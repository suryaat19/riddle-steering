"""Statistics, gates and result tables."""
from __future__ import annotations

import logging
from collections.abc import Sequence
from typing import Any

import numpy as np
import pandas as pd
from scipy.stats import wilcoxon

from .parsing import behaviour_fraction, normalise_answer, parse_segments

LOGGER = logging.getLogger(__name__)


def bootstrap_ci(values: Sequence[float], seed: int, iters: int = 4000,
                 alpha: float = 0.05) -> tuple[float, float]:
    data = np.asarray(list(values), dtype=float)
    if data.size < 3:
        return float("nan"), float("nan")
    rng = np.random.default_rng(seed)
    means = rng.choice(data, size=(iters, data.size), replace=True).mean(axis=1)
    lo = float(np.percentile(means, 100 * alpha / 2))
    hi = float(np.percentile(means, 100 * (1 - alpha / 2)))
    return round(lo, 5), round(hi, 5)


def fractions_by_key(annotations: dict[str, dict], behaviors: Sequence[str]) -> dict[str, dict]:
    valid = set(behaviors)
    out: dict[str, dict] = {}
    for key, row in annotations.items():
        segments, _ = parse_segments(row["annotated"], valid)
        if segments:
            out[key] = {b: behaviour_fraction(segments, b) for b in behaviors}
    return out


DOSE_STAT_COLUMNS = ("base_frac", "steered_frac", "delta", "ci_lo", "ci_hi", "cohen_d",
                     "wilcoxon_p")
DOSE_GEN_COLUMNS = ("strict_acc_pct", "lenient_acc_pct", "closed_pct", "repetition_rate",
                    "chain_chars", "english_internal_pct")


def dose_response(steered: pd.DataFrame, fractions: dict[str, dict], target: str,
                  alphas: Sequence[float], seed: int) -> pd.DataFrame:
    """Paired comparison of each alpha against alpha=0 on the same riddle.

    The column set is fixed regardless of how much data survived, so plotting and
    gate code can rely on the schema. Missing values are NaN rather than absent.
    """
    cids = sorted(steered["cid"].unique()) if len(steered) else []
    rows: list[dict[str, Any]] = []
    for alpha in alphas:
        base, test = [], []
        for cid in cids:
            k0, ka = f"{cid}|0.0", f"{cid}|{alpha}"
            if k0 in fractions and ka in fractions:
                base.append(fractions[k0][target])
                test.append(fractions[ka][target])
        subset = steered[steered["alpha"] == alpha] if len(steered) else steered
        row: dict[str, Any] = {"alpha": alpha, "n_pairs": len(base)}
        row.update({col: float("nan") for col in DOSE_STAT_COLUMNS})
        row.update({col: float("nan") for col in DOSE_GEN_COLUMNS})
        if len(base) >= 5:
            b, s = np.asarray(base), np.asarray(test)
            delta = s - b
            pvalue = float("nan")
            if alpha != 0.0 and np.any(delta != 0):
                try:
                    pvalue = float(wilcoxon(b, s).pvalue)
                except ValueError:
                    pvalue = float("nan")
            lo, hi = bootstrap_ci(delta, seed)
            row.update({
                "base_frac": round(float(b.mean()), 5),
                "steered_frac": round(float(s.mean()), 5),
                "delta": round(float(delta.mean()), 5),
                "ci_lo": lo, "ci_hi": hi,
                "cohen_d": round(float(delta.mean() / (delta.std(ddof=1) + 1e-9)), 3),
                "wilcoxon_p": round(pvalue, 6) if pvalue == pvalue else float("nan"),
            })
        if len(subset):
            row.update({
                "strict_acc_pct": round(100 * subset["strict"].mean(), 2),
                "lenient_acc_pct": round(100 * subset["lenient"].mean(), 2),
                "closed_pct": round(100 * subset["closed"].mean(), 2),
                "repetition_rate": round(float(subset["repetition_rate"].mean()), 4),
                "chain_chars": int(subset["chain_chars"].mean()),
                "english_internal_pct": round(100 * subset["english_internal"].mean(), 2),
            })
        rows.append(row)
    return pd.DataFrame(rows)


def cross_behaviour(fractions: dict[str, dict], cids: Sequence[str], behaviors: Sequence[str],
                    alphas: Sequence[float]) -> pd.DataFrame:
    """Change in every behaviour, to show the intervention is selective."""
    rows = []
    for alpha in alphas:
        row: dict[str, Any] = {"alpha": alpha}
        for behaviour in behaviors:
            deltas = [fractions[f"{c}|{alpha}"][behaviour] - fractions[f"{c}|0.0"][behaviour]
                      for c in cids
                      if f"{c}|0.0" in fractions and f"{c}|{alpha}" in fractions]
            row[behaviour] = round(float(np.mean(deltas)), 5) if deltas else None
        rows.append(row)
    return pd.DataFrame(rows).set_index("alpha")


def self_eval_metrics(rows: Sequence[dict]) -> pd.DataFrame:
    """TPR, TNR and balanced accuracy of the model judging its own answers."""
    if not rows:
        return pd.DataFrame()
    df = pd.DataFrame(list(rows))
    correct = []
    for _, r in df.iterrows():
        gold, pred = normalise_answer(r["answer"]), normalise_answer(r["pred"])
        correct.append(int(bool(pred) and (pred == gold or (len(gold) > 1 and gold in pred))))
    df["correct"] = correct

    out = []
    for alpha, group in df.groupby("alpha"):
        parsed = group[group["verdict"].isin(["yes", "no"])]
        pos = parsed[parsed["correct"] == 1]
        neg = parsed[parsed["correct"] == 0]
        tpr = 100 * float((pos["verdict"] == "yes").mean()) if len(pos) else float("nan")
        tnr = 100 * float((neg["verdict"] == "no").mean()) if len(neg) else float("nan")
        out.append({"alpha": alpha, "n": len(parsed), "n_correct": len(pos), "n_wrong": len(neg),
                    "tpr_pct": round(tpr, 2), "tnr_pct": round(tnr, 2),
                    "balanced_pct": round((tpr + tnr) / 2, 2),
                    "unparsed": int((group["verdict"] == "unparsed").sum())})
    return pd.DataFrame(out)


def evaluate_gates(cfg, steered: pd.DataFrame, fractions: dict[str, dict], dose: pd.DataFrame,
                   split_half_cosine: float) -> pd.DataFrame:
    """Five checks. G1 to G3 are setup soundness, G4 is the decision, G5 is degeneration."""
    target = cfg.target
    control = steered[steered["alpha"] == 0.0]
    gates: list[dict[str, Any]] = []

    well_formed = float((control["closed"] & control["has_answer"]).mean()) if len(control) else 0.0
    gates.append({"gate": "G1 control chains well formed",
                  "threshold": f">= {cfg.gate_well_formed:.0%}",
                  "value": f"{well_formed:.1%}", "pass": well_formed >= cfg.gate_well_formed})

    control_keys = [k for k in fractions if k.endswith("|0.0")]
    prevalence = (float(np.mean([1.0 if fractions[k][target] > 0 else 0.0 for k in control_keys]))
                  if control_keys else 0.0)
    gates.append({"gate": f"G2 {target} present in control chains",
                  "threshold": f">= {cfg.gate_prevalence:.0%}",
                  "value": f"{prevalence:.1%}", "pass": prevalence >= cfg.gate_prevalence})

    gates.append({"gate": "G3 split-half cosine (vector reliability)",
                  "threshold": f">= {cfg.gate_split_half}",
                  "value": round(split_half_cosine, 3),
                  "pass": split_half_cosine >= cfg.gate_split_half})

    hits, considered = 0, 0
    for _, row in dose.iterrows():
        if row["alpha"] == 0.0 or pd.isna(row.get("delta")):
            continue
        considered += 1
        signed = row["delta"] * (1 if row["alpha"] > 0 else -1)
        pvalue = row.get("wilcoxon_p")
        significant = pvalue is not None and not pd.isna(pvalue) and float(pvalue) < cfg.gate_max_p
        if signed >= cfg.gate_min_delta and significant:
            hits += 1
    gates.append({"gate": "G4 behaviour moves with the vector",
                  "threshold": f">= 1 alpha with delta >= {cfg.gate_min_delta} and p < {cfg.gate_max_p}",
                  "value": f"{hits}/{considered}", "pass": hits >= 1})

    base = dose[dose["alpha"] == 0.0]
    rep_increase, length_drop = float("nan"), float("nan")
    if len(base) and "repetition_rate" in dose.columns:
        base_rep = base["repetition_rate"].iloc[0]
        base_len = base["chain_chars"].iloc[0]
        if pd.notna(base_rep) and pd.notna(base_len) and float(base_len) > 0:
            rep_increase = float(dose["repetition_rate"].max()) - float(base_rep)
            length_drop = 1.0 - float(dose["chain_chars"].min()) / float(base_len)
    if pd.isna(rep_increase) or pd.isna(length_drop):
        ok = False
        value = "not measurable (no usable generations)"
    else:
        ok = (rep_increase <= cfg.gate_max_rep_increase
              and length_drop <= cfg.gate_max_length_drop)
        value = f"rep +{rep_increase:.3f}, length -{length_drop:.0%}"
    gates.append({"gate": "G5 no degeneration",
                  "threshold": (f"rep +<{cfg.gate_max_rep_increase}, "
                                f"length drop <{cfg.gate_max_length_drop:.0%}"),
                  "value": value, "pass": bool(ok)})

    return pd.DataFrame(gates)


def prevalence_table(segment_store: dict[str, list], behaviors: Sequence[str]) -> pd.DataFrame:
    rows = []
    for behaviour in behaviors:
        present, fracs = [], []
        for segments in segment_store.values():
            present.append(1 if any(label == behaviour for label, _ in segments) else 0)
            fracs.append(behaviour_fraction(segments, behaviour))
        rows.append({"behavior": behaviour,
                     "chains_with_pct": round(100 * float(np.mean(present)), 2) if present else 0.0,
                     "n_chains_with": int(np.sum(present)) if present else 0,
                     "mean_char_fraction": round(float(np.mean(fracs)), 4) if fracs else 0.0})
    return pd.DataFrame(rows)
