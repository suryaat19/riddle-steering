#!/usr/bin/env python
"""Stage 5 — annotate steered chains, compute results and the go/no-go gates per behaviour.

    python scripts/05_analyze.py --config configs/telugu.yaml

Annotation uses the local annotator model (``annot_backend: local``), so this stage needs
an accelerator too; with ``annot_backend: openrouter`` it needs OPENROUTER_API_KEY only.

Every steered chain is annotated once. Each behaviour is then analysed against the
shared alpha = 0 control, with its outputs under ``targets/<behaviour>/``. Two tables
compare across behaviours: ``summary.csv`` (one row per steered vector) and
``selectivity.csv`` (change in every behaviour under every vector).
"""
from __future__ import annotations

import argparse
import logging

import pandas as pd

from riddle_steering import plots
from riddle_steering.analysis import (
    cross_behaviour,
    dose_response,
    evaluate_gates,
    fractions_by_key,
    self_eval_metrics,
)
from riddle_steering.annotate import annotate
from riddle_steering.config import add_config_args, load_config
from riddle_steering.io_utils import read_json, read_jsonl, setup_logging, write_json, write_jsonl
from riddle_steering.parsing import parse_generation, score_answer
from riddle_steering.prompts import annotation_prompt_template

LOGGER = logging.getLogger("stage5")
MIN_CHAIN_CHARS = 50
CONTROL = "control"


def target_view(steered: pd.DataFrame, self_rows: list[dict], fractions: dict[str, dict],
                target: str) -> tuple[pd.DataFrame, list[dict], dict[str, dict]]:
    """One behaviour's rows plus the control, keyed ``cid|alpha`` as the analysis expects."""
    view = steered[steered["target"].isin([CONTROL, target])].copy()
    view["key"] = view["cid"] + "|" + view["alpha"].astype(str)
    view_fractions = {short: fractions[full] for short, full in zip(view["key"], view["full_key"])
                      if full in fractions}
    view_self = [r for r in self_rows if r.get("target") in (CONTROL, target)]
    return view, view_self, view_fractions


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    add_config_args(parser)
    args = parser.parse_args()
    cfg = load_config(args.config, args.overrides)
    setup_logging(args.log_level, cfg.path("logs/05_analyze.log"))

    steered_path = cfg.path("steered.jsonl")
    if not steered_path.exists():
        raise SystemExit(f"{steered_path} not found — run stage 4 first")

    gen_rows, self_rows = [], []
    for row in read_jsonl(steered_path):
        if row.get("kind") == "gen":
            parsed = parse_generation(row["raw"], cfg.script_range)
            strict, lenient = score_answer(row["answer"], parsed["pred"])
            gen_rows.append({**row, **parsed, "strict": strict, "lenient": lenient,
                             "full_key": f"{row['cid']}|{row['target']}|{row['alpha']}"})
        elif row.get("kind") == "selfeval":
            self_rows.append(row)
    steered = pd.DataFrame(gen_rows)
    LOGGER.info("%d steered generations, %d self-eval rows", len(steered), len(self_rows))
    LOGGER.info("per behaviour and alpha\n%s", steered.groupby(["target", "alpha"])[
        ["closed", "has_answer", "strict", "lenient", "repetition_rate", "chain_chars"]
    ].mean().round(3).to_string())

    template = annotation_prompt_template(cfg.labels)
    tasks = [{"id": r["full_key"], "chain": r["chain"]} for r in gen_rows
             if r["closed"] and len(r["chain"]) > MIN_CHAIN_CHARS]
    annotations = annotate(tasks, cfg.path("annot_steered.jsonl"), template, cfg)
    fractions = fractions_by_key(annotations, cfg.behaviors)
    LOGGER.info("parsed behaviour fractions for %d of %d chains", len(fractions), len(tasks))

    meta = read_json(cfg.path("extract_meta.json"))
    present = set(steered["target"].unique())
    targets = [t for t in cfg.targets if t in meta["targets"] and t in present]
    if not targets:
        raise SystemExit("no steered behaviour found in steered.jsonl — run stage 4 first")

    summary, selectivity, per_target = [], [], {}
    for target in targets:
        LOGGER.info("##### %s", target)
        tcfg = cfg.for_target(target)
        view, view_self, view_fractions = target_view(steered, self_rows, fractions, target)

        dose = dose_response(view, view_fractions, target, cfg.alphas, cfg.seed)
        dose.to_csv(cfg.target_path(target, "dose_response.csv"), index=False)
        LOGGER.info("%s dose response\n%s", target, dose.to_string(index=False))

        cross = cross_behaviour(view_fractions, sorted(view["cid"].unique()), cfg.behaviors,
                                cfg.alphas)
        cross.to_csv(cfg.target_path(target, "cross_behavior.csv"))
        LOGGER.info("%s: change in every behaviour (selectivity check)\n%s",
                    target, cross.to_string())
        selectivity.append(cross.reset_index().assign(steered=target))

        self_eval = self_eval_metrics(view_self)
        if len(self_eval):
            self_eval.to_csv(cfg.target_path(target, "self_eval.csv"), index=False)
            LOGGER.info("%s self evaluation\n%s", target, self_eval.to_string(index=False))

        info = meta["targets"][target]
        split_half = float(info["split_half_cosine"])
        gates = evaluate_gates(tcfg, view, view_fractions, dose, split_half)
        gates.to_csv(cfg.target_path(target, "gates.csv"), index=False)
        LOGGER.info("%s gates\n%s", target, gates.to_string(index=False))

        figures = cfg.target_path(target, "figures")
        figures.mkdir(parents=True, exist_ok=True)
        plots.plot_dose_response(dose, target, figures / "dose_response.png")
        plots.plot_self_eval(self_eval, figures / "self_eval.png")

        passed = bool(gates["pass"].all())
        steered_only = dose[dose["alpha"] != 0.0]
        summary.append({
            "target": target, "layer": int(info["best_layer"]),
            "split_half_cosine": split_half,
            "delta_at_max_alpha": steered_only.loc[steered_only["alpha"].idxmax(), "delta"]
            if len(steered_only) else float("nan"),
            "delta_at_min_alpha": steered_only.loc[steered_only["alpha"].idxmin(), "delta"]
            if len(steered_only) else float("nan"),
            **{g.split(" ")[0]: bool(p) for g, p in zip(gates["gate"], gates["pass"])},
            "all_gates_passed": passed,
        })
        per_target[target] = {
            "layer": int(info["best_layer"]), "split_half_cosine": split_half,
            "gates": gates.to_dict("records"), "dose_response": dose.to_dict("records"),
            "self_eval": self_eval.to_dict("records") if len(self_eval) else [],
            "all_gates_passed": passed,
        }

    summary_df = pd.DataFrame(summary)
    summary_df.to_csv(cfg.path("summary.csv"), index=False)
    LOGGER.info("summary across behaviours\n%s", summary_df.to_string(index=False))

    selectivity_df = pd.concat(selectivity, ignore_index=True)
    selectivity_df = selectivity_df[["steered", "alpha"] + cfg.behaviors]
    selectivity_df.to_csv(cfg.path("selectivity.csv"), index=False)

    write_jsonl(cfg.path("steered_parsed.jsonl"),
                [{k: v for k, v in r.items() if k != "raw"} for r in gen_rows])

    working = [t for t, r in per_target.items() if r["all_gates_passed"]]
    decision = (f"method carries on this language for {', '.join(working)}"
                if working else "no behaviour passes every gate — fix those before scaling up")
    write_json(cfg.path("result.json"),
               {"tag": cfg.tag, "language": cfg.language, "family": cfg.family,
                "model_id": cfg.model_id, "targets": targets, "alphas": cfg.alphas,
                "labels": cfg.behaviors, "n_layers": int(meta["n_layers"]),
                "skipped": meta.get("skipped", {}), "per_target": per_target,
                "behaviours_passing": working, "decision": decision})

    control = steered[steered["target"] == CONTROL]
    if len(control):
        LOGGER.info("english-internal at alpha 0: %.1f%%",
                    100 * float(control["english_internal"].mean()))
    LOGGER.info("DECISION: %s", decision)


if __name__ == "__main__":
    main()
