import numpy as np
import pandas as pd

from riddle_steering.analysis import (
    bootstrap_ci,
    cross_behaviour,
    dose_response,
    evaluate_gates,
    fractions_by_key,
    prevalence_table,
    self_eval_metrics,
)
from riddle_steering.config import Config


def make_steered(alphas, n=20, rep=0.05, chars=1000):
    rows = []
    for alpha in alphas:
        for i in range(n):
            rows.append({"cid": f"c{i}", "alpha": alpha, "strict": i % 5 == 0,
                         "lenient": i % 3 == 0, "closed": True, "has_answer": True,
                         "repetition_rate": rep, "chain_chars": chars,
                         "english_internal": False})
    return pd.DataFrame(rows)


def make_annotations(alphas, n=20, effect=0.08, seed=0):
    """Synthetic annotator output where backtracking scales with alpha."""
    rng = np.random.default_rng(seed)
    out = {}
    for alpha in alphas:
        for i in range(n):
            base = 0.15 + 0.02 * rng.standard_normal()
            share = float(np.clip(base + effect * alpha, 0.01, 0.9))
            back = int(200 * share)
            ded = 200 - back
            out[f"c{i}|{alpha}"] = {
                "annotated": (f'["backtracking"]{"b" * back}["end-section"]'
                              f'["deduction"]{"d" * ded}["end-section"]')
            }
    return out


def test_bootstrap_ci_brackets_a_known_effect():
    rng = np.random.default_rng(0)
    lo, hi = bootstrap_ci(rng.normal(0.05, 0.08, 200), seed=1)
    assert lo < 0.05 < hi
    assert hi - lo < 0.05


def test_bootstrap_ci_handles_tiny_samples():
    lo, hi = bootstrap_ci([0.1, 0.2], seed=1)
    assert np.isnan(lo) and np.isnan(hi)


def test_dose_response_recovers_monotone_effect():
    alphas = [-1.0, 0.0, 1.0]
    fractions = fractions_by_key(make_annotations(alphas), ["backtracking", "deduction"])
    dose = dose_response(make_steered(alphas), fractions, "backtracking", alphas, seed=1)
    assert len(dose) == 3
    deltas = dict(zip(dose["alpha"], dose["delta"], strict=True))
    assert deltas[-1.0] < 0 < deltas[1.0]
    assert abs(deltas[0.0]) < 1e-9
    positive = dose[dose["alpha"] == 1.0].iloc[0]
    assert positive["wilcoxon_p"] < 0.05
    assert positive["ci_lo"] > 0


def test_dose_response_marks_control_row_without_a_pvalue():
    alphas = [0.0, 1.0]
    fractions = fractions_by_key(make_annotations(alphas), ["backtracking", "deduction"])
    dose = dose_response(make_steered(alphas), fractions, "backtracking", alphas, seed=1)
    control = dose[dose["alpha"] == 0.0].iloc[0]
    assert control["wilcoxon_p"] is None or np.isnan(control["wilcoxon_p"])


def test_dose_response_flags_too_few_pairs():
    dose = dose_response(make_steered([0.0, 1.0], n=2), {}, "backtracking", [0.0, 1.0], seed=1)
    assert (dose["n_pairs"] == 0).all()
    assert "delta" not in dose.columns or dose["delta"].isna().all()


def test_cross_behaviour_shows_selectivity():
    alphas = [0.0, 1.0]
    behaviors = ["backtracking", "deduction"]
    fractions = fractions_by_key(make_annotations(alphas), behaviors)
    cross = cross_behaviour(fractions, [f"c{i}" for i in range(20)], behaviors, alphas)
    assert cross.loc[1.0, "backtracking"] > 0
    assert cross.loc[1.0, "deduction"] < 0


def test_self_eval_metrics_computes_tpr_and_tnr():
    rows = [{"alpha": 0.0, "answer": "map", "pred": "map", "verdict": "yes"},
            {"alpha": 0.0, "answer": "map", "pred": "map", "verdict": "no"},
            {"alpha": 0.0, "answer": "map", "pred": "lamp", "verdict": "no"},
            {"alpha": 0.0, "answer": "map", "pred": "lamp", "verdict": "yes"}]
    out = self_eval_metrics(rows).iloc[0]
    assert out["tpr_pct"] == 50.0
    assert out["tnr_pct"] == 50.0
    assert out["balanced_pct"] == 50.0


def test_self_eval_metrics_counts_unparsed():
    rows = [{"alpha": 1.0, "answer": "map", "pred": "map", "verdict": "unparsed"}]
    assert int(self_eval_metrics(rows).iloc[0]["unparsed"]) == 1


def test_gates_pass_on_a_clean_synthetic_result():
    cfg = Config(target="backtracking")
    alphas = cfg.alphas
    fractions = fractions_by_key(make_annotations(alphas, n=40), cfg.behaviors)
    steered = make_steered(alphas, n=40)
    dose = dose_response(steered, fractions, cfg.target, alphas, seed=1)
    gates = evaluate_gates(cfg, steered, fractions, dose, split_half_cosine=0.85)
    assert gates["pass"].all(), gates.to_string()


def test_gates_catch_an_unreliable_vector():
    cfg = Config(target="backtracking")
    alphas = cfg.alphas
    fractions = fractions_by_key(make_annotations(alphas, n=40), cfg.behaviors)
    steered = make_steered(alphas, n=40)
    dose = dose_response(steered, fractions, cfg.target, alphas, seed=1)
    gates = evaluate_gates(cfg, steered, fractions, dose, split_half_cosine=0.2)
    failed = gates[~gates["pass"]]["gate"].tolist()
    assert any("G3" in g for g in failed)


def test_gates_catch_a_null_effect():
    cfg = Config(target="backtracking")
    alphas = cfg.alphas
    fractions = fractions_by_key(make_annotations(alphas, n=40, effect=0.0), cfg.behaviors)
    steered = make_steered(alphas, n=40)
    dose = dose_response(steered, fractions, cfg.target, alphas, seed=1)
    gates = evaluate_gates(cfg, steered, fractions, dose, split_half_cosine=0.9)
    failed = gates[~gates["pass"]]["gate"].tolist()
    assert any("G4" in g for g in failed)


def test_gates_catch_degeneration():
    cfg = Config(target="backtracking")
    alphas = cfg.alphas
    fractions = fractions_by_key(make_annotations(alphas, n=40), cfg.behaviors)
    steered = make_steered(alphas, n=40)
    steered.loc[steered["alpha"] == max(alphas), "repetition_rate"] = 0.9
    steered.loc[steered["alpha"] == max(alphas), "chain_chars"] = 100
    dose = dose_response(steered, fractions, cfg.target, alphas, seed=1)
    gates = evaluate_gates(cfg, steered, fractions, dose, split_half_cosine=0.9)
    failed = gates[~gates["pass"]]["gate"].tolist()
    assert any("G5" in g for g in failed)


def test_prevalence_table_counts_chains_and_fractions():
    store = {"a": [["backtracking", "xxxx"], ["deduction", "yyyy"]],
             "b": [["deduction", "zzzz"]]}
    table = prevalence_table(store, ["backtracking", "deduction"]).set_index("behavior")
    assert table.loc["backtracking", "n_chains_with"] == 1
    assert table.loc["deduction", "chains_with_pct"] == 100.0


def test_dose_response_schema_is_stable_with_no_data():
    """Plot and gate code rely on these columns existing even when nothing parsed."""
    from riddle_steering.analysis import DOSE_GEN_COLUMNS, DOSE_STAT_COLUMNS
    alphas = [-1.0, 0.0, 1.0]
    dose = dose_response(make_steered(alphas, n=2), {}, "backtracking", alphas, seed=1)
    for col in DOSE_STAT_COLUMNS + DOSE_GEN_COLUMNS:
        assert col in dose.columns, f"{col} missing from the dose-response schema"
    assert dose["delta"].isna().all()


def test_dose_response_schema_is_stable_with_empty_frame():
    from riddle_steering.analysis import DOSE_STAT_COLUMNS
    dose = dose_response(pd.DataFrame(columns=["cid", "alpha"]), {}, "backtracking",
                         [0.0, 1.0], seed=1)
    assert len(dose) == 2
    for col in DOSE_STAT_COLUMNS:
        assert col in dose.columns


def test_plots_skip_gracefully_when_there_is_nothing_to_draw(tmp_path):
    from riddle_steering import plots
    alphas = [-1.0, 0.0, 1.0]
    dose = dose_response(make_steered(alphas, n=2), {}, "backtracking", alphas, seed=1)
    target = tmp_path / "dose.png"
    plots.plot_dose_response(dose, "backtracking", target)
    assert not target.exists(), "an unplottable frame should be skipped, not drawn"

    plots.plot_dose_response(pd.DataFrame({"alpha": [0.0]}), "backtracking",
                             tmp_path / "partial.png")
    assert not (tmp_path / "partial.png").exists()

    plots.plot_self_eval(pd.DataFrame(), tmp_path / "se.png")
    assert not (tmp_path / "se.png").exists()


def test_plots_draw_when_data_is_present(tmp_path):
    from riddle_steering import plots
    cfg = Config(target="backtracking")
    alphas = cfg.alphas
    fractions = fractions_by_key(make_annotations(alphas, n=40), cfg.behaviors)
    steered = make_steered(alphas, n=40)
    dose = dose_response(steered, fractions, cfg.target, alphas, seed=1)
    out = tmp_path / "dose.png"
    plots.plot_dose_response(dose, cfg.target, out)
    assert out.exists() and out.stat().st_size > 1000


def test_gates_report_g5_as_unmeasurable_without_generations():
    """No generations at all means degeneration cannot be assessed, so G5 must not pass."""
    cfg = Config(target="backtracking")
    empty = pd.DataFrame(columns=["cid", "alpha", "strict", "lenient", "closed",
                                  "has_answer", "repetition_rate", "chain_chars",
                                  "english_internal"])
    dose = dose_response(empty, {}, cfg.target, cfg.alphas, seed=1)
    gates = evaluate_gates(cfg, empty, {}, dose, split_half_cosine=0.9)
    g5 = gates[gates["gate"].str.startswith("G5")].iloc[0]
    assert not bool(g5["pass"])
    assert "not measurable" in str(g5["value"])


def test_gates_still_measure_g5_when_generations_exist_but_annotation_failed():
    """Generations present but nothing parsed: G4 fails, G5 is still measurable."""
    cfg = Config(target="backtracking")
    steered = make_steered(cfg.alphas, n=20)
    dose = dose_response(steered, {}, cfg.target, cfg.alphas, seed=1)
    gates = evaluate_gates(cfg, steered, {}, dose, split_half_cosine=0.9).set_index("gate")
    g4 = [g for g in gates.index if g.startswith("G4")][0]
    g5 = [g for g in gates.index if g.startswith("G5")][0]
    assert not bool(gates.loc[g4, "pass"])
    assert bool(gates.loc[g5, "pass"])
