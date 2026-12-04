#!/usr/bin/env python
"""Stage 3 — build steering vectors and pick a layer for each steered behaviour.

    python scripts/03_extract.py --config configs/telugu.yaml
"""
from __future__ import annotations

import argparse
import logging

import numpy as np
import pandas as pd

from riddle_steering import patching, plots, vectors
from riddle_steering.config import add_config_args, load_config
from riddle_steering.io_utils import read_json, read_jsonl, setup_logging, write_json
from riddle_steering.model import load_model

LOGGER = logging.getLogger("stage3")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    add_config_args(parser)
    args = parser.parse_args()
    cfg = load_config(args.config, args.overrides)
    setup_logging(args.log_level, cfg.path("logs/03_extract.log"))

    parsed_path = cfg.path(f"parsed_{cfg.tag}.jsonl")
    segments_path = cfg.path(f"segments_{cfg.tag}.json")
    for path in (parsed_path, segments_path):
        if not path.exists():
            raise SystemExit(f"{path} not found — run the earlier stages first")

    traces = {r["cid"]: r for r in read_jsonl(parsed_path)}
    segments = read_json(segments_path)
    extract_cids = [c for c in segments if c in traces and traces[c]["split"] == "extract"]
    LOGGER.info("%d annotated chains on the extract split", len(extract_cids))

    model, tokenizer = load_model(cfg.model_id, cfg.dtype, cfg.attn_implementation,
                                 cfg.device_map, cfg.trust_remote_code,
                                 backend=cfg.backend, quantization=cfg.quantization)

    records = []
    for cid in extract_cids:
        row = traces[cid]
        prompt_ids = tokenizer(row["prompt"], add_special_tokens=False)["input_ids"]
        chain_ids, spans = vectors.locate_spans(tokenizer, row["chain"], segments[cid],
                                                cfg.behaviors)
        budget = cfg.max_model_len - len(prompt_ids)
        if budget < 64 or not chain_ids:
            continue
        records.append({"cid": cid, "prompt_ids": prompt_ids,
                        "chain_ids": chain_ids[:budget], "spans": spans})
    LOGGER.info("%d usable records", len(records))
    if not records:
        raise SystemExit("no usable records — check that stage 2 produced segments")

    collected = vectors.collect_activations(model, tokenizer, records, cfg.behaviors,
                                            cfg.max_model_len)
    built = vectors.build_vectors(collected, cfg.behaviors, cfg.min_chains_for_vector, cfg.seed)
    n_layers = built["n_layers"]

    # Every behaviour gets its own layer: the one where its vector moves the
    # next-token distribution most is not necessarily the same for all six.
    curves: dict[str, np.ndarray] = {}
    best_layers: dict[str, int] = {}
    skipped: dict[str, str] = {}
    for target in cfg.targets:
        if target not in built["vectors"]:
            skipped[target] = (f"in {built['counts'].get(target, 0)} chains, "
                               f"need {cfg.min_chains_for_vector}")
            LOGGER.warning("not steering %s: %s (gate G2 fails)", target, skipped[target])
            continue
        windows = patching.build_windows(records, target, cfg.patch_window, cfg.patch_n)
        if not windows:
            skipped[target] = "no usable patching window"
            LOGGER.warning("not steering %s: %s", target, skipped[target])
            continue
        LOGGER.info("%s: patching on %d windows of up to %d tokens",
                    target, len(windows), cfg.patch_window)
        curves[target] = patching.kl_layer_sweep(model, built["vectors"][target], windows,
                                                 n_layers)
        best_layers[target] = patching.select_layer(curves[target], n_layers,
                                                    cfg.early_layer_skip)
        LOGGER.info("%s: selected layer %d of %d", target, best_layers[target], n_layers)
    if not best_layers:
        raise SystemExit("no behaviour has a usable vector; steering would be meaningless")

    vec_path = cfg.path("vectors.npz")
    vectors.save_vectors(vec_path, built, curves, best_layers)
    loaded = vectors.load_vectors(vec_path)

    per_target: dict[str, dict] = {}
    for target, best in best_layers.items():
        target_vec = loaded[f"u_{target}"][best]
        sh = vectors.cosine(loaded[f"h1_{target}"][best], loaded[f"h2_{target}"][best])
        rows = [{"comparison": f"split-half {target} (reliability ceiling)",
                 "cosine": round(sh, 4)}]
        for behaviour in cfg.behaviors:
            if behaviour == target or f"u_{behaviour}" not in loaded:
                continue
            rows.append({"comparison": f"{target} vs {behaviour}",
                         "cosine": round(vectors.cosine(target_vec,
                                                        loaded[f"u_{behaviour}"][best]), 4)})
        rows.append({"comparison": "random direction",
                     "cosine": round(vectors.random_cosine_baseline(target_vec, cfg.seed), 4)})
        reliability = pd.DataFrame(rows)
        reliability.to_csv(cfg.target_path(target, "vector_reliability.csv"), index=False)
        LOGGER.info("%s vector reliability\n%s", target, reliability.to_string(index=False))
        if sh < cfg.gate_split_half:
            LOGGER.warning("%s split-half cosine %.3f is below %.2f — gate G3 will fail and "
                           "its steering result will be hard to interpret",
                           target, sh, cfg.gate_split_half)

        figures = cfg.target_path(target, "figures")
        figures.mkdir(parents=True, exist_ok=True)
        plots.plot_layer_curve(curves[target], best, n_layers, cfg.early_layer_skip,
                               figures / "layer_curve.png")
        plots.plot_vector_reliability(loaded, target, cfg.behaviors, n_layers, best,
                                     figures / "vector_reliability.png")
        per_target[target] = {"best_layer": int(best), "split_half_cosine": round(sh, 4)}

    write_json(cfg.path("extract_meta.json"),
               {"n_layers": int(n_layers), "hidden": int(built["hidden"]),
                "counts": built["counts"], "vectors": sorted(built["vectors"]),
                "targets": per_target, "skipped": skipped})
    LOGGER.info("stage 3 complete: steering %s", sorted(per_target))


if __name__ == "__main__":
    main()
