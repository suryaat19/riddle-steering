#!/usr/bin/env python
"""Stage 2 — label every chain with reasoning behaviours, using a local annotator model.

    python scripts/02_annotate.py --config configs/telugu.yaml

Needs an accelerator (the annotator is a 31B model run directly, like the reasoner).
With ``annot_backend: openrouter`` it needs only OPENROUTER_API_KEY and no GPU.
"""
from __future__ import annotations

import argparse
import logging
import random

import numpy as np
import pandas as pd

from riddle_steering.analysis import prevalence_table
from riddle_steering.annotate import annotate
from riddle_steering.config import add_config_args, load_config
from riddle_steering.io_utils import read_jsonl, setup_logging, write_json
from riddle_steering.parsing import char_label_map, parse_segments, segment_coverage
from riddle_steering.prompts import annotation_prompt_template

LOGGER = logging.getLogger("stage2")
MIN_CHAIN_CHARS = 50


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    add_config_args(parser)
    parser.add_argument("--skip-agreement", action="store_true",
                        help="skip the repeated-annotation self-consistency check")
    args = parser.parse_args()
    cfg = load_config(args.config, args.overrides)
    setup_logging(args.log_level, cfg.path("logs/02_annotate.log"))

    parsed_path = cfg.path(f"parsed_{cfg.tag}.jsonl")
    if not parsed_path.exists():
        raise SystemExit(f"{parsed_path} not found — run stage 1 first")
    traces = {r["cid"]: r for r in read_jsonl(parsed_path)}
    LOGGER.info("loaded %d traces", len(traces))

    template = annotation_prompt_template(cfg.labels)
    LOGGER.info("taxonomy: %s", cfg.behaviors)

    usable = [r for r in traces.values()
              if r["closed"] and len(r["chain"]) > MIN_CHAIN_CHARS]
    LOGGER.info("%d usable chains of %d", len(usable), len(traces))
    tasks = [{"id": r["cid"], "chain": r["chain"]} for r in usable]
    annotations = annotate(tasks, cfg.path(f"annot_{cfg.tag}.jsonl"), template, cfg)

    valid = set(cfg.behaviors)
    store: dict[str, list] = {}
    rejected: dict[str, int] = {}
    coverage: list[float] = []
    for cid, row in annotations.items():
        segments, bad = parse_segments(row["annotated"], valid)
        for label in bad:
            rejected[label] = rejected.get(label, 0) + 1
        if segments:
            store[cid] = segments
            coverage.append(segment_coverage(segments, traces[cid]["chain"]))

    stats = {
        "annotated": len(annotations),
        "parsed": len(store),
        "parse_rate_pct": round(100 * len(store) / max(len(annotations), 1), 2),
        "mean_coverage": round(float(np.mean(coverage)), 4) if coverage else 0.0,
        "mean_segments": round(float(np.mean([len(v) for v in store.values()])), 2) if store else 0.0,
        "rejected_labels": dict(sorted(rejected.items(), key=lambda kv: -kv[1])[:8]),
    }
    for key, value in stats.items():
        LOGGER.info("%-20s %s", key, value)
    if stats["parse_rate_pct"] < 80:
        LOGGER.warning("low parse rate — the annotator may be ignoring the output format")
    if rejected:
        LOGGER.warning("annotator invented labels %s; tighten the descriptions or add them "
                       "to labels in the config", list(rejected)[:5])

    prevalence = prevalence_table(store, cfg.behaviors)
    prevalence.to_csv(cfg.path(f"prevalence_{cfg.tag}.csv"), index=False)
    LOGGER.info("behaviour prevalence\n%s", prevalence.to_string(index=False))
    for target in cfg.targets:
        target_row = prevalence[prevalence["behavior"] == target]
        if (len(target_row)
                and float(target_row["chains_with_pct"].iloc[0]) < 100 * cfg.gate_prevalence):
            LOGGER.warning("%s appears in only %.1f%% of chains — gate G2 will fail for it",
                           target, float(target_row["chains_with_pct"].iloc[0]))

    agreement = pd.DataFrame()
    if not args.skip_agreement and len(store) >= 5:
        picks = random.Random(cfg.seed).sample(sorted(store), min(cfg.n_repeat_annotations,
                                                                  len(store)))
        repeat_tasks = [{"id": f"{cid}#r2", "chain": traces[cid]["chain"]} for cid in picks]
        repeated = annotate(repeat_tasks, cfg.path(f"annot_repeat_{cfg.tag}.jsonl"), template, cfg,
                            temperature=cfg.annot_repeat_temperature)
        rows = []
        for cid in picks:
            key = f"{cid}#r2"
            if key not in repeated:
                continue
            second, _ = parse_segments(repeated[key]["annotated"], valid)
            if not second:
                continue
            first = store[cid]
            set1, set2 = {lab for lab, _ in first}, {lab for lab, _ in second}
            jaccard = len(set1 & set2) / max(len(set1 | set2), 1)
            chain = traces[cid]["chain"]
            map1, map2 = char_label_map(first, chain), char_label_map(second, chain)
            both = [(a, b) for a, b in zip(map1, map2, strict=True)
                    if a is not None and b is not None]
            same = sum(1 for a, b in both if a == b) / max(len(both), 1)
            rows.append({"cid": cid, "jaccard": round(jaccard, 4),
                         "label_agreement": round(same, 4)})
        agreement = pd.DataFrame(rows)
        if len(agreement):
            agreement.to_csv(cfg.path(f"agreement_{cfg.tag}.csv"), index=False)
            LOGGER.info("annotator self-consistency: jaccard %.3f, label agreement %.3f (n=%d)",
                        agreement["jaccard"].mean(), agreement["label_agreement"].mean(),
                        len(agreement))
            LOGGER.info("a steering effect smaller than 1 - %.3f is inside annotator noise",
                        agreement["label_agreement"].mean())

    spot = []
    for cid in random.Random(cfg.seed).sample(sorted(store), min(cfg.n_spotcheck, len(store))):
        for i, (label, text) in enumerate(store[cid]):
            spot.append({"cid": cid, "segment": i, "model_label": label,
                         "text": text[:400], "human_label": "", "agree": ""})
    pd.DataFrame(spot).to_csv(cfg.path(f"spotcheck_{cfg.tag}.csv"), index=False)

    write_json(cfg.path(f"segments_{cfg.tag}.json"), store)
    write_json(cfg.path(f"labels_{cfg.tag}.json"),
               {"labels": cfg.labels, "order": cfg.behaviors,
                "annot_model": cfg.annot_model, "stats": stats,
                "agreement": (agreement.mean(numeric_only=True).round(4).to_dict()
                              if len(agreement) else {})})
    LOGGER.info("wrote segments for %d chains", len(store))


if __name__ == "__main__":
    main()
