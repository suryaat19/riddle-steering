#!/usr/bin/env python
"""Stage 1 — generate reasoning traces for one language.

    python scripts/01_generate.py --config configs/telugu.yaml
"""
from __future__ import annotations

import argparse
import logging

import pandas as pd

from riddle_steering import data, prompts
from riddle_steering.config import add_config_args, load_config
from riddle_steering.generate import run_generation
from riddle_steering.io_utils import (
    JsonlAppender,
    done_keys,
    read_jsonl,
    setup_logging,
    write_json,
    write_jsonl,
)
from riddle_steering.model import load_model
from riddle_steering.parsing import parse_generation, score_answer

LOGGER = logging.getLogger("stage1")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    add_config_args(parser)
    args = parser.parse_args()
    cfg = load_config(args.config, args.overrides)
    setup_logging(args.log_level, cfg.path("logs/01_generate.log"))
    LOGGER.info("language=%s variant=%s model=%s", cfg.language, cfg.reasoning_lang, cfg.model_id)

    sample_path = cfg.path(f"sample_{cfg.language}.jsonl")
    if sample_path.exists():
        sample = pd.DataFrame(list(read_jsonl(sample_path)))
        LOGGER.info("reusing existing sample (%d riddles)", len(sample))
    else:
        repo = data.ensure_dataset(cfg.data_dir, cfg.repo_url)
        pool = data.load_riddles(repo, cfg.language)
        sample = data.sample_split(pool, cfg.language, cfg.n_riddles, cfg.n_heldout, cfg.seed)
        write_jsonl(sample_path, sample.to_dict("records"))
        LOGGER.info("sampled %d riddles: %s", len(sample), dict(sample["split"].value_counts()))

    traces_path = cfg.path(f"traces_{cfg.tag}.jsonl")
    already = done_keys(traces_path, lambda r: (r["id"], r["sample_idx"]))
    LOGGER.info("%d traces already generated", len(already))

    model, tokenizer = load_model(cfg.model_id, cfg.dtype, cfg.attn_implementation,
                                 cfg.device_map, cfg.trust_remote_code,
                                 backend=cfg.backend, quantization=cfg.quantization)

    jobs = []
    for row in sample.to_dict("records"):
        for idx in range(cfg.n_samples):
            if (row["id"], idx) in already:
                continue
            message = prompts.riddle_user_message(row["riddle"], cfg.display, cfg.reasoning_lang)
            job = dict(row)
            job["sample_idx"] = idx
            job["prompt"] = prompts.build_chat_prompt(tokenizer, message)
            jobs.append(job)
    LOGGER.info("%d generations to run", len(jobs))

    with JsonlAppender(traces_path) as sink:
        def on_result(job: dict, text: str) -> None:
            row = {k: job[k] for k in ("id", "riddle", "answer", "source", "split",
                                       "sample_idx", "prompt")}
            row["raw"] = text
            sink.write(row)

        run_generation(model, tokenizer, jobs, "prompt", cfg.gen_batch_size,
                       cfg.max_new_tokens, cfg.temperature, cfg.top_p, on_result,
                       label="generate", pad_multiple=cfg.tpu_pad_multiple)

    rows = []
    for row in read_jsonl(traces_path):
        parsed = parse_generation(row["raw"], cfg.script_range)
        strict, lenient = score_answer(row["answer"], parsed["pred"])
        rows.append({**row, **parsed, "strict": strict, "lenient": lenient,
                     "cid": f"{row['id']}#s{row['sample_idx']}"})
    parsed_path = cfg.path(f"parsed_{cfg.tag}.jsonl")
    write_jsonl(parsed_path, rows)

    df = pd.DataFrame(rows)
    ok = df["closed"] & df["has_answer"]
    summary = {
        "language": cfg.language, "variant": cfg.reasoning_lang, "n_rows": len(df),
        "well_formed_pct": round(100 * float(ok.mean()), 2),
        "closed_pct": round(100 * float(df["closed"].mean()), 2),
        "has_answer_pct": round(100 * float(df["has_answer"].mean()), 2),
        "mean_latin_ratio": round(float(df["latin_ratio"].mean()), 4),
        "mean_native_ratio": round(float(df["native_ratio"].mean()), 4),
        "english_internal_pct": round(100 * float(df["english_internal"].mean()), 2),
        "mean_repetition_rate": round(float(df["repetition_rate"].mean()), 4),
        "mean_chain_chars": int(df["chain_chars"].mean()),
        "strict_acc_pct": round(100 * float(df["strict"].mean()), 2),
        "lenient_acc_pct": round(100 * float(df["lenient"].mean()), 2),
    }
    write_json(cfg.path(f"meta_{cfg.tag}.json"),
               {"tag": cfg.tag, "family": cfg.family, "config": cfg.to_dict(),
                "summary": summary})

    for key, value in summary.items():
        LOGGER.info("%-24s %s", key, value)
    if summary["well_formed_pct"] < 100 * cfg.gate_well_formed:
        LOGGER.warning("only %.1f%% of chains are well formed; raise max_new_tokens or check "
                       "the prompt before annotating", summary["well_formed_pct"])
    LOGGER.info("wrote %s", parsed_path)


if __name__ == "__main__":
    main()
