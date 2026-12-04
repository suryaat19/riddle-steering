#!/usr/bin/env python
"""Stage 4 — steered generation across alphas for every behaviour, plus self-evaluation.

    python scripts/04_steer.py --config configs/telugu.yaml

alpha = 0 adds nothing to the residual stream, so it is the same condition whichever
vector is hooked. It is generated once, unhooked, and shared as the control for every
behaviour (rows tagged ``target: control``). Each behaviour then runs only its
non-zero alphas, at its own layer.
"""
from __future__ import annotations

import argparse
import contextlib
import logging
import os

from riddle_steering import prompts, vectors
from riddle_steering.config import add_config_args, load_config
from riddle_steering.generate import run_generation
from riddle_steering.io_utils import JsonlAppender, done_keys, read_json, read_jsonl, setup_logging
from riddle_steering.model import load_model, steering_hook
from riddle_steering.parsing import ANSWER_RE, THINK_CLOSE

LOGGER = logging.getLogger("stage4")
CONTROL = "control"


def extract_pred(raw: str) -> str:
    tail = raw.split(THINK_CLOSE)[-1]
    match = ANSWER_RE.search(tail)
    return match.group(1).strip().split("\n")[0] if match else ""


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    add_config_args(parser)
    parser.add_argument("--skip-self-eval", action="store_true",
                        default=bool(os.environ.get("RS_SKIP_SELF_EVAL")),
                        help="skip the self-evaluation pass (also set by env RS_SKIP_SELF_EVAL=1, "
                             "which is how run_batch.sh and the notebooks reach it)")
    args = parser.parse_args()
    cfg = load_config(args.config, args.overrides)
    setup_logging(args.log_level, cfg.path("logs/04_steer.log"))

    vec_path = cfg.path("vectors.npz")
    if not vec_path.exists():
        raise SystemExit(f"{vec_path} not found — run stage 3 first")
    loaded = vectors.load_vectors(vec_path)
    meta = read_json(cfg.path("extract_meta.json"))
    targets = [t for t in cfg.targets if t in meta["targets"]]
    for missing in sorted(set(cfg.targets) - set(targets)):
        LOGGER.warning("no vector for %s (stage 3: %s); skipping it", missing,
                       meta.get("skipped", {}).get(missing, "not extracted"))
    if not targets:
        raise SystemExit(f"none of {cfg.targets} has a vector in {vec_path}")

    traces = {r["cid"]: r for r in read_jsonl(cfg.path(f"parsed_{cfg.tag}.jsonl"))}
    heldout = [r for r in traces.values() if r["split"] == "heldout"][:cfg.n_steer]
    LOGGER.info("%d held-out riddles", len(heldout))

    out_path = cfg.path("steered.jsonl")
    already = done_keys(out_path, lambda r: (r["cid"], r["target"], r["alpha"], r["kind"]))
    LOGGER.info("%d rows already present", len(already))

    model, tokenizer = load_model(cfg.model_id, cfg.dtype, cfg.attn_implementation,
                                 cfg.device_map, cfg.trust_remote_code,
                                 backend=cfg.backend, quantization=cfg.quantization)

    steered_alphas = [a for a in cfg.alphas if a != 0.0]
    total = len(heldout) * (1 + len(targets) * len(steered_alphas))
    LOGGER.info("up to %d generations at %d new tokens (%d behaviours x %d alphas + control)",
                total, cfg.max_new_tokens_steer, len(targets), len(steered_alphas))

    # (target, alphas, hook): the control first, then one block per behaviour, so a
    # behaviour's results are complete before the next one starts.
    plan = [(CONTROL, [0.0], None)]
    for target in targets:
        layer = int(meta["targets"][target]["best_layer"])
        plan.append((target, steered_alphas, (layer, loaded[f"u_{target}"][layer])))

    for target, alphas, hook in plan:
        alpha_box = {"alpha": 0.0}
        if hook:
            LOGGER.info("##### steering %s at layer %d with alphas %s", target, hook[0], alphas)
            context = steering_hook(model, hook[0], hook[1], alpha_box)
        else:
            LOGGER.info("##### control (alpha 0, no hook)")
            context = contextlib.nullcontext()
        with context:
            run_target(cfg, model, tokenizer, heldout, target, alphas, alpha_box, out_path,
                       already, args.skip_self_eval)
            alpha_box["alpha"] = 0.0

    LOGGER.info("stage 4 complete")


def run_target(cfg, model, tokenizer, heldout, target, alphas, alpha_box, out_path, already,
               skip_self_eval) -> None:
    with JsonlAppender(out_path) as sink:
        for alpha in alphas:
            alpha_box["alpha"] = float(alpha)
            jobs = [r for r in heldout if (r["cid"], target, alpha, "gen") not in already]
            LOGGER.info("=== %s alpha %s: %d to generate", target, alpha, len(jobs))

            def on_result(job: dict, text: str, _alpha=alpha) -> None:
                sink.write({"cid": job["cid"], "id": job["id"], "target": target,
                            "alpha": _alpha, "kind": "gen", "riddle": job["riddle"],
                            "answer": job["answer"], "source": job["source"], "raw": text})

            run_generation(model, tokenizer, jobs, "prompt", cfg.steer_batch_size,
                           cfg.max_new_tokens_steer, cfg.temperature, cfg.top_p,
                           on_result, label=f"{target} a={alpha}",
                           pad_multiple=cfg.tpu_pad_multiple)

    if skip_self_eval:
        return

    generated = {(r["cid"], r["alpha"]): r for r in read_jsonl(out_path)
                 if r.get("kind") == "gen" and r.get("target") == target}

    with JsonlAppender(out_path) as sink:
        for alpha in alphas:
            alpha_box["alpha"] = float(alpha)
            jobs = []
            for rec in heldout:
                key = (rec["cid"], alpha)
                if key not in generated or (rec["cid"], target, alpha, "selfeval") in already:
                    continue
                pred = extract_pred(generated[key]["raw"])
                if not pred:
                    continue
                jobs.append({"cid": rec["cid"], "id": rec["id"], "answer": rec["answer"],
                             "pred": pred,
                             "prompt": prompts.build_self_eval_prompt(tokenizer, rec["riddle"],
                                                                      pred)})
            LOGGER.info("=== %s self-eval alpha %s: %d items", target, alpha, len(jobs))

            def on_result(job: dict, text: str, _alpha=alpha) -> None:
                value = text.strip().lower()
                verdict = ("yes" if value.startswith("yes")
                           else "no" if value.startswith("no") else "unparsed")
                sink.write({"cid": job["cid"], "id": job["id"], "target": target,
                            "alpha": _alpha, "kind": "selfeval", "answer": job["answer"],
                            "pred": job["pred"], "verdict": verdict, "raw": text})

            run_generation(model, tokenizer, jobs, "prompt", cfg.steer_batch_size, 8,
                           cfg.temperature, cfg.top_p, on_result, greedy=True,
                           label=f"{target} selfeval a={alpha}",
                           pad_multiple=cfg.tpu_pad_multiple)


if __name__ == "__main__":
    main()
