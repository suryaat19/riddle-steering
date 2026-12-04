"""Behaviour annotation: a local model by default, OpenRouter as an opt-in alternative.

Both backends share one cache format (JSONL rows of ``id`` / ``model`` / ``annotated``),
so a run can be resumed, or switched between backends, without redoing finished chains.
"""
from __future__ import annotations

import asyncio
import logging
import os
from pathlib import Path
from typing import Any

import httpx

from .io_utils import JsonlAppender, read_jsonl

LOGGER = logging.getLogger(__name__)
ENDPOINT = "https://openrouter.ai/api/v1/chat/completions"
RETRY_STATUS = {408, 429, 500, 502, 503, 504}
ANNOT_MIN_PAD = 512   # TPU: annotator prompts are long, so use coarse length buckets


def get_api_key() -> str:
    key = os.environ.get("OPENROUTER_API_KEY", "").strip()
    if not key:
        raise RuntimeError("set OPENROUTER_API_KEY in the environment (see README)")
    return key


def load_cache(path: str | Path) -> dict[str, dict]:
    return {row["id"]: row for row in read_jsonl(path) if "id" in row}


async def _one(client: httpx.AsyncClient, task: dict, index: int, *, template: str,
               cache: JsonlAppender, lock: asyncio.Lock, sem: asyncio.Semaphore,
               delay: float, model: str, fallback: str, retries: int, max_chars: int,
               max_tokens: int, key: str, stats: dict) -> dict | None:
    await asyncio.sleep(index * delay)
    content = template.format(chain=task["chain"][:max_chars])
    async with sem:
        for attempt in range(retries):
            use_model = model if attempt < retries - 1 else fallback
            try:
                resp = await client.post(
                    ENDPOINT,
                    headers={"Authorization": f"Bearer {key}"},
                    json={"model": use_model, "temperature": 0.0, "max_tokens": max_tokens,
                          "messages": [{"role": "user", "content": content}]},
                    timeout=240.0,
                )
                if resp.status_code in RETRY_STATUS:
                    await asyncio.sleep(15 * (attempt + 1))
                    continue
                resp.raise_for_status()
                text = resp.json()["choices"][0]["message"]["content"]
                row = {"id": task["id"], "model": use_model, "annotated": text}
                async with lock:
                    cache.write(row)
                    stats["ok"] += 1
                    if stats["ok"] % 25 == 0:
                        LOGGER.info("annotated %d (failed %d)", stats["ok"], stats["fail"])
                return row
            except Exception as exc:
                if attempt == retries - 1:
                    LOGGER.warning("giving up on %s: %s", task["id"], exc)
                await asyncio.sleep(8 * (attempt + 1))
    async with lock:
        stats["fail"] += 1
    return None


async def annotate_async(tasks: list[dict], cache_path: str | Path, template: str,
                         cfg: Any) -> dict[str, dict]:
    """Annotate every task not already cached. Returns the full cache."""
    done = load_cache(cache_path)
    todo = [t for t in tasks if t["id"] not in done]
    LOGGER.info("annotation: %d cached, %d to do", len(done), len(todo))
    if not todo:
        return done

    key = get_api_key()
    sem = asyncio.Semaphore(cfg.annot_concurrency)
    lock = asyncio.Lock()
    stats = {"ok": 0, "fail": 0}
    delay = 60.0 / max(cfg.annot_rpm, 1)

    with JsonlAppender(cache_path) as cache:
        async with httpx.AsyncClient() as client:
            results = await asyncio.gather(*[
                _one(client, task, i, template=template, cache=cache, lock=lock, sem=sem,
                     delay=delay, model=cfg.annot_model, fallback=cfg.annot_fallback_model,
                     retries=cfg.annot_retries, max_chars=cfg.annot_max_chars,
                     max_tokens=cfg.annot_max_tokens, key=key, stats=stats)
                for i, task in enumerate(todo)])

    for row in results:
        if row:
            done[row["id"]] = row
    LOGGER.info("annotation finished: %d ok, %d failed", stats["ok"], stats["fail"])
    return done


# ------------------------------------------------------------------------ local model

_LOCAL: dict[str, Any] = {}   # (model, tokenizer) kept across calls within one process


def build_annotator_prompt(tokenizer, content: str) -> str:
    """Chat-format the annotation request. No thinking block: the output is the answer."""
    try:
        return tokenizer.apply_chat_template([{"role": "user", "content": content}],
                                             tokenize=False, add_generation_prompt=True,
                                             enable_thinking=False)
    except TypeError:   # templates that do not take the flag
        return tokenizer.apply_chat_template([{"role": "user", "content": content}],
                                             tokenize=False, add_generation_prompt=True)


def _local_model(cfg: Any):
    """Load the annotator once per process; stages 2 and 5 call ``annotate`` repeatedly."""
    if cfg.annot_model not in _LOCAL:
        from .model import load_model
        _LOCAL.clear()
        _LOCAL[cfg.annot_model] = load_model(
            cfg.annot_model, cfg.dtype, cfg.attn_implementation, cfg.device_map,
            cfg.trust_remote_code, backend=cfg.backend, quantization=cfg.annot_quantization)
    return _LOCAL[cfg.annot_model]


def annotate_local(tasks: list[dict], cache_path: str | Path, template: str,
                   cfg: Any, temperature: float = 0.0) -> dict[str, dict]:
    """Annotate every uncached task with a locally-run model.

    Greedy by default, matching the API's temperature 0. The repeated-annotation pass
    samples instead (see ``annot_repeat_temperature``): greedy decoding would return the
    identical text twice and report a meaningless 100% agreement.
    """
    done = load_cache(cache_path)
    todo = [t for t in tasks if t["id"] not in done]
    LOGGER.info("annotation (local %s): %d cached, %d to do", cfg.annot_model, len(done),
                len(todo))
    if not todo:
        return done

    from .generate import run_generation

    model, tokenizer = _local_model(cfg)
    jobs = [{"id": t["id"],
             "prompt": build_annotator_prompt(tokenizer,
                                              template.format(chain=t["chain"][:cfg.annot_max_chars]))}
            for t in todo]
    pad = max(cfg.tpu_pad_multiple, ANNOT_MIN_PAD)

    with JsonlAppender(cache_path) as cache:
        def on_result(job: dict, text: str) -> None:
            row = {"id": job["id"], "model": cfg.annot_model, "annotated": text}
            cache.write(row)
            done[job["id"]] = row

        run_generation(model, tokenizer, jobs, "prompt", cfg.annot_batch_size,
                       cfg.annot_max_tokens, temperature, 0.95, on_result,
                       greedy=temperature <= 0.0,
                       label="annotate", pad_multiple=pad)
    LOGGER.info("annotation finished: %d chains", len(todo))
    return done


def annotate(tasks: list[dict], cache_path: str | Path, template: str, cfg: Any,
             temperature: float = 0.0) -> dict[str, dict]:
    if cfg.annot_backend == "openrouter":
        return asyncio.run(annotate_async(tasks, cache_path, template, cfg))
    return annotate_local(tasks, cache_path, template, cfg, temperature)
