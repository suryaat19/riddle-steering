"""Batched generation, used for both baseline and steered runs.

GPU and CPU go through ``model.generate``. TPU goes through ``generate_xla``, a decode loop
with fixed shapes, because ``generate`` recompiles the XLA program at every step.
"""
from __future__ import annotations

import inspect
import logging
import time
from collections.abc import Callable, Sequence
from typing import Any

import torch

from . import device as dev

LOGGER = logging.getLogger(__name__)


def _sort_by_length(prompts: Sequence[str]) -> list[int]:
    """Group similar lengths together so padding waste stays low."""
    return sorted(range(len(prompts)), key=lambda i: len(prompts[i]))


def pad_batch(prompts: Sequence[str], size: int) -> list[str]:
    """Repeat the last prompt until there are ``size`` of them.

    XLA compiles one program per tensor shape, so a short final batch would trigger a
    fresh multi-minute compile. The padding rows are generated and discarded.
    """
    prompts = list(prompts)
    return prompts + [prompts[-1]] * (size - len(prompts))


# Decode steps between host syncs that ask "has every row hit EOS?". Each check stalls the
# TPU pipeline, so it is not done every step.
EOS_CHECK_EVERY = 16
_LOGITS_KW: list[str | None] = []   # which "keep only the last position" kwarg this version has


def _make_static_cache(model, batch: int, total: int):
    """A StaticCache, whose constructor changed between transformers 4.x and 5.x."""
    from transformers import StaticCache

    from .model import text_config

    params = inspect.signature(StaticCache.__init__).parameters
    if "max_batch_size" in params:
        return StaticCache(config=text_config(model), max_batch_size=batch,
                           max_cache_len=total, device=model.device, dtype=model.dtype)
    return StaticCache(config=text_config(model), max_cache_len=total)


def _forward_last(model, **inputs) -> torch.Tensor:
    """Logits of the final position only (B, V); avoids a (B, L, V) tensor on prefill."""
    if not _LOGITS_KW:
        accepted = inspect.signature(model.forward).parameters
        _LOGITS_KW.append(next((k for k in ("logits_to_keep", "num_logits_to_keep")
                                if k in accepted), None))
    kw = {_LOGITS_KW[0]: 1} if _LOGITS_KW[0] else {}
    return model(**inputs, **kw).logits[:, -1]


def _sample(logits: torch.Tensor, temperature: float, top_p: float, greedy: bool) -> torch.Tensor:
    """Next token per row. Gumbel-max sampling, so no multinomial op is needed on XLA."""
    logits = logits.float()
    if greedy:
        return logits.argmax(-1)
    logits = logits / max(temperature, 1e-5)
    if top_p < 1.0:
        sorted_logits, order = torch.sort(logits, descending=True, dim=-1)
        probs = torch.softmax(sorted_logits, dim=-1)
        drop = (probs.cumsum(-1) - probs) > top_p       # keeps at least the best token
        sorted_logits = sorted_logits.masked_fill(drop, float("-inf"))
        logits = torch.full_like(logits, float("-inf")).scatter(-1, order, sorted_logits)
    uniform = torch.rand_like(logits).clamp_(1e-10, 1.0 - 1e-7)
    return (logits - torch.log(-torch.log(uniform))).argmax(-1)


def _eos_ids(model, tokenizer) -> list[int]:
    ids: set[int] = set()
    for source in (getattr(model, "generation_config", None), tokenizer):
        value = getattr(source, "eos_token_id", None)
        if value is not None:
            ids.update(value if isinstance(value, (list, tuple)) else [value])
    return sorted(ids)


@torch.no_grad()
def generate_xla(model, tokenizer, texts: Sequence[str], max_new_tokens: int,
                 temperature: float, top_p: float, greedy: bool, pad_multiple: int) -> torch.Tensor:
    """Autoregressive decoding with every tensor shape fixed, for XLA / TPU.

    ``model.generate`` cannot be used here. Its attention mask grows by one column per
    step, and XLA compiles one program per input shape, so a 2,048-token chain meant
    ~2,000 compiles of the whole sharded model (hours per batch, and no output). Here:

    * the KV cache is a static buffer of ``prompt + max_new_tokens`` slots;
    * the attention mask always spans all of those slots; future slots are masked;
    * the write position and position ids are device tensors incremented in place of
      Python ints, so they are program inputs rather than constants.

    That leaves exactly two programs per (batch, prompt-bucket): prefill and one decode
    step. Returns the generated ids (B, n), padded with the pad token after EOS.
    """
    import torch_xla.core.xla_model as xm

    enc = tokenizer(list(texts), return_tensors="pt", padding=True, pad_to_multiple_of=pad_multiple)
    ids, mask = enc["input_ids"], enc["attention_mask"]
    batch, prompt_len = ids.shape
    total = prompt_len + max_new_tokens
    device = model.device

    full_mask = torch.zeros(batch, total, dtype=mask.dtype)
    full_mask[:, :prompt_len] = mask
    position_ids = (mask.cumsum(-1) - 1).clamp(min=0)
    next_position = (position_ids[:, -1:] + 1).to(device)
    ids, full_mask, position_ids = ids.to(device), full_mask.to(device), position_ids.to(device)
    cache = _make_static_cache(model, batch, total)
    slots = torch.arange(total, device=device)[None, :]
    eos = torch.tensor(_eos_ids(model, tokenizer), device=device)
    pad_id = tokenizer.pad_token_id
    cursor = torch.tensor([prompt_len], device=device)      # next cache slot to fill

    logits = _forward_last(model, input_ids=ids, attention_mask=full_mask,
                           position_ids=position_ids, past_key_values=cache, use_cache=True,
                           cache_position=torch.arange(prompt_len, device=device))
    token = _sample(logits, temperature, top_p, greedy)
    finished = torch.zeros(batch, dtype=torch.bool, device=device)
    produced: list[torch.Tensor] = []
    xm.mark_step()
    started = time.time()
    LOGGER.info("[tpu] prefill dispatched (batch %d, prompt %d, cache %d); the first batch of "
                "each new shape also compiles, which can take minutes", batch, prompt_len, total)

    for step in range(max_new_tokens):
        token = token.masked_fill(finished, pad_id)
        produced.append(token)
        finished = finished | ((token[:, None] == eos[None, :]).sum(-1) > 0)
        if step == max_new_tokens - 1:
            break
        if step % EOS_CHECK_EVERY == EOS_CHECK_EVERY - 1:
            all_done = bool(finished.all())     # host sync: also makes the timing below real
            if step % (8 * EOS_CHECK_EVERY) == 8 * EOS_CHECK_EVERY - 1 or all_done:
                LOGGER.info("[tpu] step %d/%d | %.2f s/step | %d/%d rows finished", step + 1,
                            max_new_tokens, (time.time() - started) / (step + 1),
                            int(finished.sum()), batch)
            if all_done:
                break
        full_mask = torch.where(slots == cursor, torch.ones_like(full_mask), full_mask)
        logits = _forward_last(model, input_ids=token[:, None], attention_mask=full_mask,
                               position_ids=next_position, past_key_values=cache,
                               use_cache=True, cache_position=cursor)
        token = _sample(logits, temperature, top_p, greedy)
        cursor = cursor + 1
        next_position = next_position + 1
        xm.mark_step()
    xm.mark_step()
    return torch.stack(produced, dim=1).cpu()


@torch.no_grad()
def generate_batch(model, tokenizer, prompts: Sequence[str], max_new_tokens: int,
                   temperature: float = 0.6, top_p: float = 0.95,
                   greedy: bool = False, pad_multiple: int = 128,
                   fixed_batch: int | None = None) -> list[str]:
    """Generate for a batch of prompts.

    GPU / CPU use ``model.generate``. TPU uses ``generate_xla``, with prompts padded to a
    multiple of ``pad_multiple`` and the batch to ``fixed_batch`` so that XLA reuses its
    compiled programs from one batch to the next.
    """
    xla = dev.is_xla(model)
    n_real = len(prompts)
    if xla:
        texts = pad_batch(prompts, fixed_batch) if fixed_batch else list(prompts)
        new_tokens = generate_xla(model, tokenizer, texts, max_new_tokens, temperature, top_p,
                                  greedy, pad_multiple)
        return tokenizer.batch_decode(new_tokens, skip_special_tokens=True)[:n_real]

    enc = tokenizer(list(prompts), return_tensors="pt", padding=True)
    if enc["input_ids"].shape[-1] == 0:
        raise ValueError(
            "the tokenizer produced zero tokens for this batch. The usual cause is a "
            "tokenizer that does not match the model directory, so check that "
            "tokenizer_config.json names the right tokenizer_class and that the prompt "
            "is not empty.")
    enc.pop("token_type_ids", None)   # some tokenizers emit it; causal LMs reject it
    enc = {k: v.to(model.device) for k, v in enc.items()}
    kwargs: dict[str, Any] = {"max_new_tokens": max_new_tokens,
                              "pad_token_id": tokenizer.pad_token_id}
    if greedy:
        kwargs["do_sample"] = False
    else:
        kwargs.update({"do_sample": True, "temperature": temperature, "top_p": top_p})
    out = model.generate(**enc, **kwargs)
    new_tokens = out[:, enc["input_ids"].shape[1]:]
    return tokenizer.batch_decode(new_tokens, skip_special_tokens=True)


def run_generation(model, tokenizer, jobs: list[dict], prompt_key: str, batch_size: int,
                   max_new_tokens: int, temperature: float, top_p: float,
                   on_result: Callable[[dict, str], None], greedy: bool = False,
                   label: str = "generate", pad_multiple: int = 128) -> int:
    """Generate for every job and hand each result to ``on_result`` immediately.

    Results are emitted per batch rather than at the end, so an interrupted run
    keeps everything already finished.
    """
    if not jobs:
        LOGGER.info("[%s] nothing to do", label)
        return 0

    order = _sort_by_length([j[prompt_key] for j in jobs])
    done = 0
    start = time.time()
    for begin in range(0, len(order), batch_size):
        idx = order[begin:begin + batch_size]
        chunk = [jobs[i] for i in idx]
        try:
            texts = generate_batch(model, tokenizer, [j[prompt_key] for j in chunk],
                                   max_new_tokens, temperature, top_p, greedy, pad_multiple,
                                   fixed_batch=batch_size)
        except Exception as exc:
            if not dev.is_oom(exc) or len(chunk) == 1:
                raise
            dev.release_memory(model)
            LOGGER.warning("[%s] OOM on a batch of %d; retrying one at a time", label, len(chunk))
            texts = []
            for job in chunk:
                texts.extend(generate_batch(model, tokenizer, [job[prompt_key]],
                                            max_new_tokens, temperature, top_p, greedy,
                                            pad_multiple, fixed_batch=1))
        for job, text in zip(chunk, texts, strict=True):
            on_result(job, text)
        done += len(chunk)
        dev.release_memory(model)
        rate = done / max(time.time() - start, 1e-6)
        remaining = (len(order) - done) / max(rate, 1e-9)
        LOGGER.info("[%s] %d/%d done | %.1f items/min | eta %.0f min",
                    label, done, len(order), rate * 60, remaining / 60)
    return done
