"""Difference-of-means steering vectors, split-half reliability, span location."""
from __future__ import annotations

import logging
import random
from collections.abc import Sequence
from pathlib import Path
from typing import Any

import numpy as np

LOGGER = logging.getLogger(__name__)
MAX_SPAN_TOKENS = 10
FORWARD_PAD = 256     # XLA only: sequence-length bucket for forward passes


def locate_spans(tokenizer, chain: str, segments: Sequence[Sequence[str]],
                 behaviors: Sequence[str]) -> tuple[list[int], dict[str, list[list[int]]]]:
    """Map each labelled span onto chain token indices.

    The cursor only moves forward, so repeated text is matched in the order the
    annotator emitted it rather than always matching the first occurrence.
    """
    enc = tokenizer(chain, add_special_tokens=False, return_offsets_mapping=True)
    offsets = enc["offset_mapping"]
    spans: dict[str, list[list[int]]] = {b: [] for b in behaviors}
    cursor = 0
    for label, text in segments:
        text = text.strip()
        if len(text) < 3 or label not in spans:
            continue
        start = chain.find(text, cursor)
        if start < 0:
            start = chain.find(text[:40], cursor)
        if start < 0:
            continue
        end = start + len(text)
        cursor = end
        idx = [k for k, (s, e) in enumerate(offsets) if e > start and s < end]
        if idx:
            spans[label].append(idx)
    return enc["input_ids"], spans


def target_positions(span_idx: Sequence[int], prompt_len: int, cap: int) -> list[int]:
    """The decision point plus the start of the behaviour.

    One position before the span (where the model commits to the behaviour) and the
    first ten tokens of the span itself (where it executes it), following the
    steering paper.
    """
    positions: list[int] = []
    if span_idx[0] > 0:
        positions.append(prompt_len + span_idx[0] - 1)
    positions += [prompt_len + k for k in span_idx[:MAX_SPAN_TOKENS]]
    return sorted({p for p in positions if 0 <= p < cap})


def difference_of_means(per_chain: Sequence[np.ndarray], mean_all: np.ndarray) -> np.ndarray:
    """Mean activation over behaviour positions minus the overall mean, rescaled.

    Rescaling each layer to the overall mean activation norm makes alpha comparable
    across layers and behaviours.
    """
    stacked = np.stack(list(per_chain), axis=0).mean(axis=0)
    direction = stacked - mean_all
    norms = np.linalg.norm(direction, axis=1, keepdims=True)
    scale = np.linalg.norm(mean_all, axis=1)[:, None]
    return (direction / np.maximum(norms, 1e-8) * scale).astype(np.float32)


def split_half(per_chain: Sequence[np.ndarray], mean_all: np.ndarray,
               seed: int) -> tuple[np.ndarray, np.ndarray]:
    """Two vectors from disjoint halves. Their cosine is the reliability ceiling."""
    order = list(range(len(per_chain)))
    random.Random(seed).shuffle(order)
    middle = len(order) // 2
    first = difference_of_means([per_chain[i] for i in order[:middle]], mean_all)
    second = difference_of_means([per_chain[i] for i in order[middle:]], mean_all)
    return first, second


def cosine(a: np.ndarray, b: np.ndarray) -> float:
    denom = float(np.linalg.norm(a) * np.linalg.norm(b))
    return float(np.dot(a, b) / denom) if denom > 0 else 0.0


def random_cosine_baseline(vector: np.ndarray, seed: int, trials: int = 300) -> float:
    rng = np.random.default_rng(seed)
    return float(np.mean([abs(cosine(vector, rng.normal(size=vector.shape[0])))
                          for _ in range(trials)]))


def collect_activations(model, tokenizer, records: list[dict], behaviors: Sequence[str],
                        max_model_len: int, log_every: int = 25) -> dict[str, Any]:
    """One forward pass per chain, keeping only the per-behaviour position means.

    Hidden states are reduced layer by layer and moved to host memory as we go. A
    full 7B hidden-state tensor for a long chain is hundreds of megabytes, so
    stacking them first would exhaust memory on a 16 GB card.

    ``torch`` is imported here rather than at module scope so the pure-numpy
    helpers above stay importable on a machine without a GPU stack.
    """
    import torch

    from .device import is_xla, pad_right, release_memory
    from .model import text_config

    n_layers = text_config(model).num_hidden_layers
    hidden = text_config(model).hidden_size
    running_sum = np.zeros((n_layers + 1, hidden), dtype=np.float64)
    token_count = 0
    per_chain: dict[str, list[tuple[str, np.ndarray]]] = {b: [] for b in behaviors}

    for i, rec in enumerate(records):
        ids = torch.tensor([rec["prompt_ids"] + rec["chain_ids"]])
        prompt_len = len(rec["prompt_ids"])
        total = ids.shape[1]
        if total > max_model_len:
            continue
        if is_xla(model):
            ids = pad_right(ids, FORWARD_PAD)   # one compiled program per bucket, not per chain
        with torch.no_grad():
            states = model(ids.to(model.device), output_hidden_states=True).hidden_states

        wanted: dict[str, list[int]] = {}
        for behaviour in behaviors:
            spans = rec["spans"].get(behaviour) or []
            positions = sorted({p for span in spans
                                for p in target_positions(span, prompt_len, total)})
            if positions:
                wanted[behaviour] = positions

        mats = {b: np.zeros((n_layers + 1, hidden), dtype=np.float32) for b in wanted}
        for layer_idx in range(n_layers + 1):
            layer = states[layer_idx][0].float().cpu().numpy()[:total]
            running_sum[layer_idx] += layer[prompt_len:].sum(axis=0)
            for behaviour, positions in wanted.items():
                mats[behaviour][layer_idx] = layer[positions].mean(axis=0)
        token_count += total - prompt_len

        for behaviour in wanted:
            per_chain[behaviour].append((rec["cid"], mats[behaviour]))

        del states
        release_memory(model)
        if (i + 1) % log_every == 0:
            LOGGER.info("activations %d/%d", i + 1, len(records))

    mean_all = (running_sum / max(token_count, 1)).astype(np.float32)
    return {"mean_all": mean_all, "per_chain": per_chain,
            "n_layers": n_layers, "hidden": hidden}


def build_vectors(collected: dict[str, Any], behaviors: Sequence[str], min_chains: int,
                  seed: int) -> dict[str, Any]:
    mean_all = collected["mean_all"]
    vectors: dict[str, np.ndarray] = {}
    halves: dict[str, tuple[np.ndarray, np.ndarray]] = {}
    counts: dict[str, int] = {}
    for behaviour in behaviors:
        items = collected["per_chain"].get(behaviour, [])
        counts[behaviour] = len(items)
        if len(items) < min_chains:
            LOGGER.warning("skipping %s: only %d chains (need %d)",
                           behaviour, len(items), min_chains)
            continue
        mats = [m for _, m in items]
        vectors[behaviour] = difference_of_means(mats, mean_all)
        halves[behaviour] = split_half(mats, mean_all, seed)
    LOGGER.info("built vectors for %s", sorted(vectors))
    return {"vectors": vectors, "halves": halves, "counts": counts, "mean_all": mean_all,
            "n_layers": collected["n_layers"], "hidden": collected["hidden"]}


def save_vectors(path: str | Path, built: dict[str, Any], curves: dict[str, np.ndarray],
                 best_layers: dict[str, int]) -> None:
    """Every vector, plus the patching curve and chosen layer for each steered behaviour."""
    payload = {"mean_all": built["mean_all"], "n_layers": np.array(built["n_layers"]),
               "hidden": np.array(built["hidden"])}
    for name, curve in curves.items():
        payload[f"curve_{name}"] = curve
        payload[f"best_layer_{name}"] = np.array(best_layers[name])
    for name, vec in built["vectors"].items():
        payload[f"u_{name}"] = vec
    for name, (a, b) in built["halves"].items():
        payload[f"h1_{name}"] = a
        payload[f"h2_{name}"] = b
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    np.savez(path, **payload)
    LOGGER.info("saved vectors to %s", path)


def load_vectors(path: str | Path):
    return np.load(path)
