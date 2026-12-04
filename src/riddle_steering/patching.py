"""Layer selection by activation patching.

The steering paper approximates the patching effect with a gradient, but KL
divergence has zero gradient at the clean point, so that approximation is not
well defined for its own stated metric. Here the true KL of the next-token
distribution is measured with the vector added.

To keep that affordable, only the first labelled span per chain is used and the
sequence is cut to a window ending at that trigger. Clean logits are computed once
per chain and reused across every layer, halving the forward passes.
"""
from __future__ import annotations

import logging
from collections.abc import Sequence

import numpy as np
import torch
import torch.nn.functional as F

from . import device as dev
from .model import patch_position_hook
from .vectors import target_positions

LOGGER = logging.getLogger(__name__)


def build_windows(records: Sequence[dict], behaviour: str, window: int,
                  limit: int) -> list[tuple[torch.Tensor, int]]:
    out: list[tuple[torch.Tensor, int]] = []
    for rec in records:
        spans = rec["spans"].get(behaviour) or []
        if not spans:
            continue
        prompt_len = len(rec["prompt_ids"])
        full = rec["prompt_ids"] + rec["chain_ids"]
        positions = target_positions(spans[0], prompt_len, len(full))
        if not positions:
            continue
        trigger = positions[0]
        if trigger < 1:
            continue
        lo = max(0, trigger - window + 1)
        out.append((torch.tensor([full[lo:trigger + 1]]), trigger - lo))
        if len(out) >= limit:
            break
    return out


def _logits_at(model, ids: torch.Tensor, pos: int, pad_to: int | None) -> torch.Tensor:
    """Next-token logits at ``pos`` as a float CPU vector.

    The position is selected with a device-side index tensor and the sequence is
    right-padded, so on XLA every window shares one program per patched layer.
    """
    if pad_to:
        ids = dev.pad_right(ids, pad_to, min_len=pad_to)
    logits = model(ids.to(model.device)).logits[0]
    index = torch.tensor([pos], device=logits.device)
    return torch.index_select(logits, 0, index)[0].float().cpu()


@torch.no_grad()
def kl_layer_sweep(model, vector: np.ndarray, windows: Sequence[tuple[torch.Tensor, int]],
                   n_layers: int) -> np.ndarray:
    """Mean absolute KL divergence per layer when the vector is added at the trigger."""
    curve = np.zeros(n_layers + 1, dtype=np.float64)
    if not len(windows):
        LOGGER.warning("no patching windows; layer curve left at zero")
        return curve

    pad_to = max(int(ids.shape[1]) for ids, _ in windows) if dev.is_xla(model) else None
    clean = [_logits_at(model, ids, pos, pad_to) for ids, pos in windows]

    for layer in range(1, n_layers + 1):
        total, count = 0.0, 0
        layer_vec = vector[layer]
        for (ids, pos), base in zip(windows, clean, strict=True):
            with patch_position_hook(model, layer, layer_vec, [pos]):
                patched = _logits_at(model, ids, pos, pad_to)
            kl = F.kl_div(F.log_softmax(patched, dim=-1), F.log_softmax(base, dim=-1),
                          log_target=True, reduction="sum")
            total += abs(float(kl))
            count += 1
        curve[layer] = total / max(count, 1)
        if layer % 4 == 0 or layer == n_layers:
            LOGGER.info("layer %d: mean |KL| %.5f", layer, curve[layer])
        dev.release_memory(model)
    return curve


def select_layer(curve: np.ndarray, n_layers: int, early_skip: float) -> int:
    """Highest-KL layer, excluding the early block where directions track token identity."""
    lo = max(1, int(early_skip * n_layers))
    if float(np.max(curve)) <= 0:
        LOGGER.warning("flat KL curve; defaulting to the middle layer")
        return n_layers // 2
    return int(np.argmax(curve[lo:]) + lo)
