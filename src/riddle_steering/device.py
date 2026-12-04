"""Which accelerator we are on, and the few places where TPU and GPU genuinely differ.

Everything else in the package is written against ``model.device`` and ordinary torch
ops, so this module stays small. It is the only place that knows about ``torch_xla``,
which is imported lazily: a CUDA or CPU machine never needs it installed.

Backends
--------
cuda  P100 / T4 / L4 / A100 ... through HuggingFace ``device_map`` (and bitsandbytes
      when a model will not fit in fp16).
tpu   Kaggle's TPU VM (v5e-8) through PyTorch/XLA in SPMD mode. Weights are sharded
      tensor-parallel across every chip, which is what lets a 31B model run at all.
cpu   Last resort, used by the tests.
"""
from __future__ import annotations

import glob
import importlib.util
import logging
import os
from typing import Any

LOGGER = logging.getLogger(__name__)

TPU_MESH_AXIS = "model"


# ------------------------------------------------------------------ static shapes (XLA)

def pad_right(ids, multiple: int, pad_id: int = 0, min_len: int = 0):
    """Right-pad a (batch, seq) id tensor up to a multiple of ``multiple``.

    For forward-only passes through a causal model this changes nothing: every position
    at or before the real end attends only to real tokens, so callers just read the
    first ``seq`` positions of the output. What it buys on XLA is that chains of 1,001
    and 1,019 tokens share one compiled program instead of two.
    """
    import torch

    target = max(ids.shape[1], min_len)
    target = -(-target // multiple) * multiple
    if target == ids.shape[1]:
        return ids
    filler = torch.full((ids.shape[0], target - ids.shape[1]), pad_id, dtype=ids.dtype)
    return torch.cat([ids, filler], dim=1)


# --------------------------------------------------------------------------- detection

def tpu_visible() -> bool:
    """True when this process can see a TPU and torch_xla is installed.

    Looks at the filesystem and environment only: initialising the XLA runtime just to
    ask would claim the TPU, and only one process may hold it at a time.
    """
    if importlib.util.find_spec("torch_xla") is None:
        return False
    if os.environ.get("PJRT_DEVICE", "").upper() == "TPU":
        return True
    return bool(glob.glob("/dev/accel*") or glob.glob("/dev/vfio/[0-9]*"))


def resolve_backend(requested: str = "auto") -> str:
    """Turn ``auto`` into cuda, tpu or cpu; check that an explicit choice is possible."""
    import torch

    if requested == "auto":
        if torch.cuda.is_available():
            return "cuda"
        if tpu_visible():
            return "tpu"
        return "cpu"
    if requested == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("backend=cuda but torch.cuda.is_available() is False")
    if requested == "tpu" and importlib.util.find_spec("torch_xla") is None:
        raise RuntimeError("backend=tpu but torch_xla is not installed "
                           "(pip install torch_xla, matching your torch version)")
    return requested


def is_xla(model_or_tensor: Any) -> bool:
    """True when the object lives on an XLA (TPU) device."""
    device = getattr(model_or_tensor, "device", None)
    return device is not None and getattr(device, "type", str(device)).startswith("xla")


def is_oom(exc: BaseException) -> bool:
    """Out-of-memory on any backend. XLA reports it as a plain RuntimeError."""
    import torch

    if isinstance(exc, torch.cuda.OutOfMemoryError):
        return True
    text = str(exc).lower()
    return isinstance(exc, RuntimeError) and (
        "out of memory" in text or "resource_exhausted" in text or "ran out of memory" in text)


def release_memory(model: Any = None) -> None:
    """Free cached allocator blocks between batches."""
    import torch

    if torch.cuda.is_available():
        torch.cuda.empty_cache()
    if model is not None and is_xla(model):
        import torch_xla.core.xla_model as xm
        xm.mark_step()


# ------------------------------------------------------------------ TPU / XLA (SPMD)

_MESH: Any = None


def xla_device():
    import torch_xla.core.xla_model as xm
    return xm.xla_device()


def init_spmd():
    """Enable SPMD and return a 1 x N mesh whose second axis is the tensor-parallel one.

    ``use_spmd`` must run before any XLA tensor exists, so ``load_model`` calls this first.
    """
    global _MESH
    if _MESH is not None:
        return _MESH
    import numpy as np
    import torch_xla.runtime as xr
    from torch_xla.distributed.spmd import Mesh

    xr.use_spmd()
    n = xr.global_runtime_device_count()
    _MESH = Mesh(np.arange(n), (1, n), ("data", TPU_MESH_AXIS))
    LOGGER.info("TPU SPMD mesh: %d devices, tensor-parallel over '%s'", n, TPU_MESH_AXIS)
    return _MESH


# Linear layers whose OUTPUT dimension is split (their result stays sharded and feeds the
# next layer), and the ones whose INPUT dimension is split (their result is all-reduced).
# This is the standard Megatron layout; GSPMD inserts the collectives.
_COLUMN_PARALLEL = ("q_proj", "k_proj", "v_proj", "gate_proj", "up_proj", "query_key_value",
                    "qkv_proj", "gate_up_proj", "fc1", "wi", "w1", "w3", "c_attn", "c_fc")
_ROW_PARALLEL = ("o_proj", "down_proj", "out_proj", "fc2", "wo", "w2", "c_proj", "dense")


def shard_spec(name: str, shape: tuple[int, ...]) -> tuple[str | None, ...] | None:
    """Mesh axis for each dimension of a parameter, or None to replicate it.

    Pure function of the parameter name and shape so it can be tested without a TPU.
    1-D tensors (norms, biases) are small and stay replicated, except biases of
    column-parallel layers, which must follow their layer's output split.
    """
    axis = TPU_MESH_AXIS
    leaf_module = name.rsplit(".", 2)[-2] if name.count(".") >= 1 else name
    is_bias = name.endswith(".bias")

    if len(shape) == 1:
        if is_bias and leaf_module in _COLUMN_PARALLEL:
            return (axis,)
        return None
    if len(shape) != 2:
        return None
    if "embed" in name or name.startswith("lm_head") or ".lm_head" in name:
        # embedding: split the hidden dim; output head: split the vocab dim
        return (None, axis) if "embed" in name else (axis, None)
    if leaf_module in _COLUMN_PARALLEL:
        return (axis, None)
    if leaf_module in _ROW_PARALLEL:
        return (None, axis)
    # Unknown big matrix (new architecture): split its larger dimension.
    return (axis, None) if shape[0] >= shape[1] else (None, axis)


def shard_model_for_tpu(model) -> Any:
    """Move a CPU-resident model onto the TPU mesh, parameter by parameter.

    Going one parameter at a time keeps the transient device-0 footprint to the largest
    single tensor (the embedding, ~1 GB), instead of materialising the whole model on one
    16 GB chip before sharding it.
    """
    import torch
    import torch_xla.distributed.spmd as xs

    mesh = init_spmd()
    device = xla_device()
    sharded = replicated = 0
    moved: dict[int, torch.nn.Parameter] = {}   # tied weights share one Parameter
    # A Parameter cannot swap its storage between device types, so each one is replaced.
    for mod_name, module in model.named_modules():
        for key, param in list(module._parameters.items()):
            if param is None:
                continue
            if id(param) not in moved:
                new = torch.nn.Parameter(param.data.to(device), requires_grad=False)
                spec = shard_spec(f"{mod_name}.{key}" if mod_name else key, tuple(new.shape))
                if spec is not None:
                    xs.mark_sharding(new, mesh, spec)
                    sharded += 1
                else:
                    replicated += 1
                moved[id(param)] = new
            module._parameters[key] = moved[id(param)]
    for module in model.modules():
        for key, buf in module._buffers.items():
            if buf is not None:
                module._buffers[key] = buf.to(device)
    LOGGER.info("sharded %d parameters, replicated %d small ones", sharded, replicated)
    return model
