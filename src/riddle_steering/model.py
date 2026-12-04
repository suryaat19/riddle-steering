"""Model loading, hardware checks and the steering hook.

Generation and steering share one code path on purpose. In an earlier notebook
version the baseline came from vLLM and steered runs from HuggingFace, which mixed
the intervention with the inference stack; here alpha=0 is the same code as any
other alpha.
"""
from __future__ import annotations

import contextlib
import logging
import re
from collections.abc import Iterator

import torch

from . import device as dev

LOGGER = logging.getLogger(__name__)

DTYPES = {"float16": torch.float16, "bfloat16": torch.bfloat16, "float32": torch.float32}
PASCAL = (6, 0)
# Fraction of total GPU memory the weights may take before "auto" quantization kicks in.
# The rest is for the KV cache and activations.
FIT_FRACTION = 0.92


def describe_gpus() -> list[dict]:
    if not torch.cuda.is_available():
        LOGGER.warning("no CUDA device visible")
        return []
    info = []
    for i in range(torch.cuda.device_count()):
        props = torch.cuda.get_device_properties(i)
        info.append({"index": i, "name": props.name,
                     "capability": (props.major, props.minor),
                     "total_gb": round(props.total_memory / 1e9, 1)})
        LOGGER.info("gpu %d: %s sm_%d%d %.1f GB", i, props.name, props.major, props.minor,
                    props.total_memory / 1e9)
    return info


def check_hardware(dtype: str, attn_implementation: str,
                   backend: str = "cuda") -> tuple[str, str]:
    """Resolve ``dtype: auto`` and validate dtype / attention against the hardware.

    TPU: bfloat16 is native and the default; float16 works but has the narrower range.
    Pascal (P100, sm_60) and Turing (T4, sm_75) have no bfloat16, and neither has
    FlashAttention, so those are downgraded rather than left to fail in the first
    forward pass.
    """
    if backend == "tpu":
        if dtype == "auto":
            dtype = "bfloat16"
        if attn_implementation.startswith("flash"):
            LOGGER.warning("FlashAttention is CUDA only; using sdpa on TPU")
            attn_implementation = "sdpa"
        return dtype, attn_implementation
    if backend == "cpu":
        return ("float32" if dtype == "auto" else dtype), "sdpa"

    gpus = describe_gpus()
    if not gpus:
        return ("float16" if dtype == "auto" else dtype), attn_implementation
    oldest = min(g["capability"] for g in gpus)

    if dtype == "auto":
        dtype = "bfloat16" if oldest >= (8, 0) else "float16"
        LOGGER.info("dtype auto -> %s (oldest GPU is sm_%d%d)", dtype, *oldest)
    if dtype == "bfloat16" and oldest < (8, 0):
        LOGGER.warning("bfloat16 needs sm_80+; falling back to float16")
        dtype = "float16"
    if attn_implementation.startswith("flash") and oldest < (8, 0):
        LOGGER.warning("FlashAttention needs sm_80+; falling back to sdpa")
        attn_implementation = "sdpa"
    if oldest <= PASCAL:
        LOGGER.warning(
            "Pascal GPU detected (sm_%d%d). vLLM and FlashAttention do not support it; "
            "this project uses HuggingFace generate with sdpa, which does. "
            "Install a torch build that still ships sm_60 kernels (cu126 or earlier).",
            oldest[0], oldest[1])
    smallest = min(g["total_gb"] for g in gpus)
    if smallest < 20 and len(gpus) == 1:
        LOGGER.warning("single %.0f GB GPU: a 7B model in fp16 leaves little room for KV cache; "
                       "reduce gen_batch_size if you hit OOM", smallest)
    return dtype, attn_implementation


def estimate_weight_gb(model_id: str, dtype: str, trust_remote_code: bool = True) -> float | None:
    """Weight size in GB, from the config alone (no download of the weights).

    Builds the architecture on the ``meta`` device, which allocates nothing, and counts
    parameters. Falls back to the ``31b`` / ``7b`` hint in the repo name; None if neither
    works.
    """
    bytes_per = {"float16": 2, "bfloat16": 2, "float32": 4}.get(dtype, 2)
    try:
        from accelerate import init_empty_weights
        from transformers import AutoConfig, AutoModelForCausalLM

        config = AutoConfig.from_pretrained(model_id, trust_remote_code=trust_remote_code)
        with init_empty_weights():
            skeleton = AutoModelForCausalLM.from_config(config, trust_remote_code=trust_remote_code)
        return sum(p.numel() for p in skeleton.parameters()) * bytes_per / 1e9
    except Exception as exc:  # offline, gated, or an architecture without a causal-LM head
        LOGGER.debug("could not build %s on the meta device (%s); trying the name", model_id, exc)
    match = re.search(r"(\d+(?:\.\d+)?)\s*b(?![a-z])", model_id.lower())
    return float(match.group(1)) * bytes_per if match else None


def choose_quantization(requested: str, model_id: str, dtype: str, backend: str,
                        trust_remote_code: bool = True) -> str:
    """Resolve ``auto`` to ``none`` or ``4bit``. Quantization is CUDA only (bitsandbytes)."""
    if requested != "auto":
        if requested != "none" and backend != "cuda":
            LOGGER.warning("quantization=%s needs CUDA; ignoring it on %s", requested, backend)
            return "none"
        return requested
    if backend != "cuda":
        return "none"
    total = sum(g["total_gb"] for g in describe_gpus())
    need = estimate_weight_gb(model_id, dtype, trust_remote_code)
    if need is None:
        LOGGER.warning("cannot estimate the size of %s; loading unquantized", model_id)
        return "none"
    choice = "4bit" if need > FIT_FRACTION * total else "none"
    LOGGER.info("%s needs ~%.1f GB in %s, GPUs have %.1f GB -> quantization %s",
                model_id, need, dtype, total, choice)
    return choice


def _quantization_config(mode: str, dtype: str):
    if mode == "none":
        return None
    try:
        import bitsandbytes  # noqa: F401
        from transformers import BitsAndBytesConfig
    except ImportError as exc:
        raise RuntimeError(f"quantization={mode} needs bitsandbytes "
                           "(pip install bitsandbytes)") from exc
    if mode == "8bit":
        return BitsAndBytesConfig(load_in_8bit=True)
    return BitsAndBytesConfig(load_in_4bit=True, bnb_4bit_quant_type="nf4",
                              bnb_4bit_use_double_quant=True,
                              bnb_4bit_compute_dtype=DTYPES[dtype])


def _auto_classes() -> list:
    """Causal-LM first; multimodal checkpoints (Gemma 4) only load through these others."""
    import transformers

    names = ("AutoModelForCausalLM", "AutoModelForImageTextToText", "AutoModelForMultimodalLM")
    return [getattr(transformers, n) for n in names if hasattr(transformers, n)]


def _from_pretrained(model_id: str, attn_implementation: str, kwargs: dict):
    """Try each Auto class and, for each, the requested attention then eager."""
    last: Exception | None = None
    for auto_cls in _auto_classes():
        for attn in dict.fromkeys([attn_implementation, "eager"]):
            try:
                return auto_cls.from_pretrained(model_id, attn_implementation=attn, **kwargs)
            except (ValueError, ImportError, RuntimeError, KeyError) as exc:
                if dev.is_oom(exc):
                    raise
                last = exc
                LOGGER.warning("%s with attn=%s failed for %s: %s", auto_cls.__name__, attn,
                               model_id, str(exc)[:200])
    raise RuntimeError(f"no Auto class could load {model_id}") from last


def load_model(model_id: str, dtype: str = "auto", attn_implementation: str = "sdpa",
               device_map: str = "auto", trust_remote_code: bool = True,
               padding_side: str = "left", backend: str = "auto",
               quantization: str = "none"):
    """Load a causal LM and its tokenizer onto whichever accelerator is present.

    cuda  fp16/bf16 across the visible GPUs via ``device_map`` (optionally 4/8-bit).
    tpu   bf16 on the host, then sharded over the TPU mesh (see ``device.shard_spec``).
    cpu   float32, for tests.
    """
    from transformers import AutoTokenizer

    backend = dev.resolve_backend(backend)
    dtype, attn_implementation = check_hardware(dtype, attn_implementation, backend)
    quantization = choose_quantization(quantization, model_id, dtype, backend,
                                       trust_remote_code)
    LOGGER.info("loading %s | backend=%s dtype=%s quantization=%s", model_id, backend, dtype,
                quantization)

    tokenizer = AutoTokenizer.from_pretrained(model_id, padding_side=padding_side,
                                              trust_remote_code=trust_remote_code)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token

    kwargs = {"torch_dtype": DTYPES[dtype], "trust_remote_code": trust_remote_code,
              "low_cpu_mem_usage": True}
    if backend == "cuda":
        kwargs["device_map"] = device_map
        quant_config = _quantization_config(quantization, dtype)
        if quant_config is not None:
            kwargs["quantization_config"] = quant_config
    if backend == "tpu":
        dev.init_spmd()   # before any XLA tensor exists

    model = _from_pretrained(model_id, attn_implementation, kwargs)
    if backend == "tpu":
        dev.shard_model_for_tpu(model)
    model.eval()
    config = text_config(model)
    LOGGER.info("loaded %s | %d layers | hidden %d", model_id,
                config.num_hidden_layers, config.hidden_size)
    return model, tokenizer


def text_config(model):
    """The language-model config, which sits one level down on multimodal checkpoints."""
    config = model.config
    return config.get_text_config() if hasattr(config, "get_text_config") else config


def decoder_layers(model):
    """The transformer block list, for hook registration."""
    for attr in ("model.layers", "transformer.h", "model.decoder.layers"):
        obj = model
        try:
            for part in attr.split("."):
                obj = getattr(obj, part)
            return obj
        except AttributeError:
            continue
    raise AttributeError("could not locate decoder layers on this model")


@contextlib.contextmanager
def steering_hook(model, layer: int, vector, alpha_box: dict) -> Iterator[None]:
    """Add ``alpha * vector`` to the residual stream at the output of ``layer``.

    ``layer`` is 1-indexed to match hidden_states, where index 0 is the embedding
    output, so layer L is ``decoder_layers[L - 1]``.

    ``alpha_box`` is read at call time, so one registered hook serves every strength
    including zero, which keeps the control on the identical code path.
    """
    block = decoder_layers(model)[layer - 1]
    vec = torch.as_tensor(vector)

    def hook(_module, _inputs, output):
        alpha = float(alpha_box.get("alpha", 0.0))
        if alpha == 0.0:
            return output
        hidden = output[0] if isinstance(output, tuple) else output
        shifted = hidden + alpha * vec.to(hidden.device, hidden.dtype)
        return (shifted,) + output[1:] if isinstance(output, tuple) else shifted

    handle = block.register_forward_hook(hook)
    try:
        yield
    finally:
        handle.remove()


@contextlib.contextmanager
def patch_position_hook(model, layer: int, vector, positions) -> Iterator[None]:
    """Add a vector at specific token positions only, for activation patching.

    The positions become a 0/1 mask tensor rather than a Python index. Same arithmetic,
    but on XLA a literal index is baked into the compiled program, so every distinct
    position would trigger a recompile; a mask is just another input.
    """
    block = decoder_layers(model)[layer - 1]
    vec = torch.as_tensor(vector)
    pos = list(positions)

    def hook(_module, _inputs, output):
        hidden = output[0] if isinstance(output, tuple) else output
        mask = torch.zeros(1, hidden.shape[1], 1, dtype=hidden.dtype)
        mask[:, pos, :] = 1.0
        shifted = hidden + mask.to(hidden.device) * vec.to(hidden.device, hidden.dtype)
        return (shifted,) + output[1:] if isinstance(output, tuple) else shifted

    handle = block.register_forward_hook(hook)
    try:
        yield
    finally:
        handle.remove()
