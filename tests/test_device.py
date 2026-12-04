import pytest

from riddle_steering import device as dev
from riddle_steering.config import Config, load_config

torch = pytest.importorskip("torch")


def test_shard_spec_follows_megatron_layout():
    ax = dev.TPU_MESH_AXIS
    assert dev.shard_spec("model.layers.3.self_attn.q_proj.weight", (3584, 3584)) == (ax, None)
    assert dev.shard_spec("model.layers.3.self_attn.k_proj.weight", (512, 3584)) == (ax, None)
    assert dev.shard_spec("model.layers.3.mlp.gate_proj.weight", (18944, 3584)) == (ax, None)
    assert dev.shard_spec("model.layers.3.self_attn.o_proj.weight", (3584, 3584)) == (None, ax)
    assert dev.shard_spec("model.layers.3.mlp.down_proj.weight", (3584, 18944)) == (None, ax)


def test_shard_spec_embeddings_head_and_small_tensors():
    ax = dev.TPU_MESH_AXIS
    assert dev.shard_spec("model.embed_tokens.weight", (152064, 3584)) == (None, ax)
    assert dev.shard_spec("lm_head.weight", (152064, 3584)) == (ax, None)
    assert dev.shard_spec("model.layers.0.input_layernorm.weight", (3584,)) is None
    # qwen2 q/k/v biases follow their layer's output split; o_proj has none
    assert dev.shard_spec("model.layers.0.self_attn.q_proj.bias", (3584,)) == (ax,)
    assert dev.shard_spec("model.layers.0.self_attn.o_proj.bias", (3584,)) is None


def test_shard_spec_unknown_matrix_splits_larger_dim():
    ax = dev.TPU_MESH_AXIS
    assert dev.shard_spec("model.layers.0.weird.weight", (100, 400)) == (None, ax)
    assert dev.shard_spec("model.layers.0.weird.weight", (400, 100)) == (ax, None)


def test_pad_right_buckets_lengths():
    ids = torch.arange(1, 6).unsqueeze(0)
    padded = dev.pad_right(ids, 4)
    assert padded.shape == (1, 8)
    assert torch.equal(padded[0, :5], ids[0])
    assert (padded[0, 5:] == 0).all()
    assert dev.pad_right(torch.zeros(1, 8, dtype=torch.long), 4).shape == (1, 8)
    assert dev.pad_right(ids, 4, min_len=12).shape == (1, 12)


def test_is_oom_recognises_xla_and_cuda_messages():
    assert dev.is_oom(RuntimeError("RESOURCE_EXHAUSTED: Out of memory while trying to allocate"))
    assert dev.is_oom(RuntimeError("CUDA out of memory. Tried to allocate 2 GiB"))
    assert not dev.is_oom(RuntimeError("shape mismatch"))
    assert not dev.is_oom(ValueError("out of memory"))


def test_resolve_backend_cpu_and_errors():
    assert dev.resolve_backend("cpu") == "cpu"
    if not torch.cuda.is_available():
        with pytest.raises(RuntimeError):
            dev.resolve_backend("cuda")
    assert dev.resolve_backend("auto") in {"cuda", "tpu", "cpu"}


def test_config_rejects_bad_backend_and_quantization():
    with pytest.raises(ValueError):
        Config(backend="gpu")
    with pytest.raises(ValueError):
        Config(quantization="3bit")
    with pytest.raises(ValueError):
        Config(annot_backend="api")


def test_profiles_layer_over_language_config():
    from pathlib import Path
    root = Path(__file__).resolve().parents[1] / "configs"
    cfg = load_config([root / "telugu.yaml", root / "kaggle" / "tpu_v5e8.yaml",
                       root / "kaggle" / "budget.yaml"], ["n_steer=5"])
    assert cfg.language == "telugu"            # from the language file
    assert cfg.backend == "tpu"                # from the hardware profile
    assert cfg.dtype == "bfloat16"
    assert cfg.n_riddles == 120                # budget layer wins over defaults
    assert cfg.n_steer == 5                    # --set wins over everything
    assert cfg.annot_backend == "local"
    assert cfg.out_dir.startswith("/kaggle/working")


def test_check_hardware_tpu_and_cpu_dtypes():
    from riddle_steering.model import check_hardware
    assert check_hardware("auto", "flash_attention_2", "tpu") == ("bfloat16", "sdpa")
    assert check_hardware("auto", "sdpa", "cpu") == ("float32", "sdpa")


def test_estimate_weight_gb_name_fallback():
    from riddle_steering.model import estimate_weight_gb
    assert estimate_weight_gb("nonexistent/Model-31B-it", "bfloat16") == pytest.approx(62.0)
    assert estimate_weight_gb("nonexistent/Model-7B", "float16") == pytest.approx(14.0)
    assert estimate_weight_gb("nonexistent/mystery", "float16") is None
