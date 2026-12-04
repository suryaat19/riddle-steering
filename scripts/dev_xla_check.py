#!/usr/bin/env python
"""Check the TPU code path on a CPU-backed XLA device, without a TPU.

    pip install "torch==2.8.0" "torch_xla==2.8.0"          # CPU wheels are enough
    PJRT_DEVICE=CPU CPU_NUM_DEVICES=4 python scripts/dev_xla_check.py

Builds a tiny random Qwen2, runs steered generation, activation collection and the KL
layer sweep once on plain CPU torch, then shards the same model over a 4-device SPMD mesh
and runs them again through the XLA path. Outputs must match. This catches sharding,
static-cache and recompilation-avoidance bugs; it says nothing about TPU speed or memory.
"""
from __future__ import annotations

import pathlib
import sys
import tempfile

ROOT = pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "tests"))

import numpy as np
import torch
import test_integration as ti
from transformers import Qwen2Config, Qwen2ForCausalLM

from riddle_steering import device as dev
from riddle_steering import patching, vectors
from riddle_steering.generate import generate_batch
from riddle_steering.model import steering_hook

NAMES = ["deduction", "backtracking"]


def run(model, tok, vec, records):
    outputs, box = {}, {"alpha": 0.0}
    with steering_hook(model, 3, vec, box):
        for alpha in (0.0, 1.0, -1.0):
            box["alpha"] = alpha
            outputs[alpha] = generate_batch(model, tok, ["the model is a", "okay let me think"],
                                            6, greedy=True, fixed_batch=4)
    collected = vectors.collect_activations(model, tok, records, NAMES, 512, log_every=1000)
    windows = patching.build_windows(records, "backtracking", 64, 5)
    built = vectors.build_vectors(collected, NAMES, 4, 1)
    curve = patching.kl_layer_sweep(model, built["vectors"]["backtracking"], windows, 4)
    return outputs, collected["mean_all"], curve


def compiles() -> int:
    import torch_xla.debug.metrics as met
    data = met.metric_data("CompileTime")
    return data[0] if data else 0


def check_compiles_do_not_grow_with_length(model, tok) -> None:
    """The bug this guards against: HF generate recompiled the model at every decode step."""
    prompts = ["the model is a", "okay let me think"]
    generate_batch(model, tok, prompts, 8, greedy=True, fixed_batch=4)      # warm up small ops
    counts = {}
    for n in (16, 48):                                                      # new cache length each
        before = compiles()
        generate_batch(model, tok, prompts, n, greedy=True, fixed_batch=4)
        counts[n] = compiles() - before
    again = compiles()
    generate_batch(model, tok, prompts, 48, greedy=True, fixed_batch=4)
    assert compiles() == again, "an identical second call recompiled"
    assert counts[48] <= counts[16] + 2, (
        f"compiles grew with generation length: {counts} (a program is being built per step)")
    print(f"compiles per fresh length: {counts} (constant => fixed shapes hold)")


def main() -> None:
    tok = ti.build_tokenizer(pathlib.Path(tempfile.mkdtemp()))
    config = Qwen2Config(vocab_size=len(ti.VOCAB_WORDS), hidden_size=64, intermediate_size=128,
                         num_hidden_layers=4, num_attention_heads=4, num_key_value_heads=2,
                         max_position_embeddings=512, tie_word_embeddings=True)
    torch.manual_seed(0)
    model = Qwen2ForCausalLM(config).eval()
    vec = np.random.default_rng(0).normal(scale=5, size=64).astype(np.float32)
    records = ti._records(tok, 12)

    reference = run(model, tok, vec, records)
    dev.shard_model_for_tpu(model)
    assert dev.is_xla(model), "model did not land on an XLA device"
    result = run(model, tok, vec, records)

    check_compiles_do_not_grow_with_length(model, tok)
    assert reference[0] == result[0], f"generations differ:\n{reference[0]}\n{result[0]}"
    assert reference[0][0.0] != reference[0][1.0], "steering had no effect (bad test vector)"
    assert np.allclose(reference[1], result[1], atol=1e-3), "activation means differ"
    assert np.allclose(reference[2], result[2], atol=1e-3, rtol=1e-2), "KL curves differ"
    print("OK: XLA/SPMD path matches CPU for steered generation, activations and KL sweep")


if __name__ == "__main__":
    main()
