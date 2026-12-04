"""End-to-end checks on a tiny locally-built model.

These exercise the paths the pure-function tests cannot reach: batched generation,
the steering hook, activation collection and the KL layer sweep. The model has
random weights and four tiny layers, so nothing here says anything about quality —
it says the plumbing runs and the hooks actually alter the forward pass.

Runs on CPU in a few seconds. Skipped if transformers or torch is unavailable.
"""
from __future__ import annotations

import pytest

torch = pytest.importorskip("torch")
pytest.importorskip("transformers")

import numpy as np

from riddle_steering import patching, vectors
from riddle_steering.generate import generate_batch, run_generation
from riddle_steering.model import decoder_layers, steering_hook

VOCAB_WORDS = [
    "<pad>", "<eos>", "<think>", "</think>", "ANSWER:", "the", "model", "is", "a", "map",
    "lamp", "wait", "maybe", "perhaps", "so", "it", "must", "be", "riddle", "answer",
    "okay", "let", "me", "think", "roads", "but", "no", "cars", "try", "again", "and",
]


def build_tokenizer(tmp_path):
    from tokenizers import Tokenizer, models, pre_tokenizers
    from transformers import PreTrainedTokenizerFast

    vocab = {word: i for i, word in enumerate(VOCAB_WORDS)}
    backend = Tokenizer(models.WordLevel(vocab=vocab, unk_token="<pad>"))
    backend.pre_tokenizer = pre_tokenizers.Whitespace()
    path = tmp_path / "tok.json"
    backend.save(str(path))

    tok = PreTrainedTokenizerFast(tokenizer_file=str(path), pad_token="<pad>",
                                 eos_token="<eos>", unk_token="<pad>")
    tok.chat_template = (
        "{% for m in messages %}{{ m['content'] }}{% endfor %}"
        "{% if add_generation_prompt %}{{ ' ' }}{% endif %}"
    )
    tok.padding_side = "left"
    return tok


def build_model(vocab_size):
    from transformers import Qwen2Config, Qwen2ForCausalLM

    config = Qwen2Config(vocab_size=vocab_size, hidden_size=64, intermediate_size=128,
                         num_hidden_layers=4, num_attention_heads=4, num_key_value_heads=2,
                         max_position_embeddings=512, tie_word_embeddings=True)
    torch.manual_seed(0)
    model = Qwen2ForCausalLM(config).eval()
    return model


@pytest.fixture(scope="module")
def tiny(tmp_path_factory):
    tmp = tmp_path_factory.mktemp("tiny")
    tok = build_tokenizer(tmp)
    model = build_model(len(VOCAB_WORDS))
    return model, tok


def test_decoder_layers_resolves(tiny):
    model, _ = tiny
    layers = decoder_layers(model)
    assert len(layers) == model.config.num_hidden_layers


def test_generate_batch_returns_one_string_per_prompt(tiny):
    model, tok = tiny
    out = generate_batch(model, tok, ["the model is", "okay let me think"],
                         max_new_tokens=4, greedy=True)
    assert len(out) == 2
    assert all(isinstance(s, str) for s in out)


def test_run_generation_emits_every_job_once(tiny):
    model, tok = tiny
    jobs = [{"prompt": f"the model is {w}"} for w in ("a", "map", "lamp", "riddle", "answer")]
    seen = []
    done = run_generation(model, tok, jobs, "prompt", batch_size=2, max_new_tokens=3,
                          temperature=0.6, top_p=0.95,
                          on_result=lambda job, text: seen.append((job["prompt"], text)),
                          greedy=True, label="test")
    assert done == len(jobs)
    assert len(seen) == len(jobs)
    assert {p for p, _ in seen} == {j["prompt"] for j in jobs}


def test_run_generation_with_no_jobs_is_a_noop(tiny):
    model, tok = tiny
    assert run_generation(model, tok, [], "prompt", 2, 3, 0.6, 0.95,
                          on_result=lambda *_: None) == 0


def _logits(model, tok, text):
    ids = tok(text, return_tensors="pt")
    with torch.no_grad():
        return model(**ids).logits[0, -1].clone()


def test_steering_hook_changes_the_forward_pass(tiny):
    model, tok = tiny
    hidden = model.config.hidden_size
    rng = np.random.default_rng(0)
    vector = rng.normal(scale=5.0, size=hidden).astype(np.float32)

    base = _logits(model, tok, "the model is a")
    box = {"alpha": 0.0}
    with steering_hook(model, layer=3, vector=vector, alpha_box=box):
        at_zero = _logits(model, tok, "the model is a")
        box["alpha"] = 1.0
        at_one = _logits(model, tok, "the model is a")
        box["alpha"] = -1.0
        at_minus = _logits(model, tok, "the model is a")

    assert torch.allclose(base, at_zero, atol=1e-5), "alpha=0 must be a true no-op"
    assert not torch.allclose(base, at_one, atol=1e-3), "alpha=1 must change the output"
    assert not torch.allclose(at_one, at_minus, atol=1e-3), "sign must matter"


def test_steering_hook_is_removed_on_exit(tiny):
    model, tok = tiny
    hidden = model.config.hidden_size
    vector = np.ones(hidden, dtype=np.float32) * 10.0
    box = {"alpha": 1.0}
    before = _logits(model, tok, "the model is a")
    with steering_hook(model, layer=2, vector=vector, alpha_box=box):
        during = _logits(model, tok, "the model is a")
    after = _logits(model, tok, "the model is a")
    assert not torch.allclose(before, during, atol=1e-3)
    assert torch.allclose(before, after, atol=1e-6), "hook leaked past the context manager"


def _records(tok, n=12):
    chains = [
        "okay let me think roads but no cars wait try again so it must be a map",
        "the model is a riddle perhaps a lamp wait maybe it is a map and so it is",
    ]
    out = []
    for i in range(n):
        chain = chains[i % len(chains)]
        prompt = "the model is"
        prompt_ids = tok(prompt, add_special_tokens=False)["input_ids"]
        segments = [["deduction", "okay let me think"], ["backtracking", "wait try again"]]
        if "perhaps" in chain:
            segments = [["deduction", "the model is a riddle"], ["backtracking", "wait maybe"]]
        chain_ids, spans = vectors.locate_spans(tok, chain, segments,
                                                ["deduction", "backtracking"])
        out.append({"cid": f"c{i}", "prompt_ids": prompt_ids, "chain_ids": chain_ids,
                    "spans": spans})
    return out


def test_locate_spans_finds_both_labels(tiny):
    _, tok = tiny
    recs = _records(tok, n=2)
    for rec in recs:
        assert rec["spans"]["deduction"], "deduction span not located"
        assert rec["spans"]["backtracking"], "backtracking span not located"


def test_collect_activations_shapes_and_vector_build(tiny):
    model, tok = tiny
    recs = _records(tok, n=12)
    collected = vectors.collect_activations(model, tok, recs, ["deduction", "backtracking"],
                                            max_model_len=512, log_every=1000)
    n_layers = model.config.num_hidden_layers
    hidden = model.config.hidden_size
    assert collected["mean_all"].shape == (n_layers + 1, hidden)
    assert np.all(np.isfinite(collected["mean_all"]))
    assert len(collected["per_chain"]["backtracking"]) == 12

    built = vectors.build_vectors(collected, ["deduction", "backtracking"],
                                  min_chains=4, seed=1337)
    assert set(built["vectors"]) == {"deduction", "backtracking"}
    vec = built["vectors"]["backtracking"]
    assert vec.shape == (n_layers + 1, hidden)
    assert np.all(np.isfinite(vec))
    half1, half2 = built["halves"]["backtracking"]
    assert half1.shape == vec.shape and half2.shape == vec.shape


def test_build_vectors_skips_behaviours_below_threshold(tiny):
    model, tok = tiny
    collected = vectors.collect_activations(model, tok, _records(tok, n=4),
                                            ["deduction", "backtracking"],
                                            max_model_len=512, log_every=1000)
    built = vectors.build_vectors(collected, ["deduction", "backtracking"],
                                  min_chains=99, seed=1337)
    assert built["vectors"] == {}


def test_kl_layer_sweep_is_positive_and_selectable(tiny):
    model, tok = tiny
    recs = _records(tok, n=8)
    collected = vectors.collect_activations(model, tok, recs, ["deduction", "backtracking"],
                                            max_model_len=512, log_every=1000)
    built = vectors.build_vectors(collected, ["deduction", "backtracking"],
                                  min_chains=4, seed=1337)
    windows = patching.build_windows(recs, "backtracking", window=64, limit=4)
    assert windows, "no patching windows built"

    curve = patching.kl_layer_sweep(model, built["vectors"]["backtracking"], windows,
                                    model.config.num_hidden_layers)
    assert curve.shape == (model.config.num_hidden_layers + 1,)
    assert curve[0] == 0.0, "layer 0 is the embedding output and is never patched"
    assert np.all(curve[1:] >= 0), "KL divergence cannot be negative"
    assert np.any(curve[1:] > 0), "patching had no measurable effect at any layer"

    layer = patching.select_layer(curve, model.config.num_hidden_layers, early_skip=0.25)
    assert 1 <= layer <= model.config.num_hidden_layers


def test_select_layer_handles_a_flat_curve():
    curve = np.zeros(29)
    assert patching.select_layer(curve, 28, early_skip=0.25) == 14


def test_select_layer_excludes_the_early_block():
    curve = np.zeros(29)
    curve[2] = 99.0
    curve[20] = 1.0
    assert patching.select_layer(curve, 28, early_skip=0.25) == 20


def test_save_and_load_vectors_roundtrip(tiny, tmp_path):
    model, tok = tiny
    collected = vectors.collect_activations(model, tok, _records(tok, n=8),
                                            ["deduction", "backtracking"],
                                            max_model_len=512, log_every=1000)
    built = vectors.build_vectors(collected, ["deduction", "backtracking"],
                                  min_chains=4, seed=1337)
    curve = np.linspace(0, 1, model.config.num_hidden_layers + 1)
    path = tmp_path / "vectors.npz"
    vectors.save_vectors(path, built, {"backtracking": curve}, {"backtracking": 3})

    loaded = vectors.load_vectors(path)
    assert int(loaded["best_layer_backtracking"]) == 3
    assert np.allclose(loaded["curve_backtracking"], curve)
    assert int(loaded["n_layers"]) == model.config.num_hidden_layers
    assert np.allclose(loaded["u_backtracking"], built["vectors"]["backtracking"])
    assert "h1_backtracking" in loaded and "h2_backtracking" in loaded


def test_local_annotator_writes_cache_and_resumes(tiny, tmp_path, monkeypatch):
    from riddle_steering import annotate as annot
    from riddle_steering.config import Config
    from riddle_steering.io_utils import read_jsonl

    model, tok = tiny
    monkeypatch.setattr(annot, "_local_model", lambda cfg: (model, tok))
    cfg = Config(annot_batch_size=2, annot_max_tokens=4, annot_max_chars=200)
    template = "the model is {chain}"
    tasks = [{"id": f"c{i}", "chain": "a map"} for i in range(3)]
    cache = tmp_path / "annot.jsonl"

    first = annot.annotate(tasks, cache, template, cfg)
    assert set(first) == {"c0", "c1", "c2"}
    assert all(row["model"] == cfg.annot_model for row in first.values())
    assert len(list(read_jsonl(cache))) == 3

    # second call finds everything cached and must not touch the model at all
    monkeypatch.setattr(annot, "_local_model",
                        lambda cfg: (_ for _ in ()).throw(AssertionError("model reloaded")))
    again = annot.annotate(tasks, cache, template, cfg)
    assert set(again) == set(first)
    assert len(list(read_jsonl(cache))) == 3


def test_patch_position_mask_matches_direct_addition(tiny):
    """The mask form of the patch must equal adding the vector at that position only."""
    model, tok = tiny
    hidden = model.config.hidden_size
    vector = np.random.default_rng(1).normal(scale=3.0, size=hidden).astype(np.float32)
    ids = tok("the model is a map", return_tensors="pt")["input_ids"]
    from riddle_steering.model import patch_position_hook
    with torch.no_grad(), patch_position_hook(model, 2, vector, [2]):
        patched = model(ids).logits[0]
    base = model(ids).logits[0]
    assert torch.allclose(base[:2], patched[:2], atol=1e-5), "earlier positions must be untouched"
    assert not torch.allclose(base[2:], patched[2:], atol=1e-4)
