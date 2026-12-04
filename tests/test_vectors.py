import numpy as np

from riddle_steering.vectors import (
    cosine,
    difference_of_means,
    random_cosine_baseline,
    split_half,
    target_positions,
)


def test_target_positions_includes_trigger_and_span_start():
    pos = target_positions(list(range(5, 21)), prompt_len=100, cap=500)
    assert pos[0] == 104
    assert pos[1:] == list(range(105, 115))
    assert len(pos) == 11


def test_target_positions_at_chain_start_has_no_trigger():
    pos = target_positions(list(range(0, 5)), prompt_len=100, cap=500)
    assert pos == [100, 101, 102, 103, 104]


def test_target_positions_respects_cap():
    pos = target_positions(list(range(5, 21)), prompt_len=100, cap=108)
    assert max(pos) < 108


def test_difference_of_means_direction_and_scale():
    n_layers, hidden = 4, 16
    mean_all = np.ones((n_layers, hidden), dtype=np.float32)
    offset = np.zeros((n_layers, hidden), dtype=np.float32)
    offset[:, 0] = 5.0
    per_chain = [mean_all + offset, mean_all + offset]
    vec = difference_of_means(per_chain, mean_all)
    assert np.argmax(np.abs(vec[0])) == 0
    assert np.allclose(np.linalg.norm(vec, axis=1), np.linalg.norm(mean_all, axis=1), rtol=1e-4)


def test_difference_of_means_is_zero_offset_safe():
    mean_all = np.ones((2, 8), dtype=np.float32)
    vec = difference_of_means([mean_all.copy()], mean_all)
    assert np.all(np.isfinite(vec))


def test_split_half_recovers_a_shared_direction():
    rng = np.random.default_rng(0)
    n_layers, hidden = 2, 64
    mean_all = np.zeros((n_layers, hidden), dtype=np.float32) + 0.1
    signal = rng.normal(size=(n_layers, hidden)).astype(np.float32)
    per_chain = [signal + 0.2 * rng.normal(size=(n_layers, hidden)).astype(np.float32)
                 for _ in range(40)]
    a, b = split_half(per_chain, mean_all, seed=1337)
    assert cosine(a[0], b[0]) > 0.8


def test_split_half_on_pure_noise_is_unreliable():
    rng = np.random.default_rng(1)
    n_layers, hidden = 2, 64
    mean_all = np.zeros((n_layers, hidden), dtype=np.float32) + 0.1
    per_chain = [rng.normal(size=(n_layers, hidden)).astype(np.float32) for _ in range(40)]
    a, b = split_half(per_chain, mean_all, seed=1337)
    assert abs(cosine(a[0], b[0])) < 0.6


def test_cosine_edge_cases():
    v = np.array([1.0, 0.0, 0.0])
    assert cosine(v, v) == 1.0
    assert abs(cosine(v, np.array([0.0, 1.0, 0.0]))) < 1e-12
    assert cosine(v, np.zeros(3)) == 0.0


def test_random_baseline_is_small_in_high_dimensions():
    rng = np.random.default_rng(2)
    assert random_cosine_baseline(rng.normal(size=1024), seed=3, trials=100) < 0.1
