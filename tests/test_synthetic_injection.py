"""Behavior: synthetic injections are reproducible and never mutate the source."""

import numpy as np

from model_observatory.inject_synthetics.corruptions import CorruptionParams, apply_corruption
from model_observatory.inject_synthetics.streams import build_episode_plan, inject


def test_sudden_shift_applies_only_after_t_start():
    base = [0.0] * 20
    params = CorruptionParams(kind="sudden", t_start=10, t_end=20, magnitude=5.0)
    out = apply_corruption(base, params, std=1.0)
    assert out[:10] == [0.0] * 10
    assert all(v > 4.0 for v in out[10:])


def test_injection_is_deterministic_given_plan(rng):
    base = rng.normal(size=60_000)
    eps = build_episode_plan(
        "run-a", "demo", horizon=60_000, types=("sudden", "gradual"),
        magnitudes=("medium",), gap_windows=6,
    )
    a, b = inject(base, eps, seed=1), inject(base, eps, seed=1)
    assert len(eps) == 2
    assert np.array_equal(a, b)


def test_input_stream_not_mutated():
    base = np.zeros(100)
    snapshot = base.copy()
    params = CorruptionParams(kind="sudden", t_start=50, t_end=100, magnitude=3.0)
    apply_corruption(list(base), params, std=1.0)
    apply_corruption(base, params, std=1.0)  # accepts ndarray too, still copy-on-write
    assert np.array_equal(base, snapshot)


def test_gradual_ramp_is_monotonic():
    base = np.zeros(100, dtype=float)
    params = CorruptionParams(kind="gradual", t_start=20, t_end=100, magnitude=2.0, ramp_windows=4)
    out = apply_corruption(base.tolist(), params, std=1.0)
    active = [v for v in out[20:100]]
    assert active == sorted(active)


def test_clean_control_untouched():
    base = [1.0, 2.0, 3.0]
    params = CorruptionParams(kind="clean", t_start=0, t_end=3, magnitude=9.0)
    assert apply_corruption(base, params, std=1.0) == base


def test_unknown_kind_raises():
    import pytest

    with pytest.raises(ValueError, match="unknown corruption"):
        apply_corruption([1.0], CorruptionParams("bogus", 0, 1, 1.0), std=1.0)
