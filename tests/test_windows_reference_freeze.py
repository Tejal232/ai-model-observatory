"""Behavior: sliding window capacity, reference freeze and re-anchoring."""

import numpy as np

from model_observatory.drift.windows import ReferenceWindow, SlidingWindow, subsample


def test_window_evicts_oldest_beyond_capacity():
    w = SlidingWindow(size=10)
    w.push(list(range(20)))
    assert w.is_full
    assert w.array()[0] == 10.0
    assert w.array()[-1] == 19.0


def test_window_not_full_until_capacity():
    w = SlidingWindow(size=100)
    w.push([1.0, 2.0])
    assert not w.is_full


def test_reference_is_frozen_until_reanchored():
    ref = ReferenceWindow(values=np.arange(100.0), label="train")
    ref.window_id = 7
    ref.reanchor(np.arange(50.0), label="post-retrain")
    assert ref.label == "post-retrain"
    assert ref.window_id == 0
    assert ref.values.size == 50


def test_subsample_is_deterministic_and_bounded(rng):
    x = rng.normal(size=(1000, 3))
    a = subsample(x, 100, seed=5)
    b = subsample(x, 100, seed=5)
    assert a.shape == (100, 3)
    assert np.array_equal(a, b)
    assert subsample(x[:10], 100).shape == (10, 3)


def test_window_rejects_tiny_size():
    import pytest

    with pytest.raises(ValueError):
        SlidingWindow(size=1)
