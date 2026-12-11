"""Behavior: KS fires on genuine CDF shifts and stays quiet on i.i.d. data."""

import numpy as np

from model_observatory.drift.ks import ks_two_sample


def test_ks_does_not_fire_on_same_distribution(clean_pair):
    res = ks_two_sample(*clean_pair, alpha=0.01)
    assert not res.fired
    assert res.p_value > 0.01


def test_ks_fires_on_mean_shift(gaussian_pair):
    res = ks_two_sample(*gaussian_pair, alpha=0.01)
    assert res.fired
    assert 0.0 <= res.statistic <= 1.0


def test_ks_false_positive_rate_bounded_by_alpha(rng):
    # 200 trials at alpha=0.01: false firings should be roughly <= alpha (loose bound)
    fires = 0
    for i in range(200):
        r = rng.normal(size=800)
        c = np.random.default_rng(1000 + i).normal(size=400)
        fires += int(ks_two_sample(r, c, alpha=0.01).fired)
    assert fires <= 20  # 10% of 200, generous against the 1% nominal rate


def test_ks_rejects_tiny_samples():
    import pytest

    with pytest.raises(ValueError):
        ks_two_sample(np.array([1.0]), np.array([2.0]))
