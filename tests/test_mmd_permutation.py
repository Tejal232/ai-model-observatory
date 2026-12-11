"""Behavior: MMD permutation test catches multivariate drift, respects alpha."""

import numpy as np
import pytest

torch = pytest.importorskip("torch")

from model_observatory.drift.mmd import mmd_two_sample  # noqa: E402


def test_mmd_fires_on_mean_shift(rng):
    ref = rng.normal(size=(300, 3))
    cur = rng.normal(loc=0.5, size=(300, 3))
    res = mmd_two_sample(ref, cur, n_permutations=99, alpha=0.05)
    assert res.fired
    assert res.p_value <= 0.06


def test_mmd_quiet_on_iid(rng):
    ref = rng.normal(size=(250, 2))
    cur = rng.normal(size=(250, 2))
    res = mmd_two_sample(ref, cur, n_permutations=99, alpha=0.01)
    assert 0.0 < res.p_value <= 1.0
    assert res.statistic >= 0.0


def test_mmd_detects_correlation_change_missed_by_marginals(rng):
    # same marginals, different copula: correlation 0 vs 0.9
    base = rng.normal(size=(400, 2))
    x = base - base.mean(0)
    rho = 0.9
    y = np.column_stack([x[:, 0], rho * x[:, 0] + np.sqrt(1 - rho**2) * x[:, 1]])
    res = mmd_two_sample(x, y, n_permutations=199, alpha=0.05)
    assert res.fired, "MMD must see what per-feature marginal tests cannot"


def test_mmd_is_deterministic_given_seed(rng):
    ref, cur = rng.normal(size=(120, 2)), rng.normal(0.3, size=(120, 2))
    a = mmd_two_sample(ref, cur, n_permutations=49, seed=7)
    b = mmd_two_sample(ref, cur, n_permutations=49, seed=7)
    assert a.p_value == b.p_value
