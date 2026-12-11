"""Behavior: PSI is zero for identical samples and non-negative always."""

import numpy as np

from model_observatory.drift.psi import psi, psi_per_bin


def test_psi_of_identical_samples_is_zero(rng):
    x = rng.normal(size=3000)
    assert abs(psi(x, x)) < 1e-9


def test_psi_is_non_negative(rng):
    a, b = rng.normal(size=2000), rng.normal(size=1500)
    assert psi(a, b) >= 0.0


def test_psi_handles_constant_feature():
    ref = np.ones(1000)
    cur = np.ones(500) * 5.0  # everything falls in one bin; must not crash
    assert np.isfinite(psi(ref, cur))


def test_per_bin_contributions_sum_to_total(rng):
    ref, cur = rng.normal(size=4000), rng.normal(0.5, size=1500)
    # epsilon floors distort only empty bins; compare against per-bin total
    assert abs(psi_per_bin(ref, cur).sum() - psi(ref, cur)) < 1e-9


def test_psi_rejects_empty_samples():
    import pytest

    with pytest.raises(ValueError):
        psi(np.array([1.0, 2.0]), np.array([]))
