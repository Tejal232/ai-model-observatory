"""Behavior: categorical detectors - chi-square firing, JS bounds and symmetry."""

import pytest

from model_observatory.drift.categorical import cramer_chi2, jensen_shannon, psi_categorical


def test_cramer_fires_on_category_skew():
    ref = {"a": 500, "b": 300, "c": 200}
    cur = {"a": 200, "b": 300, "c": 500}
    res = cramer_chi2(ref, cur, alpha=0.01)
    assert res["fired"]
    assert 0.0 <= res["cramers_v"] <= 1.0


def test_cramer_quiet_on_same_distribution():
    counts = {"a": 400, "b": 600}
    res = cramer_chi2(counts, dict(counts), alpha=0.01)
    assert not res["fired"]


def test_js_zero_for_identical_and_bounded():
    p = {"a": 0.5, "b": 0.5}
    q = {"a": 0.9, "b": 0.1}
    assert jensen_shannon(p, p) == pytest.approx(0.0, abs=1e-12)
    d = jensen_shannon(p, q)
    assert 0.0 < d <= 1.0 + 1e-9


def test_js_is_symmetric():
    p = {"x": 0.7, "y": 0.3, "z": 0.0}
    q = {"x": 0.2, "y": 0.3, "z": 0.5}
    assert jensen_shannon(p, q) == pytest.approx(jensen_shannon(q, p))


def test_psi_categorical_detects_new_category():
    ref = {"a": 0.9, "b": 0.1}
    cur = {"a": 0.5, "b": 0.2, "new": 0.3}
    assert psi_categorical(ref, cur) > 0.25
