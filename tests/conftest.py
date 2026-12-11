"""Shared fixtures: seeded reference/current matrices and session helpers."""

from __future__ import annotations

import numpy as np
import pytest


@pytest.fixture
def rng() -> np.random.Generator:
    return np.random.default_rng(42)


@pytest.fixture
def gaussian_pair(rng):
    """Reference N(0,1)^n and a current with a known 0.8-sigma mean shift."""
    ref = rng.normal(0.0, 1.0, size=4000)
    cur = rng.normal(0.8, 1.0, size=1200)
    return ref, cur


@pytest.fixture
def clean_pair(rng):
    """Two i.i.d. samples from the same distribution (no-drift control)."""
    return rng.normal(0.0, 1.0, size=4000), rng.normal(0.0, 1.0, size=1200)
