"""MMD^2 is a squared distance, so it cannot be negative and must grow with drift.

The shipped statistic used a per-term median bandwidth (kxx, kyy, kxy each their own
kernel) but calibrated against a pooled-kernel null. That breaks both halves of the
contract: kxx.mean() + kyy.mean() - 2*kxy.mean() is only ||mu_P - mu_Q||^2 when the
three terms share one k, so the "distance" went negative, and the observed value was
scored against a null built from a different kernel, so p_value came out 1.0 for a 0.5
sigma mean shift that the shared-kernel test rejects at 0.005. Worse, a mean shift
inflates the *cross*-block median, so the statistic fell as drift grew: the detector was
quietest exactly when it should have been loudest.
"""

from __future__ import annotations

import numpy as np
import pytest

torch = pytest.importorskip("torch")

from model_observatory.drift import mmd as mmd_module  # noqa: E402
from model_observatory.drift.mmd import mmd_two_sample  # noqa: E402


def _shared_kernel_stat(ref: np.ndarray, cur: np.ndarray) -> float:
    """Reference implementation of the biased MMD^2 the docstring promises."""
    kzz, _ = mmd_module._kernel_matrix(
        torch.as_tensor(np.vstack([ref, cur]), dtype=torch.float64)
    )
    n = len(ref)
    return mmd_module._block_mmd2(kzz, torch.arange(n), torch.arange(n, len(kzz)))


@pytest.mark.parametrize("shift", [0.0, 0.25, 0.5, 1.0, 3.0])
def test_the_statistic_is_a_non_negative_distance_and_grows_with_the_shift(shift: float) -> None:
    rng = np.random.default_rng(11)
    ref = rng.normal(size=(200, 3))
    cur = rng.normal(loc=shift, size=(200, 3))
    res = mmd_two_sample(ref, cur, n_permutations=99)
    assert res.statistic >= 0.0
    assert res.statistic == pytest.approx(_shared_kernel_stat(ref, cur), rel=1e-9)
    if shift >= 0.5:
        assert res.fired, f"a {shift} sigma multivariate shift must fire, got p={res.p_value}"


def test_the_p_value_separates_drift_from_iid_instead_of_pinning_both_high() -> None:
    """HEAD scored p=1.0 on both classes, so no alpha could ever separate them."""
    rng = np.random.default_rng(3)
    iid = [mmd_two_sample(rng.normal(size=(150, 2)), rng.normal(size=(150, 2)), 99).p_value for _ in range(8)]
    drift = [
        mmd_two_sample(rng.normal(size=(150, 2)), rng.normal(loc=0.6, size=(150, 2)), 99).p_value
        for _ in range(8)
    ]
    assert max(drift) < 0.05, drift
    assert min(iid) > max(drift), (iid, drift)


def test_the_iid_false_positive_rate_tracks_alpha_instead_of_sitting_at_zero() -> None:
    """A test that never rejects is not a calibrated test: p must be ~uniform under H0."""
    alpha, reps, rejections = 0.10, 40, 0
    for i in range(reps):
        g = np.random.default_rng(1000 + i)
        res = mmd_two_sample(g.normal(size=(80, 2)), g.normal(size=(80, 2)), n_permutations=99, alpha=alpha)
        rejections += int(res.fired)
    assert 0 < rejections <= 9, f"FP rate {rejections}/{reps} is not alpha={alpha} behaviour"


def test_observed_and_permuted_blocks_use_the_identical_gram_matrix() -> None:
    """A permutation null is only a null if the observed statistic is scored by the same kernel."""
    z = torch.as_tensor(np.random.default_rng(0).normal(size=(60, 2)), dtype=torch.float64)
    kzz, med = mmd_module._kernel_matrix(z)
    d = torch.cdist(z, z) ** 2
    assert torch.allclose(kzz, torch.exp(-d / med) + torch.exp(-d.sqrt() / med.sqrt()), atol=0, rtol=0)
    assert float(kzz.diagonal().max()) == pytest.approx(2.0)  # Gaussian + Laplacian self-kernel


def test_the_drift_scan_reports_an_mmd_firing_for_a_shifted_window() -> None:
    """The user-visible symptom lives in run_scan: the multivariate verdict stayed silent."""
    engine = pytest.importorskip("model_observatory.drift.engine")
    g = np.random.default_rng(21)
    ref = [(f"f{i}", g.normal(size=400)) for i in range(3)]
    cur = [(f"f{i}", g.normal(loc=0.7, size=400)) for i in range(3)]
    verdicts = engine.run_scan(ref, cur, cfg=engine.ScanConfig(alpha=0.05))
    fired = [v for v in verdicts if v.detector == "mmd"]
    assert fired, verdicts
    assert fired[0].fired and fired[0].p_value is not None and fired[0].score >= 0.0


@pytest.mark.parametrize("n_perm", [9, 49, 99])
def test_the_smallest_attainable_p_value_is_rejectable_at_that_alpha(n_perm: int) -> None:
    """The plus-one estimator floors p at 1/(1+n_perm); alpha exactly there must still fire.

    At n_perm=99, alpha=0.01 (the engine's alpha, a cheap permutation count) a strict
    less-than left the floor equal to alpha, so no amount of drift could reject.
    """
    g = np.random.default_rng(n_perm)
    res = mmd_two_sample(
        g.normal(size=(120, 2)), g.normal(loc=4.0, size=(120, 2)), n_permutations=n_perm, alpha=1.0 / (1 + n_perm)
    )
    assert res.p_value == pytest.approx(1.0 / (1 + n_perm))
    assert res.fired, f"p at the floor ({res.p_value}) with alpha={1.0/(1+n_perm)} must reject"
