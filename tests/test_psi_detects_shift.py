"""Behavior: PSI grows with shift magnitude and crosses the crit threshold."""


from model_observatory.drift.psi import psi


def test_psi_monotone_in_shift_magnitude(rng):
    ref = rng.normal(size=5000)
    scores = [psi(ref, rng.normal(m, 1.0, size=2000)) for m in (0.0, 0.25, 0.5, 1.0, 2.0)]
    # epsilon floor can tie tiny values; require non-decreasing then a strict rise
    assert scores == sorted(scores)
    assert scores[-1] > scores[0] + 0.5


def test_one_sigma_shift_exceeds_crit_target(rng, gaussian_pair):
    ref, cur = gaussian_pair
    # TARGET: 0.8-sigma mean shift on 1200 samples should exceed psi_crit=0.25
    assert psi(ref, cur) > 0.25


def test_variance_only_shift_still_visible(rng):
    ref = rng.normal(size=5000)
    cur = rng.normal(0.0, 2.0, size=2000)
    assert psi(ref, cur) > 0.1
