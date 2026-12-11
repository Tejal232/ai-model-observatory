"""Behavior: hysteresis prevents flapping; alert only on none->fire transition."""

from model_observatory.alerts.rules import HysteresisGate


def test_no_alert_oscillation_around_single_threshold():
    # naive threshold at 0.2 would flap; hysteresis (warn 0.1 / crit 0.25) must not
    g = HysteresisGate(warn=0.1, crit=0.25)
    seq = [0.24, 0.26, 0.24, 0.26, 0.24]
    states = [g.update(v) for v in seq]
    # once crit, dropping to 0.24 (above warn) only de-escalates to warn, never none
    assert "none" not in states[1:]


def test_crit_requires_crossing_crit_threshold():
    g = HysteresisGate(warn=0.1, crit=0.25)
    assert g.update(0.2) == "warn"
    assert g.update(0.2) == "warn"  # sustained warn is not a new crit
    assert g.update(0.3) == "crit"


def test_resolution_requires_dropping_below_warn():
    g = HysteresisGate(warn=0.1, crit=0.25)
    g.update(0.3)
    assert g.update(0.2) == "warn"
    assert g.update(0.05) == "none"
