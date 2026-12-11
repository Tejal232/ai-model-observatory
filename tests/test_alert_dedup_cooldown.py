"""Behavior: cooldown suppresses repeat fires; warn suppressed, crit routed."""

from datetime import UTC, datetime, timedelta

from model_observatory.alerts.dedup import AlertRouter, CandidateAlert
from model_observatory.alerts.rules import CooldownState

T0 = datetime(2026, 1, 1, tzinfo=UTC)


def _mk(sev="crit", rule="psi_drift:x", ts=T0):
    return CandidateAlert(rule_key=rule, model_id="m1", severity=sev, ts=ts)


def test_first_crit_routes_repeat_suppressed():
    router = AlertRouter(CooldownState(minutes=60), page_severity="crit")
    assert router.route(_mk()).routed
    d = router.route(_mk(ts=T0 + timedelta(minutes=10)))
    assert not d.routed and d.reason == "suppressed_cooldown"
    assert router.routed_count == 1
    assert len(router.suppressed) == 1


def test_alert_passes_after_cooldown_expires():
    router = AlertRouter(CooldownState(minutes=60), page_severity="crit")
    router.route(_mk())
    assert router.route(_mk(ts=T0 + timedelta(minutes=61))).routed


def test_distinct_rules_do_not_share_cooldown():
    router = AlertRouter(CooldownState(minutes=60), page_severity="crit")
    assert router.route(_mk(rule="psi_drift:x")).routed
    assert router.route(_mk(rule="ks_drift:x")).routed


def test_warn_severity_suppressed_and_counted():
    router = AlertRouter(CooldownState(minutes=60), page_severity="crit")
    d = router.route(_mk(sev="warn"))
    assert not d.routed and d.reason == "suppressed_low_severity"
    assert len(router.suppressed) == 1  # suppressed naive fires ARE meta-eval input
