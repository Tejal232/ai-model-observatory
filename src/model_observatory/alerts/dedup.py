"""Alert routing: dedup by key, cooldown suppression, severity grouping.

Every suppression is *recorded* - suppressed raw fires are the denominator
the meta-eval needs to quantify alert-fatigue reduction. The router is the
single funnel from (detector verdict / cost breach / quality breach) to
(notifier, DB row); nothing alerts outside it.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from datetime import datetime

from model_observatory.alerts.rules import CooldownState, Severity


@dataclass
class CandidateAlert:
    rule_key: str
    model_id: str
    severity: Severity
    ts: datetime
    body: dict = field(default_factory=dict)

    def dedup_key(self) -> str:
        return f"{self.model_id}:{self.rule_key}"


@dataclass
class RoutingDecision:
    routed: bool
    reason: str  # routed | suppressed_cooldown | suppressed_low_severity
    alert: CandidateAlert | None


class AlertRouter:
    def __init__(self, cooldown: CooldownState, page_severity: Severity = "crit") -> None:
        self.cooldown = cooldown
        self.page_severity = page_severity
        self.suppressed: list[CandidateAlert] = []
        self.routed_count = 0

    def route(self, alert: CandidateAlert) -> RoutingDecision:
        # Only crit pages; warn is dashboard-only (alert-fatigue control).
        if self.page_severity == "crit" and alert.severity != "crit":
            self.suppressed.append(alert)
            return RoutingDecision(False, "suppressed_low_severity", alert)
        if not self.cooldown.allow(alert.dedup_key(), alert.ts):
            self.suppressed.append(alert)
            return RoutingDecision(False, "suppressed_cooldown", alert)
        self.routed_count += 1
        return RoutingDecision(True, "routed", alert)
