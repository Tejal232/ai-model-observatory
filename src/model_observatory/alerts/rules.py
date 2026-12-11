"""Alert rules with hysteresis and the retraining-trigger policy.

Hysteresis (Schmitt trigger) is the primary anti-flap device: a metric must
cross crit to fire and fall back below warn to resolve, so noise around one
threshold cannot oscillate the alert. The meta-eval reports naive vs managed
firing counts to prove the alert-fatigue reduction (target: managed <= 50% of
naive at equal TPR - a TARGET, not an achieved result).
"""

from __future__ import annotations

from dataclasses import dataclass, field
from datetime import datetime, timedelta
from typing import Literal

Severity = Literal["none", "warn", "crit"]


@dataclass
class HysteresisGate:
    warn: float
    crit: float
    _state: Severity = "none"

    def update(self, value: float) -> Severity:
        if self._state == "none":
            if value >= self.crit:
                self._state = "crit"
            elif value >= self.warn:
                self._state = "warn"
        elif self._state == "warn":
            if value >= self.crit:
                self._state = "crit"
            elif value < self.warn:
                self._state = "none"
        else:  # crit
            if value < self.warn:
                self._state = "none"
            elif value < self.crit:
                self._state = "warn"
        return self._state


@dataclass
class RuleResult:
    rule_key: str
    severity: Severity
    fired_transition: bool  # True only on none->warn/crit (new alert), not sustained


@dataclass
class RetrainTrigger:
    """Retrain only when drift persists K windows AND quality dropped AND enough
    labeled data accrued - three AND-ed guards against retrain thrash."""

    persist_windows: int
    min_labeled: int
    quality_drop: float = 0.1
    _streak: int = 0
    _requested: bool = False
    last_reason: str = ""

    def update(self, drifted: bool, quality_delta: float, labeled: int, ts: datetime | None = None) -> bool:
        self._streak = self._streak + 1 if drifted else 0
        if self._requested:
            return False
        if (
            self._streak >= self.persist_windows
            and quality_delta >= self.quality_drop
            and labeled >= self.min_labeled
        ):
            self._requested = True
            self.last_reason = (
                f"drift persisted {self._streak} windows; quality drop {quality_delta:.3f}; "
                f"{labeled} labeled samples"
            )
            return True
        return False

    def reset(self) -> None:
        self._streak = 0
        self._requested = False


@dataclass
class CooldownState:
    minutes: int
    last_fire: dict[str, datetime] = field(default_factory=dict)

    def allow(self, key: str, ts: datetime) -> bool:
        prev = self.last_fire.get(key)
        if prev is not None and ts - prev < timedelta(minutes=self.minutes):
            return False
        self.last_fire[key] = ts
        return True
