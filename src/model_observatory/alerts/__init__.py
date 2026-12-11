"""Alerting: threshold rules with hysteresis, cooldown/dedup, notification."""

from model_observatory.alerts.dedup import AlertRouter
from model_observatory.alerts.rules import HysteresisGate, RetrainTrigger, RuleResult

__all__ = ["HysteresisGate", "RuleResult", "RetrainTrigger", "AlertRouter"]
