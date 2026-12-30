"""Scorecard math: TPR with binomial CI, false-alarm/week, precision@alert, TTD.

Pure functions over MatchResults so the report is reproducible and diffable.
Wilson interval (not normal approximation) because episode counts per cell
are small (5-10) and the normal CI is badly wrong there.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field

from model_observatory.meta_eval.matching import MatchResult


def wilson_interval(k: int, n: int, z: float = 1.96) -> tuple[float, float]:
    if n == 0:
        return (0.0, 1.0)
    p = k / n
    d = 1 + z**2 / n
    c = (p + z**2 / (2 * n)) / d
    hw = z * math.sqrt(p * (1 - p) / n + z**2 / (4 * n**2)) / d
    return (max(0.0, c - hw), min(1.0, c + hw))


@dataclass(frozen=True)
class CellMetrics:
    tpr: float
    tpr_ci: tuple[float, float]
    false_alarms: int
    false_alarms_per_week: float
    precision_at_alert: float
    median_ttd_windows: float | None
    n_episodes: int
    low_power: bool  # CI width > 0.3 (evaluation-plan rule)
    probe_firings: int = 0  # firings inside the exception probe: false alarms, never TPs
    correct_quiet: int = 0  # probe episodes left un-fired (the plan's covariate-quiet row)


@dataclass
class DetectorScorecard:
    cells: dict[tuple[str, str], CellMetrics] = field(default_factory=dict)  # (detector, (type,mag) key)
    naive_fires: int = 0
    managed_fires: int = 0

    @property
    def alert_fatigue_ratio(self) -> float | None:
        if self.naive_fires == 0:
            return None
        return self.managed_fires / self.naive_fires


def score_cell(
    matches: list[MatchResult],
    total_episodes: int,
    observed_weeks: float,
) -> CellMetrics:
    """TPR over the detector's own episode universe.

    ``total_episodes`` must be the count of episodes the detector is *able* to catch: passing the
    full corpus makes the exception probe an unconditional miss for a covariate detector (capping
    TPR below 1.0 even at perfect behaviour) and, worse, hands it TP credit for firing there.
    """
    tp = sum(len(m.true_positives) for m in matches)
    fa = sum(len(m.false_alarms) for m in matches)
    alerts = tp + fa
    ttds = [t for m in matches for t in m.true_positives.values()]
    tpr = tp / total_episodes if total_episodes else 0.0
    ci = wilson_interval(tp, total_episodes) if total_episodes else (0.0, 1.0)
    weeks = max(observed_weeks, 1e-9)
    return CellMetrics(
        tpr=tpr,
        tpr_ci=ci,
        false_alarms=fa,
        false_alarms_per_week=fa / weeks,
        precision_at_alert=tp / alerts if alerts else 1.0,
        median_ttd_windows=sorted(ttds)[len(ttds) // 2] if ttds else None,
        n_episodes=total_episodes,
        low_power=(ci[1] - ci[0]) > 0.3,
        probe_firings=sum(len(m.probe_firings) for m in matches),
        correct_quiet=sum(len(m.correct_quiet) for m in matches),
    )
