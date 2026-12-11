"""Behavior: scorecard metrics — perfect detector, Wilson CI, low-power flag."""

from model_observatory.meta_eval.matching import MatchResult
from model_observatory.meta_eval.scorecard import score_cell, wilson_interval


def _mk(tp=None, fa=None):
    return MatchResult(true_positives=tp or {}, misses=[], false_alarms=fa or [])


def test_perfect_detector_scores_full_tpr_zero_fpr():
    m = _mk(tp={0: 1, 1: 2}, fa=[])
    cell = score_cell([m], total_episodes=2, observed_weeks=1.0)
    assert cell.tpr == 1.0
    assert cell.false_alarms_per_week == 0.0
    assert cell.precision_at_alert == 1.0
    assert cell.median_ttd_windows == 2.0  # upper median of [1,2]


def test_false_alarm_rate_per_week_computed():
    m = _mk(tp={0: 1}, fa=[10, 20, 30])
    cell = score_cell([m], total_episodes=4, observed_weeks=1.5)
    assert cell.false_alarms == 3
    assert abs(cell.false_alarms_per_week - 2.0) < 1e-9


def test_missed_episode_reduces_tpr():
    cell = score_cell([_mk(tp={0: 1})], total_episodes=5, observed_weeks=1.0)
    assert cell.tpr == 0.2
    assert cell.low_power  # CI is wide at 1 episode


def test_wilson_interval_brackets_point_estimate():
    lo, hi = wilson_interval(9, 10)
    assert lo <= 0.9 <= hi
    assert 0.5 < lo < hi <= 1.0


def test_wilson_empty_is_full_range():
    assert wilson_interval(0, 0) == (0.0, 1.0)
