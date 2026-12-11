"""Behavior: matching counts TP once per episode, FAs outside, TTD in windows."""

from model_observatory.inject_synthetics.ground_truth import Episode
from model_observatory.meta_eval.matching import match_detections

# W=1000, stride=500 -> window w covers [500w, 500w+1000), mid = 500w+500
EP = Episode("r", "s", "sudden", "f0", "medium", t_start=3000, t_end=9000)
# grace 1 window: in-episode window numbers (midpoint in [4000, 9000]) = 7..17


def test_in_episode_fire_is_tp_with_ttd():
    res = match_detections([9], [EP], window_size=1000, stride=500)
    assert res.true_positives == {0: 2}  # first usable window is 7 -> TTD 2
    assert res.false_alarms == []
    assert res.misses == []


def test_fire_outside_all_episodes_is_false_alarm():
    res = match_detections([1], [EP], window_size=1000, stride=500)
    assert res.false_alarms == [1]
    assert res.misses == [0]


def test_multiple_fires_in_same_episode_count_once():
    res = match_detections([8, 9, 10], [EP], window_size=1000, stride=500)
    assert res.true_positives == {0: 1}
    assert res.false_alarms == []


def test_no_fire_is_a_miss():
    res = match_detections([], [EP], window_size=1000, stride=500)
    assert res.misses == [0]
