"""The exception probe was handing out detection credit to detectors that caught nothing.

docs/evaluation-plan.md:13 defines `label_shift` episodes as the probe that "tests whether
covariate-only detectors correctly stay quiet", and :49 scores it as "covariate detectors correctly
quiet | false-alarm contribution <= alpha". `matching.py`'s own docstring says firings there are
"counted separately as correct_quiet vs false alarm". None of that was implemented:
`match_detections` matched a firing against *every* episode, and `build_report` divided by
`len(episodes)`, so the probe sat in the numerator as a TP and in the denominator as a miss.

Measured on the shipped 15-episode injected corpus (3 label_shift probes, `psi` the only detector):

    a detector that fires ONLY inside the probe episodes
        shipped: tpr 0.20  false_alarms 0  precision_at_alert 1.00   n_episodes 15
        now:     tpr 0.00  false_alarms 69 precision_at_alert 0.00   n_episodes 12

and the other half of the same bug: a covariate detector that catches *every* real episode prints
`tpr 0.80` at HEAD, because 3 of the 15 episodes are ones it must not fire on - so the plan's
"TPR >= 0.90" gate is unreachable by construction, and the only way to pass it is to fire on the
probe. The denominator is now the detector's own universe, and probe firings are charged as false
alarms exactly as the plan's row says.
"""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from model_observatory.inject_synthetics.ground_truth import Episode, episode_windows
from model_observatory.inject_synthetics.streams import build_episode_plan
from model_observatory.meta_eval.matching import match_detections
from model_observatory.meta_eval.report import build_report
from model_observatory.meta_eval.scorecard import score_cell

W, S = 1000, 500
PROBE = Episode("r", "s", "label_shift", "f0", "large", t_start=3000, t_end=9000)
COV = Episode("r", "s", "sudden", "f0", "large", t_start=20000, t_end=26000)


def _probe_windows() -> set[int]:
    return episode_windows(PROBE, W, S)


def _cov_windows() -> set[int]:
    return episode_windows(COV, W, S)


def test_firing_on_the_probe_is_a_false_alarm_not_a_detection() -> None:
    res = match_detections([min(_probe_windows())], [PROBE, COV], window_size=W, stride=S)
    assert res.true_positives == {}, "the probe is not something covariate drift can be caught in"
    assert res.false_alarms and res.probe_firings == res.false_alarms
    assert res.misses == [1], "the un-fired covariate episode is the miss, not the probe"
    assert res.correct_quiet == []


def test_a_probe_left_quiet_is_the_credit_outcome_not_a_miss() -> None:
    res = match_detections(sorted(_cov_windows())[:1], [PROBE, COV], window_size=W, stride=S)
    assert res.true_positives == {1: 0}
    assert res.misses == []
    assert res.correct_quiet == [0], "staying quiet on the probe is what the run exists to measure"


def test_score_cell_no_longer_caps_a_perfect_covariate_detector_below_the_gate() -> None:
    res = match_detections(sorted(_cov_windows()), [PROBE, COV], window_size=W, stride=S)
    cell = score_cell([res], total_episodes=1, observed_weeks=1.0)
    assert cell.tpr == pytest.approx(1.0)
    assert (cell.probe_firings, cell.correct_quiet) == (0, 1)


def _write_run(tmp_path: Path, fired: list[int]) -> Path:
    episodes = build_episode_plan("t", "synthetic-demo", 500_000, window_size=W)
    run = tmp_path / "run"
    run.mkdir(parents=True)
    (run / "episodes.jsonl").write_text(
        "\n".join(json.dumps(e.__dict__) for e in episodes), encoding="utf-8"
    )
    (run / "drift_scores.jsonl").write_text(
        "\n".join(
            json.dumps({"detector": "psi", "feature": "f0", "window_start": w, "score": 0.9, "fired": 1})
            for w in fired
        )
        or '{"detector": "psi", "window_start": 0, "fired": 0}',
        encoding="utf-8",
    )
    return run


def test_report_scores_psi_on_the_covariate_universe_only(tmp_path: Path) -> None:
    probes = [e for e in build_episode_plan("t", "s", 500_000, window_size=W) if e.drift_type == "label_shift"]
    probe_windows = sorted({w for e in probes for w in episode_windows(e, W, S)})
    out = build_report(_write_run(tmp_path, probe_windows))
    cell = out["detector"]["psi"]
    assert out["probe_episodes"] == 3 and out["covariate_episodes"] == 12
    assert cell["tpr"] == 0.0, "firing on nothing but the probe is not 20% detection"
    assert cell["false_alarms"] == len(probe_windows) > 0
    assert cell["precision_at_alert"] == 0.0
    assert cell["n_episodes"] == 12


def test_a_detector_catching_every_real_episode_reaches_the_documented_gate(tmp_path: Path) -> None:
    episodes = build_episode_plan("t", "s", 500_000, window_size=W)
    cov = sorted({w for e in episodes if e.drift_type != "label_shift" for w in episode_windows(e, W, S)})
    cell = build_report(_write_run(tmp_path, cov))["detector"]["psi"]
    assert cell["tpr"] == pytest.approx(1.0), "0.80 at HEAD made the >= 0.90 gate unreachable"
    assert cell["correct_quiet"] == 3 and cell["probe_firings"] == 0
