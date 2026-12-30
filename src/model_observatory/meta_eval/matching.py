"""Detection-to-episode matching (the scoring rule of docs/evaluation-plan.md).

Windows are the atomic evaluation unit. A detection is any window where the
detector fired. Rules:
- first fire inside an episode's in-episode window set -> TP, records TTD;
- any further fire in the same episode -> not counted (per-episode recall);
- fire outside every episode -> false alarm;
- episode with no fire before its end + horizon -> miss.
label_shift episodes are the exception probe: covariate-only detectors should
produce NO firings there (counted separately as correct_quiet vs false alarm).
"""

from __future__ import annotations

from dataclasses import dataclass, field

from model_observatory.inject_synthetics.ground_truth import Episode, episode_windows

PROBE_TYPES = ("label_shift",)  # docs/evaluation-plan.md:13,49 - exception probe, never a detection


@dataclass
class MatchResult:
    true_positives: dict[int, int] = field(default_factory=dict)  # episode idx -> TTD windows
    misses: list[int] = field(default_factory=list)  # episode indices
    false_alarms: list[int] = field(default_factory=list)  # window indices
    probe_firings: list[int] = field(default_factory=list)  # firings inside a probe episode
    correct_quiet: list[int] = field(default_factory=list)  # probe episode indices with no firing


def match_detections(
    fired_windows: list[int],
    episodes: list[Episode],
    window_size: int,
    stride: int,
    grace_windows: int = 1,
    horizon_windows: int = 6,
    probe_types: tuple[str, ...] = PROBE_TYPES,
) -> MatchResult:
    """fired_windows: window numbers (start//stride) at which the detector fired.

    ``probe_types`` episodes are the exception probe: a firing there is a false alarm, never a
    detection, and a probe episode left un-fired is the outcome the run exists to measure, so it
    is recorded as ``correct_quiet`` rather than as a miss.
    """
    per_episode: dict[int, set[int]] = {}
    covered: set[int] = set()
    for i, ep in enumerate(episodes):
        w = episode_windows(ep, window_size, stride, grace_windows)
        per_episode[i] = w
        covered |= w
    probes = {i for i, ep in enumerate(episodes) if ep.drift_type in probe_types}
    res = MatchResult()
    fired = sorted(set(fired_windows))
    for w in fired:
        hit = [i for i, s in per_episode.items() if w in s]
        covariate_hit = [i for i in hit if i not in probes]
        if covariate_hit:
            ep_idx = min(covariate_hit)  # earliest covariate episode containing w
            if ep_idx not in res.true_positives:
                start_w = min(per_episode[ep_idx])
                res.true_positives[ep_idx] = w - start_w  # TTD in windows
        elif hit:  # inside a probe episode only: the detector fired where it must not
            res.probe_firings.append(w)
            res.false_alarms.append(w)
        else:
            res.false_alarms.append(w)
    # miss = covariate episode with no TP fire anywhere in its in-episode window set
    for i in range(len(episodes)):
        if i in probes:
            fired_here = any(w in per_episode[i] for w in fired)
            if not fired_here:
                res.correct_quiet.append(i)
        elif i not in res.true_positives:
            res.misses.append(i)
    return res
