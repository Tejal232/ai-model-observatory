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


@dataclass
class MatchResult:
    true_positives: dict[int, int] = field(default_factory=dict)  # episode idx -> TTD windows
    misses: list[int] = field(default_factory=list)  # episode indices
    false_alarms: list[int] = field(default_factory=list)  # window indices


def match_detections(
    fired_windows: list[int],
    episodes: list[Episode],
    window_size: int,
    stride: int,
    grace_windows: int = 1,
    horizon_windows: int = 6,
) -> MatchResult:
    """fired_windows: window numbers (start//stride) at which the detector fired."""
    per_episode: dict[int, set[int]] = {}
    covered: set[int] = set()
    for i, ep in enumerate(episodes):
        w = episode_windows(ep, window_size, stride, grace_windows)
        per_episode[i] = w
        covered |= w
    res = MatchResult()
    fired = sorted(set(fired_windows))
    for w in fired:
        hit = [i for i, s in per_episode.items() if w in s]
        if hit:
            ep_idx = min(hit)  # earliest episode containing w
            if ep_idx not in res.true_positives:
                start_w = min(per_episode[ep_idx])
                res.true_positives[ep_idx] = w - start_w  # TTD in windows
        else:
            res.false_alarms.append(w)
    # miss = episode with no TP fire anywhere in its in-episode window set
    for i in range(len(episodes)):
        if i not in res.true_positives:
            res.misses.append(i)
    return res
