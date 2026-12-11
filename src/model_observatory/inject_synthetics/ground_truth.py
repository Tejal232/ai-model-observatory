"""Ground-truth episode records: the oracle that makes meta-evaluation possible.

An Episode is written *at injection time* (not inferred later), so matching
detections to reality is exact. `episode_windows` implements the protocol in
docs/evaluation-plan.md: a window is in-episode iff its midpoint lies in
[t_start + grace, t_end], grace = 1 window (detector needs samples to react).
"""

from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True)
class Episode:
    run_id: str
    stream: str
    drift_type: str
    feature: str
    magnitude: str  # small | medium | large
    t_start: int  # event index
    t_end: int  # event index (exclusive)

    @property
    def duration(self) -> int:
        return self.t_end - self.t_start


def episode_windows(
    ep: Episode, window_size: int, stride: int, grace_windows: int = 1
) -> set[int]:
    """Indices of evaluation windows (start-aligned at multiples of stride) that
    count as 'inside' this episode for matching purposes."""
    if window_size <= 0 or stride <= 0:
        raise ValueError("window_size and stride must be positive")
    lo = ep.t_start + grace_windows * window_size
    hi = ep.t_end
    out: set[int] = set()
    start = 0
    while start + window_size <= hi + stride:  # covers windows overlapping stream
        mid = start + window_size // 2
        if lo <= mid <= hi:
            out.add(start // stride if stride else start)
        start += stride
    return out
