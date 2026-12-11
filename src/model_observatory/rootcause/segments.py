"""Segment-level drift: separate global drift from cohort-specific drift.

A global alert whose PSI concentrates in one segment (region, tenant, device)
has a different root cause (upstream data for that cohort) than uniform
global drift (model/input-pipeline change). Rank segments by within-segment
PSI to route the incident to the right owner.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from model_observatory.drift.psi import psi


@dataclass(frozen=True)
class SegmentDrift:
    segment: str
    psi: float
    n_current: int


def segment_ranking(
    reference: np.ndarray,
    current: np.ndarray,
    current_segment: list[str],
    min_n: int = 50,
    top_k: int = 5,
) -> list[SegmentDrift]:
    """PSI of each current segment against the *global* reference distribution."""
    out: list[SegmentDrift] = []
    for seg in sorted(set(current_segment)):
        idx = np.array([i for i, s in enumerate(current_segment) if s == seg])
        if idx.size < min_n:
            continue
        try:
            p = psi(reference, current[idx])
        except ValueError:
            continue
        out.append(SegmentDrift(segment=seg, psi=p, n_current=int(idx.size)))
    out.sort(key=lambda d: d.psi, reverse=True)
    return out[:top_k]
