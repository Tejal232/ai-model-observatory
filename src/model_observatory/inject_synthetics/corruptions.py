"""Parametric corruption functions: the drift types the meta-eval injects.

Each returns a *copy* with drift applied over an event-index range; inputs are
never mutated (replay harnesses reuse the base stream across runs). Magnitude
is expressed in reference sigmas (numeric) or probability mass (categorical /
label prior). Deterministic given (rng_seed, params) - the same episode must
reproduce exactly for scorecard diffing across code changes.

Implemented drift types (TARGET set, docs/evaluation-plan.md):
  sudden, gradual, recurring, label_shift, anomaly_burst, clean (control).
"""

from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True)
class CorruptionParams:
    kind: str  # sudden | gradual | recurring | label_shift | anomaly_burst | clean
    t_start: int  # event index where drift may begin
    t_end: int  # event index where drift ends (exclusive)
    magnitude: float  # sigmas (numeric) or mass points (categorical/label)
    ramp_windows: int = 3  # for gradual; ignored by others
    period: int = 0  # for recurring; 0 = not recurring


def apply_corruption(
    values: list[float], params: CorruptionParams, std: float, rng_seed: int = 0
) -> list[float]:
    """Apply drift to a 1-D feature stream `values` (time order). std = reference sigma."""
    out = list(values)
    n = len(out)
    shift = params.magnitude * std
    if params.kind == "clean":
        return out
    if params.kind == "sudden":
        for i in range(min(params.t_start, n), min(params.t_end, n)):
            out[i] += shift
    elif params.kind == "gradual":
        span = max(params.t_end - params.t_start, 1)
        for i in range(min(params.t_start, n), min(params.t_end, n)):
            frac = min((i - params.t_start) / max(span * 0.5, 1), 1.0)
            out[i] += shift * frac
    elif params.kind == "recurring":
        period = max(params.period, 1)
        width = max((params.t_end - params.t_start) // 2, 1)
        for i in range(min(params.t_start, n), min(params.t_end, n)):
            if (i - params.t_start) % period < width:
                out[i] += shift
    elif params.kind == "label_shift":
        # For a binary indicator feature, rescale mass: shift toward +1 with prob
        # proportional to magnitude (approximate prior change; exact for scores).
        import random

        rng = random.Random(rng_seed)
        p = min(max(params.magnitude / 10.0, 0.0), 0.9)
        for i in range(min(params.t_start, n), min(params.t_end, n)):
            if rng.random() < p:
                out[i] = out[i] + abs(shift)
    elif params.kind == "anomaly_burst":
        import random

        rng = random.Random(rng_seed)
        k = max((params.t_end - params.t_start) // 10, 1)
        idxs = rng.sample(range(min(params.t_start, n), min(params.t_end, n)), k=k)
        for i in idxs:
            out[i] += shift * 5.0
    else:
        raise ValueError(f"unknown corruption kind: {params.kind}")
    return out
