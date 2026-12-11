"""Feature attribution: which features caused a multivariate drift alert.

Given per-feature reference/current arrays, rank by univariate PSI (and mean
shift for direction) so an incident packet starts with the most suspicious
features. This is diagnostic, not causal - it narrows the search space for
the engineer (implement: counterfactual "would the alert still fire if we
held feature f at reference?" as a stronger attribution).
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from model_observatory.drift.psi import psi


@dataclass(frozen=True)
class FeatureDelta:
    feature: str
    psi: float
    mean_shift_sigmas: float
    top_bin_contrib: float


def rank_features(
    ref: dict[str, np.ndarray], cur: dict[str, np.ndarray], top_k: int = 5
) -> list[FeatureDelta]:
    results: list[FeatureDelta] = []
    for f in ref:
        if f not in cur or ref[f].size < 2 or cur[f].size < 2:
            continue
        r, c = np.asarray(ref[f], float), np.asarray(cur[f], float)
        sd = r.std(ddof=1) or 1.0
        from model_observatory.drift.psi import psi_per_bin

        bins = psi_per_bin(r, c)
        results.append(
            FeatureDelta(
                feature=f,
                psi=psi(r, c),
                mean_shift_sigmas=float((c.mean() - r.mean()) / sd),
                top_bin_contrib=float(bins.max()),
            )
        )
    results.sort(key=lambda d: d.psi, reverse=True)
    return results[:top_k]
