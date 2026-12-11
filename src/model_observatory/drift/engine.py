"""Drift engine: compose detectors into a per-tick scan producing verdicts.

`run_scan` is the unit the worker and the meta-eval replay both call, so the
code path validated offline is exactly the code path that alerts online.
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass

import numpy as np

from model_observatory.drift.categorical import cramer_chi2, jensen_shannon, psi_categorical
from model_observatory.drift.ks import ks_two_sample
from model_observatory.drift.mmd import mmd_two_sample
from model_observatory.drift.psi import psi
from model_observatory.drift.windows import subsample


@dataclass(frozen=True)
class DriftVerdict:
    detector: str
    feature: str | None  # None = multivariate
    score: float
    p_value: float | None
    fired: bool


@dataclass(frozen=True)
class ScanConfig:
    alpha: float = 0.01
    psi_crit: float = 0.25
    mmd_sample_size: int = 512
    mmd_permutations: int = 200
    seed: int = 0


def run_scan(
    numeric_ref: Sequence[tuple[str, np.ndarray]],
    numeric_cur: Sequence[tuple[str, np.ndarray]],
    categorical_ref: dict[str, dict[str, float]] | None = None,
    categorical_cur: dict[str, dict[str, float]] | None = None,
    cfg: ScanConfig = ScanConfig(),
) -> list[DriftVerdict]:
    """Scan one window. numeric_* are parallel sequences of (feature, values)."""
    verdicts: list[DriftVerdict] = []
    ref_map = dict(numeric_ref)
    cur_map = dict(numeric_cur)
    common = [f for f in ref_map if f in cur_map and ref_map[f].size >= 2 and cur_map[f].size >= 2]

    for f in common:
        r, c = ref_map[f], cur_map[f]
        p = psi(r, c)
        verdicts.append(DriftVerdict("psi", f, p, None, p > cfg.psi_crit))
        k = ks_two_sample(r, c, alpha=cfg.alpha)
        verdicts.append(DriftVerdict("ks", f, k.statistic, k.p_value, k.fired))

    if len(common) >= 2:
        matrix_ref = np.column_stack([ref_map[f] for f in common])
        matrix_cur = np.column_stack([cur_map[f] for f in common])
        # equalize lengths, then subsample both sides for a bounded kernel cost
        n = min(matrix_ref.shape[0], matrix_cur.shape[0])
        a = subsample(matrix_ref[:n], cfg.mmd_sample_size, cfg.seed)
        b = subsample(matrix_cur[:n], cfg.mmd_sample_size, cfg.seed + 1)
        m = mmd_two_sample(a, b, n_permutations=cfg.mmd_permutations, alpha=cfg.alpha, seed=cfg.seed)
        verdicts.append(DriftVerdict("mmd", None, m.statistic, m.p_value, m.fired))

    if categorical_ref and categorical_cur:
        for feat, ref_counts in categorical_ref.items():
            cur_counts = categorical_cur.get(feat)
            if not cur_counts:
                continue
            ch = cramer_chi2(ref_counts, cur_counts, alpha=cfg.alpha)
            verdicts.append(DriftVerdict("cramer", feat, ch["cramers_v"], ch["p_value"], ch["fired"]))
            js = jensen_shannon(ref_counts, cur_counts)
            verdicts.append(
                DriftVerdict("js", feat, js, None, psi_categorical(ref_counts, cur_counts) > cfg.psi_crit)
            )
    return verdicts
