"""Categorical / population-stability variants: Cramer chi-square, JS, PSI-cat.

Categorical features (and LLM intent/label distributions) have no meaningful
quantile bins, so PSI is replaced by count-vector divergence and a chi-square
test of homogeneity between reference and current contingency tables.
Jensen-Shannon divergence gives a bounded [0,1] (log2) interpretability score.
"""

from __future__ import annotations

import numpy as np
from scipy import stats

from model_observatory.drift.psi import EPS


def _shared_support(
    ref_counts: dict[str, float], cur_counts: dict[str, float]
) -> tuple[np.ndarray, np.ndarray, list[str]]:
    support = sorted(set(ref_counts) | set(cur_counts))
    ref = np.array([ref_counts.get(k, 0.0) for k in support], dtype=float)
    cur = np.array([cur_counts.get(k, 0.0) for k in support], dtype=float)
    return ref, cur, support


def cramer_chi2(
    ref_counts: dict[str, float], cur_counts: dict[str, float], alpha: float = 0.01
) -> dict[str, float | bool]:
    """Chi-square test of homogeneity + Cramer's V effect size on category counts."""
    ref, cur, _ = _shared_support(ref_counts, cur_counts)
    table = np.vstack([ref, cur])
    keep = table.sum(axis=0) > 0
    table = table[:, keep]
    if table.shape[1] < 2 or table.sum() < 2:
        return {"statistic": 0.0, "p_value": 1.0, "cramers_v": 0.0, "fired": False}
    chi2, p, _, _ = stats.chi2_contingency(table)
    n = table.sum()
    v = np.sqrt(chi2 / (n * (min(table.shape) - 1)))
    return {
        "statistic": float(chi2),
        "p_value": float(p),
        "cramers_v": float(v),
        "fired": bool(p < alpha),
    }


def jensen_shannon(p: dict[str, float], q: dict[str, float]) -> float:
    """JS divergence base-2, bounded in [0, 1]. Symmetric, smooth."""
    pv, qv, _ = _shared_support(p, q)  # type: ignore[arg-type]
    p = pv / pv.sum() if pv.sum() > 0 else pv
    q = qv / qv.sum() if qv.sum() > 0 else qv
    m = 0.5 * (p + q)
    def _kl(a: np.ndarray, b: np.ndarray) -> float:
        mask = a > 0
        return float(np.sum(a[mask] * np.log2(a[mask] / np.maximum(b[mask], EPS))))
    return 0.5 * _kl(p, m) + 0.5 * _kl(q, m)


def psi_categorical(
    ref_counts: dict[str, float], cur_counts: dict[str, float]
) -> float:
    """PSI on category shares (the population-stability variant for discrete data)."""
    ref, cur, _ = _shared_support(ref_counts, cur_counts)
    q = np.maximum(ref / max(ref.sum(), EPS), EPS)
    p = np.maximum(cur / max(cur.sum(), EPS), EPS)
    return float(np.sum((p - q) * np.log(p / q)))
