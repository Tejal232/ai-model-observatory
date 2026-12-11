"""Population Stability Index (PSI), quantile-binned against a frozen reference.

PSI = sum_i (p_i - q_i) * ln(p_i / q_i) over bins, p = current share, q =
reference share. Bins come from reference quantiles (equal-frequency).
Known pathologies we must handle and test:
- ties in reference quantiles (constant/discrete features) -> collapse bins;
- zero current mass -> epsilon smoothing (psi floors, does not explode);
- interpret per-bin contributions for root-cause (psi_per_bin).
"""

from __future__ import annotations

import numpy as np

EPS = 1e-4


def _bin_edges(reference: np.ndarray, bins: int) -> np.ndarray:
    """Equal-frequency edges from reference quantiles; robust to heavy ties."""
    qs = np.linspace(0.0, 1.0, bins + 1)[1:-1]
    cuts = np.unique(np.quantile(reference, qs))
    return np.concatenate(([-np.inf], cuts, [np.inf]))


def psi(reference: np.ndarray, current: np.ndarray, bins: int = 10) -> float:
    reference = np.asarray(reference, dtype=float).ravel()
    current = np.asarray(current, dtype=float).ravel()
    if reference.size == 0 or current.size == 0:
        raise ValueError("PSI needs non-empty reference and current samples")
    edges = _bin_edges(reference, bins)
    ref_counts, _ = np.histogram(reference, bins=edges)
    cur_counts, _ = np.histogram(current, bins=edges)
    q = np.maximum(ref_counts / ref_counts.sum(), EPS)
    p = np.maximum(cur_counts / cur_counts.sum(), EPS)
    return float(np.sum((p - q) * np.log(p / q)))


def psi_per_bin(reference: np.ndarray, current: np.ndarray, bins: int = 10) -> np.ndarray:
    """Per-bin contributions; sorted descending this is the root-cause hint set."""
    reference = np.asarray(reference, dtype=float).ravel()
    current = np.asarray(current, dtype=float).ravel()
    edges = _bin_edges(reference, bins)
    ref_counts, _ = np.histogram(reference, bins=edges)
    cur_counts, _ = np.histogram(current, bins=edges)
    q = np.maximum(ref_counts / ref_counts.sum(), EPS)
    p = np.maximum(cur_counts / cur_counts.sum(), EPS)
    return (p - q) * np.log(p / q)
