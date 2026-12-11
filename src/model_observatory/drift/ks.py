"""Two-sample Kolmogorov-Smirnov drift test on continuous features.

KS is distribution-free (no binning) and sensitive to CDF shifts PSI hides.
We return statistic + p-value + fired boolean. The exact p-value from scipy is
valid under no ties; with ties/discreteness it is conservative - documented,
not corrected, because we calibrate thresholds via meta-eval anyway.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from scipy import stats


@dataclass(frozen=True)
class KsResult:
    statistic: float
    p_value: float
    fired: bool

    def as_dict(self) -> dict[str, float | bool]:
        return {"statistic": self.statistic, "p_value": self.p_value, "fired": self.fired}


def ks_two_sample(
    reference: np.ndarray, current: np.ndarray, alpha: float = 0.01, mode: str = "asymp"
) -> KsResult:
    reference = np.asarray(reference, dtype=float).ravel()
    current = np.asarray(current, dtype=float).ravel()
    if reference.size < 2 or current.size < 2:
        raise ValueError("KS needs at least two observations per sample")
    res = stats.ks_2samp(reference, current, method=mode)
    return KsResult(statistic=float(res.statistic), p_value=float(res.pvalue), fired=res.pvalue < alpha)
