"""Reference and sliding-window state for online drift scoring.

The reference is frozen at (re)training; the current window slides. Comparing
a window to a *seasonal* reference (not global) is the main defense against
drift-vs-seasonality confusion - implemented here as pluggable reference
selection; the season-aware reference is a week-4 stretch within this seam.
"""

from __future__ import annotations

from collections import deque
from dataclasses import dataclass, field

import numpy as np


class SlidingWindow:
    """Fixed-capacity numeric window; push returns the window when full."""

    def __init__(self, size: int) -> None:
        if size < 2:
            raise ValueError("window size must be >= 2")
        self._buf: deque[float] = deque(maxlen=size)
        self.size = size

    def push(self, values: list[float] | np.ndarray) -> None:
        self._buf.extend(float(v) for v in values)

    @property
    def is_full(self) -> bool:
        return len(self._buf) == self.size

    def array(self) -> np.ndarray:
        return np.asarray(self._buf, dtype=float)


@dataclass
class ReferenceWindow:
    """A frozen reference distribution plus a monotonic window counter."""

    values: np.ndarray
    label: str = "train"
    window_id: int = field(default=0)

    def reanchor(self, new_values: np.ndarray, label: str) -> None:
        """Call on model promotion so post-retrain drift restarts measurement."""
        self.values = np.asarray(new_values, dtype=float)
        self.label = label
        self.window_id = 0


def subsample(x: np.ndarray, n: int, seed: int = 0) -> np.ndarray:
    """Deterministic random subsample for O(m^2) kernels like MMD."""
    rng = np.random.default_rng(seed)
    if x.shape[0] <= n:
        return x
    idx = rng.choice(x.shape[0], size=n, replace=False)
    return x[idx]
