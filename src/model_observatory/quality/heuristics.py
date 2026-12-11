"""Reference-free output-quality heuristics: cheap, unbiased, always on.

These never replace semantic judgment, but they catch the dominant real LLM
output failures (degenerate repetition, refusals, length collapse/explosion)
at zero cost and zero judge bias. The aggregate quality index is designed so
heuristic flags gate the *expensive* judge (judge runs on a sampled subset).
"""

from __future__ import annotations

import re

import numpy as np

REFUSAL_PATTERNS = (
    "i cannot",
    "i can't",
    "as an ai",
    "i'm sorry",
    "unable to help",
)


def empty_or_refusal(text: str) -> bool:
    t = (text or "").strip().lower()
    if not t:
        return True
    return any(p in t for p in REFUSAL_PATTERNS)


def repetition_rate(text: str, n: int = 4) -> float:
    """Fraction of repeated n-grams (whitespace tokenized), 0.0 for short texts."""
    toks = re.findall(r"\w+", (text or "").lower())
    if len(toks) < 2 * n:
        return 0.0
    grams = [tuple(toks[i : i + n]) for i in range(len(toks) - n + 1)]
    return 1.0 - len(set(grams)) / len(grams)


def length_zscore(lengths: np.ndarray, x: int | float) -> float:
    """How anomalous is this output length vs the historical window (in sigmas)."""
    lengths = np.asarray(list(lengths), dtype=float)
    if lengths.size < 2:
        return 0.0
    sd = lengths.std(ddof=1)
    if sd == 0:
        return 0.0
    return float((x - lengths.mean()) / sd)
