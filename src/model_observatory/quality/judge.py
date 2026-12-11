"""LLM-as-judge with built-in bias instrumentation.

LLM-as-judge agrees with humans better than heuristics but carries known
biases (MT-Bench, Zheng et al., arXiv:2306.05685): position, verbosity,
self-enhancement. This module does NOT pretend the judge is objective; it
wraps a pluggable JudgeBackend and reports:

- swap_agreement: does reversing A/B order flip the winner consistently?
- verbosity_suspect: does the higher score go to the longer answer?
- self_consistency: k repeats at temperature 0 must be identical.

A disagreement lowers trust in that score (flagged, not silently averaged).
Implement: concrete OpenAI-compatible / local-server backends behind the
protocol; the judge's own token cost is metered like any LLM event.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Literal, Protocol

Winner = Literal["a", "b", "tie"]


class JudgeBackend(Protocol):
    def compare(self, prompt: str, answer_a: str, answer_b: str) -> tuple[Winner, float]:
        """Return (winner, confidence in [0,1]) for a single, un-swapped order."""
        ...


@dataclass(frozen=True)
class JudgeVerdict:
    winner: Winner
    confidence: float
    swap_agreement: bool
    verbosity_suspect: bool
    self_consistent: bool

    @property
    def trusted(self) -> bool:
        return self.swap_agreement and self.self_consistent and not self.verbosity_suspect


class PairwiseJudge:
    def __init__(self, backend: JudgeBackend, self_consistency_k: int = 3) -> None:
        self.backend = backend
        self.k = self_consistency_k

    def score(self, prompt: str, a: str, b: str) -> JudgeVerdict:
        w1, c1 = self.backend.compare(prompt, a, b)
        w2, _ = self.backend.compare(prompt, b, a)
        swapped = {"a": "b", "b": "a", "tie": "tie"}[w1]
        swap_agreement = swapped == w2
        self_consistent = self._check_consistency(prompt, a, b, w1)
        verbosity_suspect = (w1 == "a" and len(a) > len(b)) or (w1 == "b" and len(b) > len(a))
        return JudgeVerdict(
            winner=w1,
            confidence=c1,
            swap_agreement=swap_agreement,
            verbosity_suspect=verbosity_suspect,
            self_consistent=self_consistent,
        )

    def _check_consistency(self, prompt: str, a: str, b: str, expect: Winner) -> bool:
        for _ in range(self.k):
            w, _ = self.backend.compare(prompt, a, b)
            if w != expect:
                return False
        return True
