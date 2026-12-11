"""Sampled quality scoring: heuristics always, judge on a sampled subset.

Combines reference-free flags (always computed, free) with pairwise judge
scoring on a Bernoulli-sampled subset (bounded cost). Emits per-event quality
records the alert engine can threshold on (refusal rate, repetition rate,
judge disagreement rate) - these are output-quality drift signals distinct
from input distribution drift.
"""

from __future__ import annotations

import numpy as np

from model_observatory.collect.schemas import PredictionEvent
from model_observatory.quality.heuristics import empty_or_refusal, repetition_rate
from model_observatory.quality.judge import PairwiseJudge


class QualityScorer:
    def __init__(
        self,
        judge: PairwiseJudge | None,
        sample_rate: float = 0.05,
        rng: np.random.Generator | None = None,
    ) -> None:
        self.judge = judge
        self.sample_rate = sample_rate
        self._rng = rng or np.random.default_rng(0)

    def score_event(
        self, event: PredictionEvent, baseline: str | None = None
    ) -> dict[str, float | bool]:
        out = event.output_text or ""
        record: dict[str, float | bool] = {
            "refusal": empty_or_refusal(out),
            "repetition": repetition_rate(out),
            "judged": False,
        }
        if self.judge and baseline and self._rng.random() < self.sample_rate:
            verdict = self.judge.score(event.prompt_text or "", out, baseline)
            record.update(
                judged=True,
                judge_winner=verdict.winner,
                judge_trusted=verdict.trusted,
                judge_swap_agreement=verdict.swap_agreement,
            )
        return record


def window_quality_summary(records: list[dict]) -> dict[str, float]:
    """Aggregate: refusal rate, mean repetition, judge-trust rate, A-loss rate."""
    n = len(records) or 1
    refusals = sum(1 for r in records if r.get("refusal"))
    rep = [float(r.get("repetition", 0.0)) for r in records]
    judged = [r for r in records if r.get("judged")]
    nj = len(judged) or 1
    return {
        "refusal_rate": refusals / n,
        "mean_repetition": float(np.mean(rep)) if rep else 0.0,
        "judge_untrusted_rate": sum(1 for r in judged if not r.get("judge_trusted")) / nj,
        "judge_loss_rate": sum(1 for r in judged if r.get("judge_winner") == "b") / nj,
    }
