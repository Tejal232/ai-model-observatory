"""Behavior: judge wrapper detects position inconsistency and verbosity suspicion."""

from model_observatory.quality.judge import PairwiseJudge


class ConsistentJudge:
    """Deterministic backend that always prefers answer_a when it is longer."""

    def compare(self, prompt, answer_a, answer_b):
        if len(answer_a) == len(answer_b):
            return ("tie", 0.5)
        return ("a", 0.9) if len(answer_a) > len(answer_b) else ("b", 0.9)


class FlippyJudge:
    """Position-biased backend: always picks whatever comes first."""

    def __init__(self):
        self.calls = 0

    def compare(self, prompt, answer_a, answer_b):
        self.calls += 1
        return ("a", 0.8)


def test_consistent_judge_is_trusted_but_flagged_for_verbosity():
    j = PairwiseJudge(ConsistentJudge(), self_consistency_k=2)
    v = j.score("p", "longer answer here", "short")
    assert v.winner == "a"
    assert v.swap_agreement
    assert v.self_consistent
    assert v.verbosity_suspect  # winner is the longer answer
    assert not v.trusted  # verbosity suspicion lowers trust


def test_position_bias_is_caught():
    j = PairwiseJudge(FlippyJudge(), self_consistency_k=2)
    v = j.score("p", "alpha", "beta gamma delta")
    assert not v.swap_agreement
    assert not v.trusted


def test_tie_is_position_stable():
    class TieJudge:
        def compare(self, prompt, a, b):
            return ("tie", 0.5)

    v = PairwiseJudge(TieJudge()).score("p", "same", "same")
    assert v.swap_agreement and v.winner == "tie"
