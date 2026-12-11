"""Meta-evaluation: detector TPR, false-alarm rate, TTD, precision@alert."""

from model_observatory.meta_eval.matching import MatchResult, match_detections
from model_observatory.meta_eval.scorecard import DetectorScorecard, score_cell

__all__ = ["match_detections", "MatchResult", "DetectorScorecard", "score_cell"]
