"""Synthetic drift injection: the ground-truth oracle for meta-evaluation."""

from model_observatory.inject_synthetics.corruptions import apply_corruption
from model_observatory.inject_synthetics.ground_truth import Episode, episode_windows

__all__ = ["apply_corruption", "Episode", "episode_windows"]
