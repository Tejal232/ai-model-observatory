"""Behavior: reference-free heuristics catch degeneration, refusals, length blowups."""

import numpy as np

from model_observatory.quality.heuristics import empty_or_refusal, length_zscore, repetition_rate


def test_repetition_flags_degenerate_output():
    text = "the answer is forty two. " * 12
    assert repetition_rate(text, n=4) > 0.5


def test_repetition_quiet_for_natural_text():
    text = "The refund policy covers items returned within thirty days of delivery."
    assert repetition_rate(text, n=4) < 0.2


def test_refusal_detection():
    assert empty_or_refusal("")
    assert empty_or_refusal("I cannot assist with that request.")
    assert not empty_or_refusal("Your order shipped yesterday and arrives Tuesday.")


def test_length_zscore_direction():
    lengths = np.array([100, 110, 90, 105, 95])
    assert length_zscore(lengths, 400) > 2  # explosion
    assert length_zscore(lengths, 5) < -2  # collapse
    assert abs(length_zscore(lengths, lengths.mean())) < 1e-9
