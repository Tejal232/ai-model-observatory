"""Behavior: retrain only when drift persists AND quality dropped AND data accrued."""

from model_observatory.alerts.rules import RetrainTrigger


def test_no_retrain_until_three_consecutive_windows():
    t = RetrainTrigger(persist_windows=3, min_labeled=500, quality_drop=0.1)
    assert not t.update(drifted=True, quality_delta=0.2, labeled=600)
    assert not t.update(drifted=True, quality_delta=0.2, labeled=600)
    assert not t.update(drifted=False, quality_delta=0.0, labeled=600)  # streak resets
    assert not t.update(drifted=True, quality_delta=0.2, labeled=600)
    assert not t.update(drifted=True, quality_delta=0.2, labeled=600)
    assert t.update(drifted=True, quality_delta=0.2, labeled=600)


def test_no_retrain_without_quality_drop():
    t = RetrainTrigger(persist_windows=2, min_labeled=100)
    t.update(drifted=True, quality_delta=0.0, labeled=500)
    assert not t.update(drifted=True, quality_delta=0.05, labeled=500)


def test_no_retrain_without_labeled_data():
    t = RetrainTrigger(persist_windows=2, min_labeled=1000)
    t.update(drifted=True, quality_delta=0.5, labeled=10)
    assert not t.update(drifted=True, quality_delta=0.5, labeled=10)


def test_single_request_until_reset():
    t = RetrainTrigger(persist_windows=1, min_labeled=0)
    assert t.update(drifted=True, quality_delta=1.0, labeled=1)
    assert not t.update(drifted=True, quality_delta=1.0, labeled=1)
    t.reset()
    assert t.update(drifted=True, quality_delta=1.0, labeled=1)
