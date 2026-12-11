"""Behavior: events round-trip through the repository with computed cost."""

from datetime import UTC, datetime
from pathlib import Path

from model_observatory.collect.schemas import ModelType, PredictionEvent
from model_observatory.store.db import make_session
from model_observatory.store.repository import fetch_numeric_features, insert_events

PRICES = {"llm-x": {"prompt": 1e-6, "completion": 2e-6}, "default": {"prompt": 1e-6, "completion": 2e-6}}


def _events():
    ts = datetime(2026, 1, 1, tzinfo=UTC)
    return [
        PredictionEvent(
            model_id="m1", request_id=f"r{i}", ts=ts,
            features={"a": float(i), "b": "cat"}, model_type=ModelType.LLM,
            prompt_tokens=100, completion_tokens=50, latency_ms=5.0,
        )
        for i in range(5)
    ]


def _sm(tmp_path: Path):
    # Windows keeps file locks open; tmp_path cleanup is best-effort and dispose
    # releases the connection so reruns never fight over the sqlite file.
    sm = make_session(f"sqlite:///{(tmp_path / 't.db').as_posix()}")
    return sm


def test_insert_and_fetch_roundtrip(tmp_path):
    sm = _sm(tmp_path)
    with sm() as s:
        n = insert_events(s, _events(), PRICES)
        assert n == 5
        arr = fetch_numeric_features(s, "m1", 100, ["a"])
        assert arr["a"].tolist() == [0.0, 1.0, 2.0, 3.0, 4.0]
    sm.kw["bind"].dispose()


def test_cost_computed_at_write_time(tmp_path):
    sm = _sm(tmp_path)
    with sm() as s:
        insert_events(s, _events(), PRICES)
        from model_observatory.store.models import PredictionEventRow

        row = s.query(PredictionEventRow).first()
        assert row.cost_usd == 100 * 1e-6 + 50 * 2e-6
    sm.kw["bind"].dispose()


def test_fetch_drops_nonnumeric_and_missing_features(tmp_path):
    sm = _sm(tmp_path)
    with sm() as s:
        insert_events(s, _events(), PRICES)
        arr = fetch_numeric_features(s, "m1", 100, ["b", "ghost"])
        assert arr["b"].size == 0
        assert arr["ghost"].size == 0
    sm.kw["bind"].dispose()
