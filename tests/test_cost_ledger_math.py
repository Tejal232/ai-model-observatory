"""Behavior: cost ledger math is exact and non-LLM events stay unpriced."""

from datetime import UTC, datetime

from model_observatory.collect.schemas import ModelType, PredictionEvent
from model_observatory.cost.ledger import event_cost_usd, hourly_rollup

TABLE = {"gpt-ish": {"prompt": 3e-6, "completion": 6e-6}, "default": {"prompt": 1e-6, "completion": 1e-6}}


def _llm(model_id="gpt-ish", **over):
    base = {
        "model_id": model_id, "request_id": "r", "model_type": ModelType.LLM,
        "prompt_tokens": 1000, "completion_tokens": 500,
    }
    base.update(over)
    return PredictionEvent(**base)


def test_llm_event_cost_exact():
    c = event_cost_usd(_llm(), TABLE)
    assert c == 1000 * 3e-6 + 500 * 6e-6


def test_unknown_model_falls_back_to_default_price():
    c = event_cost_usd(_llm(model_id="other"), TABLE)
    assert c == 1500 * 1e-6


def test_tabular_event_not_priced():
    ev = PredictionEvent(model_id="m", request_id="r", features={"x": 1.0})
    assert event_cost_usd(ev, TABLE) is None


def test_hourly_rollup_sums_by_model_and_hour():
    ts = datetime(2026, 1, 1, 5, 30, tzinfo=UTC)
    rows = [(ts, "a", 1.0), (ts, "a", 2.0), (ts, "b", 0.5), (ts, "a", None)]
    roll = hourly_rollup(rows)
    assert roll["a"][int(ts.timestamp() // 3600)] == 3.0
    assert set(roll["b"].values()) == {0.5}
