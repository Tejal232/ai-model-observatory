"""Behavior: event schema rejects naive timestamps, extras, negative telemetry."""

import pytest
from pydantic import ValidationError

from model_observatory.collect.schemas import PredictionEvent


def valid_payload(**over):
    base = {
        "model_id": "fraud-v3",
        "request_id": "r1",
        "features": {"amount": 12.5, "city": "BER"},
        "score": 0.9,
        "latency_ms": 11.0,
    }
    base.update(over)
    return base


def test_valid_event_accepted():
    ev = PredictionEvent.model_validate(valid_payload())
    assert ev.model_id == "fraud-v3"


def test_naive_timestamp_rejected():
    from datetime import datetime

    with pytest.raises(ValueError, match="timezone-aware"):
        PredictionEvent.model_validate(valid_payload(ts=datetime(2026, 1, 1, 12, 0)))


def test_extra_fields_rejected():
    with pytest.raises(ValidationError):
        PredictionEvent.model_validate(valid_payload(hacker_field="x"))


def test_negative_latency_rejected():
    with pytest.raises(ValidationError):
        PredictionEvent.model_validate(valid_payload(latency_ms=-1))


def test_empty_model_id_rejected():
    with pytest.raises(ValidationError):
        PredictionEvent.model_validate(valid_payload(model_id=""))
