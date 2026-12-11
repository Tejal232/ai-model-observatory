"""Behavior: API auth gate, partial-batch ingest semantics, health and metrics."""

from datetime import UTC, datetime
from pathlib import Path

from fastapi.testclient import TestClient

from model_observatory.api.app import create_app
from model_observatory.config import Settings


def _client(tmpdir: Path, token: str = "secret") -> TestClient:
    cfg = Settings(
        database_url=f"sqlite:///{(tmpdir / 'api.db').as_posix()}",
        auth_token=token,
    )
    return TestClient(create_app(cfg))


def _event(i=0):
    return {
        "model_id": "fraud-v3",
        "request_id": f"r{i}",
        "ts": datetime(2026, 1, 1, tzinfo=UTC).isoformat(),
        "features": {"amount": 10.0 + i},
        "score": 0.5,
        "latency_ms": 3.0,
    }


def test_healthz_open(tmp_path):
    assert _client(tmp_path).get("/healthz").json() == {"status": "ok"}


def test_missing_token_rejected(tmp_path):
    r = _client(tmp_path).post("/v1/events", json={"events": [_event()]})
    assert r.status_code == 401


def test_valid_token_ingests(tmp_path):
    c = _client(tmp_path)
    r = c.post("/v1/events", json={"events": [_event()]}, headers={"X-Obs-Token": "secret"})
    assert r.status_code == 202
    assert r.json()["accepted"] == 1


def test_batch_accepts_valid_and_reports_invalid(tmp_path):
    c = _client(tmp_path, token="")
    bad = _event(9)
    bad["latency_ms"] = -5
    r = c.post("/v1/events", json={"events": [_event(1), _event(2), bad]})
    assert r.status_code == 202
    body = r.json()
    assert body["accepted"] == 2
    assert body["rejected"] == 1
    assert body["errors"][0]["index"] == 2


def test_metrics_exposed_for_prometheus(tmp_path):
    c = _client(tmp_path, token="")
    c.post("/v1/events", json={"events": [_event(1)]})
    m = c.get("/metrics").text
    assert "observatory_events_total" in m


def test_oversized_batch_rejected(tmp_path):
    c = _client(tmp_path, token="")
    r = c.post("/v1/events", json={"events": [_event(i) for i in range(501)]})
    assert r.status_code == 400
