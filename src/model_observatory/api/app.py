"""FastAPI app factory: validated batch ingestion + ops endpoints.

Design rules:
- ingest is hot-path only: validate, price, insert; NO torch imports here
  (keep p95 < 25 ms target achievable on a micro instance);
- auth = shared token header when OBS_AUTH_TOKEN is set (implement: real
  per-model API keys);
- Prometheus: request histogram, events_total, drift_psi gauge;
- partial-batch semantics: 202 with per-item errors, never all-or-nothing.
"""

from __future__ import annotations

from typing import Any

from fastapi import FastAPI, HTTPException, Request
from prometheus_client import CONTENT_TYPE_LATEST, Counter, Gauge, Histogram, generate_latest
from pydantic import ValidationError

from model_observatory.collect.schemas import PredictionEvent
from model_observatory.config import Settings, get_settings
from model_observatory.store.repository import insert_events, list_alerts

EVENTS = Counter("observatory_events_total", "events accepted", ["model_id"])
LATENCY = Histogram(
    "observatory_event_latency_ms", "event payload latency_ms", buckets=(5, 10, 25, 50, 100, 250, 500)
)
REJECTED = Counter("observatory_rejects_total", "validation rejects", ["reason"])
DRIFT_GAUGE = Gauge("observatory_drift_psi", "latest PSI", ["model_id", "feature"])
HEARTBEAT_AGE = Gauge("observatory_heartbeat_age_minutes", "age of last heartbeat", ["source"])


def create_app(settings: Settings | None = None) -> FastAPI:
    cfg = settings or get_settings()
    from model_observatory.store.db import make_session

    app = FastAPI(title="Model Observatory", version="0.1.0")
    app.state.settings = cfg
    app.state.sessions = make_session(cfg.database_url)

    def _check_auth(request: Request) -> None:
        if cfg.auth_token and request.headers.get("x-obs-token") != cfg.auth_token:
            raise HTTPException(status_code=401, detail="bad token")

    @app.get("/healthz")
    def healthz() -> dict[str, str]:
        return {"status": "ok"}

    @app.post("/v1/events", status_code=202)
    async def ingest(request: Request) -> dict[str, Any]:
        _check_auth(request)
        payload = await request.json()
        items = payload.get("events", [])
        if not isinstance(items, list) or len(items) > 500:
            raise HTTPException(status_code=400, detail="events must be a list of <=500")
        accepted, errors = [], []
        for i, item in enumerate(items):
            try:
                ev = PredictionEvent.model_validate(item)
                accepted.append(ev)
                if ev.latency_ms is not None:
                    LATENCY.observe(ev.latency_ms)
            except ValidationError as e:
                REJECTED.labels(reason=e.errors()[0]["type"] if e.errors() else "schema").inc()
                errors.append({"index": i, "detail": e.errors()[0]["msg"] if e.errors() else "invalid"})
        if accepted:
            with app.state.sessions() as session:
                insert_events(session, accepted, cfg.price_table)
            for ev in accepted:
                EVENTS.labels(model_id=ev.model_id).inc()
        return {"accepted": len(accepted), "rejected": len(errors), "errors": errors[:20]}

    @app.post("/v1/heartbeat", status_code=202)
    async def heartbeat(request: Request) -> dict[str, Any]:
        _check_auth(request)
        body = await request.json()
        from model_observatory.collect.heartbeat import record_heartbeat

        with app.state.sessions() as session:
            record_heartbeat(session, str(body.get("source", "unknown")), int(body.get("sent_total", 0)))
        return {"ok": True}

    @app.get("/v1/alerts")
    def alerts(request: Request, model_id: str | None = None, limit: int = 100) -> list[dict]:
        _check_auth(request)
        with app.state.sessions() as session:
            rows = list_alerts(session, model_id, min(limit, 500))
        return [
            {
                "id": a.id,
                "ts": a.ts.isoformat(),
                "model_id": a.model_id,
                "rule_key": a.rule_key,
                "severity": a.severity,
                "status": a.status,
                "disposition": a.disposition,
                "body": a.body,
            }
            for a in rows
        ]

    @app.get("/metrics")
    def metrics() -> Any:
        return generate_latest(), {"Content-Type": CONTENT_TYPE_LATEST}

    return app


app = create_app()
