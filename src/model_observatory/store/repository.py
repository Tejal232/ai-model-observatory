"""Repository functions: the only place SQL lives.

Kept intentionally boring: bulk inserts, bounded window reads, and typed
extracts for the drift engine. No ORM identity map games across processes.
"""

from __future__ import annotations

from datetime import UTC, datetime
from typing import Any

import numpy as np
from sqlalchemy import select
from sqlalchemy.orm import Session

from model_observatory.collect.schemas import PredictionEvent
from model_observatory.cost.ledger import event_cost_usd
from model_observatory.store.models import Alert, DriftRecord, PredictionEventRow


def insert_events(session: Session, events: list[PredictionEvent], price_table: dict) -> int:
    """Persist validated events; returns rows written. Rejects are counted by caller."""
    rows = []
    for e in events:
        row = PredictionEventRow(
            ts=e.ts,
            model_id=e.model_id,
            request_id=e.request_id,
            model_type=e.model_type.value,
            features=e.features,
            prediction=None if e.prediction is None else str(e.prediction),
            score=e.score,
            latency_ms=e.latency_ms,
            prompt_tokens=e.prompt_tokens,
            completion_tokens=e.completion_tokens,
            cost_usd=event_cost_usd(e, price_table),
            prompt_text=e.prompt_text,
            output_text=e.output_text,
            ground_truth=None if e.ground_truth is None else str(e.ground_truth),
            segment=e.segment,
            meta=e.meta,
        )
        rows.append(row)
    session.add_all(rows)
    session.commit()
    return len(rows)


def fetch_event_window(
    session: Session, model_id: str, limit: int, since: datetime | None = None
) -> list[PredictionEventRow]:
    stmt = select(PredictionEventRow).where(PredictionEventRow.model_id == model_id)
    if since is not None:
        stmt = stmt.where(PredictionEventRow.ts >= since)
    stmt = stmt.order_by(PredictionEventRow.id.desc()).limit(limit)
    return list(session.execute(stmt).scalars())


def fetch_numeric_features(
    session: Session, model_id: str, limit: int, features: list[str]
) -> dict[str, np.ndarray]:
    """Return {feature: array} newest-first sliced to `limit`, reversed to time order.

    Non-numeric values for a requested numeric feature are dropped (and should
    be counted - implement a coercion-drop metric so schema drift becomes
    visible as a data-quality signal rather than silent NaNs).
    """
    rows = fetch_event_window(session, model_id, limit)
    rows.reverse()
    out: dict[str, list[float]] = {f: [] for f in features}
    for r in rows:
        for f in features:
            v: Any = (r.features or {}).get(f)
            if isinstance(v, (int, float)) and not isinstance(v, bool):
                out[f].append(float(v))
    return {f: np.asarray(v, dtype=float) for f, v in out.items()}


def insert_drift_records(session: Session, records: list[dict[str, Any]]) -> None:
    session.add_all([DriftRecord(**r) for r in records])
    session.commit()


def insert_alert(session: Session, alert: dict[str, Any]) -> Alert:
    row = Alert(**alert)
    session.add(row)
    session.commit()
    return row


def list_alerts(session: Session, model_id: str | None = None, limit: int = 100) -> list[Alert]:
    stmt = select(Alert).order_by(Alert.ts.desc()).limit(limit)
    if model_id:
        stmt = stmt.where(Alert.model_id == model_id)
    return list(session.execute(stmt).scalars())


def count_events_since(session: Session, since: datetime) -> int:
    return (
        session.query(PredictionEventRow)
        .filter(PredictionEventRow.ts >= since.replace(tzinfo=UTC))
        .count()
    )
