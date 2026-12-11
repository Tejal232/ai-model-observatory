"""Heartbeat / dead-man switch for the collector pipeline.

Three independent tripwires against silent failure (see docs/architecture.md):
recency of heartbeats, row-rate collapse, and SDK-vs-DB reconciliation.
This module implements the first; the worker surfaces the third using the
sent_total carried in heartbeat payloads.
"""

from __future__ import annotations

from datetime import UTC, datetime, timedelta
from typing import Any

from sqlalchemy import select
from sqlalchemy.orm import Session

from model_observatory.store.models import Heartbeat


def record_heartbeat(session: Session, source: str, sent_total: int = 0) -> Heartbeat:
    hb = Heartbeat(source=source, sent_total=sent_total, ts=datetime.now(UTC))
    session.add(hb)
    session.commit()
    return hb


def last_heartbeat(session: Session, source: str) -> Heartbeat | None:
    stmt = (
        select(Heartbeat)
        .where(Heartbeat.source == source)
        .order_by(Heartbeat.ts.desc())
        .limit(1)
    )
    return session.execute(stmt).scalar_one_or_none()


def is_stale(session: Session, source: str, threshold_minutes: int) -> bool:
    """True if no heartbeat for `source` within threshold - collector is dead or cut off."""
    hb = last_heartbeat(session, source)
    if hb is None:
        return True
    now = datetime.now(UTC)
    ts = hb.ts if hb.ts.tzinfo else hb.ts.replace(tzinfo=UTC)
    return now - ts > timedelta(minutes=threshold_minutes)


def reconcile(session: Session, model_id: str, expected: dict[str, Any]) -> dict[str, Any]:
    """Compare SDK-reported sent_total against actual rows for the model.

    expected: {"sent_total": int, "tolerance": float}. Returns a divergence
    report the alert engine can consume. Implement: window the DB count to the
    heartbeat's reporting interval instead of lifetime totals once multiple
    SDK replicas report.
    """
    from model_observatory.store.models import PredictionEventRow

    rows = (
        session.query(PredictionEventRow)
        .filter(PredictionEventRow.model_id == model_id)
        .count()
    )
    sent = int(expected.get("sent_total", 0))
    tol = float(expected.get("tolerance", 0.01))
    divergence = 0.0 if sent == 0 else abs(rows - sent) / sent
    return {
        "model_id": model_id,
        "sdk_sent": sent,
        "db_rows": rows,
        "divergence": divergence,
        "ok": divergence <= tol,
    }
