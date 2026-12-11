"""Declarative ORM models. Append-only event log plus derived analysis state.

Column choices favor analytic reads (windowed scans by model_id, ts). JSONB on
Postgres is handled by SQLAlchemy's JSON type, portable to SQLite for tests.
"""

from __future__ import annotations

from datetime import UTC, datetime

from sqlalchemy import JSON, DateTime, Float, ForeignKey, Index, Integer, String, Text
from sqlalchemy.orm import DeclarativeBase, Mapped, mapped_column


def _utcnow() -> datetime:
    return datetime.now(UTC)


class Base(DeclarativeBase):
    pass


class PredictionEventRow(Base):
    __tablename__ = "prediction_events"
    __table_args__ = (Index("ix_events_model_ts", "model_id", "ts"),)

    id: Mapped[int] = mapped_column(Integer, primary_key=True, autoincrement=True)
    ts: Mapped[datetime] = mapped_column(DateTime(timezone=True), default=_utcnow)
    model_id: Mapped[str] = mapped_column(String(128))
    request_id: Mapped[str] = mapped_column(String(128))
    model_type: Mapped[str] = mapped_column(String(32), default="classification")
    features: Mapped[dict] = mapped_column(JSON, default=dict)
    prediction: Mapped[str | None] = mapped_column(String(256), nullable=True)
    score: Mapped[float | None] = mapped_column(Float, nullable=True)
    latency_ms: Mapped[float | None] = mapped_column(Float, nullable=True)
    prompt_tokens: Mapped[int | None] = mapped_column(Integer, nullable=True)
    completion_tokens: Mapped[int | None] = mapped_column(Integer, nullable=True)
    cost_usd: Mapped[float | None] = mapped_column(Float, nullable=True)
    prompt_text: Mapped[str | None] = mapped_column(Text, nullable=True)
    output_text: Mapped[str | None] = mapped_column(Text, nullable=True)
    ground_truth: Mapped[str | None] = mapped_column(String(256), nullable=True)
    segment: Mapped[str | None] = mapped_column(String(128), nullable=True)
    meta: Mapped[dict] = mapped_column(JSON, default=dict)


class DriftRecord(Base):
    __tablename__ = "drift_records"
    __table_args__ = (Index("ix_drift_model_ts", "model_id", "ts_computed"),)

    id: Mapped[int] = mapped_column(Integer, primary_key=True, autoincrement=True)
    ts_computed: Mapped[datetime] = mapped_column(DateTime(timezone=True), default=_utcnow)
    model_id: Mapped[str] = mapped_column(String(128))
    detector: Mapped[str] = mapped_column(String(32))  # psi|ks|mmd|cramer|js
    feature: Mapped[str | None] = mapped_column(String(128), nullable=True)
    window_id: Mapped[str] = mapped_column(String(64), default="")
    score: Mapped[float] = mapped_column(Float)
    p_value: Mapped[float | None] = mapped_column(Float, nullable=True)
    fired: Mapped[int] = mapped_column(Integer, default=0)
    run_id: Mapped[str] = mapped_column(String(64), default="", index=True)


class Alert(Base):
    __tablename__ = "alerts"

    id: Mapped[int] = mapped_column(Integer, primary_key=True, autoincrement=True)
    ts: Mapped[datetime] = mapped_column(DateTime(timezone=True), default=_utcnow)
    model_id: Mapped[str] = mapped_column(String(128))
    rule_key: Mapped[str] = mapped_column(String(128))
    severity: Mapped[str] = mapped_column(String(16), default="warn")
    status: Mapped[str] = mapped_column(String(16), default="firing")
    dedup_key: Mapped[str] = mapped_column(String(256), default="")
    incident_id: Mapped[str | None] = mapped_column(String(64), nullable=True)
    disposition: Mapped[str | None] = mapped_column(String(16), nullable=True)  # tp|fp, operator-labeled
    body: Mapped[dict] = mapped_column(JSON, default=dict)


class SyntheticEpisodeRow(Base):
    """Ground-truth drift episodes written by the injector (the meta-eval oracle)."""

    __tablename__ = "synthetic_episodes"

    id: Mapped[int] = mapped_column(Integer, primary_key=True, autoincrement=True)
    run_id: Mapped[str] = mapped_column(String(64), index=True)
    stream: Mapped[str] = mapped_column(String(64))
    drift_type: Mapped[str] = mapped_column(String(32))  # sudden|gradual|recurring|label_shift|anomaly_burst
    feature: Mapped[str] = mapped_column(String(128))
    magnitude: Mapped[str] = mapped_column(String(16))
    t_start: Mapped[int] = mapped_column(Integer)  # event index
    t_end: Mapped[int] = mapped_column(Integer)
    direction: Mapped[str] = mapped_column(String(32), default="")


class Heartbeat(Base):
    __tablename__ = "heartbeats"

    id: Mapped[int] = mapped_column(Integer, primary_key=True, autoincrement=True)
    ts: Mapped[datetime] = mapped_column(DateTime(timezone=True), default=_utcnow)
    source: Mapped[str] = mapped_column(String(128), index=True)
    sent_total: Mapped[int] = mapped_column(Integer, default=0)


class JudgeScore(Base):
    __tablename__ = "judge_scores"

    id: Mapped[int] = mapped_column(Integer, primary_key=True, autoincrement=True)
    ts: Mapped[datetime] = mapped_column(DateTime(timezone=True), default=_utcnow)
    event_id: Mapped[int] = mapped_column(ForeignKey("prediction_events.id"))
    judge: Mapped[str] = mapped_column(String(64))
    score_a: Mapped[float] = mapped_column(Float)
    score_b: Mapped[float] = mapped_column(Float)
    swapped_agreement: Mapped[int] = mapped_column(Integer, default=1)
    verbosity_flag: Mapped[int] = mapped_column(Integer, default=0)


class RetrainRequest(Base):
    __tablename__ = "retrain_requests"

    id: Mapped[int] = mapped_column(Integer, primary_key=True, autoincrement=True)
    ts: Mapped[datetime] = mapped_column(DateTime(timezone=True), default=_utcnow)
    model_id: Mapped[str] = mapped_column(String(128))
    reason: Mapped[str] = mapped_column(Text, default="")
    evidence: Mapped[dict] = mapped_column(JSON, default=dict)
