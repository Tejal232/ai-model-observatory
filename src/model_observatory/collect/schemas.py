"""Pydantic schemas for prediction events flowing into the observatory.

The contract is deliberately permissive on feature payload (JSONB) but strict
on numeric telemetry (latency, tokens) because those feed cost/latency
monitoring where silent nulls destroy the ledger. Implement: extend with
prompt/output capture policies (PII redaction hooks) before enabling text
quality scoring in production.
"""

from __future__ import annotations

from datetime import UTC, datetime
from enum import StrEnum
from typing import Any, Literal

from pydantic import BaseModel, Field, field_validator


class ModelType(StrEnum):
    CLASSIFICATION = "classification"
    REGRESSION = "regression"
    LLM = "llm"


class FeatureSpec(BaseModel):
    """Declared schema for one monitored feature."""

    name: str
    dtype: Literal["numeric", "categorical"] = "numeric"
    required: bool = False


class PredictionEvent(BaseModel):
    model_config = {"extra": "forbid"}

    model_id: str = Field(min_length=1, max_length=128)
    request_id: str = Field(min_length=1, max_length=128)
    ts: datetime = Field(default_factory=lambda: datetime.now(UTC))
    model_type: ModelType = ModelType.CLASSIFICATION
    features: dict[str, Any] = Field(default_factory=dict)
    prediction: float | str | None = None
    score: float | None = Field(default=None, description="probability or regression value")
    latency_ms: float | None = Field(default=None, ge=0)
    prompt_tokens: int | None = Field(default=None, ge=0)
    completion_tokens: int | None = Field(default=None, ge=0)
    prompt_text: str | None = None
    output_text: str | None = None
    ground_truth: float | str | None = Field(default=None, description="late-arriving label")
    segment: str | None = Field(default=None, description="cohort key for segment-level RCA")
    meta: dict[str, Any] = Field(default_factory=dict)

    @field_validator("ts")
    @classmethod
    def _ensure_tz(cls, v: datetime) -> datetime:
        if v.tzinfo is None:
            raise ValueError("ts must be timezone-aware; naive timestamps break window math")
        return v
