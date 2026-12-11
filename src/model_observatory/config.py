"""Runtime configuration, env-driven (prefix OBS_). Single source of tunables.

Settings are consumed by the API, worker, and offline jobs so thresholds and
window parameters used in production monitoring and in meta-evaluation are
provably identical - a requirement for the scorecard to be meaningful.
"""

from __future__ import annotations

import json
from functools import lru_cache
from typing import Any

from pydantic import Field
from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    model_config = SettingsConfigDict(env_prefix="OBS_", env_file=".env", extra="ignore")

    # storage / api
    database_url: str = "sqlite://"
    auth_token: str = ""
    api_host: str = "0.0.0.0"
    api_port: int = 8000

    # windows
    reference_size: int = 20_000
    window_size: int = 1_000
    window_stride: int = 500
    mmd_sample_size: int = 512
    mmd_permutations: int = 200
    alpha: float = 0.01

    # thresholds (seeds; re-selected by meta-eval, see docs/evaluation-plan.md)
    psi_warn: float = 0.1
    psi_crit: float = 0.25

    # alerting
    alert_cooldown_minutes: int = 60
    webhook_url: str = ""
    heartbeat_stale_minutes: int = 15

    # cost
    price_table_json: str = Field(
        default='{"default": {"prompt": 0.0000005, "completion": 0.0000015}}'
    )

    # judge
    judge_backend: str = "none"  # none | local | openai-compatible
    judge_base_url: str = ""
    judge_model: str = "local-judge"
    judge_sample_rate: float = 0.05

    # retraining policy
    retrain_persist_windows: int = 3
    retrain_min_labeled: int = 500

    @property
    def price_table(self) -> dict[str, dict[str, float]]:
        parsed: dict[str, Any] = json.loads(self.price_table_json)
        return parsed


@lru_cache
def get_settings() -> Settings:
    return Settings()
