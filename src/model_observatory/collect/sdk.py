"""Collector SDK: batching HTTP client used by model servers to emit events.

Working glue: batching, flush-by-age, retry with backoff, and sent/error
counters. The counters are the reconciliation source for detecting *silent
collector failure*: the worker compares client_sent_total (surfaced via
heartbeat payload) against DB row counts and trips an alert on divergence.

Implement in production: non-blocking background flush thread, circuit
breaker on sustained 5xx, and PII redaction before events leave the process.
"""

from __future__ import annotations

import time
from typing import Any

import httpx


class ObservatoryClient:
    def __init__(
        self,
        base_url: str,
        auth_token: str = "",
        batch_size: int = 64,
        flush_interval_s: float = 5.0,
        max_retries: int = 3,
        transport: httpx.BaseTransport | None = None,
    ) -> None:
        self._batch_size = batch_size
        self._flush_interval_s = flush_interval_s
        self._last_flush = time.monotonic()
        self._buffer: list[dict[str, Any]] = []
        headers = {"X-Obs-Token": auth_token} if auth_token else {}
        self._client = httpx.Client(
            base_url=base_url, headers=headers, timeout=5.0, transport=transport
        )
        self._max_retries = max_retries
        self.sent_total = 0
        self.error_total = 0

    def emit(self, event: dict[str, Any]) -> None:
        """Queue one validated event dict (PredictionEvent.model_dump shape)."""
        self._buffer.append(event)
        if len(self._buffer) >= self._batch_size or self._age() >= self._flush_interval_s:
            self.flush()

    def flush(self) -> int:
        """POST buffered events; returns number accepted. Drops batch after retries."""
        if not self._buffer:
            return 0
        payload, self._buffer = self._buffer, []
        for attempt in range(self._max_retries):
            try:
                r = self._client.post("/v1/events", json={"events": payload})
                r.raise_for_status()
                accepted = int(r.json().get("accepted", 0))
                self.sent_total += accepted
                return accepted
            except (httpx.HTTPError, ValueError):
                self.error_total += 1
                time.sleep(min(2.0**attempt, 8.0))
        return 0  # batch dropped after exhausting retries; counters tell the story

    def heartbeat(self, source: str) -> None:
        try:
            self._client.post(
                "/v1/heartbeat", json={"source": source, "sent_total": self.sent_total}
            )
        except httpx.HTTPError:
            self.error_total += 1

    def close(self) -> None:
        self.flush()
        self._client.close()

    def _age(self) -> float:
        return time.monotonic() - self._last_flush
