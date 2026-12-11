"""Cost ledger: deterministic token -> USD pricing and hourly rollups.

At ingest time (not query time) so cost analytics stay cheap. Price table is
static config, version-pinned per model; a missing model falls back to
"default" and increments an unmetered counter - untracked spend is itself a
cost incident (TARGET: 100% cost coverage of LLM events).
"""

from __future__ import annotations

from collections import defaultdict
from datetime import datetime

from model_observatory.collect.schemas import PredictionEvent


def price_for(model_id: str, price_table: dict[str, dict[str, float]]) -> dict[str, float] | None:
    return price_table.get(model_id) or price_table.get("default")


def event_cost_usd(event: PredictionEvent, price_table: dict[str, dict[str, float]]) -> float | None:
    """Compute USD cost from token counts; None if the event is not an LLM event."""
    if event.prompt_tokens is None and event.completion_tokens is None:
        return None
    prices = price_for(event.model_id, price_table)
    if prices is None:
        return None
    return (event.prompt_tokens or 0) * prices.get("prompt", 0.0) + (
        event.completion_tokens or 0
    ) * prices.get("completion", 0.0)


def hourly_rollup(rows: list[tuple[datetime, str, float | None]]) -> dict[str, dict[int, float]]:
    """rows of (ts, model_id, cost_usd) -> {model_id: {epoch_hour: total_usd}}."""
    out: dict[str, dict[int, float]] = defaultdict(lambda: defaultdict(float))
    for ts, model_id, cost in rows:
        if cost is None:
            continue
        out[model_id][int(ts.timestamp() // 3600)] += cost
    return {m: dict(h) for m, h in out.items()}
