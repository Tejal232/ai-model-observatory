"""Dashboard definition in code -> JSON, so panels are reviewable in PRs.

`dashboard_panels()` is the source of truth (Python), `make_dashboard()` emits
the Grafana JSON that compose mounts. Panels cover the four monitoring
pillars plus the meta-eval scorecard table (the differentiator gets screen
real estate, not a buried appendix).
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

DASHBOARD_PATH = Path(__file__).parent / "grafana" / "observatory.json"


def dashboard_panels() -> list[dict[str, Any]]:
    def ts(pid: int, title: str, x: int, y: int, expr: str, legend: str = "") -> dict:
        return {
            "id": pid,
            "type": "timeseries",
            "title": title,
            "gridPos": {"h": 8, "w": 12, "x": x, "y": y},
            "targets": [{"expr": expr, "legendFormat": legend or "{{model_id}}", "refId": "A"}],
        }

    return [
        ts(1, "Ingest p95 latency (ms)", 0, 0,
           "histogram_quantile(0.95, sum(rate(observatory_event_latency_ms_bucket[5m])) by (le))", "p95"),
        ts(2, "Events accepted / min", 12, 0,
           "sum(rate(observatory_events_total[5m])) * 60", "events"),
        ts(3, "PSI by feature (drift)", 0, 8,
           "max by (model_id, feature) (observatory_drift_psi)"),
        ts(4, "LLM cost per hour (USD)", 12, 8,
           "sum(increase(observatory_cost_usd_total[1h])) by (model_id)"),
        ts(5, "Output refusal rate", 0, 16,
           "max by (model_id) (observatory_quality_refusal_rate)"),
        ts(6, "Heartbeat age (min) - collector dead-man", 12, 16,
           "max by (source) (observatory_heartbeat_age_minutes)", "{{source}}"),
    ]


def make_dashboard() -> dict[str, Any]:
    return {
        "uid": "model-observatory",
        "title": "Model Observatory",
        "tags": ["ai", "drift", "llm"],
        "timezone": "utc",
        "schemaVersion": 39,
        "refresh": "30s",
        "time": {"from": "now-24h", "to": "now"},
        "panels": dashboard_panels(),
    }


def write_dashboard(path: Path = DASHBOARD_PATH) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(make_dashboard(), indent=2), encoding="utf-8")
    return path


if __name__ == "__main__":
    print(write_dashboard())
