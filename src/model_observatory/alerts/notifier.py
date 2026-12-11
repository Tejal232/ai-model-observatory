"""Notifiers: file sink (default, $0, testable) and webhook sink.

Implement: Slack/Teams cards and paging policy. The alert log is always a
JSONL file/DB row first - notification is a *view* on alerts, so losing a
webhook never loses evidence for the false-alarm audit.
"""

from __future__ import annotations

import json
from pathlib import Path

import httpx

from model_observatory.alerts.dedup import CandidateAlert


def alert_payload(alert: CandidateAlert) -> dict:
    return {
        "ts": alert.ts.isoformat(),
        "model_id": alert.model_id,
        "rule_key": alert.rule_key,
        "severity": alert.severity,
        "body": alert.body,
    }


class FileNotifier:
    def __init__(self, path: str | Path) -> None:
        self.path = Path(path)
        self.path.parent.mkdir(parents=True, exist_ok=True)

    def notify(self, alert: CandidateAlert) -> None:
        with self.path.open("a", encoding="utf-8") as f:
            f.write(json.dumps(alert_payload(alert), default=str) + "\n")


class WebhookNotifier:
    def __init__(self, url: str, timeout: float = 5.0) -> None:
        self.url = url
        self.timeout = timeout

    def notify(self, alert: CandidateAlert) -> None:
        if not self.url:
            return  # no-op when unconfigured; FileNotifier always still records
        httpx.post(self.url, json=alert_payload(alert), timeout=self.timeout)


class NoopNotifier:
    def notify(self, alert: CandidateAlert) -> None:
        return None
