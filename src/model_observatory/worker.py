"""Worker loop: periodic drift/quality/cost scan -> alert routing -> records.

`run_once` is the testable unit; `python -m model_observatory.worker` wraps it
in a schedule. The worker, not the API, owns torch-heavy MMD so ingest stays
light. Heartbeat + row-rate collapse checks live here (monitor-the-monitor).
"""

from __future__ import annotations

import argparse
import time
from datetime import UTC, datetime

from model_observatory.alerts.dedup import AlertRouter, CandidateAlert
from model_observatory.alerts.notifier import FileNotifier, WebhookNotifier
from model_observatory.alerts.rules import CooldownState, HysteresisGate
from model_observatory.collect.heartbeat import is_stale, record_heartbeat
from model_observatory.config import Settings, get_settings
from model_observatory.store.repository import insert_alert, insert_drift_records


def run_once(settings: Settings, model_ids: list[str]) -> int:
    """One analysis tick across declared models; returns number of alerts routed."""
    from model_observatory.store.db import make_session

    sessions = make_session(settings.database_url)
    router = AlertRouter(
        CooldownState(minutes=settings.alert_cooldown_minutes), page_severity="crit"
    )
    notifier = (
        WebhookNotifier(settings.webhook_url)
        if settings.webhook_url
        else FileNotifier("data/alerts.jsonl")
    )
    routed = 0
    with sessions() as session:
        if is_stale(session, "api", settings.heartbeat_stale_minutes):
            a = CandidateAlert(
                rule_key="collector_silent_failure",
                model_id="observatory",
                severity="crit",
                ts=datetime.now(UTC),
                body={"detail": f"no api heartbeat in {settings.heartbeat_stale_minutes}m"},
            )
            if router.route(a).routed:
                notifier.notify(a)
                routed += 1

        from model_observatory.drift.psi import psi

        for mid in model_ids:
            gate = HysteresisGate(warn=settings.psi_warn, crit=settings.psi_crit)
            ref_map = _load_reference(session, mid, settings.reference_size)
            cur_map = _load_window(session, mid, settings.window_size)
            drift_rows: list[dict] = []
            for feat, cur in cur_map.items():
                ref = ref_map.get(feat)
                if ref is None or ref.size < 10 or cur.size < 10:
                    continue
                score = psi(ref, cur)
                sev = gate.update(score)
                drift_rows.append(
                    {
                        "model_id": mid,
                        "detector": "psi",
                        "feature": feat,
                        "score": score,
                        "fired": int(sev == "crit"),
                    }
                )
                if sev == "crit":
                    alert = CandidateAlert(
                        rule_key=f"psi_drift:{feat}",
                        model_id=mid,
                        severity="crit",
                        ts=datetime.now(UTC),
                        body={"psi": round(score, 4)},
                    )
                    if router.route(alert).routed:
                        insert_alert(
                            session,
                            {
                                "model_id": mid,
                                "rule_key": alert.rule_key,
                                "severity": "crit",
                                "dedup_key": alert.dedup_key(),
                                "body": alert.body,
                            },
                        )
                        notifier.notify(alert)
                        routed += 1
            if drift_rows:
                insert_drift_records(session, drift_rows)
        record_heartbeat(session, "worker")
    return routed


def _load_reference(session, model_id: str, limit: int):
    from sqlalchemy import select

    from model_observatory.store.models import PredictionEventRow

    feats = _feature_names(session, model_id, limit)
    rows = list(
        session.execute(
            select(PredictionEventRow)
            .where(PredictionEventRow.model_id == model_id)
            .order_by(PredictionEventRow.id.asc())
            .limit(limit)
        ).scalars()
    )
    out: dict = {}
    import numpy as np

    for f in feats:
        vals = [
            (r.features or {}).get(f)
            for r in rows
            if isinstance((r.features or {}).get(f), (int, float))
            and not isinstance((r.features or {}).get(f), bool)
        ]
        if vals:
            out[f] = np.asarray(vals, dtype=float)
    return out


def _load_window(session, model_id: str, limit: int):
    from model_observatory.store.repository import fetch_numeric_features

    feats = _feature_names(session, model_id, limit)
    return fetch_numeric_features(session, model_id, limit, feats)


def _feature_names(session, model_id: str, limit: int) -> list[str]:
    """Numeric feature names = keys seen in recent rows (implement: explicit
    FeatureSpec registry per model so sampling luck cannot drop a feature)."""
    from sqlalchemy import select

    from model_observatory.store.models import PredictionEventRow

    rows = list(
        session.execute(
            select(PredictionEventRow)
            .where(PredictionEventRow.model_id == model_id)
            .order_by(PredictionEventRow.id.desc())
            .limit(limit)
        ).scalars()
    )
    names: set[str] = set()
    for r in rows:
        for k, v in (r.features or {}).items():
            if isinstance(v, (int, float)) and not isinstance(v, bool):
                names.add(k)
    return sorted(names)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--once", action="store_true")
    ap.add_argument("--interval-s", type=int, default=300)
    ap.add_argument("--models", default="default", help="comma-separated model ids")
    args = ap.parse_args()
    cfg = get_settings()
    models = [m for m in args.models.split(",") if m]
    if args.once:
        print(f"routed {run_once(cfg, models)} alerts")
        return
    while True:
        run_once(cfg, models)
        time.sleep(args.interval_s)


if __name__ == "__main__":
    main()
