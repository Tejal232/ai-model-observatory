"""Behavior: dead-man switch - stale or missing heartbeats trip, fresh do not."""

from datetime import UTC, datetime, timedelta
from pathlib import Path

from model_observatory.collect.heartbeat import is_stale, record_heartbeat
from model_observatory.store.db import make_session
from model_observatory.store.models import Heartbeat


def _sm(tmp_path: Path):
    return make_session(f"sqlite:///{(tmp_path / 'hb.db').as_posix()}")


def test_missing_heartbeat_is_stale(tmp_path):
    sm = _sm(tmp_path)
    with sm() as s:
        assert is_stale(s, "api", threshold_minutes=15)
    sm.kw["bind"].dispose()


def test_fresh_heartbeat_not_stale(tmp_path):
    sm = _sm(tmp_path)
    with sm() as s:
        record_heartbeat(s, "api", sent_total=10)
        assert not is_stale(s, "api", threshold_minutes=15)
    sm.kw["bind"].dispose()


def test_old_heartbeat_is_stale(tmp_path):
    sm = _sm(tmp_path)
    with sm() as s:
        old = datetime.now(UTC) - timedelta(minutes=30)
        s.add(Heartbeat(source="sdk-a", ts=old, sent_total=5))
        s.commit()
        assert is_stale(s, "sdk-a", threshold_minutes=15)
    sm.kw["bind"].dispose()
