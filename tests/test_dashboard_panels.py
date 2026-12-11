"""Behavior: dashboards are code-generated, valid JSON, with live PromQL targets."""

import json

from model_observatory.dashboards.build import DASHBOARD_PATH, dashboard_panels, make_dashboard


def test_dashboard_json_on_disk_is_valid():
    data = json.loads(DASHBOARD_PATH.read_text(encoding="utf-8"))
    assert data["uid"] == "model-observatory"
    assert len(data["panels"]) >= 4


def test_every_panel_has_a_prometheus_query():
    for p in dashboard_panels():
        assert p["targets"], p["title"]
        for t in p["targets"]:
            assert t["expr"].startswith(("histogram_quantile", "sum", "max", "rate"))


def test_dashboard_covers_all_four_pillars():
    titles = " ".join(p["title"].lower() for p in dashboard_panels())
    for pillar in ("latency", "drift", "cost", "heartbeat"):
        assert pillar in titles


def test_generated_dashboard_matches_shipped_json():
    shipped = json.loads(DASHBOARD_PATH.read_text(encoding="utf-8"))
    assert make_dashboard()["panels"] == shipped["panels"]
