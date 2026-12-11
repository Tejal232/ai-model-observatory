"""Dashboard assets: Grafana JSON shipped in-repo and provisioned by compose."""

from model_observatory.dashboards.build import DASHBOARD_PATH, dashboard_panels

__all__ = ["DASHBOARD_PATH", "dashboard_panels"]
