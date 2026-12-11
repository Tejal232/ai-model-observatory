"""FastAPI service: ingest, health, alerts read API, Prometheus metrics."""

from model_observatory.api.app import create_app

__all__ = ["create_app"]
