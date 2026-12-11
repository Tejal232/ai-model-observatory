"""Engine/session bootstrap shared by API, worker, and offline jobs."""

from __future__ import annotations

from sqlalchemy import create_engine
from sqlalchemy.engine import Engine
from sqlalchemy.orm import Session, sessionmaker

from model_observatory.store.models import Base


def make_engine(database_url: str) -> Engine:
    connect_args = {"check_same_thread": False} if database_url.startswith("sqlite") else {}
    return create_engine(database_url, pool_pre_ping=True, connect_args=connect_args)


def make_session(database_url: str) -> sessionmaker[Session]:
    """Create engine, ensure tables exist, return a session factory.

    Production runs schema migrations (implement: alembic) instead of
    create_all; create_all is kept for local/dev and tests.
    """
    engine = make_engine(database_url)
    Base.metadata.create_all(engine)
    return sessionmaker(bind=engine, expire_on_commit=False)


def init_engine_and_tables(database_url: str) -> Engine:
    engine = make_engine(database_url)
    Base.metadata.create_all(engine)
    return engine
