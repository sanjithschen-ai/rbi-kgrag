"""Async SQLAlchemy engine + session management.

Two non-negotiable rules learned the hard way:

1. **NullPool** — Celery prefork workers each own a process and (per task) a
   fresh asyncio event loop. asyncpg connections hold references to the loop
   that created them; reusing a pooled connection under a *different* loop
   raises ``RuntimeError: Future attached to a different loop``. NullPool
   guarantees every connection is created and destroyed within one loop.

2. **dispose_engine() must run inside the task's loop** before the loop is
   closed (see app.celery_app._run_async). Otherwise asyncpg connections leak
   into the next task's loop → ``Event loop is closed``.
"""
from __future__ import annotations

import structlog
from sqlalchemy.ext.asyncio import (
    AsyncEngine,
    AsyncSession,
    async_sessionmaker,
    create_async_engine,
)
from sqlalchemy.orm import DeclarativeBase
from sqlalchemy.pool import NullPool

from app.config import get_settings

log = structlog.get_logger(__name__)


class Base(DeclarativeBase):
    pass


_engine: AsyncEngine | None = None
_session_factory: async_sessionmaker[AsyncSession] | None = None


def get_engine() -> AsyncEngine:
    global _engine, _session_factory
    if _engine is None:
        settings = get_settings()
        _engine = create_async_engine(
            settings.async_database_url,
            poolclass=NullPool,          # critical — see module docstring
            echo=settings.debug,
            connect_args={"timeout": 30},
        )
        _session_factory = async_sessionmaker(
            _engine, expire_on_commit=False, class_=AsyncSession
        )
        log.info("db.engine_created", url=settings.postgres_host)
    return _engine


def get_session_factory() -> async_sessionmaker[AsyncSession]:
    get_engine()
    assert _session_factory is not None
    return _session_factory


async def dispose_engine() -> None:
    """Dispose the engine *inside the current event loop*.

    Called at the end of every Celery task (and on FastAPI shutdown) so no
    asyncpg connection outlives the loop that created it.
    """
    global _engine, _session_factory
    if _engine is not None:
        await _engine.dispose()
        _engine = None
        _session_factory = None
        log.info("db.engine_disposed")


async def get_db():
    """FastAPI dependency yielding an AsyncSession."""
    factory = get_session_factory()
    async with factory() as session:
        yield session
