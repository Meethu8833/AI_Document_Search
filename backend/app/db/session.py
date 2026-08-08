"""SQLAlchemy engine and session lifecycle for the authentication database.

The engine is created lazily and cached, mirroring the ``lru_cache`` providers
already used in ``app.api.dependencies``. Nothing here runs at import time, so
``app.main`` still imports cleanly on a machine with no database configured —
only an actual authentication request will fail, and it will say why.

Sessions are synchronous. The authentication endpoints are declared as ``def``
rather than ``async def``, so FastAPI runs them in its worker threadpool and the
blocking driver never stalls the event loop that the chat and ingestion paths
depend on.
"""

import logging
from collections.abc import Iterator
from functools import lru_cache

from sqlalchemy import Engine, create_engine
from sqlalchemy.orm import Session, sessionmaker

from app.core.config import get_settings

logger = logging.getLogger(__name__)


@lru_cache()
def get_engine() -> Engine:
    """Return the cached engine for the configured database.

    ``pool_pre_ping`` is on because the engine outlives idle periods and
    connections are routinely closed underneath it by the server or by a
    container restart; without it the first request after an idle spell fails.

    Raises:
        ConfigurationError: If DATABASE_URL is missing or not a PostgreSQL URL.
    """
    settings = get_settings()

    engine = create_engine(
        settings.database_url,
        pool_pre_ping=True,
        # `future=True` is the default in SQLAlchemy 2.x and is stated for
        # clarity, not to change behaviour.
        future=True,
    )
    # The URL is rendered with the password masked by SQLAlchemy, so this line
    # can never put a credential in the log.
    logger.info("Database engine initialized | url=%s", engine.url.render_as_string(hide_password=True))
    return engine


@lru_cache()
def get_session_factory() -> sessionmaker[Session]:
    """Return the cached session factory bound to the engine."""
    return sessionmaker(
        bind=get_engine(),
        autoflush=False,
        expire_on_commit=False,
    )


def get_db() -> Iterator[Session]:
    """FastAPI dependency yielding a request-scoped session.

    The session is always closed, and rolled back if the endpoint raised, so a
    failed request can never leave a partial write visible to the next one.
    Committing is the caller's responsibility: read paths such as ``/auth/me``
    should not open a write transaction they never needed.
    """
    session = get_session_factory()()
    try:
        yield session
    except Exception:
        session.rollback()
        raise
    finally:
        session.close()
