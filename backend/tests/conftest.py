"""Shared pytest fixtures for the backend test suite.

Authentication configuration is installed into the environment at import time,
before any test module imports ``app.main``. Two things follow from that:

* ``DATABASE_URL`` is *overwritten*, never defaulted. A developer with the
  production URL exported in their shell must not have the test suite truncate
  it, so the value here always wins.
* The signing key is a fixed, obviously-fake test value. It is not a secret and
  is never used outside the suite.

The database fixtures below are deliberately **not** autouse. The RAG, upload,
chunking and catalog tests have nothing to do with SQL and must keep passing on
a machine with no PostgreSQL running; only the authentication tests opt in.
"""

import os
import uuid
from pathlib import Path

import pytest

# --- Authentication environment -------------------------------------------
# Set before `app.main` is imported by any test module. `app.core.config`
# resolves settings lazily and caches them, so the first read must already see
# these values.

BACKEND_DIR = Path(__file__).resolve().parents[1]

DEFAULT_TEST_DATABASE_URL = (
    "postgresql+psycopg://ai_docsearch:ai_docsearch_dev@localhost:5435/ai_document_search_test"
)

# A throwaway key of sufficient length. Not a credential: it signs only tokens
# minted and verified inside this process.
TEST_JWT_SECRET_KEY = "test-only-jwt-secret-key-not-used-outside-the-test-suite"

os.environ["DATABASE_URL"] = os.environ.get("TEST_DATABASE_URL", DEFAULT_TEST_DATABASE_URL)
os.environ["JWT_SECRET_KEY"] = TEST_JWT_SECRET_KEY
os.environ["JWT_ALGORITHM"] = "HS256"
os.environ["ACCESS_TOKEN_EXPIRE_MINUTES"] = "60"

from app.main import app  # noqa: E402
from app.api.dependencies import (  # noqa: E402
    get_document_catalog_service,
    get_optional_user,
)
from app.models.user import User  # noqa: E402
from app.schemas.document import DocumentCatalogEntry  # noqa: E402
from app.services.document_catalog_service import DocumentCatalogService  # noqa: E402

# The account the document and chat suites run as, via `authenticated_caller`.
# Exposed as a constant because documents are now owned: a fixture that writes a
# catalog entry the suite is meant to be able to read must stamp this id on it.
SUITE_USER_ID = uuid.UUID("00000000-0000-0000-0000-0000000000a1")
SUITE_OWNER_KEY = str(SUITE_USER_ID)


def catalog_entry(document_id: str, owner_id: str | None = SUITE_OWNER_KEY, **overrides):
    """Builds a catalog entry owned by the suite user unless told otherwise.

    Ownership defaults to the signed-in suite account, so tests about listing,
    retrieval or error mapping keep exercising their real subject rather than
    tripping the ownership check. Tests *about* ownership pass ``owner_id``
    explicitly — another user's id, or None for a pre-ownership entry.
    """
    from datetime import datetime, timezone

    fields = {
        "success": True,
        "document_id": document_id,
        "filename": f"{document_id}.pdf",
        "status": "completed",
        "page_count": 1,
        "non_empty_page_count": 1,
        "character_count": 100,
        "chunk_count": 1,
        "embedding_count": 1,
        "vector_count": 1,
        "embedding_model": "BAAI/bge-small-en-v1.5",
        "embedding_dimension": 384,
        "duration_ms": 1.0,
        "created_at": datetime.now(timezone.utc),
        "owner_id": owner_id,
    }
    fields.update(overrides)
    return DocumentCatalogEntry(**fields)


@pytest.fixture(autouse=True)
def isolated_document_catalog(tmp_path):
    """Points catalog writes at a per-test temporary directory.

    The upload endpoint persists a JSON sidecar after successful ingestion.
    Without this override every test that uploads a document successfully would
    write into the real backend/app/uploads/ directory. Only the provider is
    overridden — the production default is untouched — mirroring the
    ``isolated_upload_dir`` pattern already used in test_upload.py.
    """
    catalog_dir = tmp_path / "catalog"
    app.dependency_overrides[get_document_catalog_service] = (
        lambda: DocumentCatalogService(catalog_dir=catalog_dir)
    )
    yield catalog_dir
    app.dependency_overrides.pop(get_document_catalog_service, None)


# =====================================================================
# AUTHENTICATION DATABASE FIXTURES (opt-in)
# =====================================================================

@pytest.fixture(scope="session")
def auth_database():
    """Brings the test database to the current schema, once per session.

    The real Alembic migrations are applied rather than
    ``Base.metadata.create_all``, so every run also verifies that the migration
    and the ORM model still describe the same table. The downgrade first is what
    makes the run repeatable after an interrupted session left the schema
    half-applied.

    Only ever run against ``DATABASE_URL`` as rewritten at the top of this
    module, which is the dedicated ``*_test`` database.

    Skips the dependent tests with a clear message when no PostgreSQL server is
    reachable, rather than failing them — an unreachable database is an
    environment problem, not a defect in the code under test.
    """
    from alembic import command
    from alembic.config import Config
    from sqlalchemy.exc import OperationalError

    config = Config(str(BACKEND_DIR / "alembic.ini"))
    config.set_main_option("script_location", str(BACKEND_DIR / "alembic"))

    try:
        command.downgrade(config, "base")
        command.upgrade(config, "head")
    except OperationalError as exc:
        pytest.skip(
            "PostgreSQL test database is unreachable — start it with:\n"
            "  docker run -d --name ai-docsearch-db -e POSTGRES_USER=ai_docsearch "
            "-e POSTGRES_PASSWORD=ai_docsearch_dev -e POSTGRES_DB=ai_document_search "
            "-p 5435:5432 postgres:16-alpine\n"
            "and create the ai_document_search_test database.\n"
            f"Connection error: {exc.orig}"
        )

    yield
    command.downgrade(config, "base")


@pytest.fixture()
def clean_users(auth_database):
    """Empties the users table before and after each test that uses it.

    Truncation rather than a wrapping transaction: the endpoints under test
    commit through their own sessions, so an outer transaction held by the test
    would not contain them.
    """
    from sqlalchemy import text

    from app.db.session import get_engine

    engine = get_engine()

    def truncate():
        with engine.begin() as connection:
            connection.execute(text("TRUNCATE TABLE users"))

    truncate()
    yield
    truncate()


@pytest.fixture()
def db_session(clean_users):
    """A session on the test database for arranging and inspecting rows directly.

    Used by tests that need to assert on stored state — that the column holds a
    hash and not the plaintext, for instance — or to create a user the API
    cannot create, such as a deactivated one.
    """
    from app.db.session import get_session_factory

    session = get_session_factory()()
    try:
        yield session
    finally:
        session.close()


# =====================================================================
# CALLER IDENTITY
# =====================================================================

@pytest.fixture(autouse=True)
def authenticated_caller():
    """Makes the document and chat suites run as a signed-in user.

    Those endpoints serve two tiers. An anonymous caller is a *guest*, metered
    against a small free allowance, and an anonymous caller with no guest
    session at all is refused outright. That is the point of the guest tier, but
    it is not what these suites are about: they test ingestion, retrieval,
    catalog persistence and error mapping, and they were written before either
    tier existed.

    Overriding ``get_optional_user`` puts them back on the unmetered path, so a
    test asserting that a 20MB upload yields 413 gets its 413 rather than a
    guest-quota 403. The guest tier's own behaviour is covered directly, and
    deliberately without this fixture, in ``test_guest_access.py``.

    Autouse so no existing test needed editing. Individual tests opt out by
    popping the override — ``test_public_endpoints_regression.py`` does exactly
    that, since its subject *is* what an anonymous caller receives.
    """
    user = User(
        id=SUITE_USER_ID,
        email="suite@example.com",
        password_hash="not-a-real-hash",
        is_active=True,
    )
    app.dependency_overrides[get_optional_user] = lambda: user
    yield user
    app.dependency_overrides.pop(get_optional_user, None)
