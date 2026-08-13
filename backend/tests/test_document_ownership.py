"""Tests for per-uploader document isolation.

One user's documents must not be visible or answerable to anyone else. The
checks live in ``app.services.document_authorization`` and are applied by three
routes — the listing, the suggestion route and chat — so the tests here work at
that boundary rather than against the helper alone: the bug this guards against
is a route *forgetting* the check, which a unit test of the helper cannot catch.

Two conventions are asserted repeatedly because they are easy to regress:

* A document belonging to someone else is reported as **404**, never 403. A 403
  would confirm the id names a real document.
* Anything without a recorded owner belongs to **nobody**. Entries written
  before ownership existed must not become world-readable.
"""

import uuid
from unittest.mock import AsyncMock, MagicMock

import pytest
from fastapi.testclient import TestClient

from tests.conftest import SUITE_OWNER_KEY, catalog_entry
from app.main import app
from app.api.dependencies import (
    get_chat_service,
    get_document_catalog_service,
    get_optional_user,
    get_suggestion_service,
)
from app.models.user import User
from app.rag.chat_service import ChatResponse
from app.rag.suggestion_service import DocumentSuggestions
from app.services.document_catalog_service import DocumentCatalogService

client = TestClient(app)

# A second account, distinct from the one `authenticated_caller` installs.
OTHER_USER_ID = uuid.UUID("00000000-0000-0000-0000-0000000000b2")
OTHER_OWNER_KEY = str(OTHER_USER_ID)


@pytest.fixture
def catalog_dir(isolated_document_catalog):
    """The temporary catalog directory the routes read from.

    ``isolated_document_catalog`` is autouse and already points the provider at
    a per-test directory; this just gives it a clearer name here.
    """
    return isolated_document_catalog


def seed(catalog_dir, document_id: str, owner_id: str | None):
    """Write one catalog entry with an explicit owner."""
    service = DocumentCatalogService(catalog_dir=catalog_dir)
    entry = catalog_entry(document_id, owner_id=owner_id)
    service.path_for(document_id).write_text(
        entry.model_dump_json(indent=2), encoding="utf-8"
    )
    return entry


def sign_in_as(user_id: uuid.UUID):
    """Run subsequent requests as a specific account."""
    user = User(
        id=user_id,
        email=f"{user_id}@example.com",
        password_hash="not-a-real-hash",
        is_active=True,
    )
    app.dependency_overrides[get_optional_user] = lambda: user
    return user


@pytest.fixture
def mocked_downstream():
    """Stubs the services that would otherwise reach a model or a vector store.

    Both are configured to succeed. That matters: a test asserting a 404 has to
    prove the *authorization* check produced it, not an incidental failure
    further down the pipeline.
    """
    chat_service = AsyncMock()
    chat_service.chat.return_value = ChatResponse(
        answer="An answer.",
        sources=[],
        document_id=None,
        retrieved_count=0,
        used_context_count=0,
        model="test-model",
        latency_ms=1.0,
    )

    suggestions = AsyncMock()
    suggestions.suggest.return_value = DocumentSuggestions(
        document_id="any",
        suggestions=[],
        generated=False,
        sampled_chunk_count=0,
        latency_ms=1.0,
    )

    app.dependency_overrides[get_chat_service] = lambda: chat_service
    app.dependency_overrides[get_suggestion_service] = lambda: suggestions
    yield chat_service, suggestions
    app.dependency_overrides.pop(get_chat_service, None)
    app.dependency_overrides.pop(get_suggestion_service, None)


# =====================================================================
# 1. LISTING
# =====================================================================

def test_listing_excludes_another_users_documents(catalog_dir):
    """The listing returns the caller's own documents and nothing else."""
    seed(catalog_dir, "mine", SUITE_OWNER_KEY)
    seed(catalog_dir, "theirs", OTHER_OWNER_KEY)

    body = client.get("/api/v1/documents").json()

    assert [entry["document_id"] for entry in body] == ["mine"]


def test_listing_excludes_documents_with_no_owner(catalog_dir):
    """Entries written before ownership existed belong to nobody."""
    seed(catalog_dir, "legacy", None)

    assert client.get("/api/v1/documents").json() == []


def test_each_user_sees_only_their_own_documents(catalog_dir):
    """The same catalog yields a different listing per account."""
    seed(catalog_dir, "mine", SUITE_OWNER_KEY)
    seed(catalog_dir, "theirs", OTHER_OWNER_KEY)

    try:
        sign_in_as(OTHER_USER_ID)
        body = client.get("/api/v1/documents").json()
        assert [entry["document_id"] for entry in body] == ["theirs"]
    finally:
        app.dependency_overrides.pop(get_optional_user, None)


# =====================================================================
# 2. SUGGESTIONS
# =====================================================================

def test_suggestions_for_another_users_document_are_404(catalog_dir, mocked_downstream):
    """Someone else's document is indistinguishable from a missing one."""
    _, suggestions = mocked_downstream
    seed(catalog_dir, "theirs", OTHER_OWNER_KEY)

    response = client.get("/api/v1/documents/theirs/suggestions")

    assert response.status_code == 404
    # And the refusal costs nothing: no sampling, no LLM call.
    suggestions.suggest.assert_not_awaited()


def test_suggestions_for_an_unowned_document_are_404(catalog_dir, mocked_downstream):
    """A legacy entry is not readable just because nobody claims it."""
    seed(catalog_dir, "legacy", None)

    assert client.get("/api/v1/documents/legacy/suggestions").status_code == 404


def test_suggestions_for_your_own_document_still_work(catalog_dir, mocked_downstream):
    """The check refuses others without getting in the owner's way."""
    _, suggestions = mocked_downstream
    seed(catalog_dir, "mine", SUITE_OWNER_KEY)

    response = client.get("/api/v1/documents/mine/suggestions")

    assert response.status_code == 200
    suggestions.suggest.assert_awaited_once()


# =====================================================================
# 3. CHAT
# =====================================================================

def test_chat_about_another_users_document_is_404(catalog_dir, mocked_downstream):
    """Naming a document does not grant the right to ask about it."""
    chat_service, _ = mocked_downstream
    seed(catalog_dir, "theirs", OTHER_OWNER_KEY)

    response = client.post(
        "/api/v1/chat",
        json={"question": "What does it say?", "document_id": "theirs"},
    )

    assert response.status_code == 404
    # The model is never reached, so nothing of the document can leak into an
    # answer or an error message.
    chat_service.chat.assert_not_awaited()


def test_chat_about_an_unowned_document_is_404(catalog_dir, mocked_downstream):
    """Legacy documents are not answerable either."""
    seed(catalog_dir, "legacy", None)

    response = client.post(
        "/api/v1/chat",
        json={"question": "What does it say?", "document_id": "legacy"},
    )

    assert response.status_code == 404


def test_unscoped_chat_is_limited_to_the_callers_own_documents(catalog_dir, mocked_downstream):
    """A question naming no document must not search the whole index.

    This is the leak that ownership checks on individual documents do not
    close: with no ``document_id`` the retrieval layer would happily match
    every tenant's vectors and quote them back.
    """
    chat_service, _ = mocked_downstream
    seed(catalog_dir, "mine", SUITE_OWNER_KEY)
    seed(catalog_dir, "theirs", OTHER_OWNER_KEY)
    seed(catalog_dir, "legacy", None)

    response = client.post("/api/v1/chat", json={"question": "What does it say?"})
    assert response.status_code == 200

    scope = chat_service.chat.await_args.kwargs["scope"]
    assert scope.owner_id == SUITE_OWNER_KEY
    assert scope.document_ids == ["mine"]


def test_scope_is_taken_from_the_caller_not_the_request_body(catalog_dir, mocked_downstream):
    """A client cannot widen its own scope by sending ownership fields."""
    chat_service, _ = mocked_downstream
    seed(catalog_dir, "mine", SUITE_OWNER_KEY)
    seed(catalog_dir, "theirs", OTHER_OWNER_KEY)

    response = client.post(
        "/api/v1/chat",
        json={
            "question": "What does it say?",
            # Both are ignored: neither is part of the request schema, and the
            # endpoint builds the scope from the authenticated caller.
            "owner_id": OTHER_OWNER_KEY,
            "document_ids": ["theirs"],
        },
    )
    assert response.status_code == 200

    scope = chat_service.chat.await_args.kwargs["scope"]
    assert scope.owner_id == SUITE_OWNER_KEY
    assert scope.document_ids == ["mine"]


def test_a_caller_owning_nothing_gets_an_empty_scope(catalog_dir, mocked_downstream):
    """Owning nothing yields a scope that can match nothing.

    An empty list, not None — None would mean "no constraint" and search
    everything, which is exactly the wrong reading.
    """
    chat_service, _ = mocked_downstream
    seed(catalog_dir, "theirs", OTHER_OWNER_KEY)

    client.post("/api/v1/chat", json={"question": "What does it say?"})

    scope = chat_service.chat.await_args.kwargs["scope"]
    assert scope.document_ids == []


# =====================================================================
# 4. GUEST ISOLATION
# =====================================================================

def test_a_guest_cannot_reach_a_users_document(catalog_dir, mocked_downstream):
    """The guest tier is scoped by the same rule, not a parallel one."""
    seed(catalog_dir, "mine", SUITE_OWNER_KEY)

    # Drop the signed-in override so this request is genuinely anonymous.
    app.dependency_overrides.pop(get_optional_user, None)
    guest_id = client.post("/api/v1/guest/session").json()["guest_id"]
    headers = {"X-Guest-Id": guest_id}

    assert client.get("/api/v1/documents", headers=headers).json() == []
    assert client.get(
        "/api/v1/documents/mine/suggestions", headers=headers
    ).status_code == 404
    assert client.post(
        "/api/v1/chat",
        json={"question": "What does it say?", "document_id": "mine"},
        headers=headers,
    ).status_code == 404
