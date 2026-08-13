"""Tests for the anonymous guest tier.

These cover the promise the product makes to a visitor who has not registered:
they can try it, the trial is genuinely limited, and the limits are enforced by
the server rather than by the browser. That last point is what most of these
tests are really about — every limit here is checked by calling the API
directly, with no frontend involved, because a limit only the UI honours is not
a limit at all.

No database is required: guest sessions live in memory, and the RAG services
are mocked, so nothing reaches Pinecone, Ollama or OpenAI.
"""

import io
import uuid
from unittest.mock import AsyncMock

import pytest
from fastapi.testclient import TestClient

from app.api.dependencies import (
    get_chat_service,
    get_guest_service,
    get_ingestion_service,
    get_optional_user,
    get_suggestion_service,
    get_upload_service,
)
from app.main import app
from app.rag.chat_service import ChatResponse
from app.rag.suggestion_service import DocumentSuggestions
from app.schemas.document import IngestionResult
from app.services.guest_service import (
    GUEST_QUESTION_LIMIT,
    GUEST_UPLOAD_LIMIT,
    GuestService,
)
from app.services.upload_service import UploadService

client = TestClient(app)

GUEST_SESSION_ENDPOINT = "/api/v1/guest/session"
CHAT_ENDPOINT = "/api/v1/chat"
UPLOAD_ENDPOINT = "/api/v1/documents/upload"
DOCUMENTS_ENDPOINT = "/api/v1/documents"

MINIMAL_PDF = b"%PDF-1.4\n%\xe2\xe3\xcf\xd3\n1 0 obj\n<<>>\nendobj\ntrailer\n<<>>\n%%EOF\n"


@pytest.fixture(autouse=True)
def anonymous_caller():
    """Removes conftest's signed-in caller for every test in this file.

    That suite-wide fixture puts the document and chat suites on the unmetered
    path so they can test ingestion and retrieval without tripping over the free
    tier. Here it would make every assertion vacuous: a signed-in caller is
    never metered, so the limits under test would never fire.
    """
    app.dependency_overrides.pop(get_optional_user, None)
    yield


@pytest.fixture(autouse=True)
def isolated_guest_service():
    """Gives each test its own guest store.

    The production provider is cached process-wide on purpose — the store *is*
    the state — so without this override the sessions and spent allowances of
    one test would leak into the next.
    """
    service = GuestService()
    app.dependency_overrides[get_guest_service] = lambda: service
    yield service
    app.dependency_overrides.pop(get_guest_service, None)


@pytest.fixture()
def mocked_services(tmp_path):
    """Stands in for the chat and ingestion pipelines.

    Uploads land in ``tmp_path``; nothing here touches the network or the real
    uploads directory.
    """
    chat_service = AsyncMock()
    chat_service.chat.return_value = ChatResponse(
        answer="A grounded answer.",
        sources=[],
        document_id=None,
        retrieved_count=0,
        used_context_count=0,
        model="test-model",
        latency_ms=1.0,
    )

    def make_ingestion():
        ingestion = AsyncMock()

        async def ingest(file_path, document_id, source, owner_id=None):
            return IngestionResult(
                success=True,
                document_id=document_id,
                filename=source,
                status="completed",
                page_count=1,
                non_empty_page_count=1,
                character_count=16,
                chunk_count=1,
                embedding_count=1,
                vector_count=1,
                embedding_model="test-embedding-model",
                embedding_dimension=384,
                duration_ms=1.0,
            )

        ingestion.ingest.side_effect = ingest
        return ingestion

    suggestion_service = AsyncMock()
    suggestion_service.suggest.return_value = DocumentSuggestions(
        document_id="stub",
        suggestions=[],
        generated=False,
        sampled_chunk_count=0,
        latency_ms=1.0,
    )

    app.dependency_overrides[get_chat_service] = lambda: chat_service
    app.dependency_overrides[get_ingestion_service] = make_ingestion
    app.dependency_overrides[get_suggestion_service] = lambda: suggestion_service
    app.dependency_overrides[get_upload_service] = lambda: UploadService(
        upload_dir=tmp_path / "uploads"
    )
    yield chat_service
    for provider in (
        get_chat_service,
        get_ingestion_service,
        get_suggestion_service,
        get_upload_service,
    ):
        app.dependency_overrides.pop(provider, None)


def start_guest() -> dict:
    """Creates a guest session and returns the response body."""
    response = client.post(GUEST_SESSION_ENDPOINT)
    assert response.status_code == 201
    return response.json()


def guest_headers(session: dict) -> dict:
    """The header a guest attaches to every subsequent request."""
    return {"X-Guest-Id": session["guest_id"]}


# =====================================================================
# SESSION CREATION
# =====================================================================

def test_guest_session_starts_with_a_full_allowance():
    """A new visitor gets a session and is told exactly what it permits."""
    body = start_guest()

    assert body["guest_id"]
    assert body["questions_limit"] == GUEST_QUESTION_LIMIT
    assert body["questions_used"] == 0
    assert body["questions_remaining"] == GUEST_QUESTION_LIMIT
    assert body["uploads_limit"] == GUEST_UPLOAD_LIMIT
    assert ".txt" in body["allowed_extensions"]
    # The point of the tier: the formats needing an account are absent.
    assert ".pdf" not in body["allowed_extensions"]


def test_each_guest_session_is_distinct():
    """Two visitors get separate ids, and therefore separate allowances."""
    assert start_guest()["guest_id"] != start_guest()["guest_id"]


# =====================================================================
# THE QUESTION LIMIT
# =====================================================================

def test_guest_may_ask_up_to_the_limit(mocked_services):
    """The free questions really are free, and the count is reported back."""
    session = start_guest()

    for asked in range(1, GUEST_QUESTION_LIMIT + 1):
        response = client.post(
            CHAT_ENDPOINT,
            json={"question": "What is this about?"},
            headers=guest_headers(session),
        )
        assert response.status_code == 200
        assert response.json()["answer"] == "A grounded answer."
        assert response.headers["X-Guest-Questions-Remaining"] == str(
            GUEST_QUESTION_LIMIT - asked
        )


def test_guest_is_refused_after_the_limit(mocked_services):
    """The question after the last free one is refused with an upgrade prompt."""
    session = start_guest()

    for _ in range(GUEST_QUESTION_LIMIT):
        client.post(
            CHAT_ENDPOINT,
            json={"question": "Anything?"},
            headers=guest_headers(session),
        )

    response = client.post(
        CHAT_ENDPOINT,
        json={"question": "One more?"},
        headers=guest_headers(session),
    )

    assert response.status_code == 403
    body = response.json()
    assert body["code"] == "guest_limit_reached"
    assert "account" in body["message"].lower()


def test_exhausted_guest_costs_nothing_to_refuse(mocked_services):
    """A refused question never reaches the model.

    The limit is checked before retrieval, so an out-of-allowance guest cannot
    be used to run up inference cost.
    """
    session = start_guest()

    for _ in range(GUEST_QUESTION_LIMIT):
        client.post(
            CHAT_ENDPOINT, json={"question": "Q"}, headers=guest_headers(session)
        )

    calls_before = mocked_services.chat.await_count
    client.post(
        CHAT_ENDPOINT, json={"question": "Q"}, headers=guest_headers(session)
    )

    assert mocked_services.chat.await_count == calls_before


def test_a_failed_answer_does_not_spend_the_allowance(mocked_services):
    """A provider failure is not charged to the guest.

    Losing a free question to an outage that was not the visitor's fault is the
    kind of detail that decides whether they bother registering.
    """
    session = start_guest()
    mocked_services.chat.side_effect = RuntimeError("provider exploded")

    with pytest.raises(RuntimeError):
        client.post(
            CHAT_ENDPOINT, json={"question": "Q"}, headers=guest_headers(session)
        )

    mocked_services.chat.side_effect = None
    response = client.post(
        CHAT_ENDPOINT, json={"question": "Q"}, headers=guest_headers(session)
    )

    assert response.status_code == 200
    assert response.headers["X-Guest-Questions-Remaining"] == str(
        GUEST_QUESTION_LIMIT - 1
    )


def test_limit_survives_the_client_discarding_its_state(mocked_services):
    """The count lives on the server, which is the whole point of the design.

    A visitor who clears browser storage loses the handle to their session but
    cannot rewind its counter: presenting the same id again shows the allowance
    already spent.
    """
    session = start_guest()

    for _ in range(GUEST_QUESTION_LIMIT):
        client.post(
            CHAT_ENDPOINT, json={"question": "Q"}, headers=guest_headers(session)
        )

    # A "fresh" client, as after a reload, still holding the same guest id.
    reloaded = TestClient(app)
    response = reloaded.post(
        CHAT_ENDPOINT, json={"question": "Q"}, headers=guest_headers(session)
    )

    assert response.status_code == 403
    assert response.json()["code"] == "guest_limit_reached"


# =====================================================================
# MISSING AND INVALID SESSIONS
# =====================================================================

def test_anonymous_request_without_a_guest_id_is_refused(mocked_services):
    """No token and no guest id is not a usable caller."""
    response = client.post(CHAT_ENDPOINT, json={"question": "Q"})

    assert response.status_code == 403
    assert response.json()["code"] == "guest_session_required"


def test_unknown_guest_id_is_refused(mocked_services):
    """An id the server never issued grants nothing.

    This is what stops the limit being bypassed by inventing a new id per
    request.
    """
    response = client.post(
        CHAT_ENDPOINT,
        json={"question": "Q"},
        headers={"X-Guest-Id": "not-a-real-session"},
    )

    assert response.status_code == 403
    assert response.json()["code"] == "guest_session_required"


# =====================================================================
# THE FILE TYPE LIMIT
# =====================================================================

def test_guest_may_upload_plain_text(mocked_services):
    """A .txt upload is what the free tier is for."""
    session = start_guest()

    response = client.post(
        UPLOAD_ENDPOINT,
        files={"file": ("notes.txt", io.BytesIO(b"Some plain text."), "text/plain")},
        headers=guest_headers(session),
    )

    assert response.status_code == 201
    assert response.json()["success"] is True
    assert response.headers["X-Guest-Uploads-Remaining"] == str(GUEST_UPLOAD_LIMIT - 1)


def test_guest_pdf_upload_is_refused_with_an_upgrade_prompt(mocked_services):
    """A PDF is refused for lack of an account, not for lack of support.

    The distinction matters in the copy the user sees: 415 would say PDFs are
    unsupported, which is false and would send them away for good.
    """
    session = start_guest()

    response = client.post(
        UPLOAD_ENDPOINT,
        files={"file": ("report.pdf", io.BytesIO(MINIMAL_PDF), "application/pdf")},
        headers=guest_headers(session),
    )

    assert response.status_code == 403
    body = response.json()
    assert body["code"] == "guest_file_type_not_allowed"
    assert "account" in body["message"].lower()


@pytest.mark.parametrize("filename", ["sheet.xlsx", "deck.pptx", "doc.docx", "data.csv"])
def test_guest_is_refused_every_non_text_format(mocked_services, filename):
    """Everything beyond plain text requires registering."""
    session = start_guest()

    response = client.post(
        UPLOAD_ENDPOINT,
        files={"file": (filename, io.BytesIO(b"payload"), "application/octet-stream")},
        headers=guest_headers(session),
    )

    assert response.status_code == 403
    assert response.json()["code"] == "guest_file_type_not_allowed"


def test_guest_upload_limit_is_enforced(mocked_services):
    """A second text file exceeds the tier even though its type is allowed."""
    session = start_guest()

    for _ in range(GUEST_UPLOAD_LIMIT):
        client.post(
            UPLOAD_ENDPOINT,
            files={"file": ("first.txt", io.BytesIO(b"text"), "text/plain")},
            headers=guest_headers(session),
        )

    response = client.post(
        UPLOAD_ENDPOINT,
        files={"file": ("second.txt", io.BytesIO(b"more text"), "text/plain")},
        headers=guest_headers(session),
    )

    assert response.status_code == 403
    assert response.json()["code"] == "guest_limit_reached"


# =====================================================================
# ISOLATION BETWEEN GUESTS
# =====================================================================

def test_guests_do_not_share_an_allowance(mocked_services):
    """One visitor spending their questions does not affect another."""
    spent = start_guest()
    fresh = start_guest()

    for _ in range(GUEST_QUESTION_LIMIT):
        client.post(
            CHAT_ENDPOINT, json={"question": "Q"}, headers=guest_headers(spent)
        )

    response = client.post(
        CHAT_ENDPOINT, json={"question": "Q"}, headers=guest_headers(fresh)
    )

    assert response.status_code == 200


def test_guest_sees_only_their_own_documents(mocked_services):
    """The catalog is shared on disk; a guest's view of it is not.

    Without the per-session filter an anonymous visitor would be handed the
    filenames of every document anyone had ever uploaded.
    """
    uploader = start_guest()
    onlooker = start_guest()

    client.post(
        UPLOAD_ENDPOINT,
        files={"file": ("private.txt", io.BytesIO(b"secrets"), "text/plain")},
        headers=guest_headers(uploader),
    )

    own = client.get(DOCUMENTS_ENDPOINT, headers=guest_headers(uploader))
    other = client.get(DOCUMENTS_ENDPOINT, headers=guest_headers(onlooker))

    assert own.status_code == 200
    assert len(own.json()) == 1
    assert own.json()[0]["filename"] == "private.txt"

    assert other.status_code == 200
    assert other.json() == []


def test_guest_cannot_get_suggestions_for_another_document(mocked_services):
    """A document outside the session is reported as absent, not as forbidden."""
    onlooker = start_guest()

    response = client.get(
        f"{DOCUMENTS_ENDPOINT}/{uuid.uuid4()}/suggestions",
        headers=guest_headers(onlooker),
    )

    assert response.status_code == 404
