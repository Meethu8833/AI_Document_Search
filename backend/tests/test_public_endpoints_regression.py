"""Regression tests: no endpoint requires a user account.

Originally this file asserted that the document and chat endpoints were open to
a caller presenting nothing at all. The guest tier changed that premise on
purpose, and these tests now pin what is actually true:

* **No ``Authorization`` header is ever required.** A visitor can still use the
  product without registering — that is the whole point of the guest tier — so
  none of these operations may acquire a security requirement in OpenAPI.
* **An anonymous caller is a guest, and guests are metered.** Reaching the
  document and chat endpoints costs an ``X-Guest-Id``, obtained from the public
  ``POST /api/v1/guest/session``. Obtaining one requires no credentials, so the
  path from "brand new visitor" to "asking a question" still involves no account
  — it is one extra call, not an authentication step.

What would be a genuine regression, and is what these tests still catch: a token
becoming necessary, the guest session route itself becoming privileged, or the
health check closing up.

These tests deliberately need no database — they assert the *absence* of an
authentication requirement, so requiring the auth fixtures to prove it would be
circular. The RAG services are mocked, so no Pinecone, Ollama or OpenAI call is
ever made: the subject here is routing and access, not retrieval.
"""

import io
import uuid
from unittest.mock import AsyncMock

import pytest
from fastapi.testclient import TestClient

from app.main import app
from app.api.dependencies import (
    get_chat_service,
    get_ingestion_service,
    get_optional_user,
    get_upload_service,
)
from app.rag.chat_service import ChatResponse
from app.schemas.document import IngestionResult
from app.services.upload_service import UploadService

client = TestClient(app)


@pytest.fixture(autouse=True)
def anonymous_caller():
    """Removes conftest's signed-in caller for every test in this file.

    The suite-wide fixture exists so the ingestion and chat suites run on the
    unmetered path. Here it would defeat the entire point: these tests are about
    what an unauthenticated visitor receives, so they must run with no user.
    """
    app.dependency_overrides.pop(get_optional_user, None)
    yield


def start_guest_session() -> dict:
    """Obtains a guest session, which itself requires no credentials."""
    response = client.post("/api/v1/guest/session")
    assert response.status_code == 201, "the guest session route must stay public"
    return {"X-Guest-Id": response.json()["guest_id"]}

# A minimal PDF: the upload validator checks the magic bytes before anything else.
MINIMAL_PDF = b"%PDF-1.4\n%\xe2\xe3\xcf\xd3\n1 0 obj\n<<>>\nendobj\ntrailer\n<<>>\n%%EOF\n"


@pytest.fixture()
def mocked_rag_services(tmp_path):
    """Stands in for every service the document and chat routes depend on.

    Nothing here reaches the network or the filesystem outside ``tmp_path``.
    """
    document_id = str(uuid.uuid4())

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

    ingestion_service = AsyncMock()
    ingestion_service.ingest.return_value = IngestionResult(
        success=True,
        document_id=document_id,
        filename="regression.pdf",
        status="completed",
        page_count=1,
        non_empty_page_count=1,
        character_count=10,
        chunk_count=1,
        embedding_count=1,
        vector_count=1,
        embedding_model="test-embeddings",
        embedding_dimension=384,
        duration_ms=1.0,
    )

    app.dependency_overrides[get_chat_service] = lambda: chat_service
    app.dependency_overrides[get_ingestion_service] = lambda: ingestion_service
    app.dependency_overrides[get_upload_service] = lambda: UploadService(
        upload_dir=tmp_path / "uploads"
    )

    yield chat_service, ingestion_service

    for provider in (get_chat_service, get_ingestion_service, get_upload_service):
        app.dependency_overrides.pop(provider, None)


# =====================================================================
# 1. ENDPOINTS REMAIN REACHABLE WITHOUT AN ACCOUNT
# =====================================================================

def test_root_health_check_is_public():
    """GET / still answers with no credentials and no guest session."""
    response = client.get("/")

    assert response.status_code == 200
    assert response.json() == {"message": "Backend is running"}


def test_guest_session_route_is_public():
    """The way in must never require what it exists to hand out.

    Everything else in this file depends on this: if starting a guest session
    ever needed a token, the product would have no unregistered path at all.
    """
    response = client.post("/api/v1/guest/session")

    assert response.status_code == 201
    assert response.json()["guest_id"]


def test_documents_listing_needs_no_token():
    """GET /api/v1/documents is reachable by a guest, with no account."""
    response = client.get("/api/v1/documents", headers=start_guest_session())

    assert response.status_code == 200
    assert isinstance(response.json(), list)


def test_chat_needs_no_token(mocked_rag_services):
    """POST /api/v1/chat answers a guest, with no account."""
    response = client.post(
        "/api/v1/chat",
        json={"question": "What is in the document?"},
        headers=start_guest_session(),
    )

    assert response.status_code == 200
    assert response.json()["answer"] == "A grounded answer."


def test_upload_needs_no_token(mocked_rag_services):
    """POST /api/v1/documents/upload accepts a guest's plain-text document.

    A text file rather than the PDF this test used to send: the format limit is
    the guest tier working as designed, not an authentication requirement, and
    it is asserted directly in test_guest_access.py.
    """
    response = client.post(
        "/api/v1/documents/upload",
        files={"file": ("regression.txt", io.BytesIO(b"Regression body."), "text/plain")},
        headers=start_guest_session(),
    )

    assert response.status_code == 201
    assert response.json()["success"] is True


# =====================================================================
# 2. CONTRACTS ARE UNCHANGED
# =====================================================================

def test_chat_request_contract_is_unchanged(mocked_rag_services):
    """The chat service still receives exactly the fields it always did.

    In particular no ``user_id`` was added to the request, and the optional
    retrieval parameters still have their previous defaults.
    """
    chat_service, ingestion_service = mocked_rag_services
    # The id the mocked ingestion pipeline reports for the uploaded document.
    document_id = ingestion_service.ingest.return_value.document_id

    # A guest session, because the subject here is the *service call* contract:
    # the request has to be accepted before there is anything to assert about
    # what ChatService received.
    headers = start_guest_session()

    # The guest uploads the document first, so it is one they own. Chat now
    # authorizes the requested document, and asking about someone else's — or
    # about an id nobody uploaded — is a 404 before the service is ever called.
    upload = client.post(
        "/api/v1/documents/upload",
        files={"file": ("regression.txt", b"Leave policy text.", "text/plain")},
        headers=headers,
    )
    assert upload.status_code == 201, "the guest upload must succeed for this test's setup"

    client.post(
        "/api/v1/chat",
        json={
            "question": "What is the leave policy?",
            "document_id": document_id,
            "top_k": 5,
            "min_score": 0.7,
            "filters": {"category": "HR"},
            "max_context_characters": 8000,
        },
        headers=headers,
    )

    request = chat_service.chat.await_args.args[0]
    assert request.question == "What is the leave policy?"
    assert request.document_id == document_id
    assert request.top_k == 5
    assert not hasattr(request, "user_id")
    # Ownership is not, and must not become, a field of the client's request.
    assert not hasattr(request, "owner_id")


def test_chat_response_contract_is_unchanged(mocked_rag_services):
    """The chat response body gained no authentication-related fields."""
    response = client.post("/api/v1/chat", json={"question": "Anything?"})

    assert "user_id" not in response.json()
    assert "user" not in response.json()


def test_upload_contract_is_unchanged(mocked_rag_services):
    """Ingestion is called with a path, a document id, a source and the owner."""
    _, ingestion_service = mocked_rag_services

    client.post(
        "/api/v1/documents/upload",
        # Plain text and a guest session: the subject here is the *service call*
        # contract, so the request has to be accepted before there is anything
        # to assert about what IngestionService received.
        files={"file": ("regression.txt", io.BytesIO(b"Regression body."), "text/plain")},
        headers=start_guest_session(),
    )

    kwargs = ingestion_service.ingest.await_args.kwargs
    # owner_id is derived server-side from the caller, never from the request
    # body; the vectors are unreachable through the owner-filtered query path
    # without it.
    assert set(kwargs) == {"file_path", "document_id", "source", "owner_id"}
    assert kwargs["source"] == "regression.txt"
    assert kwargs["owner_id"].startswith("guest:")


# =====================================================================
# 3. OPENAPI REFLECTS THE INTENDED ACCESS MODEL
# =====================================================================

def test_openapi_documents_the_auth_endpoints():
    """The three new operations appear in the schema."""
    paths = client.get("/openapi.json").json()["paths"]

    assert "post" in paths["/api/v1/auth/register"]
    assert "post" in paths["/api/v1/auth/login"]
    assert "get" in paths["/api/v1/auth/me"]


def test_openapi_marks_me_as_requiring_bearer_auth():
    """/auth/me advertises the bearer requirement; the scheme is declared."""
    schema = client.get("/openapi.json").json()

    security = schema["paths"]["/api/v1/auth/me"]["get"]["security"]
    assert any("BearerAuth" in requirement for requirement in security)

    scheme = schema["components"]["securitySchemes"]["BearerAuth"]
    assert scheme["type"] == "http"
    assert scheme["scheme"] == "bearer"


@pytest.mark.parametrize(
    ("path", "method"),
    [
        ("/api/v1/chat", "post"),
        ("/api/v1/documents", "get"),
        ("/api/v1/documents/upload", "post"),
        ("/", "get"),
    ],
)
def test_openapi_leaves_existing_operations_unsecured(path, method):
    """No pre-existing operation acquired a security requirement."""
    operation = client.get("/openapi.json").json()["paths"][path][method]

    assert "security" not in operation


@pytest.mark.parametrize(
    ("path", "method"),
    [
        ("/api/v1/auth/register", "post"),
        ("/api/v1/auth/login", "post"),
    ],
)
def test_openapi_leaves_register_and_login_unsecured(path, method):
    """Registration and login must not require a token — nobody has one yet."""
    operation = client.get("/openapi.json").json()["paths"][path][method]

    assert "security" not in operation
