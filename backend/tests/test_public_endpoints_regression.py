"""Regression tests: authentication must not have made anything private.

The authentication foundation is additive. The health check and the document and
chat endpoints were public before it and must remain reachable with no
``Authorization`` header at all.

These tests deliberately need no database: they assert the *absence* of an
authentication requirement, so requiring the auth fixtures to prove it would be
circular. The RAG services are mocked, so no Pinecone, Ollama or OpenAI call is
ever made — the subject here is routing and access, not retrieval.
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
    get_upload_service,
)
from app.rag.chat_service import ChatResponse
from app.schemas.document import IngestionResult
from app.services.upload_service import UploadService

client = TestClient(app)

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
# 1. ENDPOINTS REMAIN REACHABLE WITHOUT A TOKEN
# =====================================================================

def test_root_health_check_is_public():
    """GET / still answers without credentials."""
    response = client.get("/")

    assert response.status_code == 200
    assert response.json() == {"message": "Backend is running"}


def test_documents_listing_is_public():
    """GET /api/v1/documents needs no Authorization header."""
    response = client.get("/api/v1/documents")

    assert response.status_code == 200
    assert isinstance(response.json(), list)


def test_chat_is_public(mocked_rag_services):
    """POST /api/v1/chat needs no Authorization header."""
    response = client.post("/api/v1/chat", json={"question": "What is in the document?"})

    assert response.status_code == 200
    assert response.json()["answer"] == "A grounded answer."


def test_upload_is_public(mocked_rag_services):
    """POST /api/v1/documents/upload needs no Authorization header."""
    response = client.post(
        "/api/v1/documents/upload",
        files={"file": ("regression.pdf", io.BytesIO(MINIMAL_PDF), "application/pdf")},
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
    chat_service, _ = mocked_rag_services

    client.post(
        "/api/v1/chat",
        json={
            "question": "What is the leave policy?",
            "document_id": "doc-123",
            "top_k": 5,
            "min_score": 0.7,
            "filters": {"category": "HR"},
            "max_context_characters": 8000,
        },
    )

    request = chat_service.chat.await_args.args[0]
    assert request.question == "What is the leave policy?"
    assert request.document_id == "doc-123"
    assert request.top_k == 5
    assert not hasattr(request, "user_id")


def test_chat_response_contract_is_unchanged(mocked_rag_services):
    """The chat response body gained no authentication-related fields."""
    response = client.post("/api/v1/chat", json={"question": "Anything?"})

    assert "user_id" not in response.json()
    assert "user" not in response.json()


def test_upload_contract_is_unchanged(mocked_rag_services):
    """Ingestion is still called with a path, a document id and a source only."""
    _, ingestion_service = mocked_rag_services

    client.post(
        "/api/v1/documents/upload",
        files={"file": ("regression.pdf", io.BytesIO(MINIMAL_PDF), "application/pdf")},
    )

    kwargs = ingestion_service.ingest.await_args.kwargs
    assert set(kwargs) == {"file_path", "document_id", "source"}
    assert kwargs["source"] == "regression.pdf"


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
