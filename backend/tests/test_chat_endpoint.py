import pytest
from unittest.mock import AsyncMock, MagicMock
from fastapi.testclient import TestClient

from tests.conftest import catalog_entry
from app.main import app
from app.api.dependencies import get_chat_service, get_document_catalog_service
from app.rag.chat_service import ChatResponse, ChatSource
from app.utils.exceptions import (
    EmptyChatQuestionError,
    ChatRetrievalError,
    ChatPromptBuildError,
    ChatAuthenticationError,
    ChatRateLimitError,
    ChatTransientError,
    ChatInvalidResponseError,
    ChatProviderError,
)

client = TestClient(app)


@pytest.fixture
def mock_chat_service():
    """Fixture to mock ChatService and override FastAPI dependency.

    The catalog is overridden alongside it because chat now authorizes the
    requested document before calling the service: these tests name
    ``doc-123``, so the catalog reports it as belonging to the suite's
    signed-in user. Without that the route would 404 and the service under
    test would never be reached.
    """
    service = AsyncMock()
    catalog = MagicMock()
    catalog.read.return_value = catalog_entry("doc-123")
    catalog.list_all.return_value = [catalog_entry("doc-123")]
    app.dependency_overrides[get_chat_service] = lambda: service
    app.dependency_overrides[get_document_catalog_service] = lambda: catalog
    yield service
    app.dependency_overrides.clear()


# =====================================================================
# 1. SUCCESS PATH & SCHEMA VERIFICATION
# =====================================================================

def test_successful_chat_endpoint(mock_chat_service):
    """Verify that a valid chat request returns HTTP 200 with the correct schema."""
    # Define a mock ChatResponse
    mock_response = ChatResponse(
        answer="This is a grounded answer from the doc.",
        sources=[
            ChatSource(
                chunk_id="c-1",
                document_id="doc-123",
                page=2,
                source="manual.pdf",
                score=0.88
            )
        ],
        document_id="doc-123",
        retrieved_count=3,
        used_context_count=1,
        model="gpt-4o-mini",
        latency_ms=120.5,
        prompt_tokens=100,
        completion_tokens=50,
        total_tokens=150
    )
    mock_chat_service.chat.return_value = mock_response

    payload = {
        "question": "What is the policy on annual leave?",
        "document_id": "doc-123",
        "top_k": 5,
        "min_score": 0.7,
        "filters": {"category": "HR"},
        "max_context_characters": 8000
    }

    response = client.post("/api/v1/chat", json=payload)
    
    assert response.status_code == 200
    data = response.json()
    
    # Assert JSON structure matches response model
    assert data["answer"] == "This is a grounded answer from the doc."
    assert data["document_id"] == "doc-123"
    assert len(data["sources"]) == 1
    assert data["sources"][0]["chunk_id"] == "c-1"
    assert data["sources"][0]["page"] == 2
    assert data["sources"][0]["source"] == "manual.pdf"
    assert data["sources"][0]["score"] == 0.88
    assert data["retrieved_count"] == 3
    assert data["used_context_count"] == 1
    assert data["model"] == "gpt-4o-mini"
    assert data["latency_ms"] == 120.5
    assert data["prompt_tokens"] == 100
    assert data["completion_tokens"] == 50
    assert data["total_tokens"] == 150

    # Verify parameters were passed correctly to ChatService
    mock_chat_service.chat.assert_called_once()
    called_request = mock_chat_service.chat.call_args[0][0]
    assert called_request.question == "What is the policy on annual leave?"
    assert called_request.document_id == "doc-123"
    assert called_request.top_k == 5
    assert called_request.min_score == 0.7
    assert called_request.filters == {"category": "HR"}
    assert called_request.max_context_characters == 8000


# =====================================================================
# 2. VALIDATION ERRORS (HTTP 422 AND HTTP 400)
# =====================================================================

def test_empty_question_endpoint(mock_chat_service):
    """Verify empty question yields HTTP 400."""
    payload = {"question": ""}
    response = client.post("/api/v1/chat", json=payload)
    
    assert response.status_code == 400
    data = response.json()
    assert data["success"] is False
    assert "must not be empty" in data["message"]
    mock_chat_service.chat.assert_not_called()


def test_whitespace_question_endpoint(mock_chat_service):
    """Verify whitespace-only question yields HTTP 400."""
    payload = {"question": "   \n   "}
    response = client.post("/api/v1/chat", json=payload)
    
    assert response.status_code == 400
    data = response.json()
    assert data["success"] is False
    assert "must not be empty" in data["message"]
    mock_chat_service.chat.assert_not_called()


def test_invalid_top_k_under(mock_chat_service):
    """Verify top_k < 1 yields HTTP 422 validation error."""
    payload = {"question": "Test", "top_k": 0}
    response = client.post("/api/v1/chat", json=payload)
    
    assert response.status_code == 422
    mock_chat_service.chat.assert_not_called()


def test_invalid_top_k_over(mock_chat_service):
    """Verify top_k > 20 yields HTTP 422 validation error."""
    payload = {"question": "Test", "top_k": 21}
    response = client.post("/api/v1/chat", json=payload)
    
    assert response.status_code == 422
    mock_chat_service.chat.assert_not_called()


def test_invalid_max_context_characters(mock_chat_service):
    """Verify max_context_characters <= 0 yields HTTP 422 validation error."""
    payload = {"question": "Test", "max_context_characters": 0}
    response = client.post("/api/v1/chat", json=payload)
    
    assert response.status_code == 422
    mock_chat_service.chat.assert_not_called()


# =====================================================================
# 3. PROPAGATION AND DOCUMENT FILTERS
# =====================================================================

def test_multi_document_request_propagation(mock_chat_service):
    """Verify that multi-document requests (where document_id is omitted) propagate None correctly."""
    mock_chat_service.chat.return_value = ChatResponse(
        answer="A", sources=[], document_id=None, retrieved_count=0,
        used_context_count=0, model="m", latency_ms=1.0
    )

    payload = {"question": "Search all documents"}
    response = client.post("/api/v1/chat", json=payload)
    
    assert response.status_code == 200
    assert response.json()["document_id"] is None
    
    called_request = mock_chat_service.chat.call_args[0][0]
    assert called_request.document_id is None


# =====================================================================
# 4. EXCEPTION MAPPING TO HTTP STATUS CODES
# =====================================================================

def test_retrieval_failure_mapping(mock_chat_service):
    """Verify ChatRetrievalError maps to HTTP 500 without leaking stack traces."""
    mock_chat_service.chat.side_effect = ChatRetrievalError("Failed vector query details")
    
    payload = {"question": "Test question"}
    response = client.post("/api/v1/chat", json=payload)
    
    assert response.status_code == 500
    data = response.json()
    assert data["success"] is False
    assert data["message"] == "Failed to retrieve relevant document context."
    assert "vector query" not in data["message"]


def test_prompt_build_failure_mapping(mock_chat_service):
    """Verify ChatPromptBuildError maps to HTTP 500."""
    mock_chat_service.chat.side_effect = ChatPromptBuildError("Prompt template failed")
    
    payload = {"question": "Test question"}
    response = client.post("/api/v1/chat", json=payload)
    
    assert response.status_code == 500
    data = response.json()
    assert data["success"] is False
    assert data["message"] == "Failed to construct the document prompt context."


def test_rate_limit_failure_mapping(mock_chat_service):
    """Verify ChatRateLimitError maps to HTTP 429 and includes Retry-After header."""
    mock_chat_service.chat.side_effect = ChatRateLimitError("Too many API requests")
    
    payload = {"question": "Test question"}
    response = client.post("/api/v1/chat", json=payload)
    
    assert response.status_code == 429
    assert response.headers.get("Retry-After") == "60"
    data = response.json()
    assert data["success"] is False
    assert data["message"] == "Rate limit exceeded. Please try again later."


def test_authentication_failure_mapping(mock_chat_service):
    """Verify ChatAuthenticationError maps to HTTP 502 Bad Gateway."""
    mock_chat_service.chat.side_effect = ChatAuthenticationError("Invalid API key")
    
    payload = {"question": "Test question"}
    response = client.post("/api/v1/chat", json=payload)
    
    assert response.status_code == 502
    data = response.json()
    assert data["success"] is False
    assert data["message"] == "AI service authentication failed. Please check backend configuration."


def test_transient_failure_mapping(mock_chat_service):
    """Verify ChatTransientError maps to HTTP 503 Service Unavailable."""
    mock_chat_service.chat.side_effect = ChatTransientError("Request timed out")
    
    payload = {"question": "Test question"}
    response = client.post("/api/v1/chat", json=payload)
    
    assert response.status_code == 503
    data = response.json()
    assert data["success"] is False
    assert data["message"] == "The AI service is temporarily unavailable. Please try again."


def test_invalid_provider_response_mapping(mock_chat_service):
    """Verify ChatInvalidResponseError maps to HTTP 502 Bad Gateway."""
    mock_chat_service.chat.side_effect = ChatInvalidResponseError("Returned None response")
    
    payload = {"question": "Test question"}
    response = client.post("/api/v1/chat", json=payload)
    
    assert response.status_code == 502
    data = response.json()
    assert data["success"] is False
    assert data["message"] == "Failed to generate answer from the chat provider."


def test_general_provider_failure_mapping(mock_chat_service):
    """Verify general ChatProviderError maps to HTTP 502."""
    mock_chat_service.chat.side_effect = ChatProviderError("General vendor failure")
    
    payload = {"question": "Test question"}
    response = client.post("/api/v1/chat", json=payload)
    
    assert response.status_code == 502
    data = response.json()
    assert data["success"] is False
    assert data["message"] == "Failed to generate answer from the chat provider."


# =====================================================================
# 5. ARCHITECTURAL BOUNDARY CHECKS
# =====================================================================

def test_no_direct_sdk_imports():
    """Ensure endpoint implementation doesn't bypass abstractions by importing openai/pinecone."""
    import app.api.v1.endpoints.chat as chat_endpoint
    import inspect
    
    source = inspect.getsource(chat_endpoint)
    
    assert "import openai" not in source
    assert "from openai" not in source
    assert "import pinecone" not in source
    assert "from pinecone" not in source
    assert "PineconeVectorStore" not in source
    assert "OpenAIEmbeddingProvider" not in source


# =====================================================================
# 6. LOCAL PROVIDER (OLLAMA) EXCEPTION MAPPING
# =====================================================================

def test_ollama_unavailable_mapping(mock_chat_service):
    """Verify ChatServerUnavailableError maps to HTTP 503 with an actionable message."""
    from app.utils.exceptions import ChatServerUnavailableError

    mock_chat_service.chat.side_effect = ChatServerUnavailableError(
        "Ollama server is unavailable at http://localhost:11434. "
        "Make sure Ollama is running (`ollama serve`)."
    )

    response = client.post("/api/v1/chat", json={"question": "Test question"})

    assert response.status_code == 503
    data = response.json()
    assert data["success"] is False
    assert "Ollama server is unavailable" in data["message"]
    assert "Make sure Ollama is running" in data["message"]
    # No internal detail leaks beyond the operator-actionable hint.
    assert "Traceback" not in data["message"]


def test_ollama_model_not_installed_mapping(mock_chat_service):
    """Verify ChatModelNotFoundError maps to HTTP 502 naming the missing model."""
    from app.utils.exceptions import ChatModelNotFoundError

    mock_chat_service.chat.side_effect = ChatModelNotFoundError(
        "Ollama model 'llama3.2:3b' is not installed. "
        "Install it with `ollama pull llama3.2:3b`."
    )

    response = client.post("/api/v1/chat", json={"question": "Test question"})

    assert response.status_code == 502
    data = response.json()
    assert data["success"] is False
    assert "llama3.2:3b" in data["message"]
    assert "is not installed" in data["message"]


def test_specific_handlers_win_over_generic_chat_handlers(mock_chat_service):
    """Verify the new subclasses do not fall through to the generic transient/provider handlers."""
    from app.utils.exceptions import ChatServerUnavailableError

    # A plain ChatTransientError still yields the generic message...
    mock_chat_service.chat.side_effect = ChatTransientError("some timeout")
    generic = client.post("/api/v1/chat", json={"question": "Test question"})
    assert generic.json()["message"] == "The AI service is temporarily unavailable. Please try again."

    # ...while its ChatServerUnavailableError subclass gets the specific one.
    mock_chat_service.chat.side_effect = ChatServerUnavailableError("Ollama server is unavailable at X.")
    specific = client.post("/api/v1/chat", json={"question": "Test question"})
    assert specific.status_code == 503
    assert specific.json()["message"] == "Ollama server is unavailable at X."
