"""Tests for the per-document opening-question suggestion service and endpoint.

The service is exercised against fakes for retrieval and the chat provider, so
no embedding model, vector store or LLM is required.
"""

import pytest
from unittest.mock import AsyncMock, MagicMock
from fastapi.testclient import TestClient

from tests.conftest import catalog_entry
from app.main import app
from app.api.dependencies import (
    get_document_catalog_service,
    get_suggestion_service,
)
from app.rag.chat_provider import ChatGeneration
from app.rag.retrieval_service import RetrievalResult
from app.rag.suggestion_service import (
    SUGGESTION_COUNT,
    DocumentSuggestions,
    SuggestionService,
)
from app.rag.vector_store import SearchResult
from app.utils.exceptions import (
    DocumentCatalogNotFoundError,
    RetrievalVectorStoreError,
    ChatServerUnavailableError,
    SuggestionGenerationError,
    SuggestionRetrievalError,
)


DOCUMENT_ID = "doc-123"

# Comfortably above MIN_SAMPLE_CHARACTERS, so tests exercising the generation
# path are never short-circuited by the too-thin-document guard.
DEFAULT_CHUNK_TEXT = (
    "Employees receive 20 days of annual leave per calendar year. Leave must be "
    "requested at least three working days in advance and approved by a manager. "
    "Standard working hours are 9:00 AM to 6:00 PM, Monday to Friday, with a "
    "one-hour lunch break. Sick leave is capped at 12 days per year and must be "
    "reported to the line manager as soon as possible."
)


def make_result(chunk_id: str, page: int, text: str, score: float = 0.9) -> SearchResult:
    """Builds one SearchResult as the vector store would return it."""
    return SearchResult(
        score=score,
        chunk_id=chunk_id,
        document_id=DOCUMENT_ID,
        page=page,
        text=text,
        metadata={"document_id": DOCUMENT_ID, "page": page},
    )


def make_retrieval_result(results) -> RetrievalResult:
    """Wraps chunks in the RetrievalResult envelope the service consumes."""
    return RetrievalResult(
        question="overview",
        top_k=8,
        results=results,
        result_count=len(results),
        processing_time_ms=5.0,
    )


def build_service(results=None, answer=None, provider=None) -> SuggestionService:
    """Builds a SuggestionService over fake retrieval and provider dependencies."""
    retrieval = AsyncMock()
    retrieval.retrieve.return_value = make_retrieval_result(
        results if results is not None else [make_result("c-1", 1, DEFAULT_CHUNK_TEXT)]
    )

    if provider is None:
        provider = AsyncMock()
        provider.model_name = "llama3.2:3b"
        provider.generate.return_value = ChatGeneration(
            answer=answer if answer is not None else (
                '["How many annual leave days are granted?", '
                '"What are the standard working hours?", '
                '"How is sick leave reported?", '
                '"When must leave be requested?"]'
            ),
            model="llama3.2:3b",
        )

    return SuggestionService(retrieval_service=retrieval, chat_provider=provider)


# =====================================================================
# 1. SUCCESS PATH
# =====================================================================

@pytest.mark.anyio
async def test_suggestions_are_generated_from_document_content():
    """A well-formed JSON reply yields the questions verbatim."""
    service = build_service()

    result = await service.suggest(DOCUMENT_ID)

    assert result.generated is True
    assert result.document_id == DOCUMENT_ID
    assert len(result.suggestions) == SUGGESTION_COUNT
    assert result.suggestions[0] == "How many annual leave days are granted?"
    assert result.model == "llama3.2:3b"
    assert result.sampled_chunk_count == 1


@pytest.mark.anyio
async def test_retrieval_is_filtered_to_the_requested_document():
    """Sampling must never draw chunks from another document."""
    service = build_service()

    await service.suggest(DOCUMENT_ID)

    request = service.retrieval_service.retrieve.call_args.args[0]
    assert request.document_id == DOCUMENT_ID
    assert request.question.strip()


@pytest.mark.anyio
async def test_excerpts_are_sent_to_the_provider():
    """The document's own text must reach the prompt, or nothing grounds the questions."""
    service = build_service(
        results=[make_result("c-1", 1, "Reimbursement claims are filed within 30 days. " + DEFAULT_CHUNK_TEXT)]
    )

    await service.suggest(DOCUMENT_ID)

    user_prompt = service.chat_provider.generate.call_args.kwargs["user_prompt"]
    assert "Reimbursement claims are filed within 30 days." in user_prompt


@pytest.mark.anyio
async def test_excerpts_are_ordered_by_page_not_relevance():
    """The sample reads front-to-back so it presents as one document."""
    service = build_service(
        results=[
            make_result("c-9", 7, "Closing remarks. " + DEFAULT_CHUNK_TEXT, score=0.99),
            make_result("c-1", 1, "Opening statement. " + DEFAULT_CHUNK_TEXT, score=0.40),
        ]
    )

    await service.suggest(DOCUMENT_ID)

    user_prompt = service.chat_provider.generate.call_args.kwargs["user_prompt"]
    assert user_prompt.index("Opening statement.") < user_prompt.index("Closing remarks.")


# =====================================================================
# 2. PARSING THE MODEL'S REPLY
# =====================================================================

@pytest.mark.anyio
async def test_fenced_json_reply_is_parsed():
    """A small model often wraps JSON in a code fence; that must not lose the output."""
    service = build_service(
        answer='```json\n["What is the refund window?", "Who approves refunds?"]\n```'
    )

    result = await service.suggest(DOCUMENT_ID)

    assert result.suggestions == ["What is the refund window?", "Who approves refunds?"]


@pytest.mark.anyio
async def test_prose_wrapped_json_reply_is_parsed():
    """Leading prose around the array is stripped rather than failing the parse."""
    service = build_service(
        answer='Here are some questions:\n["What is the refund window?"]\nHope that helps!'
    )

    result = await service.suggest(DOCUMENT_ID)

    assert result.suggestions == ["What is the refund window?"]


@pytest.mark.anyio
async def test_numbered_plain_text_reply_is_parsed():
    """When the model ignores the JSON instruction, one question per line still works."""
    service = build_service(
        answer=(
            "1. What is the refund window?\n"
            "2. Who approves a refund request?\n"
            "- How long does a refund take?\n"
        )
    )

    result = await service.suggest(DOCUMENT_ID)

    assert result.suggestions == [
        "What is the refund window?",
        "Who approves a refund request?",
        "How long does a refund take?",
    ]


@pytest.mark.anyio
async def test_non_questions_and_out_of_range_entries_are_dropped():
    """Fragments, statements and over-long lines must never reach the welcome screen."""
    service = build_service(
        answer=(
            '["This is a statement, not a question.", '
            '"Why?", '
            f'"{"What is " + "very " * 40}long?", '
            '"What is the refund window?"]'
        )
    )

    result = await service.suggest(DOCUMENT_ID)

    assert result.suggestions == ["What is the refund window?"]


@pytest.mark.anyio
async def test_questions_about_markup_are_dropped():
    """Extractor artefacts are not document content, so questions about them go.

    A small model shown "# Sheet: Sales" or the excerpt fence will sometimes ask
    what those markers mean — answerable from the excerpt, useless to the reader.
    """
    service = build_service(
        answer=(
            '["What does \'---\' indicate in this document?", '
            '"What information is listed under \'Sheet:\'?", '
            '"What is the sheet name?", '
            '"What is the total for the North region?"]'
        )
    )

    result = await service.suggest(DOCUMENT_ID)

    assert result.suggestions == ["What is the total for the North region?"]


@pytest.mark.anyio
async def test_duplicate_questions_are_collapsed():
    """The same question twice fills the grid without adding anything."""
    service = build_service(
        answer=(
            '["What is the refund window?", "what is the refund window?", '
            '"Who approves refunds?"]'
        )
    )

    result = await service.suggest(DOCUMENT_ID)

    assert result.suggestions == ["What is the refund window?", "Who approves refunds?"]


@pytest.mark.anyio
async def test_more_questions_than_requested_are_truncated():
    """The grid takes a fixed number; extras are discarded."""
    service = build_service(
        answer="[" + ", ".join(f'"What is item {i} about?"' for i in range(10)) + "]"
    )

    result = await service.suggest(DOCUMENT_ID)

    assert len(result.suggestions) == SUGGESTION_COUNT


@pytest.mark.anyio
async def test_unusable_reply_raises_rather_than_inventing_questions():
    """No usable question is an error, never a silently fabricated fallback."""
    service = build_service(answer="I am unable to help with that request.")

    with pytest.raises(SuggestionGenerationError):
        await service.suggest(DOCUMENT_ID)


# =====================================================================
# 3. FAILURE AND EMPTY-DOCUMENT PATHS
# =====================================================================

@pytest.mark.anyio
async def test_document_without_usable_text_returns_empty_not_generated():
    """An unreadable document yields no questions and never calls the model."""
    service = build_service(results=[make_result("c-1", 1, "   ")])

    result = await service.suggest(DOCUMENT_ID)

    assert result.generated is False
    assert result.suggestions == []
    assert result.sampled_chunk_count == 0
    service.chat_provider.generate.assert_not_called()


@pytest.mark.anyio
async def test_document_with_too_little_text_returns_empty_not_generated():
    """A near-empty document cannot support four distinct questions.

    Asked anyway, a small model pads the gap with near-duplicates or questions
    about the file's structure, so the model is never called for one this thin.
    """
    service = build_service(results=[make_result("c-1", 1, "Region Total North 100")])

    result = await service.suggest(DOCUMENT_ID)

    assert result.generated is False
    assert result.suggestions == []
    service.chat_provider.generate.assert_not_called()


@pytest.mark.anyio
async def test_document_with_no_chunks_returns_empty_not_generated():
    """A document with nothing indexed behaves the same as one with blank text."""
    service = build_service(results=[])

    result = await service.suggest(DOCUMENT_ID)

    assert result.generated is False
    assert result.suggestions == []
    service.chat_provider.generate.assert_not_called()


@pytest.mark.anyio
async def test_retrieval_failure_is_wrapped_as_suggestion_retrieval_error():
    """A vector store failure surfaces as a suggestion-domain error."""
    service = build_service()
    service.retrieval_service.retrieve.side_effect = RetrievalVectorStoreError("index down")

    with pytest.raises(SuggestionRetrievalError):
        await service.suggest(DOCUMENT_ID)


@pytest.mark.anyio
async def test_provider_failure_is_wrapped_as_suggestion_generation_error():
    """An unreachable LLM must not surface as a chat error on this route."""
    provider = AsyncMock()
    provider.model_name = "llama3.2:3b"
    provider.generate.side_effect = ChatServerUnavailableError("ollama down")
    service = build_service(provider=provider)

    with pytest.raises(SuggestionGenerationError):
        await service.suggest(DOCUMENT_ID)


# =====================================================================
# 4. CACHING
# =====================================================================

@pytest.mark.anyio
async def test_results_are_cached_per_document():
    """A document's content is immutable per id, so it is generated once."""
    service = build_service()

    first = await service.suggest(DOCUMENT_ID)
    second = await service.suggest(DOCUMENT_ID)

    assert first.suggestions == second.suggestions
    assert service.chat_provider.generate.await_count == 1


@pytest.mark.anyio
async def test_failures_are_not_cached():
    """A transient failure must not permanently deny a document its suggestions."""
    provider = AsyncMock()
    provider.model_name = "llama3.2:3b"
    provider.generate.side_effect = [
        ChatServerUnavailableError("ollama down"),
        ChatGeneration(answer='["What is the refund window?"]', model="llama3.2:3b"),
    ]
    service = build_service(provider=provider)

    with pytest.raises(SuggestionGenerationError):
        await service.suggest(DOCUMENT_ID)

    result = await service.suggest(DOCUMENT_ID)
    assert result.suggestions == ["What is the refund window?"]


# =====================================================================
# 5. ENDPOINT
# =====================================================================

client = TestClient(app)


@pytest.fixture
def mock_services():
    """Overrides the catalog and suggestion providers for endpoint tests."""
    catalog = MagicMock()
    # Documents are owned, and the endpoint checks that before it will spend an
    # LLM call. A bare MagicMock would carry a MagicMock owner_id that matches
    # nobody, so the read returns an entry belonging to the suite's signed-in
    # user. Tests that want a *missing* document still set read.side_effect.
    catalog.read.return_value = catalog_entry(DOCUMENT_ID)
    suggestions = AsyncMock()
    app.dependency_overrides[get_document_catalog_service] = lambda: catalog
    app.dependency_overrides[get_suggestion_service] = lambda: suggestions
    yield catalog, suggestions
    app.dependency_overrides.clear()


def test_endpoint_returns_suggestions(mock_services):
    """The happy path returns 200 with the generated questions."""
    catalog, suggestions = mock_services
    suggestions.suggest.return_value = DocumentSuggestions(
        document_id=DOCUMENT_ID,
        suggestions=["What is the refund window?"],
        generated=True,
        model="llama3.2:3b",
        sampled_chunk_count=4,
        latency_ms=900.0,
    )

    response = client.get(f"/api/v1/documents/{DOCUMENT_ID}/suggestions")

    assert response.status_code == 200
    body = response.json()
    assert body["suggestions"] == ["What is the refund window?"]
    assert body["generated"] is True
    assert body["document_id"] == DOCUMENT_ID


def test_endpoint_returns_404_for_unknown_document(mock_services):
    """An id with no catalog entry is a 404, and costs no LLM call."""
    catalog, suggestions = mock_services
    catalog.read.side_effect = DocumentCatalogNotFoundError("no entry")

    response = client.get("/api/v1/documents/missing-doc/suggestions")

    assert response.status_code == 404
    assert response.json()["success"] is False
    suggestions.suggest.assert_not_called()


def test_endpoint_returns_502_when_generation_fails(mock_services):
    """A provider failure is reported as a bad gateway, not a 500."""
    catalog, suggestions = mock_services
    suggestions.suggest.side_effect = SuggestionGenerationError("model unusable")

    response = client.get(f"/api/v1/documents/{DOCUMENT_ID}/suggestions")

    assert response.status_code == 502
    assert response.json()["success"] is False


def test_endpoint_reports_empty_document_without_failing(mock_services):
    """A document with no usable text returns 200 and an empty list."""
    catalog, suggestions = mock_services
    suggestions.suggest.return_value = DocumentSuggestions(
        document_id=DOCUMENT_ID,
        suggestions=[],
        generated=False,
        model=None,
        sampled_chunk_count=0,
        latency_ms=12.0,
    )

    response = client.get(f"/api/v1/documents/{DOCUMENT_ID}/suggestions")

    assert response.status_code == 200
    assert response.json()["suggestions"] == []
    assert response.json()["generated"] is False
