import sys
import pytest
from unittest.mock import AsyncMock, MagicMock

from app.rag.chat_service import ChatService, ChatRequest, ChatResponse, ChatSource
from app.rag.chat_provider import ChatProvider, ChatGeneration
from app.rag.retrieval_service import RetrievalService, RetrievalResult, RetrievalRequest
from app.rag.vector_store import SearchResult
from app.rag.prompt_builder import PromptBuilder, PromptResult, PromptSource, PromptRequest
from app.utils.exceptions import (
    ChatServiceError,
    EmptyChatQuestionError,
    ChatRetrievalError,
    ChatPromptBuildError,
    ChatProviderError,
    RetrievalError,
    PromptBuilderError,
    PromptContextError,
)


@pytest.fixture
def mock_retrieval_service():
    service = MagicMock(spec=RetrievalService)
    service.retrieve = AsyncMock()
    return service


@pytest.fixture
def mock_prompt_builder():
    builder = MagicMock(spec=PromptBuilder)
    builder.build_prompt = MagicMock()
    return builder


@pytest.fixture
def mock_chat_provider():
    provider = MagicMock(spec=ChatProvider)
    provider.generate = AsyncMock()
    provider.model_name = "gpt-4o-mini"
    return provider


@pytest.fixture
def chat_service(mock_retrieval_service, mock_prompt_builder, mock_chat_provider):
    return ChatService(
        retrieval_service=mock_retrieval_service,
        prompt_builder=mock_prompt_builder,
        chat_provider=mock_chat_provider
    )


# =====================================================================
# 1. SUCCESSFUL RAG CHAT & ORCHESTRATION PIPELINE
# =====================================================================

@pytest.mark.anyio
async def test_successful_rag_chat(
    chat_service, mock_retrieval_service, mock_prompt_builder, mock_chat_provider
):
    """Verify the success path where retrieval, prompt builder, and provider execute correctly."""
    question = "How does RAG work?"
    doc_id = "doc-123"
    
    # 1. Mock RetrievalService outcome
    search_results = [
        SearchResult(
            score=0.95,
            chunk_id="chunk-1",
            document_id=doc_id,
            page=1,
            text="Retrieval-Augmented Generation retrieves context and passes it to the LLM.",
            metadata={"source": "rag_info.pdf"}
        )
    ]
    mock_retrieval_service.retrieve.return_value = RetrievalResult(
        question=question,
        top_k=5,
        results=search_results,
        result_count=1,
        processing_time_ms=12.5
    )

    # 2. Mock PromptBuilder outcome
    sources = [
        PromptSource(
            chunk_id="chunk-1",
            document_id=doc_id,
            page=1,
            source="rag_info.pdf",
            score=0.95
        )
    ]
    mock_prompt_builder.build_prompt.return_value = PromptResult(
        question=question,
        system_prompt="You are a helpful grounding assistant.",
        context="Retrieval-Augmented Generation retrieves context...",
        user_prompt="Grounded User Prompt",
        sources=sources,
        context_character_count=45,
        source_count=1,
        truncated=False
    )

    # 3. Mock ChatProvider outcome
    mock_chat_provider.generate.return_value = ChatGeneration(
        answer="RAG works by retrieving documents and passing them as context to the LLM.",
        model="gpt-4o-mini",
        prompt_tokens=50,
        completion_tokens=20,
        total_tokens=70
    )

    # 4. Execute ChatService
    request = ChatRequest(
        question=question,
        document_id=doc_id,
        top_k=5,
        min_score=0.8,
        filters={"category": "tech"},
        max_context_characters=10000
    )
    
    response = await chat_service.chat(request)

    # 5. Verify the ChatResponse fields
    assert isinstance(response, ChatResponse)
    assert response.answer == "RAG works by retrieving documents and passing them as context to the LLM."
    assert response.model == "gpt-4o-mini"
    assert response.document_id == doc_id
    assert response.retrieved_count == 1
    assert response.used_context_count == 1
    assert response.latency_ms > 0
    assert response.prompt_tokens == 50
    assert response.completion_tokens == 20
    assert response.total_tokens == 70

    # Verify sources list is preserved and correctly mapped
    assert len(response.sources) == 1
    src = response.sources[0]
    assert isinstance(src, ChatSource)
    assert src.chunk_id == "chunk-1"
    assert src.document_id == doc_id
    assert src.page == 1
    assert src.source == "rag_info.pdf"
    assert src.score == 0.95


# =====================================================================
# 2. VALIDATION & ERROR HANDLING TESTS
# =====================================================================

def test_empty_question():
    """Verify EmptyChatQuestionError raises for empty query."""
    with pytest.raises(EmptyChatQuestionError) as exc_info:
        ChatRequest(question="")
    assert "must not be empty" in str(exc_info.value)


def test_whitespace_question():
    """Verify EmptyChatQuestionError raises for whitespace-only query."""
    with pytest.raises(EmptyChatQuestionError) as exc_info:
        ChatRequest(question="   \n   ")
    assert "must not be empty" in str(exc_info.value)


@pytest.mark.anyio
async def test_retrieval_service_failure(chat_service, mock_retrieval_service):
    """Verify RetrievalService error is caught and wrapped as ChatRetrievalError."""
    mock_retrieval_service.retrieve.side_effect = RetrievalError("Vector store timeout")
    
    request = ChatRequest(question="Will this fail?")
    
    with pytest.raises(ChatRetrievalError) as exc_info:
        await chat_service.chat(request)
    
    assert "Retrieval step failed" in str(exc_info.value)
    assert isinstance(exc_info.value.__cause__, RetrievalError)


@pytest.mark.anyio
async def test_prompt_builder_failure(chat_service, mock_retrieval_service, mock_prompt_builder):
    """Verify PromptBuilder failure is caught and wrapped as ChatPromptBuildError."""
    # Mock retrieval to succeed
    mock_retrieval_service.retrieve.return_value = RetrievalResult(
        question="Test", top_k=5, results=[], result_count=0, processing_time_ms=1.0
    )
    # Mock PromptBuilder to raise a PromptBuilderError or PromptContextError
    mock_prompt_builder.build_prompt.side_effect = PromptContextError("Oversized chunk")

    request = ChatRequest(question="Test question")

    with pytest.raises(ChatPromptBuildError) as exc_info:
        await chat_service.chat(request)
        
    assert "Prompt build step failed" in str(exc_info.value)
    assert isinstance(exc_info.value.__cause__, PromptContextError)


@pytest.mark.anyio
async def test_chat_provider_failure(
    chat_service, mock_retrieval_service, mock_prompt_builder, mock_chat_provider
):
    """Verify ChatProvider errors propagate through ChatService directly."""
    mock_retrieval_service.retrieve.return_value = RetrievalResult(
        question="Test", top_k=5, results=[], result_count=0, processing_time_ms=1.0
    )
    mock_prompt_builder.build_prompt.return_value = PromptResult(
        question="Test", system_prompt="System", context="Ctx", user_prompt="User",
        sources=[], context_character_count=3, source_count=0, truncated=False
    )
    # Provider returns ChatProviderError or a subclass
    mock_chat_provider.generate.side_effect = ChatProviderError("API failure")

    request = ChatRequest(question="Test question")

    with pytest.raises(ChatProviderError) as exc_info:
        await chat_service.chat(request)
    assert "API failure" in str(exc_info.value)


# =====================================================================
# 3. CONNER/EDGE CASES (NO RETRIEVED RESULTS)
# =====================================================================

@pytest.mark.anyio
async def test_no_retrieved_results(
    chat_service, mock_retrieval_service, mock_prompt_builder, mock_chat_provider
):
    """Verify pipeline proceeds gracefully even when no chunks are retrieved."""
    question = "Is water wet?"
    
    # 1. Mock empty retrieval results
    mock_retrieval_service.retrieve.return_value = RetrievalResult(
        question=question,
        top_k=5,
        results=[],
        result_count=0,
        processing_time_ms=2.0
    )

    # 2. Mock PromptBuilder to build prompt with empty context
    mock_prompt_builder.build_prompt.return_value = PromptResult(
        question=question,
        system_prompt="You are a helpful grounding assistant.",
        context="No relevant document context was retrieved.",
        user_prompt="Grounded User Prompt (No context)",
        sources=[],
        context_character_count=41,
        source_count=0,
        truncated=False
    )

    # 3. Mock ChatProvider response
    mock_chat_provider.generate.return_value = ChatGeneration(
        answer="The information is not available in the provided documents.",
        model="gpt-4o-mini",
        prompt_tokens=30,
        completion_tokens=10,
        total_tokens=40
    )

    request = ChatRequest(question=question)
    response = await chat_service.chat(request)

    assert response.answer == "The information is not available in the provided documents."
    assert response.sources == []
    assert response.retrieved_count == 0
    assert response.used_context_count == 0

    # Ensure PromptBuilder was called with the empty retrieved results
    mock_prompt_builder.build_prompt.assert_called_once()
    called_request = mock_prompt_builder.build_prompt.call_args[0][0]
    assert called_request.retrieved_results == []


# =====================================================================
# 4. PARAMETER PROPAGATION AND DOCUMENT FILTERS
# =====================================================================

@pytest.mark.anyio
async def test_document_specific_query_propagation(
    chat_service, mock_retrieval_service, mock_prompt_builder, mock_chat_provider
):
    """Verify document_id constraint is propagated to RetrievalService and preserved in ChatResponse."""
    question = "Tell me about section 4"
    doc_id = "doc-999-uuid"
    
    mock_retrieval_service.retrieve.return_value = RetrievalResult(
        question=question, top_k=5, results=[], result_count=0, processing_time_ms=1.5
    )
    mock_prompt_builder.build_prompt.return_value = PromptResult(
        question=question, system_prompt="Sys", context="Ctx", user_prompt="User",
        sources=[], context_character_count=3, source_count=0, truncated=False
    )
    mock_chat_provider.generate.return_value = ChatGeneration(
        answer="I don't know", model="gpt-4o-mini"
    )

    request = ChatRequest(
        question=question,
        document_id=doc_id,
        top_k=7,
        min_score=0.75,
        filters={"status": "published"}
    )
    
    response = await chat_service.chat(request)

    # Assert document_id is preserved in response
    assert response.document_id == doc_id

    # Assert parameters propagate unchanged to RetrievalRequest
    mock_retrieval_service.retrieve.assert_called_once()
    retrieval_req = mock_retrieval_service.retrieve.call_args[0][0]
    assert isinstance(retrieval_req, RetrievalRequest)
    assert retrieval_req.question == question
    assert retrieval_req.document_id == doc_id
    assert retrieval_req.top_k == 7
    assert retrieval_req.min_score == 0.75
    assert retrieval_req.filters == {"status": "published"}


@pytest.mark.anyio
async def test_multi_document_retrieval_preserves_none_document_id(
    chat_service, mock_retrieval_service, mock_prompt_builder, mock_chat_provider
):
    """Verify ChatResponse.document_id is None when none was specified, even if chunks come from various documents."""
    question = "Explain photosynthesis"
    
    # Retrieval results from multiple docs
    search_results = [
        SearchResult(score=0.9, chunk_id="c1", document_id="doc-A", page=1, text="Text A", metadata={}),
        SearchResult(score=0.85, chunk_id="c2", document_id="doc-B", page=2, text="Text B", metadata={})
    ]
    mock_retrieval_service.retrieve.return_value = RetrievalResult(
        question=question, top_k=5, results=search_results, result_count=2, processing_time_ms=1.5
    )
    
    sources = [
        PromptSource(chunk_id="c1", document_id="doc-A", page=1, score=0.9),
        PromptSource(chunk_id="c2", document_id="doc-B", page=2, score=0.85)
    ]
    mock_prompt_builder.build_prompt.return_value = PromptResult(
        question=question, system_prompt="Sys", context="Ctx", user_prompt="User",
        sources=sources, context_character_count=6, source_count=2, truncated=False
    )
    mock_chat_provider.generate.return_value = ChatGeneration(
        answer="Photosynthesis is...", model="gpt-4o-mini"
    )

    request = ChatRequest(question=question)  # document_id is None
    response = await chat_service.chat(request)

    # Response document ID must remain None
    assert response.document_id is None
    # Sources must preserve their individual document IDs
    assert response.sources[0].document_id == "doc-A"
    assert response.sources[1].document_id == "doc-B"


# =====================================================================
# 5. CALL-ORDER AND INTEGRITY VERIFICATION
# =====================================================================

@pytest.mark.anyio
async def test_call_ordering_and_prompt_integrity(
    mock_retrieval_service, mock_prompt_builder, mock_chat_provider
):
    """Verify that ChatService calls services in the correct sequence and passes prompts untouched."""
    # Use a mock manager to track execution order across dependencies
    manager = MagicMock()
    
    # Assign our mocks to the manager
    manager.retrieval = mock_retrieval_service
    manager.prompt_builder = mock_prompt_builder
    manager.chat_provider = mock_chat_provider
    
    # Configure mock responses
    mock_retrieval_service.retrieve.return_value = RetrievalResult(
        question="Order test", top_k=5, results=[], result_count=0, processing_time_ms=1.0
    )
    
    mock_prompt_builder.build_prompt.return_value = PromptResult(
        question="Order test",
        system_prompt="EXACT_SYSTEM_PROMPT_123",
        context="",
        user_prompt="EXACT_USER_PROMPT_456",
        sources=[],
        context_character_count=0,
        source_count=0,
        truncated=False
    )
    
    mock_chat_provider.generate.return_value = ChatGeneration(
        answer="Order test response", model="test-model"
    )

    chat_service = ChatService(
        retrieval_service=mock_retrieval_service,
        prompt_builder=mock_prompt_builder,
        chat_provider=mock_chat_provider
    )
    
    request = ChatRequest(question="Order test")
    await chat_service.chat(request)

    # Verify that prompts were passed to provider exactly as built by PromptBuilder
    mock_chat_provider.generate.assert_called_once_with(
        system_prompt="EXACT_SYSTEM_PROMPT_123",
        user_prompt="EXACT_USER_PROMPT_456"
    )

    # Extract method names in order from manager's call history
    call_names = [call[0] for call in manager.mock_calls]
    
    # Ensure retrieval, prompt building, and generating were executed in chronological order
    retrieval_idx = call_names.index("retrieval.retrieve")
    prompt_idx = call_names.index("prompt_builder.build_prompt")
    generate_idx = call_names.index("chat_provider.generate")
    
    assert retrieval_idx < prompt_idx < generate_idx


# =====================================================================
# 6. ARCHITECTURAL BOUNDARY SANITY CHECKS
# =====================================================================

def test_no_direct_sdk_imports():
    """Ensure ChatService does not bypass abstractions by importing openai or pinecone."""
    import app.rag.chat_service
    
    # Inspect modules imported inside chat_service
    # We can inspect the modules imported inside chat_service by searching sys.modules or using AST.
    # A simple search of terms in sys.modules is not fully isolating, but we can verify the text file does not contain imports.
    import inspect
    source_lines = inspect.getsource(app.rag.chat_service)
    
    assert "import openai" not in source_lines
    assert "from openai" not in source_lines
    assert "import pinecone" not in source_lines
    assert "from pinecone" not in source_lines
    assert "PineconeVectorStore" not in source_lines
    assert "OpenAIEmbeddingProvider" not in source_lines
