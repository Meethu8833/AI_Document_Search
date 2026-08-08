import pytest
from unittest.mock import AsyncMock, MagicMock
from pydantic import ValidationError

from app.rag.embedding_service import EmbeddingService
from app.rag.vector_store import VectorStore, SearchResult
from app.rag.retrieval_service import RetrievalRequest, RetrievalService
from app.utils.exceptions import (
    EmptyQuestionError,
    RetrievalEmbeddingError,
    RetrievalVectorStoreError,
)


@pytest.fixture
def mock_embedding_service():
    """Mock the EmbeddingService abstraction."""
    service = MagicMock(spec=EmbeddingService)
    service.generate_query_embedding = AsyncMock()
    return service


@pytest.fixture
def mock_vector_store():
    """Mock the VectorStore abstraction."""
    store = MagicMock(spec=VectorStore)
    store.query = AsyncMock()
    return store


@pytest.fixture
def retrieval_service(mock_embedding_service, mock_vector_store):
    """Instantiate RetrievalService with mock dependencies."""
    return RetrievalService(
        embedding_service=mock_embedding_service,
        vector_store=mock_vector_store
    )


# =====================================================================
# 1. Successful retrieval & 11. Processing time
# =====================================================================
@pytest.mark.anyio
async def test_successful_retrieval(retrieval_service, mock_embedding_service, mock_vector_store):
    """Verify standard successful retrieval pipeline flow."""
    question = "What is FastAPI?"
    mock_embedding_service.generate_query_embedding.return_value = [0.1, 0.2, 0.3]
    
    mock_results = [
        SearchResult(
            score=0.9,
            chunk_id="chunk-1",
            document_id="doc-1",
            page=1,
            text="FastAPI is a modern, fast, web framework for building APIs with Python 3.8+.",
            metadata={"source": "fastapi.pdf"}
        )
    ]
    mock_vector_store.query.return_value = mock_results

    request = RetrievalRequest(question=question, top_k=5)
    result = await retrieval_service.retrieve(request)

    # Verify method call orchestrations
    mock_embedding_service.generate_query_embedding.assert_called_once_with(question)
    mock_vector_store.query.assert_called_once_with(
        query_embedding=[0.1, 0.2, 0.3],
        top_k=5,
        filter=None
    )
    
    # Verify result values
    assert result.question == question
    assert result.top_k == 5
    assert result.result_count == 1
    assert len(result.results) == 1
    assert result.results[0].chunk_id == "chunk-1"
    assert result.results[0].score == 0.9
    assert result.processing_time_ms > 0.0


# =====================================================================
# 2. Empty question
# =====================================================================
def test_empty_question():
    """Verify EmptyQuestionError is raised for an empty query string."""
    with pytest.raises(EmptyQuestionError):
        RetrievalRequest(question="")


# =====================================================================
# 3. Whitespace-only question
# =====================================================================
def test_whitespace_only_question():
    """Verify EmptyQuestionError is raised for a whitespace-only query string."""
    with pytest.raises(EmptyQuestionError):
        RetrievalRequest(question="   ")


# =====================================================================
# 4. Document filtering
# =====================================================================
@pytest.mark.anyio
async def test_document_filtering(retrieval_service, mock_embedding_service, mock_vector_store):
    """Verify document_id constraint correctly updates search filter schema."""
    mock_embedding_service.generate_query_embedding.return_value = [0.1, 0.2, 0.3]
    mock_vector_store.query.return_value = []

    request = RetrievalRequest(question="What is FastAPI?", document_id="abc")
    await retrieval_service.retrieve(request)

    mock_vector_store.query.assert_called_once_with(
        query_embedding=[0.1, 0.2, 0.3],
        top_k=5,
        filter={"document_id": {"$eq": "abc"}}
    )


# =====================================================================
# 5. Custom metadata filters
# =====================================================================
@pytest.mark.anyio
async def test_custom_metadata_filters(retrieval_service, mock_embedding_service, mock_vector_store):
    """Verify user-defined filters are combined with document_id filter."""
    mock_embedding_service.generate_query_embedding.return_value = [0.1, 0.2, 0.3]
    mock_vector_store.query.return_value = []

    request = RetrievalRequest(
        question="What is FastAPI?",
        document_id="abc",
        filters={"category": "documentation", "author": "Sebastian"}
    )
    await retrieval_service.retrieve(request)

    mock_vector_store.query.assert_called_once_with(
        query_embedding=[0.1, 0.2, 0.3],
        top_k=5,
        filter={
            "document_id": {"$eq": "abc"},
            "category": "documentation",
            "author": "Sebastian"
        }
    )


# =====================================================================
# 6. Top-K validation
# =====================================================================
def test_top_k_validation():
    """Verify invalid top_k options raise ValidationErrors."""
    # top_k = 0
    with pytest.raises(ValidationError):
        RetrievalRequest(question="test", top_k=0)
    
    # top_k = -1
    with pytest.raises(ValidationError):
        RetrievalRequest(question="test", top_k=-1)
    
    # top_k > maximum (20)
    with pytest.raises(ValidationError):
        RetrievalRequest(question="test", top_k=21)


# =====================================================================
# 7. Empty retrieval result
# =====================================================================
@pytest.mark.anyio
async def test_empty_retrieval_result(retrieval_service, mock_embedding_service, mock_vector_store):
    """Verify a search with no matching document chunks returns a valid result of size 0."""
    mock_embedding_service.generate_query_embedding.return_value = [0.1, 0.2, 0.3]
    mock_vector_store.query.return_value = []

    request = RetrievalRequest(question="What is FastAPI?")
    result = await retrieval_service.retrieve(request)

    assert result.result_count == 0
    assert result.results == []


# =====================================================================
# 8. Embedding service failure
# =====================================================================
@pytest.mark.anyio
async def test_embedding_service_failure(retrieval_service, mock_embedding_service):
    """Verify embedding service failures are wrapped in RetrievalEmbeddingError."""
    mock_embedding_service.generate_query_embedding.side_effect = Exception("OpenAI connection timed out")

    request = RetrievalRequest(question="What is FastAPI?")
    with pytest.raises(RetrievalEmbeddingError) as exc_info:
        await retrieval_service.retrieve(request)
    
    assert "Failed to generate query embedding" in str(exc_info.value)


# =====================================================================
# 9. Vector store failure
# =====================================================================
@pytest.mark.anyio
async def test_vector_store_failure(retrieval_service, mock_embedding_service, mock_vector_store):
    """Verify vector database query failures are wrapped in RetrievalVectorStoreError."""
    mock_embedding_service.generate_query_embedding.return_value = [0.1, 0.2, 0.3]
    mock_vector_store.query.side_effect = Exception("Pinecone server rejected connection")

    request = RetrievalRequest(question="What is FastAPI?")
    with pytest.raises(RetrievalVectorStoreError) as exc_info:
        await retrieval_service.retrieve(request)
    
    assert "Failed to query vector store" in str(exc_info.value)


# =====================================================================
# 10. Similarity threshold
# =====================================================================
@pytest.mark.anyio
async def test_similarity_threshold(retrieval_service, mock_embedding_service, mock_vector_store):
    """Verify chunks below min_score threshold are filtered out."""
    mock_embedding_service.generate_query_embedding.return_value = [0.1, 0.2, 0.3]
    
    mock_results = [
        SearchResult(
            score=0.9,
            chunk_id="chunk-1",
            document_id="doc-1",
            page=1,
            text="High score text",
            metadata={"source": "fastapi.pdf"}
        ),
        SearchResult(
            score=0.7,
            chunk_id="chunk-2",
            document_id="doc-1",
            page=2,
            text="Medium score text",
            metadata={"source": "fastapi.pdf"}
        ),
        SearchResult(
            score=0.5,
            chunk_id="chunk-3",
            document_id="doc-1",
            page=3,
            text="Low score text",
            metadata={"source": "fastapi.pdf"}
        ),
    ]
    mock_vector_store.query.return_value = mock_results

    # Search with min_score threshold of 0.7
    request = RetrievalRequest(question="What is FastAPI?", min_score=0.7)
    result = await retrieval_service.retrieve(request)

    # Chunks with score >= 0.7 should be kept (chunk-1: 0.9, chunk-2: 0.7)
    assert result.result_count == 2
    assert len(result.results) == 2
    assert [r.chunk_id for r in result.results] == ["chunk-1", "chunk-2"]


# =====================================================================
# 12. Dynamic Dimension Validation
# =====================================================================
@pytest.mark.anyio
@pytest.mark.parametrize("dimension", [1024, 1536, 3072])
async def test_retrieval_with_dynamic_dimensions(
    retrieval_service, mock_embedding_service, mock_vector_store, dimension
):
    """Verify retrieval pipeline works cleanly with different embedding dimensions."""
    question = "What is FastAPI?"
    # Generate mock query embedding vector of the parameterized dimension
    mock_vector = [0.1] * dimension
    mock_embedding_service.generate_query_embedding.return_value = mock_vector
    
    mock_results = [
        SearchResult(
            score=0.85,
            chunk_id="chunk-xyz",
            document_id="doc-xyz",
            page=10,
            text=f"Sample text block with embedding of size {dimension}",
            metadata={"source": "docs.pdf"}
        )
    ]
    mock_vector_store.query.return_value = mock_results

    request = RetrievalRequest(question=question, top_k=3)
    result = await retrieval_service.retrieve(request)

    # Verify query embedding is generated and passed unchanged
    mock_embedding_service.generate_query_embedding.assert_called_with(question)
    mock_vector_store.query.assert_called_with(
        query_embedding=mock_vector,
        top_k=3,
        filter=None
    )
    
    # Verify result structure and length
    assert len(mock_vector) == dimension
    assert result.question == question
    assert result.top_k == 3
    assert result.result_count == 1
    assert result.results[0].chunk_id == "chunk-xyz"

