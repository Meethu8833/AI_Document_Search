import os
import pytest
import time
from unittest.mock import AsyncMock, MagicMock, patch
from typing import List

import openai
from app.rag.embedding_service import (
    EmbeddingService,
    OpenAIEmbeddingProvider,
    EmbeddingProvider,
    EmbeddingResult,
)
from app.utils.exceptions import (
    MissingAPIKeyError,
    EmptyChunkListError,
    OpenAIAPIError,
    EmbeddingNetworkError,
    InvalidEmbeddingResponseError,
    EmbeddingRateLimitError,
    EmbeddingTimeoutError,
    EmbeddingServerError,
)
from app.rag.text_chunker import DocumentChunk, ChunkMetadata


@pytest.fixture(autouse=True)
def mock_env(monkeypatch):
    """Fixture to ensure environment variables are set during tests."""
    monkeypatch.setenv("OPENAI_API_KEY", "test-api-key-value")
    monkeypatch.setenv("OPENAI_EMBEDDING_MODEL", "text-embedding-3-small")
    monkeypatch.setenv("EMBEDDING_BATCH_SIZE", "100")


@pytest.fixture
def mock_async_openai():
    """Fixture to mock AsyncOpenAI client constructor and methods."""
    with patch("app.rag.embedding_service.AsyncOpenAI") as mock_class:
        mock_client = MagicMock()
        mock_client.embeddings = MagicMock()
        mock_client.embeddings.create = AsyncMock()
        mock_class.return_value = mock_client
        yield mock_client


def make_dummy_chunks(doc_id: str, count: int) -> List[DocumentChunk]:
    """Helper to generate dummy chunks for test cases."""
    chunks = []
    for i in range(count):
        metadata = ChunkMetadata(
            document_id=doc_id,
            page=1 + (i // 5),
            chunk_index=i,
            source="test_document.pdf"
        )
        chunk = DocumentChunk(
            document_id=doc_id,
            chunk_index=i,
            page=1 + (i // 5),
            text=f"This is chunk number {i}.",
            character_count=len(f"This is chunk number {i}."),
            metadata=metadata
        )
        chunks.append(chunk)
    return chunks


def make_openai_mock_response(vectors: List[List[float]]):
    """Helper to create a mock OpenAI API embeddings response."""
    class MockData:
        def __init__(self, embedding, index):
            self.embedding = embedding
            self.index = index

    class MockResponse:
        def __init__(self, data_list):
            self.data = data_list

    data_list = [MockData(vec, idx) for idx, vec in enumerate(vectors)]
    return MockResponse(data_list)


# =====================================================================
# 1. TEST PROVIDER INITIALIZATION & CONFIGURATION
# =====================================================================

def test_provider_initialization_defaults():
    """Verify provider loads API key and model from environment by default."""
    provider = OpenAIEmbeddingProvider()
    assert provider.model_name == "text-embedding-3-small"
    assert provider._api_key == "test-api-key-value"


def test_provider_initialization_overrides():
    """Verify provider respects custom inputs in its constructor."""
    provider = OpenAIEmbeddingProvider(
        api_key="custom-key",
        model="text-embedding-3-large",
        max_retries=5,
        backoff_factor=1.5
    )
    assert provider.model_name == "text-embedding-3-large"
    assert provider._api_key == "custom-key"
    assert provider.max_retries == 5
    assert provider.backoff_factor == 1.5


def test_provider_missing_api_key(monkeypatch):
    """Verify error raises if API key is missing or is set to env placeholder."""
    monkeypatch.delenv("OPENAI_API_KEY", raising=False)
    with pytest.raises(MissingAPIKeyError):
        OpenAIEmbeddingProvider()

    # Verify placeholder value is also treated as missing key
    monkeypatch.setenv("OPENAI_API_KEY", "your_openai_key")
    with pytest.raises(MissingAPIKeyError):
        OpenAIEmbeddingProvider()


# =====================================================================
# 2. TEST LOGIC OF CORE EMBEDDING SERVICE (SUCCESS PATH)
# =====================================================================

@pytest.mark.anyio
async def test_generate_embeddings_success(mock_async_openai):
    """Verify successful embedding generation, dynamic dimensions, and metadata preservation."""
    doc_id = "test-doc-id-123"
    chunks = make_dummy_chunks(doc_id, 3)
    
    # 3 mock vectors of dimension 4
    mock_vectors = [
        [0.1, 0.2, 0.3, 0.4],
        [0.5, 0.6, 0.7, 0.8],
        [0.9, 1.0, 1.1, 1.2]
    ]
    mock_response = make_openai_mock_response(mock_vectors)
    mock_async_openai.embeddings.create.return_value = mock_response

    service = EmbeddingService(batch_size=10)
    result = await service.generate_embeddings(
        {"chunks": chunks, "chunk_count": len(chunks)}
    )

    # Verify result metadata
    assert isinstance(result, EmbeddingResult)
    assert result.document_id == doc_id
    assert result.model == "text-embedding-3-small"
    assert result.embedding_count == 3
    assert result.embedding_dimension == 4
    
    # Verify embeddings list
    assert len(result.embeddings) == 3
    for idx, single_emb in enumerate(result.embeddings):
        assert single_emb.document_id == doc_id
        assert single_emb.chunk_index == idx
        assert single_emb.embedding == mock_vectors[idx]
        assert single_emb.metadata.document_id == doc_id
        assert single_emb.metadata.page == chunks[idx].metadata.page
        assert single_emb.metadata.source == chunks[idx].metadata.source
        assert single_emb.chunk_id == str(chunks[idx].chunk_id)


# =====================================================================
# 3. TEST DYNAMIC EMBEDDING DIMENSION DETECTION
# =====================================================================

@pytest.mark.anyio
async def test_dynamic_dimension_detection(mock_async_openai):
    """Verify that embedding dimension is parsed dynamically and not hardcoded."""
    doc_id = "test-doc-id-456"
    chunks = make_dummy_chunks(doc_id, 1)
    
    # Mock a 1536 dimension vector
    large_vector = [0.1] * 1536
    mock_response = make_openai_mock_response([large_vector])
    mock_async_openai.embeddings.create.return_value = mock_response

    service = EmbeddingService()
    result = await service.generate_embeddings({"chunks": chunks})
    assert result.embedding_dimension == 1536

    # Mock a 256 dimension vector
    small_vector = [0.1] * 256
    mock_response = make_openai_mock_response([small_vector])
    mock_async_openai.embeddings.create.return_value = mock_response

    result_small = await service.generate_embeddings({"chunks": chunks})
    assert result_small.embedding_dimension == 256


# =====================================================================
# 4. TEST BATCHING LOGIC
# =====================================================================

@pytest.mark.anyio
async def test_batching_mechanism(mock_async_openai):
    """Verify that chunks are grouped and processed in correct batch sizes."""
    doc_id = "test-batch-doc"
    # Create 5 chunks
    chunks = make_dummy_chunks(doc_id, 5)
    
    # Mock API returns: batch size is 2, so it will call 3 times (sizes: 2, 2, 1)
    vectors_b1 = [[0.1, 0.1], [0.2, 0.2]]
    vectors_b2 = [[0.3, 0.3], [0.4, 0.4]]
    vectors_b3 = [[0.5, 0.5]]
    
    mock_async_openai.embeddings.create.side_effect = [
        make_openai_mock_response(vectors_b1),
        make_openai_mock_response(vectors_b2),
        make_openai_mock_response(vectors_b3)
    ]

    service = EmbeddingService(batch_size=2)
    result = await service.generate_embeddings({"chunks": chunks})

    assert result.embedding_count == 5
    assert result.embedding_dimension == 2
    assert mock_async_openai.embeddings.create.call_count == 3
    
    # Verify values are gathered correctly
    all_returned_vectors = [e.embedding for e in result.embeddings]
    expected_vectors = vectors_b1 + vectors_b2 + vectors_b3
    assert all_returned_vectors == expected_vectors


# =====================================================================
# 5. TEST CUSTOM EXCEPTIONS
# =====================================================================

@pytest.mark.anyio
async def test_empty_chunk_list():
    """Verify EmptyChunkListError is raised when no chunks are passed."""
    service = EmbeddingService()
    with pytest.raises(EmptyChunkListError):
        await service.generate_embeddings({"chunks": []})

    with pytest.raises(EmptyChunkListError):
        await service.generate_embeddings({})


# =====================================================================
# 6. TEST RETRY LOGIC FOR TRANSIENT ERRORS (EXPONENTIAL BACKOFF)
# =====================================================================

@pytest.mark.anyio
async def test_retry_on_transient_rate_limit(mock_async_openai):
    """Verify retry logic on transient errors like HTTP 429 Rate Limits."""
    doc_id = "test-retry-doc"
    chunks = make_dummy_chunks(doc_id, 1)
    
    # Define errors: Rate Limit Error -> Success
    request_mock = MagicMock()
    response_headers = {"Retry-After": "1"}
    rate_limit_err = openai.RateLimitError(
        message="Too Many Requests",
        response=MagicMock(status_code=429, headers=response_headers),
        body=None
    )
    
    mock_async_openai.embeddings.create.side_effect = [
        rate_limit_err,
        rate_limit_err,
        make_openai_mock_response([[0.9, 0.9]])
    ]

    # Use backoff_factor=0.001 to make the test run instantly instead of sleeping
    provider = OpenAIEmbeddingProvider(max_retries=3, backoff_factor=0.001)
    service = EmbeddingService(provider=provider)

    result = await service.generate_embeddings({"chunks": chunks})
    assert result.embedding_count == 1
    assert result.embeddings[0].embedding == [0.9, 0.9]
    # Checked 3 attempts (2 errors + 1 success)
    assert mock_async_openai.embeddings.create.call_count == 3


@pytest.mark.anyio
async def test_retry_failure_exceeds_max(mock_async_openai):
    """Verify error raises if transient errors exceed configured max retries."""
    doc_id = "test-retry-fail-doc"
    chunks = make_dummy_chunks(doc_id, 1)
    
    rate_limit_err = openai.RateLimitError(
        message="Rate limit exceeded",
        response=MagicMock(status_code=429),
        body=None
    )
    
    mock_async_openai.embeddings.create.side_effect = [
        rate_limit_err,
        rate_limit_err,
        rate_limit_err,
        rate_limit_err
    ]

    provider = OpenAIEmbeddingProvider(max_retries=2, backoff_factor=0.001)
    service = EmbeddingService(provider=provider)

    # Max retries is 2, so the 3rd overall attempt raises the RateLimitException
    with pytest.raises(EmbeddingRateLimitError):
        await service.generate_embeddings({"chunks": chunks})

    # The provider will make 3 attempts in total (initial call + 2 retries) before raising
    assert mock_async_openai.embeddings.create.call_count == 3


@pytest.mark.anyio
async def test_no_retry_on_non_transient_error(mock_async_openai):
    """Verify non-transient API errors fail immediately without retry."""
    doc_id = "test-auth-fail"
    chunks = make_dummy_chunks(doc_id, 1)
    
    # 401 Unauthorized is non-transient
    auth_err = openai.AuthenticationError(
        message="Incorrect API key provided",
        response=MagicMock(status_code=401),
        body=None
    )
    
    mock_async_openai.embeddings.create.side_effect = auth_err

    provider = OpenAIEmbeddingProvider(max_retries=3, backoff_factor=0.001)
    service = EmbeddingService(provider=provider)

    with pytest.raises(OpenAIAPIError) as exc_info:
        await service.generate_embeddings({"chunks": chunks})
    
    assert "OpenAI API error" in str(exc_info.value)
    # Verify call was made only once (no retries)
    assert mock_async_openai.embeddings.create.call_count == 1


# =====================================================================
# 7. TEST PROVIDER ABSTRACTION LAYER (CUSTOM PROVIDER INJECTION)
# =====================================================================

class CustomMockEmbeddingProvider(EmbeddingProvider):
    """A dummy provider to verify that EmbeddingService behaves independently of OpenAI."""
    def __init__(self, model_name: str = "custom-local-model"):
        self._model = model_name

    @property
    def model_name(self) -> str:
        return self._model

    async def generate_embeddings(self, texts: List[str]) -> List[List[float]]:
        # Simply return vectors filled with length of each text
        return [[float(len(t))] * 8 for t in texts]


@pytest.mark.anyio
async def test_custom_provider_injection():
    """Verify EmbeddingService functions correctly with any custom implementation of EmbeddingProvider."""
    doc_id = "local-doc-id"
    chunks = make_dummy_chunks(doc_id, 2)
    chunks[0].text = "Hello"      # length 5
    chunks[1].text = "Hello World" # length 11

    # Inject our local provider
    local_provider = CustomMockEmbeddingProvider("voyage-large-2")
    service = EmbeddingService(provider=local_provider)

    result = await service.generate_embeddings({"chunks": chunks})

    # Verify custom provider outcomes
    assert result.model == "voyage-large-2"
    assert result.embedding_count == 2
    assert result.embedding_dimension == 8
    assert result.embeddings[0].embedding == [5.0] * 8
    assert result.embeddings[1].embedding == [11.0] * 8


@pytest.mark.anyio
async def test_inconsistent_embedding_dimensions(mock_async_openai):
    """Verify that EmbeddingService raises InvalidEmbeddingResponseError if vectors in a batch have inconsistent sizes."""
    provider = OpenAIEmbeddingProvider()
    service = EmbeddingService(provider=provider)
    
    # Mock OpenAI returning vectors of different dimensions (e.g. first vector is size 4, second is size 3)
    mock_async_openai.embeddings.create.return_value = make_openai_mock_response([
        [0.1, 0.2, 0.3, 0.4],
        [0.5, 0.6, 0.7]
    ])
    
    chunks = make_dummy_chunks(doc_id="test-doc", count=2)
    with pytest.raises(InvalidEmbeddingResponseError, match="Inconsistent embedding dimensions"):
        await service.generate_embeddings({"chunks": chunks})

