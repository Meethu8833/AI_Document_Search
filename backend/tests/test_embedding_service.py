"""Unit tests for the local (Sentence Transformers) embedding pipeline.

No OpenAI API key is required, and the real model is never downloaded here:
`SentenceTransformerEmbeddingProvider` loads lazily and `_load_model` is patched
with a fake encoder. The one test that exercises the real 384-d model is opt-in
via `RUN_REAL_EMBEDDING_TESTS=1`.
"""

import os
import pytest
from unittest.mock import MagicMock, patch
from typing import List

from app.rag.embedding_service import (
    EmbeddingService,
    SentenceTransformerEmbeddingProvider,
    EmbeddingProvider,
    EmbeddingResult,
    DEFAULT_EMBEDDING_MODEL,
    DEFAULT_QUERY_PREFIX,
)
from app.utils.exceptions import (
    EmptyChunkListError,
    EmbeddingModelLoadError,
    InvalidEmbeddingResponseError,
)
from app.rag.text_chunker import DocumentChunk, ChunkMetadata


EXPECTED_DIMENSION = 384


@pytest.fixture(autouse=True)
def clean_embedding_env(monkeypatch):
    """Ensure embedding config comes from defaults, and no OpenAI key is involved."""
    monkeypatch.delenv("OPENAI_API_KEY", raising=False)
    monkeypatch.delenv("EMBEDDING_MODEL", raising=False)
    monkeypatch.delenv("EMBEDDING_DEVICE", raising=False)
    monkeypatch.delenv("EMBEDDING_QUERY_PREFIX", raising=False)
    monkeypatch.setenv("EMBEDDING_BATCH_SIZE", "100")


class FakeSentenceTransformer:
    """Stand-in for a real SentenceTransformer, so no model is ever downloaded.

    Produces deterministic vectors of `dimension` floats derived from the text
    length, and records every `encode` call for batching assertions.
    """

    def __init__(self, dimension: int = EXPECTED_DIMENSION):
        self.dimension = dimension
        self.encode_calls: List[List[str]] = []
        self.encode_kwargs: List[dict] = []

    def get_sentence_embedding_dimension(self) -> int:
        return self.dimension

    def encode(self, texts, **kwargs):
        self.encode_calls.append(list(texts))
        self.encode_kwargs.append(kwargs)
        return [[float(len(t))] * self.dimension for t in texts]


@pytest.fixture
def fake_encoder():
    """Patches model loading so the provider uses a FakeSentenceTransformer."""
    encoder = FakeSentenceTransformer()
    with patch.object(
        SentenceTransformerEmbeddingProvider, "_load_model", return_value=encoder
    ):
        yield encoder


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


# =====================================================================
# 1. TEST PROVIDER INITIALIZATION & CONFIGURATION
# =====================================================================

def test_provider_initialization_defaults():
    """Verify provider defaults to the local BGE model and needs no API key."""
    provider = SentenceTransformerEmbeddingProvider()
    assert provider.model_name == DEFAULT_EMBEDDING_MODEL == "BAAI/bge-small-en-v1.5"
    assert provider.normalize_embeddings is True
    assert provider.query_prefix == DEFAULT_QUERY_PREFIX


def test_provider_reads_model_from_env(monkeypatch):
    """Verify EMBEDDING_MODEL env var selects the local model."""
    monkeypatch.setenv("EMBEDDING_MODEL", "sentence-transformers/all-MiniLM-L6-v2")
    provider = SentenceTransformerEmbeddingProvider()
    assert provider.model_name == "sentence-transformers/all-MiniLM-L6-v2"


def test_provider_initialization_overrides():
    """Verify provider respects custom inputs in its constructor."""
    provider = SentenceTransformerEmbeddingProvider(
        model="BAAI/bge-base-en-v1.5",
        device="cpu",
        normalize_embeddings=False,
        encode_batch_size=8,
        query_prefix="",
    )
    assert provider.model_name == "BAAI/bge-base-en-v1.5"
    assert provider._device == "cpu"
    assert provider.normalize_embeddings is False
    assert provider.encode_batch_size == 8
    assert provider.query_prefix == ""


def test_provider_does_not_load_model_on_construction():
    """Constructing the provider must not download or load the model (lazy loading)."""
    provider = SentenceTransformerEmbeddingProvider()
    assert provider._encoder is None
    assert provider.embedding_dimension is None


def test_provider_requires_no_api_key(monkeypatch):
    """Verify the local provider constructs fine with no OpenAI credentials present."""
    monkeypatch.delenv("OPENAI_API_KEY", raising=False)
    provider = SentenceTransformerEmbeddingProvider()
    assert provider.model_name == DEFAULT_EMBEDDING_MODEL
    assert not hasattr(provider, "_api_key")


# =====================================================================
# 2. TEST LOGIC OF CORE EMBEDDING SERVICE (SUCCESS PATH)
# =====================================================================

@pytest.mark.anyio
async def test_generate_embeddings_success(fake_encoder):
    """Verify successful embedding generation, dimensions, and metadata preservation."""
    doc_id = "test-doc-id-123"
    chunks = make_dummy_chunks(doc_id, 3)

    service = EmbeddingService(batch_size=10)
    result = await service.generate_embeddings(
        {"chunks": chunks, "chunk_count": len(chunks)}
    )

    # Verify result metadata
    assert isinstance(result, EmbeddingResult)
    assert result.document_id == doc_id
    assert result.model == DEFAULT_EMBEDDING_MODEL
    assert result.embedding_count == 3
    assert result.embedding_dimension == EXPECTED_DIMENSION

    # Verify embeddings list
    assert len(result.embeddings) == 3
    for idx, single_emb in enumerate(result.embeddings):
        assert single_emb.document_id == doc_id
        assert single_emb.chunk_index == idx
        assert len(single_emb.embedding) == EXPECTED_DIMENSION
        assert single_emb.metadata.document_id == doc_id
        assert single_emb.metadata.page == chunks[idx].metadata.page
        assert single_emb.metadata.source == chunks[idx].metadata.source
        assert single_emb.chunk_id == str(chunks[idx].chunk_id)


@pytest.mark.anyio
async def test_generate_embeddings_dimension_is_384(fake_encoder):
    """Verify the default local model contract: 384-dimensional vectors."""
    chunks = make_dummy_chunks("dim-doc", 2)
    service = EmbeddingService()
    result = await service.generate_embeddings({"chunks": chunks})

    assert result.embedding_dimension == 384
    assert all(len(e.embedding) == 384 for e in result.embeddings)


@pytest.mark.anyio
async def test_model_loaded_once_and_reused(fake_encoder):
    """Verify the model is loaded lazily on first use and cached afterwards."""
    provider = SentenceTransformerEmbeddingProvider()
    assert provider._encoder is None

    await provider.generate_embeddings(["first"])
    assert provider._encoder is fake_encoder
    assert provider.embedding_dimension == EXPECTED_DIMENSION

    with patch.object(
        SentenceTransformerEmbeddingProvider, "_load_model"
    ) as reload_mock:
        await provider.generate_embeddings(["second"])
        reload_mock.assert_not_called()


@pytest.mark.anyio
async def test_encode_receives_normalization_and_batch_settings(fake_encoder):
    """Verify provider settings are forwarded to the underlying encode() call."""
    provider = SentenceTransformerEmbeddingProvider(encode_batch_size=8)
    await provider.generate_embeddings(["alpha", "beta"])

    kwargs = fake_encoder.encode_kwargs[0]
    assert kwargs["batch_size"] == 8
    assert kwargs["normalize_embeddings"] is True
    assert kwargs["show_progress_bar"] is False


# =====================================================================
# 3. TEST DYNAMIC EMBEDDING DIMENSION DETECTION
# =====================================================================

@pytest.mark.anyio
async def test_dynamic_dimension_detection():
    """Verify that embedding dimension is parsed dynamically and not hardcoded."""
    doc_id = "test-doc-id-456"
    chunks = make_dummy_chunks(doc_id, 1)

    with patch.object(
        SentenceTransformerEmbeddingProvider,
        "_load_model",
        return_value=FakeSentenceTransformer(dimension=768),
    ):
        service = EmbeddingService()
        result = await service.generate_embeddings({"chunks": chunks})
        assert result.embedding_dimension == 768

    with patch.object(
        SentenceTransformerEmbeddingProvider,
        "_load_model",
        return_value=FakeSentenceTransformer(dimension=384),
    ):
        service_small = EmbeddingService()
        result_small = await service_small.generate_embeddings({"chunks": chunks})
        assert result_small.embedding_dimension == 384


# =====================================================================
# 4. TEST BATCHING LOGIC
# =====================================================================

@pytest.mark.anyio
async def test_batching_mechanism(fake_encoder):
    """Verify that chunks are grouped and processed in correct batch sizes."""
    doc_id = "test-batch-doc"
    chunks = make_dummy_chunks(doc_id, 5)

    # batch_size=2 over 5 chunks -> 3 provider calls (sizes: 2, 2, 1)
    service = EmbeddingService(batch_size=2)
    result = await service.generate_embeddings({"chunks": chunks})

    assert result.embedding_count == 5
    assert result.embedding_dimension == EXPECTED_DIMENSION
    assert len(fake_encoder.encode_calls) == 3
    assert [len(call) for call in fake_encoder.encode_calls] == [2, 2, 1]

    # Ordering across batches must be preserved
    submitted_texts = [t for call in fake_encoder.encode_calls for t in call]
    assert submitted_texts == [c.text for c in chunks]


@pytest.mark.anyio
async def test_batch_size_from_env(monkeypatch, fake_encoder):
    """Verify EMBEDDING_BATCH_SIZE env is honoured, and invalid values fall back."""
    monkeypatch.setenv("EMBEDDING_BATCH_SIZE", "3")
    assert EmbeddingService().batch_size == 3

    assert EmbeddingService(batch_size=0).batch_size == 100


# =====================================================================
# 5. TEST CUSTOM EXCEPTIONS / EMPTY INPUT
# =====================================================================

@pytest.mark.anyio
async def test_empty_chunk_list():
    """Verify EmptyChunkListError is raised when no chunks are passed."""
    service = EmbeddingService()
    with pytest.raises(EmptyChunkListError):
        await service.generate_embeddings({"chunks": []})

    with pytest.raises(EmptyChunkListError):
        await service.generate_embeddings({})


@pytest.mark.anyio
async def test_empty_query_text():
    """Verify EmptyChunkListError is raised for empty/whitespace-only queries."""
    service = EmbeddingService()
    with pytest.raises(EmptyChunkListError):
        await service.generate_query_embedding("")

    with pytest.raises(EmptyChunkListError):
        await service.generate_query_embedding("   ")


@pytest.mark.anyio
async def test_empty_text_list_short_circuits():
    """Verify the provider returns [] for an empty text list without loading the model."""
    provider = SentenceTransformerEmbeddingProvider()
    assert await provider.generate_embeddings([]) == []
    assert provider._encoder is None


# =====================================================================
# 6. TEST ERROR HANDLING (MODEL LOAD & INFERENCE FAILURES)
# =====================================================================

@pytest.mark.anyio
async def test_model_load_failure_raises_model_load_error():
    """Verify a failing model load surfaces as EmbeddingModelLoadError."""
    provider = SentenceTransformerEmbeddingProvider(model="does/not-exist")

    with patch.object(
        SentenceTransformerEmbeddingProvider,
        "_load_model",
        side_effect=EmbeddingModelLoadError("model not found"),
    ):
        with pytest.raises(EmbeddingModelLoadError):
            await provider.generate_embeddings(["hello"])


@pytest.mark.anyio
async def test_missing_sentence_transformers_raises_model_load_error():
    """Verify a missing sentence-transformers install is reported clearly."""
    provider = SentenceTransformerEmbeddingProvider()

    with patch.dict("sys.modules", {"sentence_transformers": None}):
        with pytest.raises(EmbeddingModelLoadError, match="sentence-transformers is not installed"):
            await provider.generate_embeddings(["hello"])


@pytest.mark.anyio
async def test_inference_failure_raises_invalid_embedding_response():
    """Verify inference failures are wrapped in InvalidEmbeddingResponseError."""
    broken_encoder = MagicMock()
    broken_encoder.get_sentence_embedding_dimension.return_value = EXPECTED_DIMENSION
    broken_encoder.encode.side_effect = RuntimeError("CUDA out of memory")

    with patch.object(
        SentenceTransformerEmbeddingProvider, "_load_model", return_value=broken_encoder
    ):
        service = EmbeddingService()
        chunks = make_dummy_chunks("broken-doc", 1)
        with pytest.raises(InvalidEmbeddingResponseError, match="Failed to generate embeddings"):
            await service.generate_embeddings({"chunks": chunks})


# =====================================================================
# 7. TEST PROVIDER ABSTRACTION LAYER (CUSTOM PROVIDER INJECTION)
# =====================================================================

class CustomMockEmbeddingProvider(EmbeddingProvider):
    """A dummy provider to verify EmbeddingService behaves independently of any vendor."""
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
async def test_custom_provider_query_path_defaults_to_generate_embeddings():
    """Verify providers that don't override the query path still work unchanged."""
    service = EmbeddingService(provider=CustomMockEmbeddingProvider())
    vector = await service.generate_query_embedding("Hello")
    assert vector == [5.0] * 8


@pytest.mark.anyio
async def test_inconsistent_embedding_dimensions():
    """Verify EmbeddingService raises if vectors in a batch have inconsistent sizes."""
    ragged_encoder = MagicMock()
    ragged_encoder.get_sentence_embedding_dimension.return_value = 4
    ragged_encoder.encode.return_value = [
        [0.1, 0.2, 0.3, 0.4],
        [0.5, 0.6, 0.7],
    ]

    with patch.object(
        SentenceTransformerEmbeddingProvider, "_load_model", return_value=ragged_encoder
    ):
        service = EmbeddingService()
        chunks = make_dummy_chunks(doc_id="test-doc", count=2)
        with pytest.raises(InvalidEmbeddingResponseError, match="Inconsistent embedding dimensions"):
            await service.generate_embeddings({"chunks": chunks})


# =====================================================================
# 8. TEST QUERY EMBEDDING PATH (BGE INSTRUCTION PREFIX)
# =====================================================================

@pytest.mark.anyio
async def test_query_embedding_applies_bge_prefix(fake_encoder):
    """Verify search queries get the BGE retrieval instruction prefix."""
    service = EmbeddingService()
    vector = await service.generate_query_embedding("What is the leave policy?")

    assert len(vector) == EXPECTED_DIMENSION
    assert fake_encoder.encode_calls[0] == [
        DEFAULT_QUERY_PREFIX + "What is the leave policy?"
    ]


@pytest.mark.anyio
async def test_document_embedding_has_no_prefix(fake_encoder):
    """Verify passages are embedded raw — the prefix is query-side only."""
    chunks = make_dummy_chunks("prefix-doc", 1)
    service = EmbeddingService()
    await service.generate_embeddings({"chunks": chunks})

    assert fake_encoder.encode_calls[0] == [chunks[0].text]


@pytest.mark.anyio
async def test_query_prefix_can_be_disabled(fake_encoder):
    """Verify the query prefix is opt-out via constructor or env var."""
    provider = SentenceTransformerEmbeddingProvider(query_prefix="")
    service = EmbeddingService(provider=provider)
    await service.generate_query_embedding("plain query")

    assert fake_encoder.encode_calls[0] == ["plain query"]


# =====================================================================
# 9. OPT-IN INTEGRATION TEST AGAINST THE REAL LOCAL MODEL
# =====================================================================

@pytest.mark.anyio
@pytest.mark.skipif(
    os.getenv("RUN_REAL_EMBEDDING_TESTS") != "1",
    reason="Set RUN_REAL_EMBEDDING_TESTS=1 to download and run the real BGE model.",
)
async def test_real_model_produces_384_dimensional_vectors():
    """Integration check: the real BAAI/bge-small-en-v1.5 model returns 384-d vectors."""
    chunks = make_dummy_chunks("real-doc", 2)
    service = EmbeddingService()
    result = await service.generate_embeddings({"chunks": chunks})

    assert result.model == "BAAI/bge-small-en-v1.5"
    assert result.embedding_dimension == 384
    assert all(len(e.embedding) == 384 for e in result.embeddings)

    query_vector = await service.generate_query_embedding("chunk number 1")
    assert len(query_vector) == 384
