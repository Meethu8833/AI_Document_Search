import os
import pytest
from unittest.mock import MagicMock, patch
from typing import List

from app.rag.vector_store import PineconeVectorStore, SearchResult
from app.rag.embedding_service import EmbeddingResult, SingleEmbedding, EmbeddingChunkMetadata
from app.utils.exceptions import (
    VectorStoreMissingAPIKeyError,
    VectorStoreMissingIndexError,
    VectorStoreConnectionError,
    VectorStoreUpsertError,
    VectorStoreQueryError,
    VectorStoreDeleteError,
)


@pytest.fixture(autouse=True)
def mock_env(monkeypatch):
    """Ensure mock environment variables are set for Pinecone configuration."""
    monkeypatch.setenv("PINECONE_API_KEY", "test-env-key")
    monkeypatch.setenv("PINECONE_INDEX_NAME", "test-env-index")
    monkeypatch.setenv("PINECONE_CLOUD", "aws")
    monkeypatch.setenv("PINECONE_REGION", "us-east-1")


@pytest.fixture
def mock_pinecone():
    """Mocks the Pinecone client, list_indexes, and Index."""
    with patch("app.rag.vector_store.Pinecone") as mock_class:
        mock_client = MagicMock()
        mock_index = MagicMock()
        
        # Setup list_indexes response containing 'test-env-index' and 'test-custom-index'
        idx_env = MagicMock()
        idx_env.name = "test-env-index"
        idx_custom = MagicMock()
        idx_custom.name = "test-custom-index"
        mock_client.list_indexes.return_value = [idx_env, idx_custom]
        mock_client.Index.return_value = mock_index
        mock_class.return_value = mock_client
        
        yield {
            "class": mock_class,
            "client": mock_client,
            "index": mock_index
        }


def make_embedding_result(doc_id: str, count: int) -> EmbeddingResult:
    """Helper to construct dummy EmbeddingResult instances."""
    embeddings = []
    for i in range(count):
        meta = EmbeddingChunkMetadata(
            document_id=doc_id,
            page=1 + (i // 5),
            chunk_index=i,
            source="document.pdf"
        )
        single = SingleEmbedding(
            document_id=doc_id,
            chunk_id=f"chunk-{doc_id}-{i}",
            chunk_index=i,
            page=1 + (i // 5),
            text=f"Sample text content for chunk {i}",
            character_count=len(f"Sample text content for chunk {i}"),
            embedding=[0.1 * i, 0.2 * i, 0.3 * i],
            metadata=meta
        )
        embeddings.append(single)
        
    return EmbeddingResult(
        document_id=doc_id,
        model="text-embedding-3-small",
        embedding_dimension=3,
        embedding_count=count,
        embeddings=embeddings
    )


# =====================================================================
# 1. TEST CONFIGURATION & INITIALIZATION
# =====================================================================

def test_initialization_from_env(mock_pinecone):
    """Verify that configuration is correctly loaded from environment variables."""
    store = PineconeVectorStore()
    assert store._api_key == "test-env-key"
    assert store._index_name == "test-env-index"
    assert store._cloud == "aws"
    assert store._region == "us-east-1"
    
    mock_pinecone["class"].assert_called_once_with(api_key="test-env-key")
    mock_pinecone["client"].Index.assert_called_once_with("test-env-index")


def test_initialization_overrides(mock_pinecone):
    """Verify that constructor arguments override environment variables."""
    store = PineconeVectorStore(
        api_key="custom-key",
        index_name="test-custom-index",
        cloud="gcp",
        region="us-central1"
    )
    assert store._api_key == "custom-key"
    assert store._index_name == "test-custom-index"
    assert store._cloud == "gcp"
    assert store._region == "us-central1"
    
    mock_pinecone["class"].assert_called_once_with(api_key="custom-key")
    mock_pinecone["client"].Index.assert_called_once_with("test-custom-index")


# =====================================================================
# 2. TEST EXCEPTION HANDLING DURING INITIALIZATION
# =====================================================================

def test_missing_api_key(monkeypatch):
    """Verify exception is raised when API key is missing."""
    monkeypatch.delenv("PINECONE_API_KEY")
    with pytest.raises(VectorStoreMissingAPIKeyError):
         PineconeVectorStore()


def test_missing_index_name(monkeypatch):
    """Verify exception is raised when index name is missing."""
    monkeypatch.delenv("PINECONE_INDEX_NAME")
    monkeypatch.delenv("PINECONE_INDEX", raising=False)
    with pytest.raises(VectorStoreMissingIndexError):
         PineconeVectorStore()


def test_index_does_not_exist(mock_pinecone):
    """Verify exception is raised when index name is not in list_indexes."""
    mock_pinecone["client"].list_indexes.return_value = []
    with pytest.raises(VectorStoreMissingIndexError, match="does not exist"):
        PineconeVectorStore()


def test_connection_error_client_init(mock_pinecone):
    """Verify exception is raised when client initialization fails."""
    mock_pinecone["class"].side_effect = Exception("Network timeout")
    with pytest.raises(VectorStoreConnectionError, match="Failed to initialize"):
        PineconeVectorStore()


def test_connection_error_index_access(mock_pinecone):
    """Verify exception is raised when Index access or list_indexes fails."""
    mock_pinecone["client"].list_indexes.side_effect = Exception("API Server down")
    with pytest.raises(VectorStoreConnectionError, match="Failed to connect"):
        PineconeVectorStore()


# =====================================================================
# 3. TEST UPSERT FUNCTIONALITY (successful & error path, batching)
# =====================================================================

@pytest.mark.anyio
async def test_successful_upsert_batching(mock_pinecone):
    """Verify successful upsert with correct batch sizes and metadata formatting."""
    store = PineconeVectorStore()
    
    # 120 elements to test batching (should trigger two batches: 100 + 20)
    result = make_embedding_result(doc_id="doc-123", count=120)
    
    await store.upsert(result)
    
    # Check that index.upsert was called exactly 2 times
    assert mock_pinecone["index"].upsert.call_count == 2
    
    # Verify contents of first call (batch of 100)
    first_call_args = mock_pinecone["index"].upsert.call_args_list[0]
    first_batch = first_call_args.kwargs["vectors"]
    assert len(first_batch) == 100
    
    # Verify metadata fields are preserved correctly
    vector_0 = first_batch[0]
    assert vector_0["id"] == "chunk-doc-123-0"
    assert vector_0["values"] == [0.0, 0.0, 0.0]
    
    meta = vector_0["metadata"]
    assert meta["document_id"] == "doc-123"
    assert meta["chunk_id"] == "chunk-doc-123-0"
    assert meta["chunk_index"] == 0
    assert meta["page"] == 1
    assert meta["source"] == "document.pdf"
    assert meta["text"] == "Sample text content for chunk 0"
    assert meta["character_count"] == len("Sample text content for chunk 0")

    # Verify second batch has remaining 20 elements
    second_call_args = mock_pinecone["index"].upsert.call_args_list[1]
    second_batch = second_call_args.kwargs["vectors"]
    assert len(second_batch) == 20


@pytest.mark.anyio
async def test_upsert_failure_raises_exception(mock_pinecone):
    """Verify upsert failures raise VectorStoreUpsertError."""
    store = PineconeVectorStore()
    mock_pinecone["index"].upsert.side_effect = Exception("Write quota exceeded")
    
    result = make_embedding_result(doc_id="doc-123", count=10)
    
    with pytest.raises(VectorStoreUpsertError, match="Failed to upsert"):
        await store.upsert(result)


# =====================================================================
# 4. TEST DELETE FUNCTIONALITY (successful & error path)
# =====================================================================

@pytest.mark.anyio
async def test_successful_delete(mock_pinecone):
    """Verify delete executes index deletion using correct document_id filter."""
    store = PineconeVectorStore()
    
    await store.delete(document_id="doc-789")
    
    mock_pinecone["index"].delete.assert_called_once_with(
        filter={"document_id": {"$eq": "doc-789"}}
    )


@pytest.mark.anyio
async def test_delete_failure_raises_exception(mock_pinecone):
    """Verify delete failures raise VectorStoreDeleteError."""
    store = PineconeVectorStore()
    mock_pinecone["index"].delete.side_effect = Exception("Delete request failed")
    
    with pytest.raises(VectorStoreDeleteError, match="Failed to delete"):
        await store.delete(document_id="doc-789")


# =====================================================================
# 5. TEST SIMILARITY QUERY (successful & error path)
# =====================================================================

@pytest.mark.anyio
async def test_successful_query_and_metadata_preservation(mock_pinecone):
    """Verify query parameters are sent, and results preserve metadata and scores."""
    store = PineconeVectorStore()
    
    # Mock return matches structure
    class MockMatch:
        def __init__(self, match_id, score, metadata):
            self.id = match_id
            self.score = score
            self.metadata = metadata

    class MockQueryResponse:
        def __init__(self, matches):
            self.matches = matches

    mock_match_1 = MockMatch(
        match_id="chunk-1",
        score=0.95,
        metadata={
            "document_id": "doc-abc",
            "page": 2,
            "text": "This is page two matched text.",
            "source": "manual.pdf",
            "chunk_index": 4,
            "character_count": 30
        }
    )
    
    mock_pinecone["index"].query.return_value = MockQueryResponse(matches=[mock_match_1])
    
    results = await store.query(
        query_embedding=[0.1, 0.2, 0.3],
        top_k=5,
        filter={"page": 2}
    )
    
    # Assert query call arguments
    mock_pinecone["index"].query.assert_called_once_with(
        vector=[0.1, 0.2, 0.3],
        top_k=5,
        filter={"page": 2},
        include_metadata=True
    )
    
    # Assert return types and content mapping
    assert len(results) == 1
    res = results[0]
    assert isinstance(res, SearchResult)
    assert res.score == 0.95
    assert res.chunk_id == "chunk-1"
    assert res.document_id == "doc-abc"
    assert res.page == 2
    assert res.text == "This is page two matched text."
    assert res.metadata["source"] == "manual.pdf"
    assert res.metadata["chunk_index"] == 4


@pytest.mark.anyio
async def test_query_failure_raises_exception(mock_pinecone):
    """Verify query failures raise VectorStoreQueryError."""
    store = PineconeVectorStore()
    mock_pinecone["index"].query.side_effect = Exception("Read timed out")
    
    with pytest.raises(VectorStoreQueryError, match="Failed to query"):
        await store.query(query_embedding=[0.1, 0.2, 0.3], top_k=5)


@pytest.mark.anyio
async def test_pinecone_vector_store_dimension_agnostic(mock_pinecone):
    """Verify PineconeVectorStore does not hardcode or validate vector dimensions.
    
    It should accept vectors of any dimension (e.g., 5 or 3072) and pass them
    directly to the Pinecone index without raising errors.
    """
    store = PineconeVectorStore()
    
    # 1. Test Query with dimension 5
    mock_pinecone["index"].query.return_value = MagicMock(matches=[])
    await store.query(query_embedding=[0.1, 0.2, 0.3, 0.4, 0.5], top_k=2)
    mock_pinecone["index"].query.assert_called_with(
        vector=[0.1, 0.2, 0.3, 0.4, 0.5],
        top_k=2,
        filter=None,
        include_metadata=True
    )
    
    # 2. Test Upsert with dimension 5
    dummy_result = make_embedding_result(doc_id="doc-dyn-dim", count=1)
    # The helper creates vectors of size 3, let's change it to size 5
    dummy_result.embeddings[0].embedding = [0.1, 0.2, 0.3, 0.4, 0.5]
    await store.upsert(dummy_result)
    
    # Verify the values passed to Pinecone match our custom dimension vector
    called_vectors = mock_pinecone["index"].upsert.call_args[1]["vectors"]
    assert len(called_vectors[0]["values"]) == 5
    assert called_vectors[0]["values"] == [0.1, 0.2, 0.3, 0.4, 0.5]

