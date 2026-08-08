"""Unit tests for IngestionService.

Tests successful document ingestion, various failure modes, exception translation,
document_id propagation, rollback cleanup, logging constraints, and architectural boundaries.
"""

import sys
import os
import tempfile
import logging
from unittest.mock import AsyncMock, MagicMock, patch
import pytest

from app.rag.ingestion_service import IngestionService
from app.schemas.document import IngestionResult
from app.utils.exceptions import (
    IngestionError,
    PDFIngestionError,
    ChunkingIngestionError,
    EmbeddingIngestionError,
    VectorStoreIngestionError,
    PDFLoaderError,
    PDFCorruptedError,
    PDFOpenError,
    NoReadableTextError,
    ChunkingError,
    EmptyInputError,
    NoChunksGeneratedError,
    EmbeddingError,
    VectorStoreError,
    VectorStoreUpsertError,
    VectorStoreDeleteError,
)
from app.rag.embedding_service import EmbeddingResult, SingleEmbedding, EmbeddingChunkMetadata


@pytest.fixture
def temp_pdf():
    """Fixture to create a temporary PDF file to satisfy path existence check."""
    with tempfile.NamedTemporaryFile(suffix=".pdf", delete=False) as tmp:
        tmp.write(b"%PDF-1.4\n...")
        tmp_path = tmp.name
    yield tmp_path
    if os.path.exists(tmp_path):
        os.unlink(tmp_path)


@pytest.fixture
def mock_pdf_loader():
    return MagicMock()


@pytest.fixture
def mock_text_chunker():
    return MagicMock()


@pytest.fixture
def mock_embedding_service():
    return AsyncMock()


@pytest.fixture
def mock_vector_store():
    return AsyncMock()


@pytest.fixture
def ingestion_service(mock_pdf_loader, mock_text_chunker, mock_embedding_service, mock_vector_store):
    return IngestionService(
        pdf_loader=mock_pdf_loader,
        text_chunker=mock_text_chunker,
        embedding_service=mock_embedding_service,
        vector_store=mock_vector_store
    )


# =====================================================================
# 1. SUCCESS PATH
# =====================================================================

@pytest.mark.anyio
async def test_successful_ingestion(
    ingestion_service, temp_pdf, mock_pdf_loader, mock_text_chunker, mock_embedding_service, mock_vector_store
):
    document_id = "test-doc-123"
    source = "manual.pdf"

    # 1. Mock PDFLoader
    mock_pdf_loader.extract.return_value = {
        "document_id": document_id,
        "page_count": 5,
        "non_empty_page_count": 4,
        "character_count": 12000,
        "pages": [{"page": i, "text": f"text {i}", "character_count": 2400} for i in range(1, 6)],
        "text": "full text"
    }

    # 2. Mock TextChunker
    mock_text_chunker.chunk_document.return_value = {
        "chunk_count": 3,
        "chunks": [
            {
                "document_id": document_id,
                "chunk_id": f"chunk-{i}",
                "chunk_index": i,
                "page": i + 1,
                "text": f"chunk text {i}",
                "character_count": 100,
                "metadata": {
                    "document_id": document_id,
                    "page": i + 1,
                    "chunk_index": i,
                    "source": source
                }
            } for i in range(3)
        ]
    }

    # 3. Mock EmbeddingService
    single_embs = []
    for i in range(3):
        single_embs.append(
            SingleEmbedding(
                document_id=document_id,
                chunk_id=f"chunk-{i}",
                chunk_index=i,
                page=i + 1,
                text=f"chunk text {i}",
                character_count=100,
                embedding=[0.1] * 1536,
                metadata=EmbeddingChunkMetadata(
                    document_id=document_id,
                    page=i + 1,
                    chunk_index=i,
                    source=source
                )
            )
        )
    mock_embedding_service.generate_embeddings.return_value = EmbeddingResult(
        document_id=document_id,
        model="BAAI/bge-small-en-v1.5",
        embedding_dimension=1536,
        embedding_count=3,
        embeddings=single_embs
    )

    # Execute
    result = await ingestion_service.ingest(file_path=temp_pdf, document_id=document_id, source=source)

    # Assertions
    assert isinstance(result, IngestionResult)
    assert result.success is True
    assert result.document_id == document_id
    assert result.filename == source
    assert result.status == "completed"
    assert result.page_count == 5
    assert result.non_empty_page_count == 4
    assert result.character_count == 12000
    assert result.chunk_count == 3
    assert result.embedding_count == 3
    assert result.vector_count == 3
    assert result.embedding_model == "BAAI/bge-small-en-v1.5"
    assert result.embedding_dimension == 1536
    assert result.duration_ms > 0

    # Verify calls
    mock_pdf_loader.extract.assert_called_once_with(document_id=document_id, file_path=temp_pdf)
    mock_text_chunker.chunk_document.assert_called_once_with(
        mock_pdf_loader.extract.return_value, source=source
    )
    mock_embedding_service.generate_embeddings.assert_called_once_with(
        mock_text_chunker.chunk_document.return_value
    )
    # Check that delete was called before upsert for idempotency
    mock_vector_store.delete.assert_called_once_with(document_id)
    mock_vector_store.upsert.assert_called_once_with(
        mock_embedding_service.generate_embeddings.return_value
    )


# =====================================================================
# 2. FILE DOES NOT EXIST
# =====================================================================

@pytest.mark.anyio
async def test_ingest_file_not_found(ingestion_service):
    with pytest.raises(PDFIngestionError) as exc_info:
        await ingestion_service.ingest(
            file_path="non_existent_file.pdf",
            document_id="doc-123",
            source="manual.pdf"
        )
    assert "does not exist" in str(exc_info.value)


# =====================================================================
# 3. PDFLOADER FAILURE & NO READABLE TEXT
# =====================================================================

@pytest.mark.anyio
async def test_pdf_extraction_failure(ingestion_service, temp_pdf, mock_pdf_loader):
    # Mock PDFLoader raising a PDFLoaderError subclass
    mock_pdf_loader.extract.side_effect = PDFOpenError("Cannot open PDF file.")

    with pytest.raises(PDFIngestionError) as exc_info:
        await ingestion_service.ingest(file_path=temp_pdf, document_id="doc-123", source="manual.pdf")
    
    assert "PDF extraction failed" in str(exc_info.value)
    # Check exception chaining
    assert isinstance(exc_info.value.__cause__, PDFOpenError)


@pytest.mark.anyio
async def test_pdf_no_readable_text(ingestion_service, temp_pdf, mock_pdf_loader):
    # Mock PDFLoader raising NoReadableTextError
    mock_pdf_loader.extract.side_effect = NoReadableTextError("No readable text exists in the PDF.")

    with pytest.raises(PDFIngestionError) as exc_info:
        await ingestion_service.ingest(file_path=temp_pdf, document_id="doc-123", source="manual.pdf")
    
    assert "PDF extraction failed" in str(exc_info.value)
    assert isinstance(exc_info.value.__cause__, NoReadableTextError)


# =====================================================================
# 4. CHUNKING FAILURE & EMPTY CHUNK RESULT
# =====================================================================

@pytest.mark.anyio
async def test_chunking_failure(ingestion_service, temp_pdf, mock_pdf_loader, mock_text_chunker):
    mock_pdf_loader.extract.return_value = {"document_id": "doc-123", "text": "some text"}
    mock_text_chunker.chunk_document.side_effect = EmptyInputError("Input document contains empty text.")

    with pytest.raises(ChunkingIngestionError) as exc_info:
        await ingestion_service.ingest(file_path=temp_pdf, document_id="doc-123", source="manual.pdf")

    assert "Text chunking failed" in str(exc_info.value)
    assert isinstance(exc_info.value.__cause__, EmptyInputError)


@pytest.mark.anyio
async def test_empty_chunk_result(ingestion_service, temp_pdf, mock_pdf_loader, mock_text_chunker):
    mock_pdf_loader.extract.return_value = {"document_id": "doc-123", "text": "some text"}
    mock_text_chunker.chunk_document.side_effect = NoChunksGeneratedError("No chunks were generated.")

    with pytest.raises(ChunkingIngestionError) as exc_info:
        await ingestion_service.ingest(file_path=temp_pdf, document_id="doc-123", source="manual.pdf")

    assert "Text chunking failed" in str(exc_info.value)
    assert isinstance(exc_info.value.__cause__, NoChunksGeneratedError)


# =====================================================================
# 5. EMBEDDING FAILURE
# =====================================================================

@pytest.mark.anyio
async def test_embedding_failure(ingestion_service, temp_pdf, mock_pdf_loader, mock_text_chunker, mock_embedding_service):
    mock_pdf_loader.extract.return_value = {"document_id": "doc-123"}
    mock_text_chunker.chunk_document.return_value = {"chunk_count": 1}
    mock_embedding_service.generate_embeddings.side_effect = EmbeddingError("API Key missing.")

    with pytest.raises(EmbeddingIngestionError) as exc_info:
        await ingestion_service.ingest(file_path=temp_pdf, document_id="doc-123", source="manual.pdf")

    assert "Embedding generation failed" in str(exc_info.value)
    assert isinstance(exc_info.value.__cause__, EmbeddingError)


# =====================================================================
# 6. VECTORSTORE FAILURE & CLEANUP / ROLLBACK
# =====================================================================

@pytest.mark.anyio
async def test_vector_store_upsert_failure_triggers_cleanup(
    ingestion_service, temp_pdf, mock_pdf_loader, mock_text_chunker, mock_embedding_service, mock_vector_store
):
    document_id = "test-doc-123"
    
    mock_pdf_loader.extract.return_value = {"document_id": document_id}
    mock_text_chunker.chunk_document.return_value = {"chunk_count": 1}
    
    emb_res = EmbeddingResult(
        document_id=document_id,
        model="model-1",
        embedding_dimension=1536,
        embedding_count=1,
        embeddings=[
            SingleEmbedding(
                document_id=document_id,
                chunk_id="chunk-1",
                chunk_index=0,
                page=1,
                text="chunk",
                character_count=5,
                embedding=[0.1] * 1536,
                metadata=EmbeddingChunkMetadata(document_id=document_id, page=1, chunk_index=0, source="manual.pdf")
            )
        ]
    )
    mock_embedding_service.generate_embeddings.return_value = emb_res
    
    # Mock upsert failure
    upsert_exc = VectorStoreUpsertError("Pinecone connection lost.")
    mock_vector_store.upsert.side_effect = upsert_exc

    with pytest.raises(VectorStoreIngestionError) as exc_info:
        await ingestion_service.ingest(file_path=temp_pdf, document_id=document_id, source="manual.pdf")

    assert "Vector store upsert failed" in str(exc_info.value)
    assert isinstance(exc_info.value.__cause__, VectorStoreUpsertError)

    # Verify delete was called twice (once before upsert, once during rollback cleanup)
    assert mock_vector_store.delete.call_count == 2
    mock_vector_store.delete.assert_called_with(document_id)


@pytest.mark.anyio
async def test_cleanup_failure_does_not_mask_original_upsert_error(
    ingestion_service, temp_pdf, mock_pdf_loader, mock_text_chunker, mock_embedding_service, mock_vector_store
):
    document_id = "test-doc-123"
    mock_pdf_loader.extract.return_value = {"document_id": document_id}
    mock_text_chunker.chunk_document.return_value = {"chunk_count": 1}
    
    emb_res = EmbeddingResult(
        document_id=document_id,
        model="model-1",
        embedding_dimension=1536,
        embedding_count=1,
        embeddings=[
            SingleEmbedding(
                document_id=document_id,
                chunk_id="chunk-1",
                chunk_index=0,
                page=1,
                text="chunk",
                character_count=5,
                embedding=[0.1] * 1536,
                metadata=EmbeddingChunkMetadata(document_id=document_id, page=1, chunk_index=0, source="manual.pdf")
            )
        ]
    )
    mock_embedding_service.generate_embeddings.return_value = emb_res
    
    # Mock pre-upsert delete to succeed, upsert to fail, and post-upsert rollback delete to fail
    mock_vector_store.delete.side_effect = [None, VectorStoreDeleteError("Cleanup delete failed.")]
    mock_vector_store.upsert.side_effect = VectorStoreUpsertError("Original upsert failure.")

    with patch('app.rag.ingestion_service.logger') as mock_logger:
        with pytest.raises(VectorStoreIngestionError) as exc_info:
            await ingestion_service.ingest(file_path=temp_pdf, document_id=document_id, source="manual.pdf")

        # Verify original error is raised
        assert "Original upsert failure" in str(exc_info.value.__cause__)
        # Verify ingestion_cleanup_failed log was outputted
        mock_logger.error.assert_any_call(
            "ingestion_cleanup_failed | document_id=%s | error_type=%s | reason=%s",
            document_id,
            "VectorStoreDeleteError",
            "Cleanup delete failed."
        )


@pytest.mark.anyio
async def test_re_ingestion_deletes_existing_vectors_before_new_upsert(
    ingestion_service, temp_pdf, mock_pdf_loader, mock_text_chunker, mock_embedding_service, mock_vector_store
):
    document_id = "test-doc-123"
    mock_pdf_loader.extract.return_value = {"document_id": document_id}
    mock_text_chunker.chunk_document.return_value = {"chunk_count": 1}
    
    emb_res = EmbeddingResult(
        document_id=document_id,
        model="model-1",
        embedding_dimension=1536,
        embedding_count=1,
        embeddings=[
            SingleEmbedding(
                document_id=document_id,
                chunk_id="chunk-1",
                chunk_index=0,
                page=1,
                text="chunk",
                character_count=5,
                embedding=[0.1] * 1536,
                metadata=EmbeddingChunkMetadata(document_id=document_id, page=1, chunk_index=0, source="manual.pdf")
            )
        ]
    )
    mock_embedding_service.generate_embeddings.return_value = emb_res

    await ingestion_service.ingest(file_path=temp_pdf, document_id=document_id, source="manual.pdf")

    # Verify delete was called before upsert
    mock_vector_store.delete.assert_called_once_with(document_id)
    # Check that delete was called before upsert (mock call order)
    calls = mock_vector_store.mock_calls
    # Delete is the first call, upsert is the second
    assert calls[0][0] == 'delete'
    assert calls[1][0] == 'upsert'


# =====================================================================
# 6b. MISSING PINECONE NAMESPACE DURING INGESTION
#
# These wire a real PineconeVectorStore (with the Pinecone SDK mocked out — no
# network calls) into IngestionService, so the namespace handling is exercised
# through the actual pipeline rather than a stubbed vector store.
# =====================================================================

def _namespace_not_found_error():
    """Builds the real SDK exception Pinecone raises for an absent namespace."""
    from pinecone.exceptions import NotFoundException

    return NotFoundException(
        message="Namespace not found",
        status_code=404,
        error_code="NOT_FOUND",
        body={"error": {"code": "NOT_FOUND", "message": "Namespace not found"}},
    )


@pytest.fixture
def real_vector_store(monkeypatch):
    """A real PineconeVectorStore backed by a mocked Pinecone SDK client."""
    from app.rag.vector_store import PineconeVectorStore

    monkeypatch.setenv("PINECONE_API_KEY", "test-env-key")
    monkeypatch.setenv("PINECONE_INDEX_NAME", "test-env-index")

    with patch("app.rag.vector_store.Pinecone") as mock_class:
        mock_client = MagicMock()
        mock_index = MagicMock()
        idx = MagicMock()
        idx.name = "test-env-index"
        mock_client.list_indexes.return_value = [idx]
        mock_client.Index.return_value = mock_index
        mock_class.return_value = mock_client

        store = PineconeVectorStore()
        yield store, mock_index


def _make_embedding_result(document_id: str) -> EmbeddingResult:
    """Single-chunk EmbeddingResult using the project's 384-dimension vectors."""
    return EmbeddingResult(
        document_id=document_id,
        model="BAAI/bge-small-en-v1.5",
        embedding_dimension=384,
        embedding_count=1,
        embeddings=[
            SingleEmbedding(
                document_id=document_id,
                chunk_id="chunk-1",
                chunk_index=0,
                page=1,
                text="chunk",
                character_count=5,
                embedding=[0.1] * 384,
                metadata=EmbeddingChunkMetadata(
                    document_id=document_id, page=1, chunk_index=0, source="manual.pdf"
                ),
            )
        ],
    )


@pytest.mark.anyio
async def test_missing_namespace_during_pre_upsert_delete_does_not_fail_ingestion(
    temp_pdf, mock_pdf_loader, mock_text_chunker, mock_embedding_service, real_vector_store
):
    """First ingestion into an absent namespace must succeed, not raise VectorStoreIngestionError."""
    store, mock_index = real_vector_store
    document_id = "first-ingestion-doc"

    mock_pdf_loader.extract.return_value = {
        "document_id": document_id,
        "page_count": 1,
        "non_empty_page_count": 1,
        "character_count": 5,
    }
    mock_text_chunker.chunk_document.return_value = {"chunk_count": 1}
    mock_embedding_service.generate_embeddings.return_value = _make_embedding_result(document_id)

    # The namespace does not exist yet, so the pre-upsert cleanup 404s.
    mock_index.delete.side_effect = _namespace_not_found_error()

    service = IngestionService(
        pdf_loader=mock_pdf_loader,
        text_chunker=mock_text_chunker,
        embedding_service=mock_embedding_service,
        vector_store=store,
    )

    result = await service.ingest(file_path=temp_pdf, document_id=document_id, source="manual.pdf")

    # Ingestion completed rather than failing with "Failed to store document vectors".
    assert result.success is True
    assert result.status == "completed"
    assert result.document_id == document_id
    assert result.vector_count == 1
    assert result.embedding_dimension == 384

    # The embedding -> delete -> upsert sequence is intact: cleanup was still
    # attempted, and the upsert still ran afterwards.
    mock_index.delete.assert_called_once_with(filter={"document_id": {"$eq": document_id}})
    assert mock_index.upsert.call_count == 1
    assert [c[0] for c in mock_index.method_calls] == ["delete", "upsert"]


@pytest.mark.anyio
async def test_rollback_still_runs_when_upsert_fails_after_missing_namespace(
    temp_pdf, mock_pdf_loader, mock_text_chunker, mock_embedding_service, real_vector_store
):
    """A tolerated namespace 404 must not disable rollback on a genuine upsert failure."""
    store, mock_index = real_vector_store
    document_id = "rollback-doc"

    mock_pdf_loader.extract.return_value = {
        "document_id": document_id,
        "page_count": 1,
        "non_empty_page_count": 1,
        "character_count": 5,
    }
    mock_text_chunker.chunk_document.return_value = {"chunk_count": 1}
    mock_embedding_service.generate_embeddings.return_value = _make_embedding_result(document_id)

    mock_index.delete.side_effect = _namespace_not_found_error()
    mock_index.upsert.side_effect = Exception("Write quota exceeded")

    service = IngestionService(
        pdf_loader=mock_pdf_loader,
        text_chunker=mock_text_chunker,
        embedding_service=mock_embedding_service,
        vector_store=store,
    )

    with pytest.raises(VectorStoreIngestionError) as exc_info:
        await service.ingest(file_path=temp_pdf, document_id=document_id, source="manual.pdf")

    # The upsert failure is preserved as the root cause.
    assert "Vector store upsert failed" in str(exc_info.value)
    assert isinstance(exc_info.value.__cause__, VectorStoreUpsertError)
    assert "Write quota exceeded" in str(exc_info.value.__cause__)

    # Rollback delete was still attempted after the failed upsert.
    assert mock_index.delete.call_count == 2
    assert [c[0] for c in mock_index.method_calls] == ["delete", "upsert", "delete"]


@pytest.mark.anyio
async def test_upsert_error_stays_root_cause_when_rollback_delete_genuinely_fails(
    temp_pdf, mock_pdf_loader, mock_text_chunker, mock_embedding_service, real_vector_store
):
    """A missing namespace pre-upsert plus a genuine rollback failure must not mask the upsert error."""
    store, mock_index = real_vector_store
    document_id = "rollback-fail-doc"

    mock_pdf_loader.extract.return_value = {
        "document_id": document_id,
        "page_count": 1,
        "non_empty_page_count": 1,
        "character_count": 5,
    }
    mock_text_chunker.chunk_document.return_value = {"chunk_count": 1}
    mock_embedding_service.generate_embeddings.return_value = _make_embedding_result(document_id)

    # Pre-upsert delete: tolerated 404. Rollback delete: genuine 500 -> must raise internally.
    from pinecone.exceptions import ServiceException

    mock_index.delete.side_effect = [
        _namespace_not_found_error(),
        ServiceException(message="Internal server error", status_code=500),
    ]
    mock_index.upsert.side_effect = Exception("Original upsert failure")

    service = IngestionService(
        pdf_loader=mock_pdf_loader,
        text_chunker=mock_text_chunker,
        embedding_service=mock_embedding_service,
        vector_store=store,
    )

    with patch("app.rag.ingestion_service.logger") as mock_logger:
        with pytest.raises(VectorStoreIngestionError) as exc_info:
            await service.ingest(file_path=temp_pdf, document_id=document_id, source="manual.pdf")

        # Original upsert failure remains the primary/root failure.
        assert "Vector store upsert failed" in str(exc_info.value)
        assert "Original upsert failure" in str(exc_info.value.__cause__)

        # The rollback failure was logged, not raised.
        logged = [str(call) for call in mock_logger.error.call_args_list]
        assert any("ingestion_cleanup_failed" in entry for entry in logged)

    assert mock_index.delete.call_count == 2


# =====================================================================
# 7. LOGGING SECURITY & CONSTRAINTS
# =====================================================================

@pytest.mark.anyio
async def test_logging_security(
    ingestion_service, temp_pdf, mock_pdf_loader, mock_text_chunker, mock_embedding_service, mock_vector_store
):
    document_id = "test-doc-123"
    source = "confidential_spec.pdf"
    sensitive_text = "CLASSIFIED DATA: The password is swordfish"
    
    mock_pdf_loader.extract.return_value = {
        "document_id": document_id,
        "page_count": 1,
        "non_empty_page_count": 1,
        "character_count": len(sensitive_text),
        "pages": [{"page": 1, "text": sensitive_text, "character_count": len(sensitive_text)}],
        "text": sensitive_text
    }
    
    mock_text_chunker.chunk_document.return_value = {
        "chunk_count": 1,
        "chunks": [
            {
                "document_id": document_id,
                "chunk_id": "chunk-1",
                "chunk_index": 0,
                "page": 1,
                "text": sensitive_text,
                "character_count": len(sensitive_text),
                "metadata": {
                    "document_id": document_id,
                    "page": 1,
                    "chunk_index": 0,
                    "source": source
                }
            }
        ]
    }
    
    emb_res = EmbeddingResult(
        document_id=document_id,
        model="model-1",
        embedding_dimension=1536,
        embedding_count=1,
        embeddings=[
            SingleEmbedding(
                document_id=document_id,
                chunk_id="chunk-1",
                chunk_index=0,
                page=1,
                text=sensitive_text,
                character_count=len(sensitive_text),
                embedding=[0.1] * 1536,
                metadata=EmbeddingChunkMetadata(document_id=document_id, page=1, chunk_index=0, source=source)
            )
        ]
    )
    mock_embedding_service.generate_embeddings.return_value = emb_res

    with patch('app.rag.ingestion_service.logger') as mock_logger:
        await ingestion_service.ingest(file_path=temp_pdf, document_id=document_id, source=source)

        # Inspect all calls to the logger and verify the sensitive text is never in the arguments
        for call in mock_logger.info.call_args_list:
            log_str = str(call)
            assert "CLASSIFIED" not in log_str
            assert "swordfish" not in log_str



# =====================================================================
# 8. ARCHITECTURAL BOUNDARY TESTS
# =====================================================================

def test_architectural_imports():
    """Verify ingestion_service.py and endpoints/documents.py do not import openai or pinecone."""
    # Ensure they are not imported in the actual files
    import app.rag.ingestion_service as ingestion_mod
    import app.api.v1.endpoints.documents as docs_mod

    # We inspect modules to make sure openai/pinecone are not imported
    # We can inspect sys.modules after loading them or do a textual check,
    # but the simplest way is to check the module dictionaries
    ingestion_file = os.path.abspath(ingestion_mod.__file__)
    docs_file = os.path.abspath(docs_mod.__file__)

    with open(ingestion_file, 'r', encoding='utf-8') as f:
        ingestion_code = f.read()
    with open(docs_file, 'r', encoding='utf-8') as f:
        docs_code = f.read()

    assert "import openai" not in ingestion_code
    assert "from openai" not in ingestion_code
    assert "import pinecone" not in ingestion_code
    assert "from pinecone" not in ingestion_code
    assert "import FastAPI" not in ingestion_code
    assert "from fastapi import FastAPI" not in ingestion_code

    assert "import openai" not in docs_code
    assert "from openai" not in docs_code
    assert "import pinecone" not in docs_code
    assert "from pinecone" not in docs_code
