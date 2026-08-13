"""Orchestrator service for the document ingestion pipeline.

Coordinates PDF text extraction, text chunking, embedding generation,
and vector database upsert operations while handling idempotency, timing,
safe logging, and clean rollback on failures.
"""

import logging
import os
import time
from pathlib import Path

from app.schemas.document import IngestionResult
from app.utils.exceptions import (
    PDFIngestionError,
    ChunkingIngestionError,
    EmbeddingIngestionError,
    VectorStoreIngestionError,
    PDFLoaderError,
    ChunkingError,
    EmbeddingError,
    VectorStoreError,
    IngestionError,
)

logger = logging.getLogger(__name__)


class IngestionService:
    """Service responsible for coordinating the document ingestion pipeline."""

    def __init__(
        self,
        pdf_loader,
        text_chunker,
        embedding_service,
        vector_store,
    ) -> None:
        """Initialize IngestionService with dependencies.

        Args:
            pdf_loader: Instance of PDFLoader service.
            text_chunker: Instance of TextChunker service.
            embedding_service: Instance of EmbeddingService.
            vector_store: Instance of VectorStore service.
        """
        self.pdf_loader = pdf_loader
        self.text_chunker = text_chunker
        self.embedding_service = embedding_service
        self.vector_store = vector_store

    async def ingest(
        self,
        file_path: str,
        document_id: str,
        source: str | None = None,
        owner_id: str | None = None
    ) -> IngestionResult:
        """Ingests a document through extraction, chunking, embedding, and vector upsert.

        Args:
            file_path: Physical path to the saved PDF document on disk.
            document_id: Canonical UUID string representing the document.
            source: Original filename or user-facing source descriptor.
            owner_id: Who the document belongs to, from ``Caller.owner_key``.
                Stamped onto every vector so retrieval can be scoped to one
                caller. None leaves the vectors unowned, and therefore
                unreachable through the owner-filtered query path.

        Returns:
            IngestionResult: Object containing ingestion statistics and status.

        Raises:
            PDFIngestionError: If file validation or text extraction fails.
            ChunkingIngestionError: If document text chunking fails.
            EmbeddingIngestionError: If embedding generation fails.
            VectorStoreIngestionError: If vector store deletion or upsert fails.
        """
        start_time = time.perf_counter()
        
        # 1. Validate file existence and path type
        path = Path(file_path)
        if not path.exists() or not path.is_file():
            error_msg = f"PDF file does not exist or is not a regular file at: {file_path}"
            logger.error("Ingestion failed: %s", error_msg)
            raise PDFIngestionError(error_msg)

        file_size = None
        try:
            file_size = path.stat().st_size
        except OSError:
            pass

        # 2. Log ingestion_started
        logger.info(
            "ingestion_started | document_id=%s | source=%s | owner_id=%s | file_size=%s",
            document_id,
            source or "unknown",
            owner_id or "none",
            f"{file_size} bytes" if file_size is not None else "unknown",
        )

        try:
            # 3. PDF Extraction
            try:
                extraction_result = self.pdf_loader.extract(
                    document_id=document_id,
                    file_path=file_path
                )
            except PDFLoaderError as exc:
                logger.error("ingestion_failed | stage=pdf_extraction | document_id=%s | reason=%s", document_id, str(exc))
                raise PDFIngestionError(f"PDF extraction failed: {str(exc)}") from exc
            except Exception as exc:
                logger.error("ingestion_failed | stage=pdf_extraction | document_id=%s | reason=unexpected: %s", document_id, str(exc))
                raise PDFIngestionError(f"Unexpected error during PDF extraction: {str(exc)}") from exc

            # 4. Log pdf_extraction_completed
            page_count = extraction_result.get("page_count", 0)
            non_empty_page_count = extraction_result.get("non_empty_page_count", 0)
            character_count = extraction_result.get("character_count", 0)
            logger.info(
                "pdf_extraction_completed | document_id=%s | page_count=%d | non_empty_page_count=%d | character_count=%d",
                document_id,
                page_count,
                non_empty_page_count,
                character_count
            )

            # 5. Text Chunking
            try:
                chunking_result = self.text_chunker.chunk_document(
                    extraction_result,
                    source=source or "unknown"
                )
            except ChunkingError as exc:
                logger.error("ingestion_failed | stage=chunking | document_id=%s | reason=%s", document_id, str(exc))
                raise ChunkingIngestionError(f"Text chunking failed: {str(exc)}") from exc
            except Exception as exc:
                logger.error("ingestion_failed | stage=chunking | document_id=%s | reason=unexpected: %s", document_id, str(exc))
                raise ChunkingIngestionError(f"Unexpected error during text chunking: {str(exc)}") from exc

            # 6. Log chunking_completed
            chunk_count = chunking_result.get("chunk_count", 0)
            logger.info(
                "chunking_completed | document_id=%s | chunk_count=%d",
                document_id,
                chunk_count
            )

            # 7. Embedding Generation
            try:
                embedding_result = await self.embedding_service.generate_embeddings(
                    chunking_result
                )
                # Set here rather than passed into generate_embeddings: the
                # embedding layer derives its fields from the chunks and has no
                # notion of who is uploading. Ownership is the ingestion
                # pipeline's concern, and this is the last point before the
                # vectors are written.
                embedding_result.owner_id = owner_id
            except EmbeddingError as exc:
                logger.error("ingestion_failed | stage=embedding | document_id=%s | reason=%s", document_id, str(exc))
                raise EmbeddingIngestionError(f"Embedding generation failed: {str(exc)}") from exc
            except Exception as exc:
                logger.error("ingestion_failed | stage=embedding | document_id=%s | reason=unexpected: %s", document_id, str(exc))
                raise EmbeddingIngestionError(f"Unexpected error during embedding generation: {str(exc)}") from exc

            # 8. Log embedding_completed
            embedding_count = embedding_result.embedding_count
            embedding_model = embedding_result.model
            embedding_dimension = embedding_result.embedding_dimension
            logger.info(
                "embedding_completed | document_id=%s | embedding_count=%d | model=%s | dimension=%d",
                document_id,
                embedding_count,
                embedding_model,
                embedding_dimension
            )

            # 9. Idempotency Cleanup: Delete existing vectors for this document_id
            # This is executed *after* successful extraction, chunking, and embedding to minimize downtime
            try:
                logger.info("ingestion_cleanup_started | document_id=%s", document_id)
                await self.vector_store.delete(document_id)
                logger.info("ingestion_cleanup_completed | document_id=%s", document_id)
            except VectorStoreError as exc:
                logger.error("ingestion_cleanup_failed | document_id=%s | error_type=%s | reason=%s", document_id, exc.__class__.__name__, str(exc))
                raise VectorStoreIngestionError(f"Failed to clear existing vectors before upsert: {str(exc)}") from exc
            except Exception as exc:
                logger.error("ingestion_cleanup_failed | document_id=%s | error_type=Unexpected | reason=%s", document_id, str(exc))
                raise VectorStoreIngestionError(f"Unexpected failure during pre-upsert vector deletion: {str(exc)}") from exc

            # 10. Vector store batch upsert
            try:
                await self.vector_store.upsert(embedding_result)
                vector_count = len(embedding_result.embeddings)
            except Exception as exc:
                logger.error("ingestion_failed | stage=vector_upsert | document_id=%s | reason=%s", document_id, str(exc))
                # Rollback/cleanup partially upserted vectors
                logger.info("ingestion_cleanup_started | document_id=%s | rollback=true", document_id)
                try:
                    await self.vector_store.delete(document_id)
                    logger.info("ingestion_cleanup_completed | document_id=%s | rollback=true", document_id)
                except Exception as cleanup_exc:
                    logger.error(
                        "ingestion_cleanup_failed | document_id=%s | error_type=%s | reason=%s",
                        document_id,
                        cleanup_exc.__class__.__name__,
                        str(cleanup_exc)
                    )
                # Re-raise original upsert exception wrapped in VectorStoreIngestionError
                if isinstance(exc, VectorStoreError):
                    raise VectorStoreIngestionError(f"Vector store upsert failed: {str(exc)}") from exc
                else:
                    raise VectorStoreIngestionError(f"Unexpected error during vector store upsert: {str(exc)}") from exc

            # 11. Log vector_upsert_completed
            logger.info(
                "vector_upsert_completed | document_id=%s | vector_count=%d",
                document_id,
                vector_count
            )

            # 12. Calculate metrics
            duration_ms = (time.perf_counter() - start_time) * 1000.0

            # 13. Log ingestion_completed
            logger.info(
                "ingestion_completed | document_id=%s | duration_ms=%.2f | status=completed",
                document_id,
                duration_ms
            )

            return IngestionResult(
                success=True,
                document_id=document_id,
                filename=source or path.name,
                status="completed",
                page_count=page_count,
                non_empty_page_count=non_empty_page_count,
                character_count=character_count,
                chunk_count=chunk_count,
                embedding_count=embedding_count,
                vector_count=vector_count,
                embedding_model=embedding_model,
                embedding_dimension=embedding_dimension,
                duration_ms=duration_ms
            )

        except IngestionError:
            # Re-raise already categorized ingestion exceptions
            raise
        except Exception as exc:
            # Fallback wrapper for any other uncaught errors
            duration_ms = (time.perf_counter() - start_time) * 1000.0
            logger.error("ingestion_failed | document_id=%s | duration_ms=%.2f | reason=%s", document_id, duration_ms, str(exc))
            raise IngestionError(f"Ingestion process failed: {str(exc)}") from exc
