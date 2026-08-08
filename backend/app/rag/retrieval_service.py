"""Service responsible for semantic search and chunk retrieval.

Orchestrates query embedding generation and similarity search querying of the vector store,
supporting document-level filtering, metadata filtering, and relevance score thresholding.
"""

import logging
import time
from typing import List, Optional, Dict, Any
from pydantic import BaseModel, Field

from app.rag.embedding_service import EmbeddingService
from app.rag.vector_store import VectorStore, SearchResult
from app.utils.exceptions import (
    EmptyQuestionError,
    RetrievalEmbeddingError,
    RetrievalVectorStoreError,
)

logger = logging.getLogger(__name__)


# =====================================================================
# PYDANTIC SCHEMAS FOR RETRIEVAL REQUEST & RESPONSE
# =====================================================================

class RetrievalRequest(BaseModel):
    """Schema representing a request to retrieve relevant document chunks."""
    
    question: str = Field(
        ...,
        description="The natural-language question or query string"
    )
    top_k: int = Field(
        default=5,
        ge=1,
        le=20,
        description="The maximum number of relevant chunks to retrieve"
    )
    document_id: Optional[str] = Field(
        default=None,
        description="Optional unique identifier to restrict search to a single document"
    )
    filters: Optional[Dict[str, Any]] = Field(
        default=None,
        description="Optional generic metadata filter dictionary"
    )
    min_score: Optional[float] = Field(
        default=None,
        description="Optional similarity score threshold to filter out low-relevance results"
    )

    def __init__(self, **data: Any) -> None:
        super().__init__(**data)
        if not self.question or not self.question.strip():
            raise EmptyQuestionError("Question must not be empty or contain only whitespace.")



class RetrievalResult(BaseModel):
    """Schema representing the structured outcome of the retrieval pipeline."""
    
    question: str = Field(
        ...,
        description="The original user question"
    )
    top_k: int = Field(
        ...,
        description="The requested top_k limit"
    )
    results: List[SearchResult] = Field(
        ...,
        description="List of matching document chunks sorted by descending relevance"
    )
    result_count: int = Field(
        ...,
        description="Total number of chunks retrieved after filtering"
    )
    processing_time_ms: float = Field(
        ...,
        description="Elapsed processing time in milliseconds for the complete retrieval operation"
    )


# =====================================================================
# CORE RETRIEVAL SERVICE
# =====================================================================

class RetrievalService:
    """Service orchestrating semantic search retrieval.
    
    Acts as a mediator between the EmbeddingService and the VectorStore
    abstractions. It is completely decoupled from any concrete API vendors
    (such as OpenAI or Pinecone).
    """

    def __init__(
        self,
        embedding_service: EmbeddingService,
        vector_store: VectorStore
    ) -> None:
        """Initializes the RetrievalService with its required dependency abstractions.

        Args:
            embedding_service: Service to generate query embeddings.
            vector_store: Vector store abstraction for similarity queries.
        """
        self.embedding_service = embedding_service
        self.vector_store = vector_store

    async def retrieve(self, request: RetrievalRequest) -> RetrievalResult:
        """Executes the semantic search workflow for the user question.

        Args:
            request: The RetrievalRequest containing search options.

        Returns:
            RetrievalResult: Structured list of matching document chunks and metadata.

        Raises:
            EmptyQuestionError: If the question string is empty or contains only whitespace.
            RetrievalEmbeddingError: If query embedding generation fails.
            RetrievalVectorStoreError: If query execution on the vector store fails.
        """
        start_time = time.perf_counter()

        # 1. Validate query question text
        if not request.question or not request.question.strip():
            raise EmptyQuestionError("Question must not be empty or contain only whitespace.")

        doc_id_log = request.document_id if request.document_id else "None"
        logger.info(
            "Retrieval started | question_length=%d | top_k=%d | document_id=%s",
            len(request.question),
            request.top_k,
            doc_id_log
        )

        # 2. Generate the query embedding vector
        try:
            query_embedding = await self.embedding_service.generate_query_embedding(request.question)
            logger.info("Query embedding successfully generated.")
        except Exception as err:
            logger.error("Embedding generation failed during retrieval: %s", str(err))
            raise RetrievalEmbeddingError(f"Failed to generate query embedding: {str(err)}") from err

        # 3. Construct query filters
        query_filter = {}
        if request.filters:
            query_filter.update(request.filters)
        if request.document_id:
            # Enforce document ID constraint using standard VectorStore metadata filter schema
            query_filter["document_id"] = {"$eq": request.document_id}

        # 4. Execute vector similarity query
        try:
            results = await self.vector_store.query(
                query_embedding=query_embedding,
                top_k=request.top_k,
                filter=query_filter if query_filter else None
            )
        except Exception as err:
            logger.error("Vector store query failed during retrieval: %s", str(err))
            raise RetrievalVectorStoreError(f"Failed to query vector store: {str(err)}") from err

        # 5. Apply similarity score threshold if specified
        if request.min_score is not None:
            results = [r for r in results if r.score >= request.min_score]

        duration_ms = (time.perf_counter() - start_time) * 1000.0
        result_count = len(results)
        top_score = results[0].score if results else 0.0

        logger.info(
            "Retrieval completed | document_id=%s | top_k=%d | results=%d | top_score=%.4f | duration_ms=%.2f",
            doc_id_log,
            request.top_k,
            result_count,
            top_score,
            duration_ms
        )

        return RetrievalResult(
            question=request.question,
            top_k=request.top_k,
            results=results,
            result_count=result_count,
            processing_time_ms=duration_ms
        )
