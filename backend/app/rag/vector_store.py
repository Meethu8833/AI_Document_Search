"""Service interface and implementations for Vector Database storage and retrieval.

This module provides an abstract interface for vector store databases to ensure Clean Architecture
separation, along with a concrete implementation for Pinecone.
"""

import abc
import logging
import os
import time
from typing import List, Optional, Dict, Any
from pydantic import BaseModel, Field

# Import Pinecone SDK
from pinecone import Pinecone

try:
    # Structured 404 type (subclass of Pinecone's ApiError, which carries
    # status_code/error_code/body). Guarded so an SDK layout change degrades
    # to the attribute-based check below instead of breaking module import.
    from pinecone.exceptions import NotFoundException
except ImportError:  # pragma: no cover - depends on installed SDK layout
    NotFoundException = None

from app.rag.embedding_service import EmbeddingResult
from app.utils.exceptions import (
    VectorStoreError,
    VectorStoreMissingAPIKeyError,
    VectorStoreMissingIndexError,
    VectorStoreConnectionError,
    VectorStoreUpsertError,
    VectorStoreQueryError,
    VectorStoreDeleteError,
)

logger = logging.getLogger(__name__)


def _is_namespace_not_found_error(exc: Exception) -> bool:
    """Returns True only for Pinecone's "namespace does not exist" 404.

    A missing namespace is a legitimate empty state — it happens on the very
    first ingestion into an index, and after a cleanup has removed every vector.
    Deleting from or querying it should behave like operating on an empty
    namespace, not like a failure.

    The check is deliberately conservative, in two independent steps, so that
    genuine failures still surface:

    1. The error must be a Pinecone 404. Authentication (401 UnauthorizedError),
       permission (403 ForbiddenError), malformed requests (400), rate limits
       (429), server errors (5xx), and connection/timeout errors are all
       distinct types with distinct status codes and never satisfy this.
    2. The 404 must actually concern a *namespace*. Pinecone also returns 404
       for an unknown index or collection, which is a real misconfiguration and
       must keep raising.

    Step 1 uses the SDK's structured types/attributes rather than string
    matching. Step 2 needs a text check because the SDK does not expose a
    dedicated namespace-not-found error code, so it is scoped to already
    confirmed 404s and looks at error_code/body/message as well as str(exc).
    """
    # 1. Structured check: Pinecone 404 only.
    is_not_found = NotFoundException is not None and isinstance(exc, NotFoundException)
    if not is_not_found and getattr(exc, "status_code", None) != 404:
        return False

    # 2. Scope the 404 to namespaces so a missing index/collection still raises.
    parts = [
        getattr(exc, "error_code", None),
        getattr(exc, "message", None),
        getattr(exc, "reason", None),
        getattr(exc, "body", None),
        exc,
    ]
    haystack = " ".join(str(part) for part in parts if part is not None).lower()
    return "namespace" in haystack


class SearchResult(BaseModel):
    """Schema representing a single similarity search result match from the vector store."""
    score: float = Field(..., description="The similarity score (e.g. cosine distance/similarity)")
    chunk_id: str = Field(..., description="The unique identifier of the text chunk")
    document_id: str = Field(..., description="The parent document's unique UUID string")
    page: int = Field(..., description="The page number from which the chunk was extracted")
    text: str = Field(..., description="The actual text content of the chunk")
    metadata: Dict[str, Any] = Field(..., description="All original metadata returned from the vector store")


class VectorStore(abc.ABC):
    """Abstract Base Class (Interface) representing a generic vector database.
    
    Allows switching backend stores (e.g., Qdrant, pgvector, Chroma, Milvus)
    without modifying the embedding or document ingestion workflows.
    """

    @abc.abstractmethod
    async def upsert(self, embedding_result: EmbeddingResult) -> None:
        """Upsert a document embedding result to the vector store.

        Args:
            embedding_result: The EmbeddingResult containing generated vectors.

        Raises:
            VectorStoreUpsertError: If the upsert operation fails.
        """
        pass

    @abc.abstractmethod
    async def delete(self, document_id: str) -> None:
        """Delete all vectors belonging to the specified document ID.

        Args:
            document_id: The unique identifier of the document to delete.

        Raises:
            VectorStoreDeleteError: If the deletion operation fails.
        """
        pass

    @abc.abstractmethod
    async def query(
        self,
        query_embedding: List[float],
        top_k: int,
        filter: Optional[Dict[str, Any]] = None,
    ) -> List[SearchResult]:
        """Perform a similarity search using query embedding and optional metadata filter.

        Args:
            query_embedding: The embedding vector for the search query.
            top_k: The number of top matches to retrieve.
            filter: Optional metadata filtering dict (e.g. {"document_id": "abc"}).

        Returns:
            List[SearchResult]: List of similar document chunks and their metrics.

        Raises:
            VectorStoreQueryError: If the query operation fails.
        """
        pass


class PineconeVectorStore(VectorStore):
    """Concrete implementation of the VectorStore interface using Pinecone.
    
    Reads configuration via arguments or environment variables.
    """

    def __init__(
        self,
        api_key: Optional[str] = None,
        index_name: Optional[str] = None,
        cloud: Optional[str] = None,
        region: Optional[str] = None,
    ) -> None:
        """Initializes connection to the Pinecone index.

        Args:
            api_key: Pinecone API Key. Falls back to PINECONE_API_KEY.
            index_name: Pinecone Index Name. Falls back to PINECONE_INDEX_NAME or PINECONE_INDEX.
            cloud: Pinecone cloud provider (e.g. 'aws'). Falls back to PINECONE_CLOUD.
            region: Pinecone region (e.g. 'us-east-1'). Falls back to PINECONE_REGION.
        """
        self._api_key = api_key or os.getenv("PINECONE_API_KEY")
        self._index_name = index_name or os.getenv("PINECONE_INDEX_NAME") or os.getenv("PINECONE_INDEX")
        self._cloud = cloud or os.getenv("PINECONE_CLOUD")
        self._region = region or os.getenv("PINECONE_REGION")

        if not self._api_key or self._api_key == "your_pinecone_key":
            raise VectorStoreMissingAPIKeyError("Pinecone API key is missing or empty.")
        if not self._index_name or self._index_name == "your_pinecone_index":
            raise VectorStoreMissingIndexError("Pinecone index name is missing or empty.")

        try:
            self._pc = Pinecone(api_key=self._api_key)
        except Exception as e:
            raise VectorStoreConnectionError(f"Failed to initialize Pinecone client: {str(e)}") from e

        try:
            # Fetch active indexes and verify existence
            active_indexes = [idx.name for idx in self._pc.list_indexes()]
            if self._index_name not in active_indexes:
                raise VectorStoreMissingIndexError(f"Pinecone index '{self._index_name}' does not exist.")
            self._index = self._pc.Index(self._index_name)
        except VectorStoreMissingIndexError:
            raise
        except Exception as e:
            raise VectorStoreConnectionError(f"Failed to connect to Pinecone index '{self._index_name}': {str(e)}") from e

        logger.info("Connection established | Index: %s", self._index_name)

    async def upsert(self, embedding_result: EmbeddingResult) -> None:
        """Convert EmbeddingResult to Pinecone vectors and batch upsert them.

        Args:
            embedding_result: The EmbeddingResult output from the EmbeddingService.
        """
        if not embedding_result.embeddings:
            logger.warning("No embeddings to upsert for Document ID: %s", embedding_result.document_id)
            return

        start_time = time.perf_counter()
        pinecone_vectors = []

        for emb in embedding_result.embeddings:
            metadata = {
                "document_id": emb.document_id,
                "chunk_id": emb.chunk_id,
                "chunk_index": emb.chunk_index,
                "page": emb.page,
                "text": emb.text,
                "source": emb.metadata.source,
                "character_count": emb.character_count,
            }
            # Only written when known. Pinecone rejects null metadata values, and
            # an absent key is also what makes the owner filter exclude these
            # vectors rather than match them — the fail-closed direction.
            if embedding_result.owner_id is not None:
                metadata["owner_id"] = embedding_result.owner_id
            pinecone_vectors.append({
                "id": emb.chunk_id,
                "values": emb.embedding,
                "metadata": metadata
            })

        total_vectors = len(pinecone_vectors)
        batch_size = 100

        try:
            # Batch upsert to optimize latency and reliability
            for i in range(0, total_vectors, batch_size):
                batch = pinecone_vectors[i : i + batch_size]
                self._index.upsert(vectors=batch)
        except Exception as e:
            logger.error("Upsert failed for Document ID: %s | Reason: %s", embedding_result.document_id, str(e))
            raise VectorStoreUpsertError(f"Failed to upsert vectors to Pinecone: {str(e)}") from e

        duration = time.perf_counter() - start_time
        logger.info(
            "Vectors uploaded | Document ID: %s | Number of vectors: %d | Upload duration: %.2fs",
            embedding_result.document_id,
            total_vectors,
            duration
        )

    async def delete(self, document_id: str) -> None:
        """Delete all vectors belonging to the document ID using metadata filtering.

        Idempotent: deleting from a namespace that does not exist yet is a
        successful no-op, since there is nothing to remove. Every other Pinecone
        failure still raises VectorStoreDeleteError.

        Args:
            document_id: Unique identifier for the document.
        """
        if not document_id:
            raise VectorStoreDeleteError("Document ID must be a non-empty string.")

        try:
            self._index.delete(filter={"document_id": {"$eq": document_id}})
        except Exception as e:
            if _is_namespace_not_found_error(e):
                # Nothing stored yet (first ingestion, or already fully cleaned up).
                logger.info(
                    "Delete skipped | Document ID: %s | Reason: namespace does not exist yet, treated as empty",
                    document_id
                )
                return
            logger.error("Delete failed for Document ID: %s | Reason: %s", document_id, str(e))
            raise VectorStoreDeleteError(f"Failed to delete vectors for document {document_id}: {str(e)}") from e

        logger.info("Delete completed | Document ID: %s", document_id)

    async def query(
        self,
        query_embedding: List[float],
        top_k: int,
        filter: Optional[Dict[str, Any]] = None,
    ) -> List[SearchResult]:
        """Perform a similarity search using query embedding and optional metadata filter.

        A namespace that does not exist yet holds no vectors, so it yields an
        empty result list — the same representation RetrievalService already
        handles for "no matches". Every other Pinecone failure still raises
        VectorStoreQueryError.

        Args:
            query_embedding: Embedding vector array.
            top_k: Number of closest items to return.
            filter: Optional Pinecone metadata filter.

        Returns:
            List[SearchResult]: Ordered list of matched search result chunks.
        """
        if not query_embedding:
            raise VectorStoreQueryError("Query embedding must not be empty.")
        if top_k <= 0:
            raise VectorStoreQueryError("top_k must be greater than 0.")

        try:
            response = self._index.query(
                vector=query_embedding,
                top_k=top_k,
                filter=filter,
                include_metadata=True
            )
        except Exception as e:
            if _is_namespace_not_found_error(e):
                logger.info("Query returned no matches | Reason: namespace does not exist yet, treated as empty")
                return []
            logger.error("Query failed | Reason: %s", str(e))
            raise VectorStoreQueryError(f"Failed to query vectors from Pinecone: {str(e)}") from e

        matches = response.matches if hasattr(response, "matches") else response.get("matches", [])
        
        results = []
        for match in matches:
            match_id = match.id if hasattr(match, "id") else match.get("id")
            score = match.score if hasattr(match, "score") else match.get("score", 0.0)
            meta = match.metadata if hasattr(match, "metadata") else match.get("metadata", {})

            results.append(SearchResult(
                score=score,
                chunk_id=match_id,
                document_id=meta.get("document_id", ""),
                page=meta.get("page", 0),
                text=meta.get("text", ""),
                metadata=meta
            ))

        logger.info("Query executed | Top K: %d", top_k)
        return results


# =====================================================================
# FUTURE INTEGRATION WORKFLOW
#
# Once retrieval is connected, the full workflow will look like:
#
#    User Question
#         │
#         ▼
#    EmbeddingService (generate query embedding)
#         │
#         ▼
#    VectorStore.query(query_embedding, top_k)
#         │
#         ▼
#    Top-k Chunks (retrieved with metadata & source text)
#         │
#         ▼
#    LLM (Synthesize answer with context)
#         │
#         ▼
#    Answer returned to User
# =====================================================================
