"""Service responsible for generating text embeddings for document chunks.

This service is decoupled from the vector storage layer (e.g., Pinecone),
focusing solely on turning text chunks into vector embeddings. It uses
an abstract provider design to support multiple embedding models/providers in the future,
with robust error handling and batching.

Embeddings are generated **locally** with a Sentence Transformers model
(default: ``BAAI/bge-small-en-v1.5``, 384 dimensions). No embedding provider
API key is required and no embedding request leaves the machine.
"""

import abc
import asyncio
import logging
import os
import time
from typing import List, Union, Any
from pydantic import BaseModel, Field

# Import pipeline exceptions
from app.utils.exceptions import (
    EmptyChunkListError,
    EmbeddingModelLoadError,
    InvalidEmbeddingResponseError,
)

# Import chunk schemas if available
try:
    from app.rag.text_chunker import ChunkingResult, ChunkingResultDict, DocumentChunk
except ImportError:
    # Fallbacks for runtime importing if needed
    ChunkingResult = Any
    ChunkingResultDict = Any
    DocumentChunk = Any

logger = logging.getLogger(__name__)


# =====================================================================
# PYDANTIC SCHEMAS FOR TYPE SAFETY
# =====================================================================

class EmbeddingChunkMetadata(BaseModel):
    """Metadata for a chunk embedded in a vector store.
    
    Must be structurally compatible with ChunkMetadata.
    """
    document_id: str = Field(..., description="The unique identifier (UUID) of the parent document")
    page: int = Field(..., description="The 1-based page number from which this chunk was extracted")
    chunk_index: int = Field(..., description="The 0-based global index of the chunk in the document")
    source: str = Field(..., description="The source document identifier (e.g., filename or file path)")


class SingleEmbedding(BaseModel):
    """Schema representing a single text chunk and its generated embedding vector."""
    document_id: str = Field(..., description="The unique identifier (UUID) of the parent document")
    chunk_id: str = Field(..., description="Unique identifier (string/UUID) of the chunk")
    chunk_index: int = Field(..., description="The 0-based global index of the chunk in the document")
    page: int = Field(..., description="The 1-based page number from which this chunk was extracted")
    text: str = Field(..., description="The text content of the chunk")
    character_count: int = Field(..., description="The number of characters in the chunk text")
    embedding: List[float] = Field(..., description="The generated embedding vector list of floats")
    metadata: EmbeddingChunkMetadata = Field(..., description="The metadata associated with this embedded chunk")


class EmbeddingResult(BaseModel):
    """Schema representing the completed embedding generation stage output.
    
    Designed to be compatible directly with VectorStore.upsert(EmbeddingResult).
    """
    document_id: str = Field(..., description="The unique identifier (UUID) of the parent document")
    owner_id: str | None = Field(
        default=None,
        description=(
            "Who owns the parent document, written into each vector's metadata so "
            "retrieval can be scoped to one caller. None means the vectors carry no "
            "owner and are therefore unreachable through the owner-filtered query path."
        )
    )
    model: str = Field(..., description="The name of the embedding model used")
    embedding_dimension: int = Field(..., description="The length/dimension of the embedding vectors")
    embedding_count: int = Field(..., description="Total number of chunks embedded")
    embeddings: List[SingleEmbedding] = Field(..., description="List of generated chunk embeddings")


# =====================================================================
# EMBEDDING PROVIDER ABSTRACTION
# =====================================================================

class EmbeddingProvider(abc.ABC):
    """Abstract Base Class representing an embedding provider.

    Decouples the core EmbeddingService from specific model runtimes
    (such as Sentence Transformers, Cohere, Google Gemini, Ollama, etc.).
    """

    @abc.abstractmethod
    async def generate_embeddings(self, texts: List[str]) -> List[List[float]]:
        """Generate embeddings for a list of input texts (documents/passages).

        Args:
            texts: A list of text strings to embed.

        Returns:
            List[List[float]]: List of embedding vectors in the same order.

        Raises:
            EmbeddingError: For general errors during generation.
        """
        pass

    async def generate_query_embeddings(self, texts: List[str]) -> List[List[float]]:
        """Generate embeddings for search queries.

        Defaults to :meth:`generate_embeddings`. Asymmetric retrieval models
        (such as the BGE family) override this to apply their query instruction
        prefix, which is required for correct query/passage similarity.
        """
        return await self.generate_embeddings(texts)

    @property
    @abc.abstractmethod
    def model_name(self) -> str:
        """Returns the identifier string of the model in use."""
        pass


DEFAULT_EMBEDDING_MODEL = "BAAI/bge-small-en-v1.5"

# BGE models are asymmetric: queries must carry this instruction prefix while
# passages are embedded raw. See the BAAI/bge-small-en-v1.5 model card.
DEFAULT_QUERY_PREFIX = "Represent this sentence for searching relevant passages: "


def _encoder_dimension(encoder: Any) -> int | None:
    """Reads a SentenceTransformer's output dimension across library versions.

    sentence-transformers >= 5.x renamed `get_sentence_embedding_dimension`
    to `get_embedding_dimension`; both names are supported here.
    """
    for attr in ("get_embedding_dimension", "get_sentence_embedding_dimension"):
        getter = getattr(encoder, attr, None)
        if callable(getter):
            return getter()
    return None


class SentenceTransformerEmbeddingProvider(EmbeddingProvider):
    """Concrete embedding provider running a Sentence Transformers model locally.

    The model (default ``BAAI/bge-small-en-v1.5``, 384 dimensions) is downloaded
    once to the local HuggingFace cache and then executed in-process, so no API
    key, network call, or rate limit applies.

    The model is loaded lazily on first use so that constructing the provider
    (for example at FastAPI dependency wiring time, or in unit tests) never
    triggers a download.

    Inference is synchronous CPU/GPU work, so every call is dispatched to a
    worker thread via :func:`asyncio.to_thread` to keep the event loop free.
    """

    def __init__(
        self,
        model: str | None = None,
        device: str | None = None,
        normalize_embeddings: bool = True,
        encode_batch_size: int = 32,
        query_prefix: str | None = None,
    ) -> None:
        """Initializes the local Sentence Transformers provider.

        Args:
            model: Model id or local path. Defaults to EMBEDDING_MODEL env or BAAI/bge-small-en-v1.5.
            device: Torch device ('cpu', 'cuda', ...). Defaults to EMBEDDING_DEVICE env,
                otherwise sentence-transformers auto-detects.
            normalize_embeddings: L2-normalize output vectors so cosine similarity equals dot product.
            encode_batch_size: Micro-batch size used inside a single ``encode`` call.
            query_prefix: Instruction prefix prepended to search queries. Defaults to
                EMBEDDING_QUERY_PREFIX env, otherwise the BGE retrieval prefix.
                Pass an empty string to disable.
        """
        self._model = model or os.getenv("EMBEDDING_MODEL", DEFAULT_EMBEDDING_MODEL)
        self._device = device or os.getenv("EMBEDDING_DEVICE") or None
        self.normalize_embeddings = normalize_embeddings
        self.encode_batch_size = encode_batch_size if encode_batch_size and encode_batch_size > 0 else 32

        if query_prefix is None:
            env_prefix = os.getenv("EMBEDDING_QUERY_PREFIX")
            query_prefix = DEFAULT_QUERY_PREFIX if env_prefix is None else env_prefix
        self.query_prefix = query_prefix

        # Populated lazily by _ensure_model(); guarded so concurrent requests load once.
        self._encoder: Any = None
        self._load_lock = asyncio.Lock()

    @property
    def model_name(self) -> str:
        return self._model

    @property
    def embedding_dimension(self) -> int | None:
        """Dimension reported by the loaded model, or None if not loaded yet."""
        if self._encoder is None:
            return None
        return _encoder_dimension(self._encoder)

    def _load_model(self) -> Any:
        """Synchronously constructs the SentenceTransformer (import is deferred by design).

        The sentence_transformers/torch import is intentionally kept inside this
        method: it costs seconds and hundreds of MB, and must not be paid by
        modules that merely import this file.
        """
        try:
            from sentence_transformers import SentenceTransformer
        except ImportError as err:
            raise EmbeddingModelLoadError(
                "sentence-transformers is not installed. Install it with "
                "'pip install sentence-transformers torch'."
            ) from err

        try:
            return SentenceTransformer(self._model, device=self._device)
        except Exception as err:
            raise EmbeddingModelLoadError(
                f"Failed to load local embedding model '{self._model}': {str(err)}"
            ) from err

    async def _ensure_model(self) -> Any:
        """Returns the loaded model, loading it off the event loop on first use."""
        if self._encoder is not None:
            return self._encoder

        async with self._load_lock:
            # Re-check: another coroutine may have loaded it while we waited.
            if self._encoder is None:
                load_start = time.perf_counter()
                encoder = await asyncio.to_thread(self._load_model)
                self._encoder = encoder
                logger.info(
                    "Local embedding model loaded | model=%s | dimension=%s | device=%s | load_time=%.2fs",
                    self._model,
                    _encoder_dimension(encoder),
                    self._device or "auto",
                    time.perf_counter() - load_start,
                )
        return self._encoder

    def _encode(self, encoder: Any, texts: List[str]) -> List[List[float]]:
        """Runs blocking model inference and converts the output to plain float lists."""
        vectors = encoder.encode(
            texts,
            batch_size=self.encode_batch_size,
            normalize_embeddings=self.normalize_embeddings,
            convert_to_numpy=True,
            show_progress_bar=False,
        )
        return [[float(v) for v in vector] for vector in vectors]

    async def generate_embeddings(self, texts: List[str]) -> List[List[float]]:
        """Embeds a batch of passages locally, without blocking the event loop."""
        if not texts:
            return []

        encoder = await self._ensure_model()
        try:
            return await asyncio.to_thread(self._encode, encoder, texts)
        except Exception as err:
            logger.error("Local embedding generation failed: %s", str(err))
            raise InvalidEmbeddingResponseError(
                f"Failed to generate embeddings with '{self._model}': {str(err)}"
            ) from err

    async def generate_query_embeddings(self, texts: List[str]) -> List[List[float]]:
        """Embeds search queries, applying the model's retrieval instruction prefix."""
        if self.query_prefix:
            texts = [f"{self.query_prefix}{text}" for text in texts]
        return await self.generate_embeddings(texts)


# =====================================================================
# CORE EMBEDDING SERVICE ORCHESTRATOR
# =====================================================================

class EmbeddingService:
    """Service orchestrating document embedding generation.
    
    Accepts text chunking results, groups chunks into configurable batches,
    invokes an EmbeddingProvider to generate vectors, detects vector dimensions,
    and returns a structured EmbeddingResult payload ready for the next pipeline stage.
    """

    def __init__(
        self,
        provider: EmbeddingProvider | None = None,
        model: str | None = None,
        batch_size: int | None = None,
    ) -> None:
        """Initializes the EmbeddingService.

        Args:
            provider: Custom implementation of EmbeddingProvider.
                Defaults to SentenceTransformerEmbeddingProvider (local model).
            model: Model identifier name (if using default provider).
            batch_size: Chunks batch size per provider call. Defaults to EMBEDDING_BATCH_SIZE env or 100.
        """
        # If no provider is given, instantiate the default local provider
        if provider is None:
            self.provider = SentenceTransformerEmbeddingProvider(model=model)
        else:
            self.provider = provider

        # Resolve batch size configuration
        if batch_size is not None:
            self.batch_size = batch_size
        else:
            env_batch = os.getenv("EMBEDDING_BATCH_SIZE")
            self.batch_size = int(env_batch) if env_batch else 100

        if self.batch_size <= 0:
            self.batch_size = 100

    async def generate_embeddings(
        self, chunking_result: Union[ChunkingResult, ChunkingResultDict, dict]
    ) -> EmbeddingResult:
        """Generates embeddings for all chunks in the given ChunkingResult.

        Batching:
        Provider calls are batched (size configured by `self.batch_size`) to avoid:
        1. Per-call overhead: One call with 100 texts is far cheaper than 100 separate calls.
        2. Unbounded memory growth: Caps how many texts are held in the provider at once.
        3. Efficient CPU/GPU utilization: Lets the local model vectorize a whole batch per forward pass.

        Args:
            chunking_result: The chunking output object or dictionary.

        Returns:
            EmbeddingResult: Payload containing mapping of chunks, vectors, and model info.

        Raises:
            EmptyChunkListError: If input chunks list is empty.
            EmbeddingError: If generation fails due to provider errors or invalid results.
        """
        start_time = time.perf_counter()

        # 1. Parse and validate input chunks list
        if not chunking_result:
            raise EmptyChunkListError("The chunking result input is empty or invalid.")

        chunks_list = []
        if hasattr(chunking_result, "chunks"):
            chunks_list = chunking_result.chunks
        elif isinstance(chunking_result, dict) and "chunks" in chunking_result:
            chunks_list = chunking_result["chunks"]
        else:
            raise InvalidEmbeddingResponseError("Could not extract chunks list from input.")

        total_chunks = len(chunks_list)
        if total_chunks == 0:
            raise EmptyChunkListError("The chunk list is empty. Cannot generate embeddings.")

        # Extract document ID from the first chunk to verify consistency
        first_chunk = chunks_list[0]
        document_id = first_chunk.document_id if hasattr(first_chunk, "document_id") else first_chunk.get("document_id", "unknown")

        logger.info(
            "Embedding generation started\nDocument ID: %s\nChunk count: %d\nModel: %s",
            document_id,
            total_chunks,
            self.provider.model_name
        )

        all_vectors: List[List[float]] = []

        # 2. Divide chunks into batches
        batches = [chunks_list[i : i + self.batch_size] for i in range(0, total_chunks, self.batch_size)]
        
        # Process each batch
        for batch_idx, batch in enumerate(batches):
            batch_start = time.perf_counter()
            
            # Extract texts for the current batch
            texts = [c.text if hasattr(c, "text") else c["text"] for c in batch]
            
            try:
                # Generate embeddings via provider
                batch_vectors = await self.provider.generate_embeddings(texts)
                
                # Validation: check return count match
                if len(batch_vectors) != len(texts):
                    raise InvalidEmbeddingResponseError(
                        f"Mismatched embedding count returned. Expected {len(texts)}, got {len(batch_vectors)}."
                    )
                
                all_vectors.extend(batch_vectors)
                
                batch_duration_ms = (time.perf_counter() - batch_start) * 1000.0
                dim = len(batch_vectors[0]) if batch_vectors else 0
                
                # Log batch metrics
                logger.info(
                    "Batch processed successfully: Batch %d/%d | Size: %d | Dimension: %d | Time: %.2fms | Avg/Chunk: %.2fms",
                    batch_idx + 1,
                    len(batches),
                    len(texts),
                    dim,
                    batch_duration_ms,
                    batch_duration_ms / len(texts) if texts else 0
                )

            except Exception as err:
                # Clean error logging
                logger.error("Embedding generation failed\nReason: %s", str(err))
                raise

        # 3. Dynamic dimension detection and consistency validation
        if not all_vectors:
            raise InvalidEmbeddingResponseError("No embedding vectors were returned by the provider.")
        
        embedding_dimension = len(all_vectors[0])
        for idx, vec in enumerate(all_vectors):
            if len(vec) != embedding_dimension:
                raise InvalidEmbeddingResponseError(
                    f"Inconsistent embedding dimensions in batch. Expected {embedding_dimension}, "
                    f"but vector at index {idx} has dimension {len(vec)}."
                )


        # 4. Map back to SingleEmbedding list preserving metadata
        embeddings: List[SingleEmbedding] = []
        for chunk, vector in zip(chunks_list, all_vectors):
            
            # Extract properties from Chunk model or dict representation
            if hasattr(chunk, "metadata"):
                # Pydantic Model
                c_id = str(chunk.chunk_id)
                c_idx = chunk.chunk_index
                c_page = chunk.page
                c_text = chunk.text
                c_char_count = chunk.character_count
                meta = chunk.metadata.model_dump()
            else:
                # Dictionary
                c_id = str(chunk["chunk_id"])
                c_idx = chunk["chunk_index"]
                c_page = chunk["page"]
                c_text = chunk["text"]
                c_char_count = chunk["character_count"]
                meta = chunk["metadata"]

            emb_metadata = EmbeddingChunkMetadata(
                document_id=meta["document_id"],
                page=meta["page"],
                chunk_index=meta["chunk_index"],
                source=meta["source"]
            )

            single_emb = SingleEmbedding(
                document_id=document_id,
                chunk_id=c_id,
                chunk_index=c_idx,
                page=c_page,
                text=c_text,
                character_count=c_char_count,
                embedding=vector,
                metadata=emb_metadata
            )
            embeddings.append(single_emb)

        total_duration = time.perf_counter() - start_time
        avg_ms_per_chunk = (total_duration * 1000.0) / total_chunks

        # Log completion details
        logger.info(
            "Embedding generation completed\nDocument ID: %s\nEmbeddings generated: %d\nDimension: %d\nDuration: %.2fs\nAvg ms/chunk: %.2fms",
            document_id,
            len(embeddings),
            embedding_dimension,
            total_duration,
            avg_ms_per_chunk
        )

        # =====================================================================
        # FUTURE INTEGRATION POINT: VECTOR STORE SERVICE
        #
        # In the next stage of the pipeline, this EmbeddingResult payload
        # will be passed directly to the VectorStore abstraction layer, which
        # will then route it to a concrete database client (like Pinecone).
        #
        # Workflow:
        #
        #    EmbeddingService
        #           │ (returns EmbeddingResult)
        #           ▼
        #     VectorStore (Interface)
        #           │ (upsert)
        #           ▼
        #  PineconeVectorStore (Concrete Implementation)
        #
        # Example call:
        #    await vector_store.upsert(embedding_result)
        #
        # EmbeddingResult is designed to require zero transformation for upsertion.
        # =====================================================================

        return EmbeddingResult(
            document_id=document_id,
            model=self.provider.model_name,
            embedding_dimension=embedding_dimension,
            embedding_count=len(embeddings),
            embeddings=embeddings
        )

    async def generate_query_embedding(
        self,
        text: str
    ) -> List[float]:
        """Generates a vector embedding for a single user query string.

        Routed through the provider's query path so asymmetric retrieval models
        (e.g. BGE) can apply their query instruction prefix.

        Args:
            text: The query text string to embed.

        Returns:
            List[float]: The generated embedding vector.

        Raises:
            EmptyChunkListError: If the input text is empty or whitespace-only.
            EmbeddingError: If embedding generation fails.
        """
        if not text or not text.strip():
            raise EmptyChunkListError("The query text is empty or whitespace-only.")

        try:
            vectors = await self.provider.generate_query_embeddings([text])
            if not vectors or len(vectors) == 0:
                raise InvalidEmbeddingResponseError("No embedding vector returned for the query.")
            return vectors[0]
        except Exception as err:
            logger.error("Query embedding generation failed: %s", str(err))
            raise

