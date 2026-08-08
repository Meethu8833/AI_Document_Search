"""Service responsible for generating text embeddings for document chunks.

This service is decoupled from the vector storage layer (e.g., Pinecone),
focusing solely on turning text chunks into vector embeddings. It uses
an abstract provider design to support multiple embedding models/providers in the future,
with robust error handling, batching, and retry logic.
"""

import abc
import asyncio
import logging
import os
import time
from typing import List, Union, Any
from pydantic import BaseModel, Field

# Import OpenAI client
import openai
from openai import AsyncOpenAI

# Import pipeline exceptions
from app.utils.exceptions import (
    MissingAPIKeyError,
    EmptyChunkListError,
    OpenAIAPIError,
    EmbeddingNetworkError,
    InvalidEmbeddingResponseError,
    EmbeddingTransientError,
    EmbeddingRateLimitError,
    EmbeddingTimeoutError,
    EmbeddingServerError,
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
    model: str = Field(..., description="The name of the embedding model used")
    embedding_dimension: int = Field(..., description="The length/dimension of the embedding vectors")
    embedding_count: int = Field(..., description="Total number of chunks embedded")
    embeddings: List[SingleEmbedding] = Field(..., description="List of generated chunk embeddings")


# =====================================================================
# EMBEDDING PROVIDER ABSTRACTION
# =====================================================================

class EmbeddingProvider(abc.ABC):
    """Abstract Base Class representing an embedding provider.
    
    Decouples the core EmbeddingService from specific vendor SDKs
    (such as OpenAI, Cohere, Google Gemini, Ollama, etc.).
    """

    @abc.abstractmethod
    async def generate_embeddings(self, texts: List[str]) -> List[List[float]]:
        """Generate embeddings for a list of input texts.

        Args:
            texts: A list of text strings to embed.

        Returns:
            List[List[float]]: List of embedding vectors in the same order.

        Raises:
            EmbeddingError: For general errors during generation.
            EmbeddingTransientError: For transient failures (rate limits, timeouts).
        """
        pass

    @property
    @abc.abstractmethod
    def model_name(self) -> str:
        """Returns the identifier string of the model in use."""
        pass


class OpenAIEmbeddingProvider(EmbeddingProvider):
    """Concrete embedding provider implementing the OpenAI Embeddings API.
    
    Supports transient failure retrying with exponential backoff.
    """

    def __init__(
        self,
        api_key: str | None = None,
        model: str | None = None,
        max_retries: int = 3,
        backoff_factor: float = 2.0,
    ) -> None:
        """Initializes the OpenAI provider.

        Args:
            api_key: The OpenAI API key. Defaults to OPENAI_API_KEY environment variable.
            model: The OpenAI embedding model to use. Defaults to OPENAI_EMBEDDING_MODEL env or text-embedding-3-small.
            max_retries: Max number of retries for transient errors.
            backoff_factor: Exponential backoff factor (multiplier for sleep durations).
        """
        self._api_key = api_key or os.getenv("OPENAI_API_KEY")
        if not self._api_key or self._api_key == "your_openai_key":
            # "your_openai_key" is the placeholder in .env, treat as missing key
            raise MissingAPIKeyError("OpenAI API key is missing or empty.")

        self._model = model or os.getenv("OPENAI_EMBEDDING_MODEL", "text-embedding-3-small")
        self.max_retries = max_retries
        self.backoff_factor = backoff_factor

        # Initialize the AsyncOpenAI client
        self.client = AsyncOpenAI(api_key=self._api_key)

    @property
    def model_name(self) -> str:
        return self._model

    async def generate_embeddings(self, texts: List[str]) -> List[List[float]]:
        """Sends batch of texts to OpenAI with exponential backoff for transient failures."""
        attempt = 0
        while True:
            try:
                response = await self.client.embeddings.create(
                    input=texts,
                    model=self._model
                )
                
                if not response or not response.data:
                    raise InvalidEmbeddingResponseError("OpenAI returned an empty or invalid response.")
                
                # Sort response items by index to guarantee correct text ordering mapping
                sorted_data = sorted(response.data, key=lambda x: x.index)
                return [item.embedding for item in sorted_data]

            except openai.APIConnectionError as err:
                # Network / connection issues
                exc = EmbeddingNetworkError(f"Network error communicating with OpenAI: {str(err)}")
                await self._handle_transient_error(exc, attempt)
                attempt += 1

            except openai.APITimeoutError as err:
                # Timeout issues
                exc = EmbeddingTimeoutError(f"OpenAI API request timed out: {str(err)}")
                await self._handle_transient_error(exc, attempt)
                attempt += 1

            except openai.RateLimitError as err:
                # HTTP 429 Rate Limits
                exc = EmbeddingRateLimitError(f"OpenAI rate limit hit: {str(err)}")
                await self._handle_transient_error(exc, attempt)
                attempt += 1

            except openai.InternalServerError as err:
                # HTTP 5xx Server Errors
                exc = EmbeddingServerError(f"OpenAI server error: {str(err)}")
                await self._handle_transient_error(exc, attempt)
                attempt += 1

            except openai.APIStatusError as err:
                # General HTTP status errors
                if err.status_code == 429:
                    exc = EmbeddingRateLimitError(f"OpenAI rate limit hit (429): {str(err)}")
                    await self._handle_transient_error(exc, attempt)
                    attempt += 1
                elif err.status_code >= 500:
                    exc = EmbeddingServerError(f"OpenAI server error ({err.status_code}): {str(err)}")
                    await self._handle_transient_error(exc, attempt)
                    attempt += 1
                else:
                    # Non-transient client status error (e.g. 401 Unauthorized, 400 Bad Request)
                    logger.error("Non-transient OpenAI API status error (%d): %s", err.status_code, err.message)
                    raise OpenAIAPIError(f"OpenAI API error: {err.message}") from err

            except openai.APIError as err:
                # Catch-all for other OpenAI-specific exceptions
                logger.error("OpenAI API exception: %s", str(err))
                raise OpenAIAPIError(f"OpenAI API error: {str(err)}") from err

            except Exception as err:
                # Catch unexpected/unknown errors
                logger.error("Unexpected error in OpenAI provider: %s", str(err))
                raise InvalidEmbeddingResponseError(f"Failed to generate embeddings: {str(err)}") from err

    async def _handle_transient_error(self, exc: EmbeddingTransientError, attempt: int) -> None:
        """Determines if a transient exception can be retried and applies exponential backoff."""
        if attempt >= self.max_retries:
            logger.error("Embedding generation failed: Max retries (%d) reached.", self.max_retries)
            raise exc

        # Calculate backoff delay: backoff_factor^(attempt)
        # Attempt 0 -> delay = backoff_factor^0 = 1.0s (default)
        # Attempt 1 -> delay = backoff_factor^1 = 2.0s
        # Attempt 2 -> delay = backoff_factor^2 = 4.0s
        delay = self.backoff_factor ** attempt
        logger.warning(
            "Transient error encountered: %s. Retrying attempt %d/%d in %.2fs...",
            exc.__class__.__name__,
            attempt + 1,
            self.max_retries,
            delay
        )
        await asyncio.sleep(delay)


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
        api_key: str | None = None,
        model: str | None = None,
        batch_size: int | None = None,
    ) -> None:
        """Initializes the EmbeddingService.

        Args:
            provider: Custom implementation of EmbeddingProvider. Defaults to OpenAIEmbeddingProvider.
            api_key: OpenAI API key (if using default provider).
            model: Model identifier name (if using default provider).
            batch_size: Chunks batch size per API call. Defaults to EMBEDDING_BATCH_SIZE env or 100.
        """
        # If no provider is given, instantiate the default OpenAI provider
        if provider is None:
            self.provider = OpenAIEmbeddingProvider(api_key=api_key, model=model)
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
        API calls are batched (size configured by `self.batch_size`) to avoid:
        1. Roundtrip network overhead: Sending 100 texts in 1 HTTP call is 100x faster than 100 separate requests.
        2. API rate limit exhaustion: Groups items to conserve requests-per-minute limits.
        3. Efficient CPU/GPU utilization: Minimizes OpenAI API server latency via internal parallelization.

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
            vectors = await self.provider.generate_embeddings([text])
            if not vectors or len(vectors) == 0:
                raise InvalidEmbeddingResponseError("No embedding vector returned for the query.")
            return vectors[0]
        except Exception as err:
            logger.error("Query embedding generation failed: %s", str(err))
            raise

