"""Domain-specific exceptions for document upload processing.

These exceptions represent business logic validation errors and are decoupled
from the API/HTTP layer, allowing them to be reused outside FastAPI if needed.
"""

class DocumentUploadError(Exception):
    """Base domain exception for document upload operations."""
    
    def __init__(self, message: str):
        self.message = message
        super().__init__(message)


class InvalidFileException(DocumentUploadError):
    """Raised when the uploaded file fails format or integrity validation."""
    pass


class FileSizeLimitExceededException(DocumentUploadError):
    """Raised when the uploaded file size exceeds the allowed threshold."""
    pass


class PDFLoaderError(Exception):
    """Base domain exception for PDF loader and extraction operations."""
    
    def __init__(self, message: str):
        self.message = message
        super().__init__(message)


class PDFCorruptedError(PDFLoaderError):
    """Raised when the PDF file is corrupted or not a valid PDF."""
    pass


class PDFOpenError(PDFLoaderError):
    """Raised when the PDF file cannot be opened (e.g. file not found or empty file)."""
    pass


class NoReadableTextError(PDFLoaderError):
    """Raised when the PDF is successfully opened but contains no readable text."""
    pass


class ChunkingError(Exception):
    """Base exception for chunking operations."""
    pass


class EmptyInputError(ChunkingError):
    """Raised when input text is empty."""
    pass


class NoChunksGeneratedError(ChunkingError):
    """Raised when no chunks are generated from the document."""
    pass


class EmbeddingError(Exception):
    """Base exception for all embedding generation errors."""
    pass


class MissingAPIKeyError(EmbeddingError):
    """Raised when the OpenAI API key is missing or empty."""
    pass


class EmptyChunkListError(EmbeddingError):
    """Raised when the input chunk list is empty."""
    pass


class OpenAIAPIError(EmbeddingError):
    """Raised when the OpenAI API returns an error."""
    pass


class EmbeddingNetworkError(EmbeddingError):
    """Raised when there is a network-level communication failure with OpenAI."""
    pass


class InvalidEmbeddingResponseError(EmbeddingError):
    """Raised when the embedding response format is invalid or incomplete."""
    pass


class EmbeddingTransientError(EmbeddingError):
    """Base exception for transient embedding failures that can be retried."""
    pass


class EmbeddingRateLimitError(EmbeddingTransientError):
    """Raised when hitting OpenAI rate limits (HTTP 429)."""
    pass


class EmbeddingTimeoutError(EmbeddingTransientError):
    """Raised when a request to OpenAI times out."""
    pass


class EmbeddingServerError(EmbeddingTransientError):
    """Raised when OpenAI servers return an internal error (HTTP 5xx)."""
    pass


# =====================================================================
# VECTOR STORE PIPELINE EXCEPTIONS
# =====================================================================

class VectorStoreError(Exception):
    """Base exception for all vector store errors."""
    pass


class VectorStoreMissingAPIKeyError(VectorStoreError):
    """Raised when the Pinecone API key is missing or empty."""
    pass


class VectorStoreMissingIndexError(VectorStoreError):
    """Raised when the Pinecone index name is missing or the index does not exist."""
    pass


class VectorStoreConnectionError(VectorStoreError):
    """Raised when connection to Pinecone client or index fails."""
    pass


class VectorStoreUpsertError(VectorStoreError):
    """Raised when uploading vectors to Pinecone fails."""
    pass


class VectorStoreQueryError(VectorStoreError):
    """Raised when query execution on Pinecone fails."""
    pass


class VectorStoreDeleteError(VectorStoreError):
    """Raised when deleting vectors from Pinecone fails."""
    pass


# =====================================================================
# RETRIEVAL PIPELINE EXCEPTIONS
# =====================================================================

class RetrievalError(Exception):
    """Base exception for all retrieval operations."""
    
    def __init__(self, message: str):
        self.message = message
        super().__init__(message)


class EmptyQuestionError(RetrievalError):
    """Raised when the retrieval query question is empty or whitespace-only."""
    pass


class RetrievalEmbeddingError(RetrievalError):
    """Raised when query embedding generation fails."""
    pass


class RetrievalVectorStoreError(RetrievalError):
    """Raised when vector store query fails."""
    pass


# =====================================================================
# PROMPT BUILDER PIPELINE EXCEPTIONS
# =====================================================================

class PromptBuilderError(Exception):
    """Base exception for prompt builder operations."""
    
    def __init__(self, message: str):
        self.message = message
        super().__init__(message)


class EmptyPromptQuestionError(PromptBuilderError):
    """Raised when the prompt question is empty or whitespace-only."""
    pass


class PromptContextError(PromptBuilderError):
    """Raised when there is an issue constructing the prompt context."""
    pass


# =====================================================================
# CHAT PIPELINE EXCEPTIONS
# =====================================================================

class ChatServiceError(Exception):
    """Base domain exception for all chat service operations."""
    
    def __init__(self, message: str):
        self.message = message
        super().__init__(message)


class EmptyChatQuestionError(ChatServiceError):
    """Raised when the user question is empty or whitespace-only."""
    pass


class ChatRetrievalError(ChatServiceError):
    """Raised when retrieval step fails during chat orchestration."""
    pass


class ChatPromptBuildError(ChatServiceError):
    """Raised when prompt building step fails during chat orchestration."""
    pass


class ChatProviderError(ChatServiceError):
    """Base domain exception for all chat provider operations."""
    pass


class ChatAuthenticationError(ChatProviderError):
    """Raised when authentication with the chat provider fails."""
    pass


class ChatRateLimitError(ChatProviderError):
    """Raised when the chat provider rate limits are exceeded."""
    pass


class ChatTransientError(ChatProviderError):
    """Raised when transient errors (timeouts, network, server errors) occur in the provider."""
    pass


class ChatInvalidResponseError(ChatProviderError):
    """Raised when the chat provider returns an empty or invalid response structure."""
    pass# =====================================================================
# INGESTION PIPELINE EXCEPTIONS
# =====================================================================

class IngestionError(Exception):
    """Base exception for all document ingestion errors."""
    def __init__(self, message: str):
        self.message = message
        super().__init__(message)


class PDFIngestionError(IngestionError):
    """Raised when PDF loading or text extraction fails."""
    pass


class ChunkingIngestionError(IngestionError):
    """Raised when chunking the extracted text fails."""
    pass


class EmbeddingIngestionError(IngestionError):
    """Raised when generating embeddings for text chunks fails."""
    pass


class VectorStoreIngestionError(IngestionError):
    """Raised when upserting embeddings to the vector store fails."""
    pass
