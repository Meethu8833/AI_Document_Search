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


class UnsupportedFileTypeError(DocumentUploadError):
    """Raised when the uploaded file's extension has no registered text extractor.

    Distinct from InvalidFileException: the file may be perfectly valid, it is
    the *format* that cannot be turned into searchable text. The API layer maps
    this to 415 Unsupported Media Type rather than 400.
    """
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
    """Raised when a required provider API key is missing or empty.

    No longer used by the embedding path, which now runs a local
    Sentence Transformers model and needs no API key.
    """
    pass


class EmbeddingModelLoadError(EmbeddingError):
    """Raised when the local embedding model cannot be imported, downloaded, or loaded."""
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
    pass


class ChatServerUnavailableError(ChatTransientError):
    """Raised when a self-hosted chat server (e.g. Ollama) cannot be reached.

    A transient error: the server may simply not be started yet. The message is
    operator-actionable and contains no secrets, so it is surfaced to the caller.
    """
    pass


class ChatModelNotFoundError(ChatProviderError):
    """Raised when the configured chat model is not installed on the provider.

    Non-transient: retrying cannot help until the model is pulled locally.
    """
    pass


# =====================================================================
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


# =====================================================================
# DOCUMENT CATALOG EXCEPTIONS
# =====================================================================

class DocumentCatalogError(Exception):
    """Base domain exception for document catalog persistence operations."""

    def __init__(self, message: str):
        self.message = message
        super().__init__(message)


class DocumentCatalogWriteError(DocumentCatalogError):
    """Raised when a catalog entry cannot be written to disk.

    Callers that have already completed ingestion should treat this as a
    non-fatal metadata failure: the document is searchable regardless.
    """
    pass


class DocumentCatalogNotFoundError(DocumentCatalogError):
    """Raised when no catalog entry exists for the requested document ID."""
    pass


class DocumentCatalogCorruptError(DocumentCatalogError):
    """Raised when a catalog file exists but is unreadable or not a valid entry.

    Distinct from "not found" so corrupt metadata is never mistaken for a
    missing document, nor silently accepted as a valid one.
    """
    pass


# =====================================================================
# SUGGESTION EXCEPTIONS
# =====================================================================

class SuggestionError(Exception):
    """Base domain exception for document question-suggestion operations.

    Kept separate from ChatServiceError: suggestions are a convenience on the
    welcome screen, and a failure here must never be reported as a failure to
    answer a question.
    """

    def __init__(self, message: str):
        self.message = message
        super().__init__(message)


class SuggestionRetrievalError(SuggestionError):
    """Raised when the document's chunks could not be sampled from the vector store."""
    pass


class SuggestionGenerationError(SuggestionError):
    """Raised when the chat provider failed, or returned nothing usable as a question."""
    pass


# =====================================================================
# AUTHENTICATION EXCEPTIONS
# =====================================================================

class AuthError(Exception):
    """Base domain exception for user authentication operations.

    Named ``AuthError`` rather than ``AuthenticationError`` to avoid confusion
    with ``ChatAuthenticationError``, which is about the *chat provider's*
    credentials and is unrelated to end-user accounts.
    """

    def __init__(self, message: str):
        self.message = message
        super().__init__(message)


class EmailAlreadyRegisteredError(AuthError):
    """Raised when registering an email address that already has an account.

    Only ever raised by registration. Login must not distinguish a known from an
    unknown address, so it raises ``InvalidCredentialsError`` in both cases.
    """
    pass


class InvalidCredentialsError(AuthError):
    """Raised when an email/password pair does not authenticate.

    Deliberately one exception for "no such user" and "wrong password". Splitting
    them would let an unauthenticated caller enumerate registered addresses by
    watching which error comes back.
    """
    pass


class InvalidTokenError(AuthError):
    """Raised when an access token is missing, malformed, expired, or unverifiable.

    Also raised when a well-formed token names a user who no longer exists or
    whose account is inactive: from the client's perspective the token simply
    does not authenticate anyone, and saying more would confirm which user ids
    are real.
    """
    pass


class PasswordHashingError(AuthError):
    """Raised when the password hashing backend fails.

    A server-side fault, not a credential problem — mapped to 500 rather than
    401 so a failing hasher is never mistaken for a wrong password.
    """
    pass


# =====================================================================
# GUEST ACCESS
# =====================================================================

class GuestAccessError(Exception):
    """Base domain exception for the anonymous (unregistered) guest tier.

    Distinct from ``AuthError``: nothing here is about credentials being wrong.
    A guest is legitimately unauthenticated — these errors say the free tier's
    allowance has run out or does not cover what was asked for, and the remedy
    is always to create an account.
    """

    def __init__(self, message: str):
        self.message = message
        super().__init__(message)


class GuestSessionRequiredError(GuestAccessError):
    """Raised when an anonymous caller omits or sends an unusable guest id.

    The client is expected to obtain one from ``POST /api/v1/guest/session``
    and echo it back in the ``X-Guest-Id`` header on every later request.
    """
    pass


class GuestQuestionLimitReachedError(GuestAccessError):
    """Raised when a guest has already spent every free question.

    The count is held server-side, so clearing browser storage does not reset
    it. Signing in removes the limit entirely.
    """
    pass


class GuestFileTypeNotAllowedError(GuestAccessError):
    """Raised when a guest uploads a format outside the free tier's allowance.

    The file type may be perfectly supported by the ingestion pipeline; what is
    missing is an account, so this is reported separately from
    ``UnsupportedFileTypeError`` and carries a different remedy.
    """
    pass
