"""Main FastAPI application entry point.

Configures logging, registers API routers, sets up global exception handlers
for domain upload errors, and initializes necessary directories on startup.
"""

import logging
import os
from contextlib import asynccontextmanager

from fastapi import FastAPI, Request, status
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse

from app.api.v1.router import api_router
from app.core.config import ConfigurationError
from app.services.storage_paths import resolve_upload_dir
from app.utils.exceptions import (
    AuthError,
    EmailAlreadyRegisteredError,
    InvalidCredentialsError,
    InvalidTokenError,
    PasswordHashingError,
    DocumentUploadError,
    FileSizeLimitExceededException,
    InvalidFileException,
    UnsupportedFileTypeError,
    ChatServiceError,
    EmptyChatQuestionError,
    ChatRetrievalError,
    ChatPromptBuildError,
    ChatAuthenticationError,
    ChatRateLimitError,
    ChatTransientError,
    ChatServerUnavailableError,
    ChatModelNotFoundError,
    ChatInvalidResponseError,
    ChatProviderError,
    IngestionError,
    PDFIngestionError,
    ChunkingIngestionError,
    EmbeddingIngestionError,
    VectorStoreIngestionError,
    DocumentCatalogError,
    DocumentCatalogNotFoundError,
    DocumentCatalogCorruptError,
    SuggestionError,
    SuggestionRetrievalError,
    SuggestionGenerationError,
    GuestAccessError,
    GuestFileTypeNotAllowedError,
    GuestQuestionLimitReachedError,
    GuestSessionRequiredError,
)


# 1. Configure logging formatting and output level
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
    handlers=[
        logging.StreamHandler()
    ]
)
logger = logging.getLogger(__name__)


# 2. Modern lifespan manager to run tasks on application startup/shutdown
@asynccontextmanager
async def lifespan(app: FastAPI):
    """Handles startup and shutdown events for the application."""
    # Ensure upload directory exists on startup
    upload_dir = resolve_upload_dir()
    upload_dir.mkdir(parents=True, exist_ok=True)
    logger.info("Upload directory initialized at: %s", upload_dir)
    yield
    logger.info("Application shutting down")


# 3. Initialize FastAPI Application
app = FastAPI(
    title="AI Document Search API",
    version="1.0.0",
    description="Clean Architecture API for AI-based document ingestion and search (RAG Chatbot)",
    lifespan=lifespan
)


# 3a. Cross-origin access for the deployed frontend
#
# In development the Vite dev server proxies /api to this backend, so the
# browser sees a same-origin request and no CORS headers are needed. A built
# frontend deployed to its own domain calls this API directly, and the browser
# blocks it unless the origin is allowed here.
#
# Origins come from CORS_ALLOW_ORIGINS as a comma-separated list. It is left
# empty by default: an unset value allows nothing, rather than defaulting to
# "*", which would let any site on the internet make credentialed calls to this
# API using a logged-in user's token.
_cors_origins = [
    origin.strip()
    for origin in os.getenv("CORS_ALLOW_ORIGINS", "").split(",")
    if origin.strip()
]

if _cors_origins:
    app.add_middleware(
        CORSMiddleware,
        allow_origins=_cors_origins,
        allow_credentials=True,
        allow_methods=["*"],
        allow_headers=["*"],
        # The guest flow returns its remaining-quota counters in response
        # headers; without this the browser hides them from the frontend.
        expose_headers=["*"],
    )
    logger.info("CORS enabled for origins: %s", ", ".join(_cors_origins))
else:
    logger.warning(
        "CORS_ALLOW_ORIGINS is not set — browser requests from a different "
        "origin will be blocked. Set it to the frontend URL when deploying."
    )


# 4. Exception Handlers mapping domain exceptions to HTTP status codes
@app.exception_handler(InvalidFileException)
async def invalid_file_handler(request: Request, exc: InvalidFileException) -> JSONResponse:
    """Handle invalid file types, headers, or extensions."""
    logger.warning("Invalid file upload attempt: %s", exc.message)
    return JSONResponse(
        status_code=status.HTTP_400_BAD_REQUEST,
        content={
            "success": False,
            "message": exc.message
        }
    )


@app.exception_handler(UnsupportedFileTypeError)
async def unsupported_file_type_handler(request: Request, exc: UnsupportedFileTypeError) -> JSONResponse:
    """Handle uploads whose extension has no registered text extractor.

    415 rather than 400: the request is well formed and the file may be valid,
    but the server cannot turn that media type into searchable text. The message
    lists the extensions that would work.
    """
    logger.warning("Unsupported file type upload attempt: %s", exc.message)
    return JSONResponse(
        status_code=status.HTTP_415_UNSUPPORTED_MEDIA_TYPE,
        content={
            "success": False,
            "message": exc.message
        }
    )


@app.exception_handler(FileSizeLimitExceededException)
async def file_size_limit_handler(request: Request, exc: FileSizeLimitExceededException) -> JSONResponse:
    """Handle files exceeding the size limit."""
    logger.warning("File size limit exceeded: %s", exc.message)
    return JSONResponse(
        status_code=status.HTTP_413_REQUEST_ENTITY_TOO_LARGE,
        content={
            "success": False,
            "message": exc.message
        }
    )


@app.exception_handler(DocumentUploadError)
async def document_upload_error_handler(request: Request, exc: DocumentUploadError) -> JSONResponse:
    """Handle generic document upload errors in service layer."""
    logger.error("Document upload system error: %s", exc.message)
    return JSONResponse(
        status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
        content={
            "success": False,
            "message": "An error occurred while processing the uploaded file."
        }
    )


@app.exception_handler(EmptyChatQuestionError)
async def empty_chat_question_handler(request: Request, exc: EmptyChatQuestionError) -> JSONResponse:
    """Handle empty or whitespace-only questions."""
    logger.warning("Empty chat question received: %s", exc.message)
    return JSONResponse(
        status_code=status.HTTP_400_BAD_REQUEST,
        content={
            "success": False,
            "message": "Question must not be empty or contain only whitespace."
        }
    )


@app.exception_handler(ChatRetrievalError)
async def chat_retrieval_handler(request: Request, exc: ChatRetrievalError) -> JSONResponse:
    """Handle semantic context retrieval failures."""
    logger.error("Chat retrieval failure: %s", exc.message)
    return JSONResponse(
        status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
        content={
            "success": False,
            "message": "Failed to retrieve relevant document context."
        }
    )


@app.exception_handler(ChatPromptBuildError)
async def chat_prompt_build_handler(request: Request, exc: ChatPromptBuildError) -> JSONResponse:
    """Handle prompt building failures."""
    logger.error("Chat prompt construction failure: %s", exc.message)
    return JSONResponse(
        status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
        content={
            "success": False,
            "message": "Failed to construct the document prompt context."
        }
    )


@app.exception_handler(ChatAuthenticationError)
async def chat_authentication_handler(request: Request, exc: ChatAuthenticationError) -> JSONResponse:
    """Handle provider authentication errors."""
    logger.error("Chat provider authentication failure: %s", exc.message)
    return JSONResponse(
        status_code=status.HTTP_502_BAD_GATEWAY,
        content={
            "success": False,
            "message": "AI service authentication failed. Please check backend configuration."
        }
    )


@app.exception_handler(ChatRateLimitError)
async def chat_rate_limit_handler(request: Request, exc: ChatRateLimitError) -> JSONResponse:
    """Handle provider rate limit errors."""
    logger.warning("Chat provider rate limit exceeded: %s", exc.message)
    return JSONResponse(
        status_code=status.HTTP_429_TOO_MANY_REQUESTS,
        content={
            "success": False,
            "message": "Rate limit exceeded. Please try again later."
        },
        headers={"Retry-After": "60"}
    )


@app.exception_handler(ChatServerUnavailableError)
async def chat_server_unavailable_handler(request: Request, exc: ChatServerUnavailableError) -> JSONResponse:
    """Handle an unreachable self-hosted chat server (e.g. Ollama not started).

    The message is surfaced verbatim: it is operator-actionable and carries no
    credentials, only the configured base URL.
    """
    logger.error("Chat provider server unreachable: %s", exc.message)
    return JSONResponse(
        status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
        content={
            "success": False,
            "message": exc.message
        }
    )


@app.exception_handler(ChatModelNotFoundError)
async def chat_model_not_found_handler(request: Request, exc: ChatModelNotFoundError) -> JSONResponse:
    """Handle a chat model that is not installed on the provider.

    Surfaced verbatim so the operator sees which model tag to pull. Non-transient,
    so it is reported as a gateway configuration failure rather than a retryable one.
    """
    logger.error("Chat model not installed: %s", exc.message)
    return JSONResponse(
        status_code=status.HTTP_502_BAD_GATEWAY,
        content={
            "success": False,
            "message": exc.message
        }
    )


@app.exception_handler(ChatTransientError)
async def chat_transient_handler(request: Request, exc: ChatTransientError) -> JSONResponse:
    """Handle transient provider failures (timeouts, network, connection)."""
    logger.error("Chat provider transient error: %s", exc.message)
    return JSONResponse(
        status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
        content={
            "success": False,
            "message": "The AI service is temporarily unavailable. Please try again."
        }
    )


@app.exception_handler(ChatInvalidResponseError)
async def chat_invalid_response_handler(request: Request, exc: ChatInvalidResponseError) -> JSONResponse:
    """Handle invalid provider responses."""
    logger.error("Chat provider returned invalid response structure: %s", exc.message)
    return JSONResponse(
        status_code=status.HTTP_502_BAD_GATEWAY,
        content={
            "success": False,
            "message": "Failed to generate answer from the chat provider."
        }
    )


@app.exception_handler(ChatProviderError)
async def chat_provider_handler(request: Request, exc: ChatProviderError) -> JSONResponse:
    """Handle general non-transient provider failures."""
    logger.error("Chat provider general error: %s", exc.message)
    return JSONResponse(
        status_code=status.HTTP_502_BAD_GATEWAY,
        content={
            "success": False,
            "message": "Failed to generate answer from the chat provider."
        }
    )


@app.exception_handler(ChatServiceError)
async def chat_service_handler(request: Request, exc: ChatServiceError) -> JSONResponse:
    """Catch-all fallback handler for ChatService errors."""
    logger.error("Chat service unhandled domain exception: %s", exc.message)
    return JSONResponse(
        status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
        content={
            "success": False,
            "message": "An unexpected error occurred in the chat service."
        }
    )


@app.exception_handler(PDFIngestionError)
async def pdf_ingestion_error_handler(request: Request, exc: PDFIngestionError) -> JSONResponse:
    """Handle PDF extraction and loader errors during ingestion."""
    logger.warning("PDF Ingestion validation error: %s", exc.message)
    return JSONResponse(
        status_code=status.HTTP_400_BAD_REQUEST,
        content={
            "success": False,
            "message": exc.message
        }
    )


@app.exception_handler(ChunkingIngestionError)
async def chunking_ingestion_error_handler(request: Request, exc: ChunkingIngestionError) -> JSONResponse:
    """Handle text chunking errors during ingestion."""
    logger.warning("Chunking Ingestion error: %s", exc.message)
    return JSONResponse(
        status_code=status.HTTP_400_BAD_REQUEST,
        content={
            "success": False,
            "message": exc.message
        }
    )


@app.exception_handler(EmbeddingIngestionError)
async def embedding_ingestion_error_handler(request: Request, exc: EmbeddingIngestionError) -> JSONResponse:
    """Handle local embedding model generation errors during ingestion."""
    logger.error("Embedding Ingestion failure: %s", exc.message)
    return JSONResponse(
        status_code=status.HTTP_502_BAD_GATEWAY,
        content={
            "success": False,
            "message": "Failed to generate embeddings for the document."
        }
    )


@app.exception_handler(VectorStoreIngestionError)
async def vector_store_ingestion_error_handler(request: Request, exc: VectorStoreIngestionError) -> JSONResponse:
    """Handle Pinecone vector database upsert/delete errors during ingestion."""
    logger.error("Vector Store Ingestion failure: %s", exc.message)
    return JSONResponse(
        status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
        content={
            "success": False,
            "message": "Failed to store document vectors."
        }
    )


@app.exception_handler(IngestionError)
async def ingestion_error_handler(request: Request, exc: IngestionError) -> JSONResponse:
    """Catch-all fallback handler for ingestion service errors."""
    logger.error("Ingestion service unhandled exception: %s", exc.message)
    return JSONResponse(
        status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
        content={
            "success": False,
            "message": "An unexpected error occurred during document ingestion."
        }
    )


@app.exception_handler(DocumentCatalogNotFoundError)
async def document_catalog_not_found_handler(request: Request, exc: DocumentCatalogNotFoundError) -> JSONResponse:
    """Handle a request naming a document that has no catalog entry."""
    logger.info("Document not found: %s", exc.message)
    return JSONResponse(
        status_code=status.HTTP_404_NOT_FOUND,
        content={
            "success": False,
            "message": "The requested document could not be found."
        }
    )


@app.exception_handler(DocumentCatalogCorruptError)
async def document_catalog_corrupt_handler(request: Request, exc: DocumentCatalogCorruptError) -> JSONResponse:
    """Handle a catalog entry that exists but cannot be read as a valid record.

    Reported as a server-side fault rather than 404: the document may well
    exist, so telling the client it does not would be inaccurate.
    """
    logger.error("Document catalog entry unreadable: %s", exc.message)
    return JSONResponse(
        status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
        content={
            "success": False,
            "message": "The document's metadata could not be read."
        }
    )


@app.exception_handler(DocumentCatalogError)
async def document_catalog_error_handler(request: Request, exc: DocumentCatalogError) -> JSONResponse:
    """Catch-all fallback handler for document catalog errors."""
    logger.error("Document catalog unhandled exception: %s", exc.message)
    return JSONResponse(
        status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
        content={
            "success": False,
            "message": "An unexpected error occurred while reading document metadata."
        }
    )


@app.exception_handler(SuggestionRetrievalError)
async def suggestion_retrieval_handler(request: Request, exc: SuggestionRetrievalError) -> JSONResponse:
    """Handle a failure to sample a document's chunks for suggestions."""
    logger.error("Suggestion retrieval failure: %s", exc.message)
    return JSONResponse(
        status_code=status.HTTP_502_BAD_GATEWAY,
        content={
            "success": False,
            "message": "Failed to read the document's content for suggestions."
        }
    )


@app.exception_handler(SuggestionGenerationError)
async def suggestion_generation_handler(request: Request, exc: SuggestionGenerationError) -> JSONResponse:
    """Handle a provider failure, or a reply containing no usable question.

    Suggestions are an optional convenience: the client falls back to its own
    generic prompts, so this never blocks the user from asking a question.
    """
    logger.error("Suggestion generation failure: %s", exc.message)
    return JSONResponse(
        status_code=status.HTTP_502_BAD_GATEWAY,
        content={
            "success": False,
            "message": "Failed to generate suggested questions for this document."
        }
    )


@app.exception_handler(SuggestionError)
async def suggestion_error_handler(request: Request, exc: SuggestionError) -> JSONResponse:
    """Catch-all fallback handler for suggestion service errors."""
    logger.error("Suggestion service unhandled exception: %s", exc.message)
    return JSONResponse(
        status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
        content={
            "success": False,
            "message": "An unexpected error occurred while suggesting questions."
        }
    )

@app.exception_handler(EmailAlreadyRegisteredError)
async def email_already_registered_handler(request: Request, exc: EmailAlreadyRegisteredError) -> JSONResponse:
    """Handle registration of an email address that already has an account.

    409 Conflict: the request is well-formed, but it conflicts with the current
    state of the resource. The email itself is never echoed back into the log.
    """
    logger.info("Registration conflict: email already registered")
    return JSONResponse(
        status_code=status.HTTP_409_CONFLICT,
        content={
            "success": False,
            "message": exc.message
        }
    )


@app.exception_handler(InvalidCredentialsError)
async def invalid_credentials_handler(request: Request, exc: InvalidCredentialsError) -> JSONResponse:
    """Handle a failed login.

    The message is fixed rather than taken from the exception, so a future
    caller cannot make this response reveal whether the address exists, whether
    the password was wrong, or whether the account is deactivated.
    """
    logger.info("Login rejected: invalid credentials")
    return JSONResponse(
        status_code=status.HTTP_401_UNAUTHORIZED,
        content={
            "success": False,
            "message": "Incorrect email or password."
        },
        headers={"WWW-Authenticate": "Bearer"}
    )


@app.exception_handler(InvalidTokenError)
async def invalid_token_handler(request: Request, exc: InvalidTokenError) -> JSONResponse:
    """Handle a missing, malformed, expired or unresolvable access token.

    Every cause collapses to the same 401 body. Distinguishing them would tell
    an unauthenticated caller which user ids are real and when tokens expire.
    """
    logger.info("Request rejected: invalid or missing access token")
    return JSONResponse(
        status_code=status.HTTP_401_UNAUTHORIZED,
        content={
            "success": False,
            "message": "Could not validate credentials."
        },
        headers={"WWW-Authenticate": "Bearer"}
    )


@app.exception_handler(PasswordHashingError)
async def password_hashing_error_handler(request: Request, exc: PasswordHashingError) -> JSONResponse:
    """Handle a failure of the password hashing backend.

    A server fault, so 500 — never 401. Reporting a broken hasher as bad
    credentials would send the user off changing a password that was fine.
    """
    logger.error("Password hashing backend failure: %s", exc.message)
    return JSONResponse(
        status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
        content={
            "success": False,
            "message": "An unexpected error occurred while processing credentials."
        }
    )


@app.exception_handler(AuthError)
async def auth_error_handler(request: Request, exc: AuthError) -> JSONResponse:
    """Catch-all fallback handler for authentication domain errors."""
    logger.error("Authentication service unhandled domain exception: %s", exc.message)
    return JSONResponse(
        status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
        content={
            "success": False,
            "message": "An unexpected error occurred during authentication."
        }
    )


@app.exception_handler(GuestSessionRequiredError)
async def guest_session_required_handler(request: Request, exc: GuestSessionRequiredError) -> JSONResponse:
    """Handle an anonymous request with no usable guest session.

    403 rather than 401: 401 means "your credentials were not accepted", and
    the client's remedy would be to authenticate. Here the caller is legitimately
    anonymous and simply needs a session handle, so a `WWW-Authenticate` challenge
    would point them at the wrong fix.

    ``code`` is machine-readable so the frontend can respond by starting a new
    session and retrying, rather than matching on the message text.
    """
    logger.info("Guest request rejected: no valid guest session")
    return JSONResponse(
        status_code=status.HTTP_403_FORBIDDEN,
        content={
            "success": False,
            "code": "guest_session_required",
            "message": exc.message
        }
    )


@app.exception_handler(GuestQuestionLimitReachedError)
async def guest_limit_reached_handler(request: Request, exc: GuestQuestionLimitReachedError) -> JSONResponse:
    """Handle a guest who has spent their free allowance.

    Not an error in the usual sense — the free tier worked exactly as intended
    — so the message is the upgrade prompt itself and is passed through
    verbatim for the client to render.
    """
    logger.info("Guest request refused: free allowance exhausted")
    return JSONResponse(
        status_code=status.HTTP_403_FORBIDDEN,
        content={
            "success": False,
            "code": "guest_limit_reached",
            "message": exc.message
        }
    )


@app.exception_handler(GuestFileTypeNotAllowedError)
async def guest_file_type_handler(request: Request, exc: GuestFileTypeNotAllowedError) -> JSONResponse:
    """Handle a guest uploading a format that requires an account.

    Deliberately 403 and not the 415 an unsupported type gets: the server can
    read this format perfectly well, and what is missing is registration. The
    distinction is what lets the client say "sign up to upload PDFs" instead of
    "PDFs are not supported", which would be false.
    """
    logger.info("Guest upload refused: file type requires an account")
    return JSONResponse(
        status_code=status.HTTP_403_FORBIDDEN,
        content={
            "success": False,
            "code": "guest_file_type_not_allowed",
            "message": exc.message
        }
    )


@app.exception_handler(GuestAccessError)
async def guest_access_error_handler(request: Request, exc: GuestAccessError) -> JSONResponse:
    """Catch-all fallback handler for guest tier errors."""
    logger.error("Guest access unhandled domain exception: %s", exc.message)
    return JSONResponse(
        status_code=status.HTTP_403_FORBIDDEN,
        content={
            "success": False,
            "code": "guest_access_denied",
            "message": exc.message
        }
    )


@app.exception_handler(ConfigurationError)
async def configuration_error_handler(request: Request, exc: ConfigurationError) -> JSONResponse:
    """Handle missing or invalid authentication configuration.

    Deployment is misconfigured, not the request. The response is deliberately
    generic: the exception's message names the offending variables, which is
    useful in the server log and is not something to hand to a client.
    """
    logger.error("Authentication configuration error: %s", exc)
    return JSONResponse(
        status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
        content={
            "success": False,
            "message": "The authentication service is not configured correctly."
        }
    )



# 5. Include API Routers
app.include_router(api_router, prefix="/api/v1")


@app.get("/", tags=["health"])
def root():
    """Simple health check endpoint."""
    return {"message": "Backend is running"}