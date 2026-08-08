"""Main FastAPI application entry point.

Configures logging, registers API routers, sets up global exception handlers
for domain upload errors, and initializes necessary directories on startup.
"""

import logging
from contextlib import asynccontextmanager
from pathlib import Path

from fastapi import FastAPI, Request, status
from fastapi.responses import JSONResponse

from app.api.v1.router import api_router
from app.utils.exceptions import (
    DocumentUploadError,
    FileSizeLimitExceededException,
    InvalidFileException,
    ChatServiceError,
    EmptyChatQuestionError,
    ChatRetrievalError,
    ChatPromptBuildError,
    ChatAuthenticationError,
    ChatRateLimitError,
    ChatTransientError,
    ChatInvalidResponseError,
    ChatProviderError,
    IngestionError,
    PDFIngestionError,
    ChunkingIngestionError,
    EmbeddingIngestionError,
    VectorStoreIngestionError,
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
    upload_dir = Path(__file__).resolve().parent / "uploads"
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
    """Handle OpenAI embedding generation errors during ingestion."""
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



# 5. Include API Routers
app.include_router(api_router, prefix="/api/v1")


@app.get("/", tags=["health"])
def root():
    """Simple health check endpoint."""
    return {"message": "Backend is running"}