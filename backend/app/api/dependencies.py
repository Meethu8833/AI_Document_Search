"""Dependency injection providers for RAG pipeline and authentication services.

Provides centralized functions to resolve dependencies for FastAPI endpoints,
caching stateless service/client instances to optimize resource usage.

The authentication providers at the bottom are deliberately *not* cached: they
depend on a per-request database session, so a cached instance would outlive the
transaction it was built on.
"""

import logging
import os
from functools import lru_cache

from fastapi import Depends
from fastapi.security import HTTPAuthorizationCredentials, HTTPBearer
from sqlalchemy.orm import Session

from app.db.session import get_db
from app.models.user import User
from app.services.auth_service import AuthService
from app.services.document_catalog_service import DocumentCatalogService
from app.services.pdf_loader import PDFLoader
from app.services.upload_service import UploadService
from app.rag.text_chunker import TextChunker
from app.rag.embedding_service import EmbeddingService
from app.rag.vector_store import VectorStore, PineconeVectorStore
from app.rag.retrieval_service import RetrievalService
from app.rag.prompt_builder import PromptBuilder
from app.rag.chat_provider import ChatProvider, OllamaChatProvider, OpenAIChatProvider
from app.rag.chat_service import ChatService
from app.rag.ingestion_service import IngestionService
from app.utils.exceptions import ChatProviderError, InvalidTokenError

logger = logging.getLogger(__name__)

# Local Ollama is the project default: free, offline, and needs no API key.
DEFAULT_CHAT_PROVIDER = "ollama"

# `auto_error=False` so an absent or non-Bearer Authorization header returns
# None here instead of FastAPI raising its own 403. Authentication failures must
# all be 401, with the same body, whatever the reason — see `get_current_user`.
# Declaring the scheme is also what puts the padlock and the Bearer requirement
# on the protected operations in the OpenAPI document.
bearer_scheme = HTTPBearer(
    scheme_name="BearerAuth",
    description="JWT access token issued by POST /api/v1/auth/login",
    auto_error=False,
)


@lru_cache()
def get_upload_service() -> UploadService:
    """Returns a cached UploadService bound to the production upload directory.

    Declaring this as an explicit provider keeps FastAPI from introspecting
    ``UploadService.__init__`` for the endpoint signature, which would otherwise
    surface its ``upload_dir`` argument as a client-supplied query parameter.
    Tests override this provider to inject a temporary directory.
    """
    return UploadService()


@lru_cache()
def get_document_catalog_service() -> DocumentCatalogService:
    """Returns a cached DocumentCatalogService bound to the production catalog directory.

    Declared explicitly for the same reason as ``get_upload_service``: it keeps
    FastAPI from introspecting ``DocumentCatalogService.__init__`` and exposing
    its ``catalog_dir`` argument as a client-supplied query parameter. Tests
    override this provider to inject a temporary directory.
    """
    return DocumentCatalogService()


@lru_cache()
def get_pdf_loader() -> PDFLoader:
    """Returns a cached instance of the PDFLoader service."""
    return PDFLoader()


@lru_cache()
def get_text_chunker() -> TextChunker:
    """Returns a cached instance of the TextChunker service."""
    return TextChunker()


@lru_cache()
def get_embedding_service() -> EmbeddingService:
    """Returns a cached instance of the EmbeddingService orchestrator."""
    return EmbeddingService()


@lru_cache()
def get_vector_store() -> VectorStore:
    """Returns a cached instance of the PineconeVectorStore backend."""
    return PineconeVectorStore()


def get_retrieval_service() -> RetrievalService:
    """Returns a new RetrievalService instance, injecting cached dependencies."""
    return RetrievalService(
        embedding_service=get_embedding_service(),
        vector_store=get_vector_store()
    )


@lru_cache()
def get_prompt_builder() -> PromptBuilder:
    """Returns a cached instance of the PromptBuilder service."""
    return PromptBuilder()


@lru_cache()
def get_chat_provider() -> ChatProvider:
    """Returns a cached ChatProvider selected by the CHAT_PROVIDER environment variable.

    Supported values are ``ollama`` (default) and ``openai``. Only the selected
    provider is constructed, so the Ollama path never requires OPENAI_API_KEY.

    Raises:
        ChatProviderError: If CHAT_PROVIDER names an unsupported provider.
    """
    provider_name = (os.getenv("CHAT_PROVIDER") or DEFAULT_CHAT_PROVIDER).strip().lower()

    if provider_name == "ollama":
        provider = OllamaChatProvider()
        logger.info(
            "Chat provider initialized | provider=ollama | model=%s | base_url=%s",
            provider.model_name,
            provider.base_url
        )
        return provider

    if provider_name == "openai":
        provider = OpenAIChatProvider()
        logger.info(
            "Chat provider initialized | provider=openai | model=%s",
            provider.model_name
        )
        return provider

    raise ChatProviderError(
        f"Unsupported CHAT_PROVIDER '{provider_name}'. Supported values: 'ollama', 'openai'."
    )


def get_chat_service() -> ChatService:
    """Returns a new ChatService instance, injecting cached dependencies."""
    return ChatService(
        retrieval_service=get_retrieval_service(),
        prompt_builder=get_prompt_builder(),
        chat_provider=get_chat_provider()
    )


def get_ingestion_service() -> IngestionService:
    """Returns a new IngestionService instance, injecting dependencies."""
    return IngestionService(
        pdf_loader=get_pdf_loader(),
        text_chunker=get_text_chunker(),
        embedding_service=get_embedding_service(),
        vector_store=get_vector_store()
    )


# =====================================================================
# AUTHENTICATION PROVIDERS
# =====================================================================

def get_auth_service(session: Session = Depends(get_db)) -> AuthService:
    """Returns an AuthService bound to the request's database session.

    Not cached: the session is per-request, so every request needs its own
    service. Tests override this provider the same way they override the RAG
    ones.
    """
    return AuthService(session=session)


def get_current_user(
    credentials: HTTPAuthorizationCredentials | None = Depends(bearer_scheme),
    auth_service: AuthService = Depends(get_auth_service),
) -> User:
    """Resolves the ``Authorization: Bearer`` header to the authenticated user.

    The single place token validation happens. Endpoints that need an
    authenticated caller depend on this and receive a ``User``; they never see a
    token, never decode one, and never accept an identity from the request body.

    The chain is: read the Bearer credentials, verify the JWT's signature and
    expiry, take the user id from the verified ``sub`` claim, load that user from
    the database, and confirm the account is active.

    Every failure raises ``InvalidTokenError``, which the application-level
    handler maps to 401 with a ``WWW-Authenticate: Bearer`` header and a message
    that does not distinguish "no token" from "expired" from "unknown user".

    Raises:
        InvalidTokenError: If no valid Bearer token identifies an active user.
    """
    if credentials is None or not credentials.credentials:
        # No Authorization header, or one that is not the Bearer scheme.
        raise InvalidTokenError("Not authenticated.")

    return auth_service.get_user_from_token(credentials.credentials)
