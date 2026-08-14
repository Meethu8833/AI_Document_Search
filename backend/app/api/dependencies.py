"""Dependency injection providers for RAG pipeline and authentication services.

Provides centralized functions to resolve dependencies for FastAPI endpoints,
caching stateless service/client instances to optimize resource usage.

The authentication providers at the bottom are deliberately *not* cached: they
depend on a per-request database session, so a cached instance would outlive the
transaction it was built on.
"""

import logging
import os
from dataclasses import dataclass
from functools import lru_cache

from fastapi import Depends, Header
from fastapi.security import HTTPAuthorizationCredentials, HTTPBearer
from sqlalchemy.orm import Session

from app.db.session import get_db
from app.models.user import User
from app.services.auth_service import AuthService
from app.services.document_catalog_service import DocumentCatalogService
from app.services.guest_service import GuestService, GuestSession
from app.services.pdf_loader import PDFLoader
from app.services.upload_service import UploadService
from app.rag.text_chunker import TextChunker
from app.rag.embedding_service import EmbeddingService
from app.rag.vector_store import VectorStore, PineconeVectorStore
from app.rag.retrieval_service import RetrievalService
from app.rag.prompt_builder import PromptBuilder
from app.rag.chat_provider import ChatProvider, OllamaChatProvider, OpenAIChatProvider
from app.rag.chat_service import ChatService
from app.rag.suggestion_service import SuggestionService
from app.rag.ingestion_service import IngestionService
from app.utils.exceptions import ChatProviderError, EmbeddingError, InvalidTokenError

logger = logging.getLogger(__name__)

# Local Ollama is the project default: free, offline, and needs no API key.
DEFAULT_CHAT_PROVIDER = "ollama"

# The in-process sentence-transformers model stays the default for the same
# reason: free and offline. Hosted deployments set EMBEDDING_PROVIDER=gemini,
# since the local model needs more memory than a small container provides.
DEFAULT_EMBEDDING_PROVIDER = "local"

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
    """Returns a cached EmbeddingService using the EMBEDDING_PROVIDER backend.

    Supported values are ``local`` (default, the in-process sentence-transformers
    model) and ``gemini`` (the hosted API). Only the selected provider is
    constructed, so the Gemini path never imports torch — which is the point of
    the setting: the local model needs roughly 850MB of resident memory, more
    than a small container has.

    Raises:
        EmbeddingError: If EMBEDDING_PROVIDER names an unsupported provider.
    """
    provider_name = (os.getenv("EMBEDDING_PROVIDER") or DEFAULT_EMBEDDING_PROVIDER).strip().lower()

    if provider_name == "local":
        logger.info("Embedding provider initialized | provider=local")
        return EmbeddingService()

    if provider_name == "gemini":
        # Imported here, not at module scope, so the local path does not pay for
        # a module it will not use and vice versa.
        from app.rag.gemini_embedding_provider import GeminiEmbeddingProvider

        provider = GeminiEmbeddingProvider()
        logger.info(
            "Embedding provider initialized | provider=gemini | model=%s | dimensions=%s",
            provider.model_name,
            provider.embedding_dimension or "model default",
        )
        return EmbeddingService(provider=provider)

    raise EmbeddingError(
        f"Unsupported EMBEDDING_PROVIDER '{provider_name}'. Supported values: 'local', 'gemini'."
    )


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

    Supported values are ``ollama`` (default), ``openai`` and ``gemini``. Only
    the selected provider is constructed, so the Ollama path never requires
    OPENAI_API_KEY or GEMINI_API_KEY.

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

    if provider_name == "gemini":
        # Deferred import, consistent with the embedding factory above.
        from app.rag.gemini_chat_provider import GeminiChatProvider

        provider = GeminiChatProvider()
        logger.info(
            "Chat provider initialized | provider=gemini | model=%s",
            provider.model_name
        )
        return provider

    raise ChatProviderError(
        f"Unsupported CHAT_PROVIDER '{provider_name}'. "
        "Supported values: 'ollama', 'openai', 'gemini'."
    )


def get_chat_service() -> ChatService:
    """Returns a new ChatService instance, injecting cached dependencies."""
    return ChatService(
        retrieval_service=get_retrieval_service(),
        prompt_builder=get_prompt_builder(),
        chat_provider=get_chat_provider()
    )


@lru_cache()
def get_suggestion_service() -> SuggestionService:
    """Returns a cached SuggestionService for document opening questions.

    Cached deliberately, unlike ``get_chat_service``: the service holds a
    per-document result cache, and a fresh instance per request would discard it
    and pay for a new LLM call every time the welcome screen is shown.
    """
    return SuggestionService(
        retrieval_service=get_retrieval_service(),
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


# =====================================================================
# GUEST ACCESS PROVIDERS
# =====================================================================

# Cached, unlike the authentication providers: the guest store *is* the state,
# so a fresh instance per request would hand every visitor an empty allowance
# and make the limits unenforceable.
@lru_cache()
def get_guest_service() -> GuestService:
    """Returns the process-wide guest session store.

    Tests override this provider to get an isolated store, the same way they
    override the upload and catalog services.
    """
    return GuestService()


def get_guest_session_id(
    x_guest_id: str | None = Header(
        default=None,
        alias="X-Guest-Id",
        description="Guest session id from POST /api/v1/guest/session.",
    ),
) -> str | None:
    """Reads the guest session id from the request headers.

    A header rather than a cookie: the frontend already attaches a bearer token
    the same way, and it keeps this out of cross-site cookie behaviour entirely.
    """
    return x_guest_id


# The same Bearer scheme, but *not* declared as a security requirement.
#
# `get_optional_user` cannot depend on `bearer_scheme`: doing so makes FastAPI
# publish `security: [{BearerAuth: []}]` on every operation that uses it, which
# would tell Swagger UI and generated clients that a token is mandatory on the
# document and chat routes. It is not — those routes are the guest tier's whole
# purpose — so the header is read directly here and the operations stay
# correctly documented as usable without an account.
def get_optional_bearer_token(
    authorization: str | None = Header(
        default=None,
        alias="Authorization",
        description="Optional `Bearer <token>`. Omit it to be treated as a guest.",
        include_in_schema=False,
    ),
) -> str | None:
    """Extracts a Bearer token from the Authorization header, if one is present.

    Returns ``None`` for an absent header and for any non-Bearer scheme, which
    the caller treats as "anonymous". A malformed *Bearer* value is passed
    through as an empty token so it is rejected rather than silently ignored.
    """
    if not authorization:
        return None

    scheme, _, credentials = authorization.partition(" ")
    if scheme.lower() != "bearer":
        return None

    return credentials.strip()


def get_optional_user(
    token: str | None = Depends(get_optional_bearer_token),
    auth_service: AuthService = Depends(get_auth_service),
) -> User | None:
    """Resolves the caller to a user, or to ``None`` when not signed in.

    The permissive counterpart to :func:`get_current_user`, for the endpoints
    that serve both tiers. A *missing* token means "guest" and returns ``None``;
    a token that is present but bad still raises, so a client whose session has
    expired is told so rather than being silently downgraded to the free tier
    mid-session and left wondering why its documents vanished.
    """
    if token is None:
        return None

    return auth_service.get_user_from_token(token)


@dataclass
class Caller:
    """Who is making a request, across both tiers.

    Endpoints depend on this instead of branching on a nullable user, so the
    guest path cannot be forgotten at a call site: there is exactly one object,
    and it always knows which tier it belongs to.
    """

    user: User | None
    guest: GuestSession | None

    @property
    def is_guest(self) -> bool:
        """True when the free tier's limits apply to this request."""
        return self.user is None

    @property
    def owner_key(self) -> str:
        """The value recorded as a document's owner for this caller.

        The single place an identity becomes a storage key, so the catalog never
        has to know the difference between the two tiers: a signed-in user is
        their account UUID, a guest is their session id under a ``guest:``
        prefix. The prefix is what keeps the two namespaces from colliding — a
        guest id is ``secrets.token_urlsafe`` output and could otherwise, in
        principle, be mistaken for some other identifier.

        Guest ownership therefore lasts exactly as long as the guest session
        does. That is intended: the documents outlive the session on disk, but
        become unreachable, which is the same fail-closed treatment legacy
        entries get.
        """
        if self.user is not None:
            return str(self.user.id)

        return f"guest:{self.guest.guest_id}"


def get_caller(
    user: User | None = Depends(get_optional_user),
    guest_id: str | None = Depends(get_guest_session_id),
    guest_service: GuestService = Depends(get_guest_service),
) -> Caller:
    """Resolves the caller to a signed-in user or a live guest session.

    A valid token wins: a signed-in user who still has a stale guest id in
    storage is a full account, and their request must not be metered.

    Raises:
        GuestSessionRequiredError: If there is no user and no usable guest id.
    """
    if user is not None:
        return Caller(user=user, guest=None)

    return Caller(user=None, guest=guest_service.get_session(guest_id))
