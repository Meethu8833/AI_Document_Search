"""Dependency injection providers for RAG pipeline services.

Provides centralized functions to resolve dependencies for FastAPI endpoints,
caching stateless service/client instances to optimize resource usage.
"""

from functools import lru_cache

from app.services.pdf_loader import PDFLoader
from app.rag.text_chunker import TextChunker
from app.rag.embedding_service import EmbeddingService
from app.rag.vector_store import VectorStore, PineconeVectorStore
from app.rag.retrieval_service import RetrievalService
from app.rag.prompt_builder import PromptBuilder
from app.rag.chat_provider import ChatProvider, OpenAIChatProvider
from app.rag.chat_service import ChatService
from app.rag.ingestion_service import IngestionService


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
    """Returns a cached instance of the OpenAIChatProvider with connection pool."""
    return OpenAIChatProvider()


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
