"""API Router endpoint for RAG chatbot operations.

Exposes the RAG ChatService functionality via HTTP routes, utilizing
dependency injection to route queries to the orchestrator.
"""

import logging
from fastapi import APIRouter, Depends, status

from app.api.dependencies import get_chat_service
from app.rag.chat_service import ChatRequest, ChatResponse, ChatService

logger = logging.getLogger(__name__)

router = APIRouter(
    prefix="/chat",
    tags=["chat"]
)


@router.post(
    "",
    response_model=ChatResponse,
    status_code=status.HTTP_200_OK,
    summary="Chat with Document Context",
    description=(
        "Executes a grounded question-answering workflow. Semantic context chunks "
        "are retrieved from the vector store, compiled into a prompt, and sent to "
        "the LLM provider to generate a citation-backed response."
    )
)
async def chat_with_context(
    request: ChatRequest,
    chat_service: ChatService = Depends(get_chat_service)
) -> ChatResponse:
    """Receives user query parameters, invokes the orchestrator, and returns the grounded answer."""
    logger.info(
        "API Chat request received | document_id=%s | top_k=%d | max_context_chars=%d",
        request.document_id or "None",
        request.top_k,
        request.max_context_characters
    )
    
    # Delegate execution to ChatService orchestrator
    response = await chat_service.chat(request)
    return response
