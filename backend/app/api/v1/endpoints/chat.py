"""API Router endpoint for RAG chatbot operations.

Exposes the RAG ChatService functionality via HTTP routes, utilizing
dependency injection to route queries to the orchestrator.

The route serves both tiers. A signed-in user asks freely; a guest is metered
against the allowance held by ``GuestService``, and the response carries what
is left so the client never has to keep its own count.
"""

import logging
from fastapi import APIRouter, Depends, Response, status

from app.api.dependencies import (
    Caller,
    get_caller,
    get_chat_service,
    get_document_catalog_service,
    get_guest_service,
)
from app.rag.chat_service import ChatRequest, ChatResponse, ChatService, RetrievalScope
from app.services.document_authorization import assert_can_access, owned_document_ids
from app.services.document_catalog_service import DocumentCatalogService
from app.services.guest_service import GUEST_QUESTION_LIMIT, GuestService

logger = logging.getLogger(__name__)

router = APIRouter(
    prefix="/chat",
    tags=["chat"]
)

# The remaining free questions travel in headers rather than in the body: the
# body is `ChatResponse`, which is about the answer, and a guest-tier counter
# has no place in the shape a signed-in user receives.
GUEST_REMAINING_HEADER = "X-Guest-Questions-Remaining"
GUEST_LIMIT_HEADER = "X-Guest-Questions-Limit"


@router.post(
    "",
    response_model=ChatResponse,
    status_code=status.HTTP_200_OK,
    summary="Chat with Document Context",
    description=(
        "Executes a grounded question-answering workflow. Semantic context chunks "
        "are retrieved from the vector store, compiled into a prompt, and sent to "
        "the LLM provider to generate a citation-backed response.\n\n"
        "Signed-in users may ask without limit. Guests must supply the `X-Guest-Id` "
        f"header and may ask {GUEST_QUESTION_LIMIT} questions in total; the "
        "`X-Guest-Questions-Remaining` response header reports what is left, and a "
        "further question is refused with 403."
    ),
    responses={
        401: {"description": "An access token was supplied but is not valid"},
        403: {"description": "The guest session has used all its free questions"},
    }
)
async def chat_with_context(
    response: Response,
    request: ChatRequest,
    caller: Caller = Depends(get_caller),
    chat_service: ChatService = Depends(get_chat_service),
    catalog_service: DocumentCatalogService = Depends(get_document_catalog_service),
    guest_service: GuestService = Depends(get_guest_service)
) -> ChatResponse:
    """Receives user query parameters, invokes the orchestrator, and returns the grounded answer."""
    # Checked before any retrieval or generation happens: a guest who is out of
    # questions should cost nothing to refuse.
    if caller.is_guest:
        guest_service.check_can_ask(caller.guest)

    # Scope the question to what this caller owns, before anything is retrieved.
    #
    # Both branches matter. Naming a document proves nothing about the right to
    # read it, so a named document is authorized outright. Naming *no* document
    # is the subtler case: without a constraint the search would run across the
    # whole index and quote other callers' documents back in the answer, so the
    # caller's own ids are passed as an explicit allow-list.
    if request.document_id:
        assert_can_access(caller, request.document_id, catalog_service)
        scope = RetrievalScope(owner_id=caller.owner_key)
    else:
        scope = RetrievalScope(
            owner_id=caller.owner_key,
            document_ids=owned_document_ids(caller, catalog_service),
        )

    logger.info(
        "API Chat request received | tier=%s | document_id=%s | top_k=%d | max_context_chars=%d",
        "guest" if caller.is_guest else "user",
        request.document_id or "None",
        request.top_k,
        request.max_context_characters
    )

    # Delegate execution to ChatService orchestrator
    answer = await chat_service.chat(request, scope=scope)

    # Spend the allowance only now. Anything that failed above raised, so a
    # provider outage or a retrieval error never costs a guest one of their
    # free questions — they get to retry.
    if caller.is_guest:
        session = guest_service.consume_question(caller.guest)
        response.headers[GUEST_REMAINING_HEADER] = str(session.questions_remaining)
        response.headers[GUEST_LIMIT_HEADER] = str(GUEST_QUESTION_LIMIT)

    return answer
