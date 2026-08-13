"""API endpoints for the anonymous (unregistered) guest tier.

One route: start a guest session. The limits it returns are enforced on the
document and chat routes, which read the session id from the ``X-Guest-Id``
header.

Nothing here authenticates anybody. A guest id is a handle to an allowance, not
a credential — it identifies a quota bucket and grants access to no account,
which is why it can be handed out to anyone who asks.
"""

import logging

from fastapi import APIRouter, Depends, status

from app.api.dependencies import get_guest_service
from app.schemas.guest import GuestSessionResponse
from app.services.guest_service import (
    GUEST_ALLOWED_EXTENSIONS,
    GUEST_QUESTION_LIMIT,
    GUEST_UPLOAD_LIMIT,
    GuestService,
    GuestSession,
)

logger = logging.getLogger(__name__)

router = APIRouter(
    prefix="/guest",
    tags=["guest"]
)


def to_response(session: GuestSession) -> GuestSessionResponse:
    """Projects a session onto the wire shape, id included."""
    return GuestSessionResponse(
        guest_id=session.guest_id,
        questions_limit=GUEST_QUESTION_LIMIT,
        questions_used=session.questions_used,
        questions_remaining=session.questions_remaining,
        uploads_limit=GUEST_UPLOAD_LIMIT,
        uploads_used=session.documents_used,
        uploads_remaining=session.uploads_remaining,
        allowed_extensions=sorted(GUEST_ALLOWED_EXTENSIONS),
    )


@router.post(
    "/session",
    response_model=GuestSessionResponse,
    status_code=status.HTTP_201_CREATED,
    summary="Start a Guest Session",
    description=(
        "Creates an anonymous session so a visitor can try the product without "
        "registering, and returns its allowance: how many documents may be "
        "uploaded, which file types are permitted, and how many questions may "
        "be asked. Send the returned `guest_id` as the `X-Guest-Id` header on "
        "every subsequent request. The counts are held server-side, so clearing "
        "browser storage does not reset them. Signing in removes the limits."
    )
)
def create_guest_session(
    guest_service: GuestService = Depends(get_guest_service),
) -> GuestSessionResponse:
    """Endpoint minting a fresh guest session with a full allowance."""
    session = guest_service.create_session()

    # The id is deliberately absent from the log: it is the handle to this
    # visitor's allowance, and a log is a poor place to leave one.
    logger.info(
        "API Guest session issued | questions_limit=%d | uploads_limit=%d",
        GUEST_QUESTION_LIMIT,
        GUEST_UPLOAD_LIMIT,
    )
    return to_response(session)
