"""Pydantic schemas for the anonymous guest tier.

The guest id is returned once, when the session is created, and echoed back by
the client on every later request. Everything else here is the allowance, sent
on each response so the UI can show what is left without keeping its own count
— the server stays the single source of truth for how many free questions
remain.
"""

from pydantic import BaseModel, Field


class GuestLimits(BaseModel):
    """What the free tier allows, and how much of it is left."""

    questions_limit: int = Field(
        ...,
        description="Total questions a guest may ask before registering."
    )
    questions_used: int = Field(
        ...,
        description="Questions already answered for this guest session."
    )
    questions_remaining: int = Field(
        ...,
        description="Questions still available. Never negative."
    )
    uploads_limit: int = Field(
        ...,
        description="Total documents a guest may upload before registering."
    )
    uploads_used: int = Field(
        ...,
        description="Documents already ingested for this guest session."
    )
    uploads_remaining: int = Field(
        ...,
        description="Uploads still available. Never negative."
    )
    allowed_extensions: list[str] = Field(
        ...,
        description="File extensions a guest may upload. Accounts get every supported format."
    )


class GuestSessionResponse(GuestLimits):
    """A newly created guest session: its id plus the starting allowance."""

    guest_id: str = Field(
        ...,
        description=(
            "Opaque session handle. Send it back as the X-Guest-Id header on "
            "every guest request. It is not a credential and grants no access "
            "to any account."
        )
    )
