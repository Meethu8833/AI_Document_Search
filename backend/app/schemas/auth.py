"""Pydantic schemas for authentication requests and responses.

``UserRead`` is the only user shape that ever leaves the API. It is built from
an explicit field list rather than by excluding ``password_hash``, so a column
added to the model in future is invisible to clients until someone deliberately
adds it here.
"""

import uuid
from datetime import datetime

from pydantic import BaseModel, ConfigDict, EmailStr, Field, field_validator

from app.models.user import EMAIL_MAX_LENGTH, normalize_email

# OWASP's current guidance: an 8-character floor, with a high ceiling rather
# than composition rules (no "must contain a symbol"), which measurably push
# users towards predictable patterns. The upper bound is not a usability
# constraint — it caps the work an unauthenticated caller can ask Argon2 to do.
MIN_PASSWORD_LENGTH = 8
MAX_PASSWORD_LENGTH = 128


class UserCreate(BaseModel):
    """Registration request body."""

    email: EmailStr = Field(
        ...,
        max_length=EMAIL_MAX_LENGTH,
        description="Email address for the new account. Case-insensitive."
    )
    password: str = Field(
        ...,
        min_length=MIN_PASSWORD_LENGTH,
        max_length=MAX_PASSWORD_LENGTH,
        description=f"Password, {MIN_PASSWORD_LENGTH}-{MAX_PASSWORD_LENGTH} characters."
    )

    @field_validator("email")
    @classmethod
    def _normalize(cls, value: str) -> str:
        """Fold the address to its canonical stored form at the edge.

        Normalizing here rather than in the service means the duplicate check,
        the insert and the login lookup all see the identical string without
        each having to remember to call it.
        """
        return normalize_email(value)

    @field_validator("password")
    @classmethod
    def _reject_blank_password(cls, value: str) -> str:
        """Reject passwords that are only whitespace.

        The password itself is passed through unchanged — trimming it would mean
        a password chosen with a trailing space could never be typed again.
        """
        if not value.strip():
            raise ValueError("Password must not consist only of whitespace.")
        return value

    model_config = ConfigDict(
        json_schema_extra={
            "example": {
                "email": "user@example.com",
                "password": "password123"
            }
        }
    )


class UserLogin(BaseModel):
    """Login request body.

    ``password`` carries only a length ceiling: the minimum belongs to
    registration. Enforcing it here would reject a short legacy password with a
    422 that says "too short", which tells an attacker their guess was the wrong
    *shape* — login must answer identically however the credentials are wrong.
    """

    email: EmailStr = Field(
        ...,
        max_length=EMAIL_MAX_LENGTH,
        description="Email address of the account. Case-insensitive."
    )
    password: str = Field(
        ...,
        max_length=MAX_PASSWORD_LENGTH,
        description="Account password."
    )

    @field_validator("email")
    @classmethod
    def _normalize(cls, value: str) -> str:
        """Apply exactly the normalization registration applied."""
        return normalize_email(value)

    model_config = ConfigDict(
        json_schema_extra={
            "example": {
                "email": "user@example.com",
                "password": "password123"
            }
        }
    )


class UserRead(BaseModel):
    """Public representation of a user account.

    Contains no credential material. ``password_hash`` is absent by
    construction: this model lists what may be returned rather than subtracting
    what may not.
    """

    model_config = ConfigDict(
        from_attributes=True,
        json_schema_extra={
            "example": {
                "id": "4ef0f56b-acde-4f11-b8de-acde48001122",
                "email": "user@example.com",
                "is_active": True,
                "created_at": "2026-01-15T09:31:22.481920+00:00"
            }
        }
    )

    id: uuid.UUID = Field(
        ...,
        description="Unique identifier of the user account"
    )
    email: str = Field(
        ...,
        description="Normalized email address of the account"
    )
    is_active: bool = Field(
        ...,
        description="Whether the account may authenticate"
    )
    created_at: datetime = Field(
        ...,
        description="UTC timestamp (ISO 8601 with offset) when the account was created"
    )


class TokenResponse(BaseModel):
    """Successful login response: the bearer token plus the account it belongs to.

    The user object is included so the client does not have to make an immediate
    follow-up call to ``/auth/me`` just to render who is signed in.
    """

    access_token: str = Field(
        ...,
        description="Signed JWT to send as 'Authorization: Bearer <token>'"
    )
    token_type: str = Field(
        "bearer",
        description="Authorization scheme for the token; always 'bearer'"
    )
    user: UserRead = Field(
        ...,
        description="The authenticated account"
    )

    model_config = ConfigDict(
        json_schema_extra={
            "example": {
                "access_token": "eyJhbGciOiJIUzI1NiIsInR5cCI6IkpXVCJ9...",
                "token_type": "bearer",
                "user": {
                    "id": "4ef0f56b-acde-4f11-b8de-acde48001122",
                    "email": "user@example.com",
                    "is_active": True,
                    "created_at": "2026-01-15T09:31:22.481920+00:00"
                }
            }
        }
    )
