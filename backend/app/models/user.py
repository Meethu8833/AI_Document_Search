"""ORM model for a registered user account.

Deliberately minimal: identity, credentials and lifecycle only. Document
ownership, roles and profile data are separate concerns and are not modelled
here — adding them later is an additive migration, whereas removing speculative
columns is not.
"""

import uuid
from datetime import datetime

from sqlalchemy import Boolean, DateTime, String, func
from sqlalchemy.dialects.postgresql import UUID as PostgresUUID
from sqlalchemy.orm import Mapped, mapped_column

from app.db.base import Base

# The maximum length of an email address permitted by RFC 5321 (64-octet local
# part + '@' + 255-octet domain).
EMAIL_MAX_LENGTH = 320

# Argon2id encoded hashes are well under 200 characters, but the column is sized
# with headroom so raising the cost parameters, or migrating to another scheme,
# never requires a schema change.
PASSWORD_HASH_MAX_LENGTH = 255


def normalize_email(email: str) -> str:
    """Return the canonical stored form of an email address.

    Addresses are trimmed and lower-cased. The domain is genuinely
    case-insensitive, and while the local part is not per the RFC, no mainstream
    provider treats it as significant — so folding both halves is what users
    expect, and it is what makes ``UNIQUE(email)`` mean "one account per person"
    rather than "one account per capitalisation".

    Applied identically on registration and on login, which is what keeps
    ``User@Example.com`` from being able to register twice or fail to log in.
    """
    return email.strip().lower()


class User(Base):
    """A user account.

    The plaintext password is never an attribute of this class. Only
    ``password_hash`` exists, and it is excluded from every API schema — see
    ``app.schemas.auth.UserRead``.
    """

    __tablename__ = "users"

    id: Mapped[uuid.UUID] = mapped_column(
        PostgresUUID(as_uuid=True),
        primary_key=True,
        default=uuid.uuid4,
        doc="Stable public identifier for the account."
    )
    # `index=True` with `unique=True` yields a single unique index
    # (``ix_users_email``) rather than a UNIQUE constraint plus a separate
    # index. One structure serves both duties: it enforces "one account per
    # address" and it is what the lookup by email — performed on every login and
    # every registration — actually reads.
    email: Mapped[str] = mapped_column(
        String(EMAIL_MAX_LENGTH),
        nullable=False,
        unique=True,
        index=True,
        doc="Normalized (trimmed, lower-cased) email address. Unique across accounts."
    )
    password_hash: Mapped[str] = mapped_column(
        String(PASSWORD_HASH_MAX_LENGTH),
        nullable=False,
        doc="Argon2id encoded hash. Never the plaintext password, and never serialized."
    )
    is_active: Mapped[bool] = mapped_column(
        Boolean,
        nullable=False,
        server_default="true",
        doc="False disables authentication for the account without deleting it."
    )
    created_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True),
        nullable=False,
        server_default=func.now(),
        doc="When the account was created (timezone-aware, set by the database)."
    )
    updated_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True),
        nullable=False,
        server_default=func.now(),
        onupdate=func.now(),
        doc="When the account last changed (timezone-aware, set by the database)."
    )

    def __repr__(self) -> str:
        """Return a debug representation.

        Includes the id only. The email is personal data and the hash is a
        credential; neither belongs in a string that may end up in a log line
        or a traceback.
        """
        return f"<User id={self.id!s}>"
