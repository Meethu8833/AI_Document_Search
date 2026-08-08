"""Persistence access for user accounts.

The repository owns every SQL statement touching ``users`` and nothing else: no
hashing, no token handling, no HTTP concerns. That keeps ``AuthService``
testable against a stand-in and keeps the query surface small enough to audit.

Callers pass a session in rather than the repository opening its own, so a
single request's reads and writes share one transaction.
"""

import logging
import uuid

from sqlalchemy import select
from sqlalchemy.orm import Session

from app.models.user import User

logger = logging.getLogger(__name__)


class UserRepository:
    """Read and write user rows."""

    def __init__(self, session: Session):
        """Bind the repository to a request-scoped session.

        Args:
            session: An open SQLAlchemy session. Not closed here — its lifetime
                belongs to the ``get_db`` dependency that created it.
        """
        self._session = session

    def get_by_id(self, user_id: uuid.UUID) -> User | None:
        """Return the user with this id, or None."""
        return self._session.get(User, user_id)

    def get_by_email(self, email: str) -> User | None:
        """Return the user with this exact email, or None.

        The email must already be normalized. This method does not normalize it,
        so a caller that skipped normalization gets a miss rather than a silent
        second match — a loud failure is better than two accounts for one person.
        """
        statement = select(User).where(User.email == email)
        return self._session.scalars(statement).one_or_none()

    def exists_by_email(self, email: str) -> bool:
        """Return True when an account already uses this (normalized) email.

        Selects the primary key rather than the row: the caller only needs the
        answer, and not loading ``password_hash`` keeps a credential out of
        memory on a path that has no use for it.
        """
        statement = select(User.id).where(User.email == email).limit(1)
        return self._session.scalars(statement).first() is not None

    def create(self, email: str, password_hash: str) -> User:
        """Insert a new user and return it, populated with database defaults.

        Flushes rather than commits: the commit belongs to the service, which
        knows whether the wider unit of work succeeded. The flush is what makes
        the generated id and the ``created_at``/``updated_at`` defaults readable
        immediately, and it is what surfaces a unique-violation here rather than
        at an unrelated point later.

        Args:
            email: An already-normalized address.
            password_hash: An encoded hash. Never a plaintext password.
        """
        user = User(email=email, password_hash=password_hash)
        self._session.add(user)
        self._session.flush()
        self._session.refresh(user)

        logger.info("User row created | user_id=%s", user.id)
        return user
