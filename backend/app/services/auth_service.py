"""Authentication business logic: registration, login and token-holder lookup.

This layer decides *what* authentication means; the repository decides how it is
stored and ``app.utils.security`` decides how it is hashed and signed. Endpoints
call only this class, which is what keeps token validation from being reimplemented
per route.
"""

import logging
import uuid

from sqlalchemy.exc import IntegrityError
from sqlalchemy.orm import Session

from app.models.user import User, normalize_email
from app.repositories.user_repository import UserRepository
from app.utils.exceptions import (
    EmailAlreadyRegisteredError,
    InvalidCredentialsError,
    InvalidTokenError,
)
from app.utils.security import (
    create_access_token,
    decode_access_token,
    hash_password,
    verify_password,
)

logger = logging.getLogger(__name__)

# Compared against when no account matches the supplied address, purely so a
# failed login costs the same Argon2 verification as a successful one. Without
# it, "no such user" returns in microseconds while "wrong password" takes tens
# of milliseconds, and that gap alone enumerates registered addresses.
#
# A hash of a random, unknowable password: it can never be matched by any input.
_DUMMY_PASSWORD_HASH = hash_password(uuid.uuid4().hex + uuid.uuid4().hex)


class AuthService:
    """Registration, credential verification and token resolution."""

    def __init__(self, session: Session, repository: UserRepository | None = None):
        """Bind the service to a request-scoped session.

        Args:
            session: An open session. The service commits it on writes; the
                ``get_db`` dependency still owns closing and rollback.
            repository: Overridable for tests. Defaults to a ``UserRepository``
                over the same session, so both share one transaction.
        """
        self._session = session
        self._repository = repository or UserRepository(session)

    def register(self, email: str, password: str) -> User:
        """Create a new account and return it.

        Args:
            email: Address to register. Normalized here as well as in the
                request schema, so a non-HTTP caller cannot bypass it.
            password: The plaintext password. Hashed immediately and never
                retained, logged, or passed anywhere else.

        Returns:
            The persisted user.

        Raises:
            EmailAlreadyRegisteredError: If the address already has an account.
            PasswordHashingError: If the hashing backend fails.
        """
        normalized_email = normalize_email(email)

        # A pre-check gives the clean 409 in the ordinary case. It is not the
        # guarantee — two concurrent registrations can both pass it — which is
        # why the insert below is also guarded.
        if self._repository.exists_by_email(normalized_email):
            logger.info("Registration rejected: email already registered")
            raise EmailAlreadyRegisteredError("An account with this email already exists.")

        password_hash = hash_password(password)

        try:
            user = self._repository.create(email=normalized_email, password_hash=password_hash)
            self._session.commit()
        except IntegrityError as exc:
            # The unique index on `users.email` is the real arbiter. Reaching
            # here means another request registered the same address between the
            # check above and this insert; the loser reports the same 409.
            self._session.rollback()
            logger.info("Registration lost a race on the unique email index")
            raise EmailAlreadyRegisteredError("An account with this email already exists.") from exc

        logger.info("User registered | user_id=%s", user.id)
        return user

    def authenticate(self, email: str, password: str) -> User:
        """Verify credentials and return the authenticated user.

        Every failure — unknown address, wrong password, deactivated account —
        raises the same exception with the same message. The caller cannot tell
        them apart, and so neither can a client probing for valid addresses.

        Args:
            email: Address to authenticate. Normalized identically to registration.
            password: The plaintext password. Passed only to Argon2.

        Raises:
            InvalidCredentialsError: If the credentials do not authenticate an
                active account.
        """
        normalized_email = normalize_email(email)
        user = self._repository.get_by_email(normalized_email)

        # Verify unconditionally, against the dummy hash when there is no user,
        # so the response time does not reveal whether the address is registered.
        password_matches = verify_password(
            password,
            user.password_hash if user else _DUMMY_PASSWORD_HASH,
        )

        if user is None or not password_matches:
            logger.info("Login failed: invalid credentials")
            raise InvalidCredentialsError("Incorrect email or password.")

        if not user.is_active:
            # Logged with the id because the account is known to exist and an
            # operator needs to see attempts against a disabled account. The
            # client is told nothing beyond the generic message.
            logger.warning("Login rejected: account is inactive | user_id=%s", user.id)
            raise InvalidCredentialsError("Incorrect email or password.")

        logger.info("User authenticated | user_id=%s", user.id)
        return user

    def create_access_token_for_user(self, user: User) -> str:
        """Return a signed access token identifying ``user``."""
        return create_access_token(user.id)

    def get_user_from_token(self, token: str) -> User:
        """Resolve a bearer token to its active user.

        The token is the only input: the user id comes from the verified ``sub``
        claim, never from the request body, a query parameter or a header the
        client controls. The account is then re-read from the database on every
        request, so deleting or deactivating a user takes effect immediately
        rather than at token expiry.

        Args:
            token: The raw JWT from the Authorization header.

        Raises:
            InvalidTokenError: If the token fails verification, or names a user
                who does not exist or is inactive.
        """
        user_id = decode_access_token(token)

        user = self._repository.get_by_id(user_id)
        if user is None:
            # A validly signed token for a deleted account. Worth a log line —
            # it should not happen in normal operation.
            logger.warning("Token references a nonexistent user | user_id=%s", user_id)
            raise InvalidTokenError("Could not validate credentials.")

        if not user.is_active:
            logger.warning("Token references an inactive user | user_id=%s", user.id)
            raise InvalidTokenError("Could not validate credentials.")

        return user
