"""Password hashing and access-token primitives.

Everything cryptographic lives here so no endpoint, service or repository ever
touches a hash format or a JWT claim directly. Two rules hold throughout:

* A plaintext password is only ever passed to the hashing library. It is never
  compared with ``==``, never stored, and never logged — not even at DEBUG.
* A token is only ever read through :func:`decode_access_token`, which verifies
  the signature and the expiry. There is no "decode without verifying" helper,
  because an unverified JWT is attacker-controlled data.
"""

import logging
import uuid
from datetime import datetime, timedelta, timezone

import jwt
from argon2 import PasswordHasher
from argon2.exceptions import (
    HashingError,
    InvalidHashError,
    VerificationError,
    VerifyMismatchError,
)

from app.core.config import get_settings
from app.utils.exceptions import InvalidTokenError, PasswordHashingError

logger = logging.getLogger(__name__)

# Argon2id is the password-hashing competition winner and the current OWASP
# first choice. `argon2-cffi` defaults to the Argon2id variant with parameters
# tracking the RFC 9106 recommendations, so they are not overridden here: a
# hand-tuned constant would silently rot as the library's advice moves on.
_password_hasher = PasswordHasher()

# Token type claim. Present so a future refresh-token implementation cannot have
# its tokens accepted by this validator, and vice versa. Refresh tokens are out
# of scope for this task; the claim costs nothing and closes that door in advance.
ACCESS_TOKEN_TYPE = "access"


def hash_password(password: str) -> str:
    """Return an Argon2id encoded hash of ``password``.

    The returned string carries its own algorithm, parameters and salt, so no
    additional column is needed to verify it later.

    Args:
        password: The plaintext password. Not logged, not retained.

    Raises:
        PasswordHashingError: If the hashing backend fails. The cause is logged
            without the password.
    """
    try:
        return _password_hasher.hash(password)
    except HashingError as exc:
        # `exc` is logged rather than interpolating any argument of this
        # function, so the password cannot reach the log through the message.
        logger.error("Password hashing failed | reason=%s", exc)
        raise PasswordHashingError("Failed to hash the password.") from exc


def verify_password(password: str, password_hash: str) -> bool:
    """Return True when ``password`` matches ``password_hash``.

    Verification is delegated entirely to Argon2, which performs the comparison
    in constant time. A mismatch, a malformed stored hash and an unreadable hash
    all return False rather than raising: to a caller they are the same
    outcome — these credentials do not authenticate — and distinguishing them in
    a response would leak the state of the stored record.

    Args:
        password: The plaintext password supplied by the client.
        password_hash: The encoded hash loaded from the database.
    """
    try:
        return _password_hasher.verify(password_hash, password)
    except VerifyMismatchError:
        # The common case: a wrong password. Not logged — it is routine, and a
        # log line per failure is a denial-of-service amplifier.
        return False
    except (InvalidHashError, VerificationError) as exc:
        # A stored hash that Argon2 cannot parse. That is a data problem worth
        # surfacing to an operator, but it must not change what the client sees.
        logger.error("Stored password hash could not be verified | reason=%s", exc)
        return False


def create_access_token(user_id: uuid.UUID | str) -> str:
    """Return a signed JWT access token for ``user_id``.

    Claims: ``sub`` (the user id), ``exp`` (expiry), ``iat`` (issued at) and
    ``type`` (always ``access``). No email, no roles and no password material —
    the token is a bearer credential and its payload is readable by anyone
    holding it.

    Args:
        user_id: The subject of the token.

    Raises:
        ConfigurationError: If the signing configuration is missing or invalid.
    """
    settings = get_settings()

    issued_at = datetime.now(timezone.utc)
    expires_at = issued_at + timedelta(minutes=settings.access_token_expire_minutes)

    payload = {
        # `sub` must be a string: RFC 7519 defines it as a StringOrURI, and PyJWT
        # rejects non-string subjects on decode.
        "sub": str(user_id),
        "iat": issued_at,
        "exp": expires_at,
        "type": ACCESS_TOKEN_TYPE,
    }

    return jwt.encode(payload, settings.jwt_secret_key, algorithm=settings.jwt_algorithm)


def decode_access_token(token: str) -> uuid.UUID:
    """Verify ``token`` and return the user id it identifies.

    The signature and the expiry are both verified, and only the single
    configured algorithm is accepted — passing an explicit ``algorithms`` list is
    what prevents an attacker from presenting a token that declares ``alg:
    none`` or a weaker family in its own header.

    Args:
        token: The raw JWT taken from the Authorization header.

    Returns:
        The ``sub`` claim, parsed as a UUID.

    Raises:
        InvalidTokenError: If the token is malformed, expired, signed with the
            wrong key, of the wrong type, or carries a subject that is not a
            UUID. One exception type for every failure, so a caller cannot
            accidentally tell a client which one occurred.
        ConfigurationError: If the signing configuration is missing or invalid.
    """
    settings = get_settings()

    try:
        payload = jwt.decode(
            token,
            settings.jwt_secret_key,
            algorithms=[settings.jwt_algorithm],
            options={"require": ["sub", "exp"], "verify_signature": True, "verify_exp": True},
        )
    except jwt.ExpiredSignatureError as exc:
        raise InvalidTokenError("The access token has expired.") from exc
    except jwt.InvalidTokenError as exc:
        # Covers a bad signature, a malformed token, a missing required claim
        # and an unaccepted algorithm.
        raise InvalidTokenError("The access token is invalid.") from exc

    if payload.get("type") != ACCESS_TOKEN_TYPE:
        raise InvalidTokenError("The access token is invalid.")

    subject = payload.get("sub")
    try:
        return uuid.UUID(str(subject))
    except (ValueError, AttributeError, TypeError) as exc:
        # A well-signed token whose subject is not one of our ids. Only reachable
        # if tokens were minted by something else using the same secret, so it is
        # worth a log line — the subject is an identifier, not a credential.
        logger.warning("Access token carries a non-UUID subject | sub=%r", subject)
        raise InvalidTokenError("The access token is invalid.") from exc
