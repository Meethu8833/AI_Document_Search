"""Unit tests for the password hashing and access-token primitives.

Pure functions over the crypto libraries — no database and no HTTP, so nothing
here needs the ``auth_database`` fixture.
"""

import uuid
from datetime import datetime, timedelta, timezone

import jwt
import pytest

from app.core.config import get_settings
from app.utils.exceptions import InvalidTokenError
from app.utils.security import (
    ACCESS_TOKEN_TYPE,
    create_access_token,
    decode_access_token,
    hash_password,
    verify_password,
)


# =====================================================================
# 1. PASSWORD HASHING
# =====================================================================

def test_hash_password_returns_argon2id_hash():
    """The stored value must be an Argon2id hash, not the password."""
    password = "correct horse battery staple"

    hashed = hash_password(password)

    assert hashed.startswith("$argon2id$")
    assert password not in hashed


def test_hash_password_is_salted():
    """The same password must hash to different values.

    A per-hash salt is what stops one precomputed table from breaking every
    account that happens to share a password.
    """
    assert hash_password("password123") != hash_password("password123")


def test_verify_password_accepts_the_correct_password():
    """A matching password verifies against its own hash."""
    assert verify_password("password123", hash_password("password123")) is True


def test_verify_password_rejects_the_wrong_password():
    """A non-matching password does not verify."""
    assert verify_password("wrong-password", hash_password("password123")) is False


def test_verify_password_is_case_sensitive():
    """Passwords are not normalized the way email addresses are."""
    assert verify_password("Password123", hash_password("password123")) is False


def test_verify_password_returns_false_for_a_malformed_hash():
    """An unparseable stored hash fails closed rather than raising.

    A corrupt row must not turn into a 500 that tells the caller something is
    wrong with *that account* specifically.
    """
    assert verify_password("password123", "not-a-valid-argon2-hash") is False


def test_verify_password_distinguishes_two_different_passwords():
    """Hashes are not interchangeable between passwords."""
    hash_a = hash_password("password-a")

    assert verify_password("password-a", hash_a) is True
    assert verify_password("password-b", hash_a) is False


# =====================================================================
# 2. ACCESS TOKEN CREATION
# =====================================================================

def test_create_access_token_contains_subject_and_expiration():
    """The token carries the user id as `sub` and a future `exp`."""
    user_id = uuid.uuid4()
    settings = get_settings()

    token = create_access_token(user_id)
    payload = jwt.decode(token, settings.jwt_secret_key, algorithms=[settings.jwt_algorithm])

    assert payload["sub"] == str(user_id)
    assert payload["type"] == ACCESS_TOKEN_TYPE
    assert "exp" in payload
    assert "iat" in payload

    expires_at = datetime.fromtimestamp(payload["exp"], tz=timezone.utc)
    assert expires_at > datetime.now(timezone.utc)


def test_create_access_token_honours_the_configured_lifetime():
    """`exp` sits at roughly `ACCESS_TOKEN_EXPIRE_MINUTES` from now."""
    settings = get_settings()

    token = create_access_token(uuid.uuid4())
    payload = jwt.decode(token, settings.jwt_secret_key, algorithms=[settings.jwt_algorithm])

    expires_at = datetime.fromtimestamp(payload["exp"], tz=timezone.utc)
    expected = datetime.now(timezone.utc) + timedelta(minutes=settings.access_token_expire_minutes)

    # A minute of slack: the assertion is about the configured lifetime being
    # applied, not about clock precision.
    assert abs((expires_at - expected).total_seconds()) < 60


def test_access_token_carries_no_credential_material():
    """No password, hash or secret ends up in the payload.

    A JWT payload is base64, not encryption — anyone holding the token can read
    every claim in it.
    """
    settings = get_settings()

    token = create_access_token(uuid.uuid4())
    payload = jwt.decode(token, settings.jwt_secret_key, algorithms=[settings.jwt_algorithm])

    assert set(payload) == {"sub", "iat", "exp", "type"}
    assert settings.jwt_secret_key not in token


# =====================================================================
# 3. ACCESS TOKEN VALIDATION
# =====================================================================

def test_decode_access_token_round_trips_the_user_id():
    """A freshly created token decodes back to the same id."""
    user_id = uuid.uuid4()

    assert decode_access_token(create_access_token(user_id)) == user_id


def test_decode_access_token_rejects_a_malformed_token():
    """Anything that is not a JWT is rejected."""
    with pytest.raises(InvalidTokenError):
        decode_access_token("this-is-not-a-jwt")


def test_decode_access_token_rejects_an_empty_token():
    """An empty string is not a token."""
    with pytest.raises(InvalidTokenError):
        decode_access_token("")


def test_decode_access_token_rejects_a_foreign_signature():
    """A token signed with a different key must not be accepted.

    This is the test that fails if signature verification is ever turned off.
    """
    settings = get_settings()
    forged = jwt.encode(
        {
            "sub": str(uuid.uuid4()),
            "exp": datetime.now(timezone.utc) + timedelta(minutes=30),
            "type": ACCESS_TOKEN_TYPE,
        },
        "an-entirely-different-signing-key-of-sufficient-length",
        algorithm=settings.jwt_algorithm,
    )

    with pytest.raises(InvalidTokenError):
        decode_access_token(forged)


def test_decode_access_token_rejects_an_expired_token():
    """Expiry is enforced, not merely recorded."""
    settings = get_settings()
    expired = jwt.encode(
        {
            "sub": str(uuid.uuid4()),
            "iat": datetime.now(timezone.utc) - timedelta(hours=2),
            "exp": datetime.now(timezone.utc) - timedelta(hours=1),
            "type": ACCESS_TOKEN_TYPE,
        },
        settings.jwt_secret_key,
        algorithm=settings.jwt_algorithm,
    )

    with pytest.raises(InvalidTokenError):
        decode_access_token(expired)


def test_decode_access_token_rejects_an_unsigned_token():
    """A token declaring `alg: none` must never be trusted.

    The classic JWT bypass: without an explicit algorithm allow-list a decoder
    can be talked into skipping verification by the token itself.
    """
    unsigned = jwt.encode(
        {
            "sub": str(uuid.uuid4()),
            "exp": datetime.now(timezone.utc) + timedelta(minutes=30),
            "type": ACCESS_TOKEN_TYPE,
        },
        key="",
        algorithm="none",
    )

    with pytest.raises(InvalidTokenError):
        decode_access_token(unsigned)


def test_decode_access_token_rejects_a_missing_subject():
    """A correctly signed token with no `sub` identifies nobody."""
    settings = get_settings()
    subjectless = jwt.encode(
        {
            "exp": datetime.now(timezone.utc) + timedelta(minutes=30),
            "type": ACCESS_TOKEN_TYPE,
        },
        settings.jwt_secret_key,
        algorithm=settings.jwt_algorithm,
    )

    with pytest.raises(InvalidTokenError):
        decode_access_token(subjectless)


def test_decode_access_token_rejects_a_non_uuid_subject():
    """A signed token whose subject is not one of our ids is rejected."""
    settings = get_settings()
    token = jwt.encode(
        {
            "sub": "administrator",
            "exp": datetime.now(timezone.utc) + timedelta(minutes=30),
            "type": ACCESS_TOKEN_TYPE,
        },
        settings.jwt_secret_key,
        algorithm=settings.jwt_algorithm,
    )

    with pytest.raises(InvalidTokenError):
        decode_access_token(token)


def test_decode_access_token_rejects_a_token_of_another_type():
    """Only tokens minted as access tokens are accepted here."""
    settings = get_settings()
    token = jwt.encode(
        {
            "sub": str(uuid.uuid4()),
            "exp": datetime.now(timezone.utc) + timedelta(minutes=30),
            "type": "refresh",
        },
        settings.jwt_secret_key,
        algorithm=settings.jwt_algorithm,
    )

    with pytest.raises(InvalidTokenError):
        decode_access_token(token)
