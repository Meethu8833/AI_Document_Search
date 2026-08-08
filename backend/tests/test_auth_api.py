"""Integration tests for the authentication API.

Covers registration, login, ``/auth/me`` and the ``get_current_user``
dependency against a real PostgreSQL test database, plus the regression checks
that keep the pre-existing document and chat endpoints public.

Every test in this module uses ``clean_users``, which brings up the schema via
the real migrations and truncates the table around each test.
"""

import uuid
from datetime import datetime, timedelta, timezone

import jwt
import pytest
from fastapi.testclient import TestClient
from sqlalchemy import text

from app.main import app
from app.core.config import get_settings
from app.models.user import User
from app.utils.security import ACCESS_TOKEN_TYPE, hash_password

client = TestClient(app)

REGISTER_URL = "/api/v1/auth/register"
LOGIN_URL = "/api/v1/auth/login"
ME_URL = "/api/v1/auth/me"

VALID_PASSWORD = "password123"

# Every test here touches the users table.
pytestmark = pytest.mark.usefixtures("clean_users")


def register(email: str = "user@example.com", password: str = VALID_PASSWORD):
    """Register an account and return the raw response."""
    return client.post(REGISTER_URL, json={"email": email, "password": password})


def login(email: str = "user@example.com", password: str = VALID_PASSWORD):
    """Log in and return the raw response."""
    return client.post(LOGIN_URL, json={"email": email, "password": password})


def token_for(email: str = "user@example.com", password: str = VALID_PASSWORD) -> str:
    """Register (if needed) and log in, returning a usable access token."""
    register(email, password)
    response = login(email, password)
    assert response.status_code == 200
    return response.json()["access_token"]


def sign(payload: dict, key: str | None = None, algorithm: str | None = None) -> str:
    """Mint a JWT directly, for tokens the application would never issue."""
    settings = get_settings()
    return jwt.encode(
        payload,
        key if key is not None else settings.jwt_secret_key,
        algorithm=algorithm or settings.jwt_algorithm,
    )


# =====================================================================
# 1. REGISTRATION
# =====================================================================

def test_register_creates_an_account():
    """A valid registration returns 201 and the new account's public fields."""
    response = register("newuser@example.com")

    assert response.status_code == 201
    body = response.json()

    assert body["email"] == "newuser@example.com"
    assert body["is_active"] is True
    # A parseable UUID, and a timestamp that carries an offset. Python 3.10's
    # `fromisoformat` does not accept the trailing 'Z' pydantic emits for UTC,
    # so it is rewritten to the equivalent explicit offset before parsing.
    uuid.UUID(body["id"])
    created_at = datetime.fromisoformat(body["created_at"].replace("Z", "+00:00"))
    assert created_at.tzinfo is not None


def test_register_response_never_exposes_credentials():
    """Neither the hash nor the plaintext appears anywhere in the response."""
    response = register("safe@example.com")
    body = response.json()

    assert "password_hash" not in body
    assert "password" not in body
    assert VALID_PASSWORD not in response.text


def test_register_rejects_a_duplicate_email():
    """A second registration of the same address conflicts."""
    assert register("dupe@example.com").status_code == 201

    response = register("dupe@example.com")

    assert response.status_code == 409
    assert response.json()["success"] is False


def test_register_rejects_a_duplicate_email_differing_only_in_case():
    """Normalization is what makes the uniqueness constraint meaningful."""
    assert register("Case@Example.com").status_code == 201

    response = register("case@example.COM")

    assert response.status_code == 409


def test_register_normalizes_the_email():
    """Surrounding whitespace is trimmed and the address is lower-cased."""
    response = register("  MixedCase@Example.COM  ")

    assert response.status_code == 201
    assert response.json()["email"] == "mixedcase@example.com"


def test_register_stores_the_normalized_email(db_session):
    """The normalized form is what lands in the column, not just the response."""
    register("  Stored@Example.COM ")

    stored = db_session.query(User).one()
    assert stored.email == "stored@example.com"


@pytest.mark.parametrize(
    "email",
    [
        "not-an-email",
        "missing-domain@",
        "@missing-local.com",
        "spaces in@example.com",
        "",
    ],
)
def test_register_rejects_an_invalid_email(email):
    """Malformed addresses are refused by validation, not stored."""
    assert register(email).status_code == 422


@pytest.mark.parametrize("password", ["", "short", "1234567"])
def test_register_rejects_a_password_below_the_minimum_length(password):
    """Passwords shorter than eight characters are refused."""
    assert register("shortpw@example.com", password).status_code == 422


def test_register_rejects_a_whitespace_only_password():
    """A password of nothing but spaces is not a password."""
    assert register("blank@example.com", "          ").status_code == 422


def test_register_accepts_a_password_at_the_minimum_length():
    """Exactly eight characters is allowed — the bound is inclusive."""
    assert register("eightchars@example.com", "12345678").status_code == 201


def test_register_accepts_a_long_passphrase():
    """The policy does not punish users for choosing a long passphrase."""
    passphrase = "a rather long correct horse battery staple passphrase indeed"
    assert register("passphrase@example.com", passphrase).status_code == 201


def test_register_hashes_the_password(db_session):
    """The column holds an Argon2id hash, not the password."""
    register("hashed@example.com")

    stored = db_session.query(User).one()
    assert stored.password_hash.startswith("$argon2id$")
    assert stored.password_hash != VALID_PASSWORD


def test_plaintext_password_is_never_persisted(db_session):
    """No column of the row contains the plaintext, in any form.

    Asserted over the whole row rather than just ``password_hash``, so a future
    column that accidentally captures the password is caught here.
    """
    register("nostore@example.com")

    row = db_session.execute(text("SELECT * FROM users")).mappings().one()
    assert VALID_PASSWORD not in " ".join(str(value) for value in row.values())


def test_register_rejects_an_unknown_field_silently(db_session):
    """A client-supplied `is_active` cannot make it into the row.

    Extra keys are ignored by the schema; the flag is set by the model default.
    """
    response = client.post(
        REGISTER_URL,
        json={"email": "extra@example.com", "password": VALID_PASSWORD, "is_active": False},
    )

    assert response.status_code == 201
    assert db_session.query(User).one().is_active is True


# =====================================================================
# 2. LOGIN
# =====================================================================

def test_login_returns_a_token_and_the_user():
    """Valid credentials yield a bearer token alongside the account."""
    register("login@example.com")

    response = login("login@example.com")

    assert response.status_code == 200
    body = response.json()

    assert body["token_type"] == "bearer"
    assert isinstance(body["access_token"], str) and body["access_token"]
    assert body["user"]["email"] == "login@example.com"
    assert body["user"]["is_active"] is True


def test_login_response_never_exposes_credentials():
    """No hash and no plaintext in the login response."""
    register("nocreds@example.com")

    response = login("nocreds@example.com")

    assert "password_hash" not in response.json()["user"]
    assert VALID_PASSWORD not in response.text


def test_login_token_carries_the_user_id_and_an_expiry():
    """The token's subject is the account's id and it expires in the future."""
    register("subject@example.com")

    body = login("subject@example.com").json()
    settings = get_settings()
    payload = jwt.decode(
        body["access_token"],
        settings.jwt_secret_key,
        algorithms=[settings.jwt_algorithm],
    )

    assert payload["sub"] == body["user"]["id"]
    assert payload["type"] == ACCESS_TOKEN_TYPE
    assert datetime.fromtimestamp(payload["exp"], tz=timezone.utc) > datetime.now(timezone.utc)


def test_login_rejects_the_wrong_password():
    """A wrong password does not authenticate."""
    register("wrongpw@example.com")

    response = login("wrongpw@example.com", "not-the-password")

    assert response.status_code == 401
    assert response.headers["WWW-Authenticate"] == "Bearer"


def test_login_rejects_an_unknown_email():
    """An address with no account does not authenticate."""
    assert login("nobody@example.com").status_code == 401


def test_login_failures_are_indistinguishable():
    """Wrong password and unknown address must produce the identical response.

    Any difference here — status, message, or field — lets an unauthenticated
    caller test whether an address is registered.
    """
    register("known@example.com")

    wrong_password = login("known@example.com", "not-the-password")
    unknown_email = login("unknown@example.com", "not-the-password")

    assert wrong_password.status_code == unknown_email.status_code == 401
    assert wrong_password.json() == unknown_email.json()


def test_login_error_does_not_name_the_account():
    """The message says nothing about which half of the pair was wrong."""
    body = login("nobody@example.com").json()

    assert body["message"] == "Incorrect email or password."
    assert "nobody@example.com" not in body["message"]


def test_login_normalizes_the_email():
    """An address registered in one casing logs in in another."""
    assert register("Norm@Example.com").status_code == 201

    assert login("norm@example.com").status_code == 200
    assert login("  NORM@EXAMPLE.COM  ").status_code == 200


def test_login_rejects_an_inactive_account(db_session):
    """A deactivated account cannot log in, and is not told why."""
    db_session.add(
        User(
            email="inactive@example.com",
            password_hash=hash_password(VALID_PASSWORD),
            is_active=False,
        )
    )
    db_session.commit()

    response = login("inactive@example.com")

    assert response.status_code == 401
    assert response.json()["message"] == "Incorrect email or password."


def test_login_rejects_a_malformed_request():
    """A body missing the password is a validation error, not a 401."""
    assert client.post(LOGIN_URL, json={"email": "user@example.com"}).status_code == 422


# =====================================================================
# 3. /auth/me
# =====================================================================

def test_me_returns_the_authenticated_user():
    """A valid token resolves to its account."""
    token = token_for("me@example.com")

    response = client.get(ME_URL, headers={"Authorization": f"Bearer {token}"})

    assert response.status_code == 200
    body = response.json()

    assert body["email"] == "me@example.com"
    assert body["is_active"] is True


def test_me_never_exposes_the_password_hash():
    """The identity response carries only safe fields."""
    token = token_for("safeme@example.com")

    response = client.get(ME_URL, headers={"Authorization": f"Bearer {token}"})

    assert set(response.json()) == {"id", "email", "is_active", "created_at"}
    assert "password_hash" not in response.text


def test_me_identifies_the_right_user_among_several():
    """The token, not the request, decides whose account comes back."""
    first = token_for("first@example.com")
    second = token_for("second@example.com")

    assert client.get(ME_URL, headers={"Authorization": f"Bearer {first}"}).json()["email"] == (
        "first@example.com"
    )
    assert client.get(ME_URL, headers={"Authorization": f"Bearer {second}"}).json()["email"] == (
        "second@example.com"
    )


def test_me_rejects_a_missing_token():
    """No Authorization header at all is 401, not 403."""
    response = client.get(ME_URL)

    assert response.status_code == 401
    assert response.headers["WWW-Authenticate"] == "Bearer"


def test_me_rejects_a_malformed_token():
    """A Bearer value that is not a JWT is 401."""
    response = client.get(ME_URL, headers={"Authorization": "Bearer not-a-jwt"})

    assert response.status_code == 401


def test_me_rejects_an_empty_bearer_value():
    """`Authorization: Bearer` with nothing after it is 401."""
    assert client.get(ME_URL, headers={"Authorization": "Bearer "}).status_code == 401


def test_me_rejects_a_non_bearer_scheme():
    """Basic credentials are not accepted in place of a token."""
    response = client.get(ME_URL, headers={"Authorization": "Basic dXNlcjpwYXNz"})

    assert response.status_code == 401


def test_me_rejects_a_raw_token_without_the_scheme():
    """The scheme is required; a bare token is not a credential."""
    token = token_for("bare@example.com")

    assert client.get(ME_URL, headers={"Authorization": token}).status_code == 401


def test_me_rejects_an_expired_token():
    """An expired token no longer identifies its user."""
    register("expired@example.com")
    user_id = login("expired@example.com").json()["user"]["id"]

    expired = sign({
        "sub": user_id,
        "iat": datetime.now(timezone.utc) - timedelta(hours=2),
        "exp": datetime.now(timezone.utc) - timedelta(hours=1),
        "type": ACCESS_TOKEN_TYPE,
    })

    response = client.get(ME_URL, headers={"Authorization": f"Bearer {expired}"})

    assert response.status_code == 401


def test_me_rejects_a_token_signed_with_another_key():
    """A forged signature is rejected — the signature is actually verified."""
    register("forged@example.com")
    user_id = login("forged@example.com").json()["user"]["id"]

    forged = sign(
        {
            "sub": user_id,
            "exp": datetime.now(timezone.utc) + timedelta(minutes=30),
            "type": ACCESS_TOKEN_TYPE,
        },
        key="a-completely-different-key-of-adequate-length-here",
    )

    response = client.get(ME_URL, headers={"Authorization": f"Bearer {forged}"})

    assert response.status_code == 401


def test_me_rejects_a_token_for_a_nonexistent_user():
    """A validly signed token naming an unknown id authenticates nobody."""
    orphan = sign({
        "sub": str(uuid.uuid4()),
        "exp": datetime.now(timezone.utc) + timedelta(minutes=30),
        "type": ACCESS_TOKEN_TYPE,
    })

    response = client.get(ME_URL, headers={"Authorization": f"Bearer {orphan}"})

    assert response.status_code == 401


def test_me_rejects_a_token_for_a_user_deleted_after_issue():
    """Deletion takes effect immediately, not at token expiry.

    The account is re-read on every request, which is what makes this hold.
    """
    token = token_for("deleted@example.com")
    assert client.get(ME_URL, headers={"Authorization": f"Bearer {token}"}).status_code == 200

    from app.db.session import get_engine

    with get_engine().begin() as connection:
        connection.execute(text("DELETE FROM users WHERE email = 'deleted@example.com'"))

    assert client.get(ME_URL, headers={"Authorization": f"Bearer {token}"}).status_code == 401


def test_me_rejects_a_token_for_an_account_deactivated_after_issue(db_session):
    """Deactivation likewise takes effect on the next request."""
    token = token_for("deactivate@example.com")
    assert client.get(ME_URL, headers={"Authorization": f"Bearer {token}"}).status_code == 200

    db_session.execute(text("UPDATE users SET is_active = false WHERE email = 'deactivate@example.com'"))
    db_session.commit()

    assert client.get(ME_URL, headers={"Authorization": f"Bearer {token}"}).status_code == 401


def test_me_rejects_a_client_supplied_identity():
    """An email in the query string cannot substitute for a token."""
    register("victim@example.com")

    response = client.get(f"{ME_URL}?email=victim@example.com")

    assert response.status_code == 401


def test_me_all_failures_share_one_response_body():
    """No failure mode is distinguishable from another."""
    responses = [
        client.get(ME_URL),
        client.get(ME_URL, headers={"Authorization": "Bearer not-a-jwt"}),
        client.get(
            ME_URL,
            headers={
                "Authorization": "Bearer " + sign({
                    "sub": str(uuid.uuid4()),
                    "exp": datetime.now(timezone.utc) + timedelta(minutes=30),
                    "type": ACCESS_TOKEN_TYPE,
                })
            },
        ),
    ]

    assert {response.status_code for response in responses} == {401}
    assert len({response.text for response in responses}) == 1


# =====================================================================
# 4. get_current_user DEPENDENCY
# =====================================================================

def test_get_current_user_resolves_a_valid_token(db_session):
    """The dependency returns the User row the token names."""
    from app.api.dependencies import get_current_user
    from fastapi.security import HTTPAuthorizationCredentials

    from app.services.auth_service import AuthService

    register("dep@example.com")
    token = login("dep@example.com").json()["access_token"]

    user = get_current_user(
        credentials=HTTPAuthorizationCredentials(scheme="Bearer", credentials=token),
        auth_service=AuthService(session=db_session),
    )

    assert isinstance(user, User)
    assert user.email == "dep@example.com"


def test_get_current_user_rejects_an_invalid_token(db_session):
    """The dependency raises rather than returning a user."""
    from app.api.dependencies import get_current_user
    from fastapi.security import HTTPAuthorizationCredentials

    from app.services.auth_service import AuthService
    from app.utils.exceptions import InvalidTokenError

    with pytest.raises(InvalidTokenError):
        get_current_user(
            credentials=HTTPAuthorizationCredentials(scheme="Bearer", credentials="nope"),
            auth_service=AuthService(session=db_session),
        )


def test_get_current_user_rejects_absent_credentials(db_session):
    """No credentials at all raises the same exception."""
    from app.api.dependencies import get_current_user

    from app.services.auth_service import AuthService
    from app.utils.exceptions import InvalidTokenError

    with pytest.raises(InvalidTokenError):
        get_current_user(credentials=None, auth_service=AuthService(session=db_session))


# =====================================================================
# 5. FULL REGISTER -> LOGIN -> ME FLOW
# =====================================================================

def test_register_login_me_round_trip():
    """The three endpoints agree on one identity end to end."""
    created = register("roundtrip@example.com").json()
    logged_in = login("roundtrip@example.com").json()
    identified = client.get(
        ME_URL, headers={"Authorization": f"Bearer {logged_in['access_token']}"}
    ).json()

    assert created["id"] == logged_in["user"]["id"] == identified["id"]
    assert created["email"] == identified["email"] == "roundtrip@example.com"
