"""API endpoints for user registration, login and identity.

Following the pattern of the document and chat routers, this layer only maps
HTTP to the service: it holds no credential logic. Hashing, verification and
token handling live in ``AuthService`` and ``app.utils.security``; the failure
cases are raised as domain exceptions and translated centrally in ``app.main``.

These routes are additive. No existing endpoint gains an authentication
requirement from this module.
"""

import logging

from fastapi import APIRouter, Depends, status

from app.api.dependencies import get_auth_service, get_current_user
from app.models.user import User
from app.schemas.auth import TokenResponse, UserCreate, UserLogin, UserRead
from app.services.auth_service import AuthService

logger = logging.getLogger(__name__)

router = APIRouter(
    prefix="/auth",
    tags=["auth"]
)


@router.post(
    "/register",
    response_model=UserRead,
    status_code=status.HTTP_201_CREATED,
    summary="Register a New User",
    description=(
        "Creates a user account. The email address is normalized (trimmed and "
        "lower-cased) before the uniqueness check, so addresses differing only "
        "in case cannot both register. The password is hashed with Argon2id and "
        "the plaintext is never stored. Responds 409 if the address is already "
        "registered. The response never includes the password or its hash."
    ),
    responses={
        409: {"description": "An account with this email already exists"},
        422: {"description": "Invalid email address or password too short"},
    }
)
def register(
    payload: UserCreate,
    auth_service: AuthService = Depends(get_auth_service),
) -> UserRead:
    """Endpoint creating a new account and returning its public representation.

    Declared ``def``, not ``async def``: it performs blocking database work and
    a deliberately expensive Argon2 hash, so FastAPI runs it in the threadpool
    and the event loop serving chat and ingestion stays free.
    """
    # `payload.password` is handed straight to the service, which hashes it. It
    # is never logged here or anywhere downstream.
    user = auth_service.register(email=payload.email, password=payload.password)

    logger.info("API Registration succeeded | user_id=%s", user.id)
    return UserRead.model_validate(user)


@router.post(
    "/login",
    response_model=TokenResponse,
    status_code=status.HTTP_200_OK,
    summary="Log In and Obtain an Access Token",
    description=(
        "Verifies an email and password and returns a JWT access token plus the "
        "authenticated account. The email is normalized exactly as it is at "
        "registration. An unknown address, a wrong password and a deactivated "
        "account all produce the same 401 response, so the endpoint cannot be "
        "used to discover which addresses are registered."
    ),
    responses={
        401: {"description": "Incorrect email or password"},
    }
)
def login(
    payload: UserLogin,
    auth_service: AuthService = Depends(get_auth_service),
) -> TokenResponse:
    """Endpoint verifying credentials and issuing an access token."""
    user = auth_service.authenticate(email=payload.email, password=payload.password)
    access_token = auth_service.create_access_token_for_user(user)

    logger.info("API Login succeeded | user_id=%s", user.id)
    return TokenResponse(
        access_token=access_token,
        token_type="bearer",
        user=UserRead.model_validate(user),
    )


@router.get(
    "/me",
    response_model=UserRead,
    status_code=status.HTTP_200_OK,
    summary="Get the Authenticated User",
    description=(
        "Returns the account identified by the bearer token. The identity comes "
        "solely from the token's verified signature — no client-supplied id or "
        "email is consulted. A missing, malformed, expired or unverifiable "
        "token, a token naming a deleted user, and a token naming a deactivated "
        "user all return 401."
    ),
    responses={
        401: {"description": "Missing, invalid, or expired access token"},
    }
)
def read_current_user(
    current_user: User = Depends(get_current_user),
) -> UserRead:
    """Endpoint returning the token holder's public account fields."""
    return UserRead.model_validate(current_user)
