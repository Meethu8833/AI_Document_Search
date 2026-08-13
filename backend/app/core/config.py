"""Typed application settings for the authentication infrastructure.

The RAG pipeline reads its own configuration directly from ``os.getenv`` at the
point of use. That is left untouched. This module covers only the settings the
authentication foundation needs — the database and the JWT signing parameters —
where a typo or an absent value must fail loudly rather than silently produce an
insecure default.

Settings are resolved lazily through :func:`get_settings` rather than at import
time, so importing ``app.main`` never requires a database URL or a signing key
to be present. A misconfigured deployment therefore fails on the first
authenticated request with a clear message, instead of failing to boot the
unrelated document and chat endpoints.
"""

import logging
from functools import lru_cache
from pathlib import Path

from pydantic import Field, ValidationError, field_validator
from pydantic_settings import BaseSettings, SettingsConfigDict
from dotenv import load_dotenv

logger = logging.getLogger(__name__)

# Resolved from this file rather than the working directory, so `uvicorn`,
# `pytest` and `alembic` all read the same backend/.env no matter where they are
# invoked from. Values already present in the environment still take precedence.
ENV_FILE = Path(__file__).resolve().parents[2] / ".env"

# The RAG pipeline reads its configuration with bare ``os.getenv`` at the point
# of use, which never consults the .env file on its own. Loading it here — at
# import of the settings module — is what puts those keys in the environment.
# ``override=False`` keeps real environment variables authoritative.
load_dotenv(ENV_FILE, override=False)

# Argon2id and a database round trip cost real time, and the token lifetime is
# a security parameter, so all three are configuration rather than constants.
DEFAULT_JWT_ALGORITHM = "HS256"
DEFAULT_ACCESS_TOKEN_EXPIRE_MINUTES = 60

# HMAC algorithms only. An asymmetric family (RS*/ES*) would need a key pair
# rather than the single shared secret this configuration models, and accepting
# ``none`` here would disable signature verification entirely.
SUPPORTED_JWT_ALGORITHMS = frozenset({"HS256", "HS384", "HS512"})

# A 32-character floor rules out the short, guessable strings people reach for
# when filling in a placeholder, without dictating a particular key format.
MIN_JWT_SECRET_LENGTH = 32


class ConfigurationError(RuntimeError):
    """Raised when authentication configuration is missing or invalid.

    Deliberately a plain runtime error rather than a domain exception: it
    signals an operator mistake, not a business rule, and must never be
    translated into a client-visible message that echoes configuration back.
    """


class Settings(BaseSettings):
    """Authentication settings, read from the environment or ``backend/.env``.

    No field carries a usable production default. ``DATABASE_URL`` and
    ``JWT_SECRET_KEY`` are required outright; the remaining two have safe
    defaults because a wrong value there is a policy choice, not a secret.
    """

    model_config = SettingsConfigDict(
        env_file=ENV_FILE,
        env_file_encoding="utf-8",
        case_sensitive=False,
        # The .env file and the process environment are shared with the RAG
        # pipeline (PINECONE_API_KEY, OLLAMA_BASE_URL, …). Ignoring unknown keys
        # keeps this model from rejecting configuration that is not its concern.
        extra="ignore",
    )

    database_url: str = Field(
        ...,
        alias="DATABASE_URL",
        description="SQLAlchemy URL of the PostgreSQL database holding user accounts."
    )
    jwt_secret_key: str = Field(
        ...,
        alias="JWT_SECRET_KEY",
        description="Secret used to sign and verify access tokens. Never logged or returned."
    )
    jwt_algorithm: str = Field(
        DEFAULT_JWT_ALGORITHM,
        alias="JWT_ALGORITHM",
        description="JWS algorithm used to sign access tokens."
    )
    access_token_expire_minutes: int = Field(
        DEFAULT_ACCESS_TOKEN_EXPIRE_MINUTES,
        alias="ACCESS_TOKEN_EXPIRE_MINUTES",
        gt=0,
        description="Lifetime of an issued access token, in minutes."
    )

    @field_validator("database_url")
    @classmethod
    def _validate_database_url(cls, value: str) -> str:
        """Reject anything that is not a PostgreSQL URL.

        SQLite would silently 'work' in development and then diverge from
        production on types, constraints and concurrency, so it is refused here
        rather than discovered later.
        """
        url = value.strip()
        if not url:
            raise ValueError("DATABASE_URL must not be empty.")
        if not url.startswith("postgresql"):
            raise ValueError(
                "DATABASE_URL must be a PostgreSQL URL "
                "(e.g. postgresql+psycopg://user:password@host:5432/dbname)."
            )
        return url

    @field_validator("jwt_secret_key")
    @classmethod
    def _validate_jwt_secret(cls, value: str) -> str:
        """Require a secret long enough not to be brute-forced.

        The value itself is never echoed in the error — only its length — so a
        misconfiguration cannot leak a partially-correct key into a log.
        """
        secret = value.strip()
        if len(secret) < MIN_JWT_SECRET_LENGTH:
            raise ValueError(
                f"JWT_SECRET_KEY must be at least {MIN_JWT_SECRET_LENGTH} characters "
                f"(got {len(secret)}). Generate one with: "
                "python -c \"import secrets; print(secrets.token_urlsafe(48))\""
            )
        return secret

    @field_validator("jwt_algorithm")
    @classmethod
    def _validate_jwt_algorithm(cls, value: str) -> str:
        """Restrict signing to the HMAC family this configuration can support."""
        algorithm = value.strip().upper()
        if algorithm not in SUPPORTED_JWT_ALGORITHMS:
            raise ValueError(
                f"JWT_ALGORITHM '{value}' is not supported. "
                f"Supported values: {', '.join(sorted(SUPPORTED_JWT_ALGORITHMS))}."
            )
        return algorithm


@lru_cache()
def get_settings() -> Settings:
    """Return the cached authentication settings.

    Raises:
        ConfigurationError: If a required variable is missing or invalid. The
            message names the offending variables and nothing else — no value
            is ever included, so secrets cannot reach a log through this path.
    """
    try:
        return Settings()
    except ValidationError as exc:
        problems = "; ".join(
            f"{'.'.join(str(part) for part in error['loc']) or 'settings'}: {error['msg']}"
            for error in exc.errors()
        )
        # Logged without the exception object: pydantic's repr of a validation
        # error can include the submitted input, which here would be the secret.
        logger.error("Authentication configuration is invalid | %s", problems)
        raise ConfigurationError(
            "Authentication configuration is invalid or incomplete. "
            "Set DATABASE_URL and JWT_SECRET_KEY (see backend/.env.example). "
            f"Details: {problems}"
        ) from None
