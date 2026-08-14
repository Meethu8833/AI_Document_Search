"""Embedding provider backed by Google's Gemini embedding REST API.

Exists so the pipeline can run on a host with too little memory for the local
model. ``SentenceTransformerEmbeddingProvider`` imports torch, which costs
~725MB of resident memory before a single vector is produced — more than a
free-tier container has in total. This provider holds no model, so the process
stays around ~150MB.

It lives in its own module, separate from ``embedding_service``, for the same
reason the torch import is deferred there: importing the local provider's module
must not be what drags a heavy dependency in. Here the dependency is only
``httpx``, which the project already uses for the Ollama chat provider, so no
new package is required.

Asymmetric retrieval is expressed through the API's ``task_type`` rather than a
text prefix. The BGE models this replaces need the instruction prefixed to the
query string; Gemini instead wants ``RETRIEVAL_QUERY`` for a search query and
``RETRIEVAL_DOCUMENT`` for stored passages. Getting that distinction wrong does
not raise — it silently returns vectors optimised for the wrong comparison and
quietly degrades every search result — so the two paths are explicit below.
"""

import asyncio
import logging
import os
from typing import Any, Dict, List

import httpx

from app.rag.embedding_service import EmbeddingProvider
from app.utils.exceptions import (
    EmbeddingError,
    EmbeddingNetworkError,
    EmbeddingRateLimitError,
    EmbeddingServerError,
    EmbeddingTimeoutError,
    InvalidEmbeddingResponseError,
)

logger = logging.getLogger(__name__)

DEFAULT_GEMINI_EMBEDDING_MODEL = "gemini-embedding-001"
DEFAULT_GEMINI_API_BASE_URL = "https://generativelanguage.googleapis.com/v1beta"
DEFAULT_TIMEOUT = 60.0
DEFAULT_MAX_RETRIES = 3
DEFAULT_BACKOFF_FACTOR = 2.0

# The API caps how many texts one batchEmbedContents call accepts. Requests are
# split to this size regardless of the caller's EMBEDDING_BATCH_SIZE, which was
# tuned for a local model that had no such ceiling.
MAX_TEXTS_PER_REQUEST = 100

# Task types that tell the model whether it is embedding a stored passage or a
# search query. Both sides must agree for cosine similarity to be meaningful.
TASK_TYPE_DOCUMENT = "RETRIEVAL_DOCUMENT"
TASK_TYPE_QUERY = "RETRIEVAL_QUERY"


class GeminiEmbeddingProvider(EmbeddingProvider):
    """Generates embeddings through the Gemini REST API.

    Note the dimension change this implies: ``gemini-embedding-001`` returns 768
    dimensions by default against the local BGE model's 384. Vectors of
    different widths cannot be compared, so an index built with one model must
    be recreated before serving the other — see ``EMBEDDING_DIMENSIONS`` below
    for the alternative.
    """

    def __init__(
        self,
        api_key: str | None = None,
        model: str | None = None,
        base_url: str | None = None,
        timeout: float | None = None,
        max_retries: int | None = None,
        dimensions: int | None = None,
    ) -> None:
        """Initializes the provider from explicit arguments or the environment.

        Args:
            api_key: Gemini API key. Defaults to GEMINI_API_KEY.
            model: Embedding model id. Defaults to EMBEDDING_MODEL, then
                ``gemini-embedding-001``.
            base_url: API root. Defaults to GEMINI_API_BASE_URL.
            timeout: Per-request timeout in seconds. Defaults to
                EMBEDDING_TIMEOUT, then 60.
            max_retries: Retry budget for transient failures. Defaults to
                EMBEDDING_MAX_RETRIES, then 3.
            dimensions: Optional output dimension. Defaults to
                EMBEDDING_DIMENSIONS. Set this to 384 to keep an index built
                for the local BGE model usable without re-indexing.

        Raises:
            EmbeddingError: If no API key is configured. Raised at construction
                rather than on first use, so a misconfigured deployment fails
                where the cause is obvious.
        """
        resolved_key = api_key or os.getenv("GEMINI_API_KEY") or ""
        if not resolved_key.strip():
            raise EmbeddingError(
                "GEMINI_API_KEY is missing or empty. It is required when "
                "EMBEDDING_PROVIDER=gemini. Create a key at "
                "https://aistudio.google.com/apikey"
            )
        self._api_key = resolved_key.strip()

        # EMBEDDING_MODEL is shared with the local provider, so a value left
        # over from a local run (a BGE id) would be sent to Gemini verbatim and
        # rejected. Fall back to the Gemini default unless it names a Gemini
        # model.
        configured_model = model or os.getenv("EMBEDDING_MODEL") or ""
        if "embedding" in configured_model and "gemini" in configured_model:
            self._model = configured_model
        else:
            if configured_model:
                logger.warning(
                    "EMBEDDING_MODEL=%r is not a Gemini model; using %s instead.",
                    configured_model,
                    DEFAULT_GEMINI_EMBEDDING_MODEL,
                )
            self._model = DEFAULT_GEMINI_EMBEDDING_MODEL

        self._base_url = (
            base_url or os.getenv("GEMINI_API_BASE_URL") or DEFAULT_GEMINI_API_BASE_URL
        ).rstrip("/")

        self.timeout = _positive_float(
            timeout, os.getenv("EMBEDDING_TIMEOUT"), DEFAULT_TIMEOUT
        )
        self.max_retries = int(
            _positive_float(max_retries, os.getenv("EMBEDDING_MAX_RETRIES"), DEFAULT_MAX_RETRIES)
        )
        self.backoff_factor = DEFAULT_BACKOFF_FACTOR

        resolved_dimensions = dimensions
        if resolved_dimensions is None:
            env_dimensions = os.getenv("EMBEDDING_DIMENSIONS")
            resolved_dimensions = int(env_dimensions) if env_dimensions else None
        self._dimensions = resolved_dimensions

        self._client = httpx.AsyncClient(timeout=self.timeout)

    @property
    def model_name(self) -> str:
        return self._model

    @property
    def embedding_dimension(self) -> int | None:
        """Configured output dimension, or None to accept the model default."""
        return self._dimensions

    @property
    def _endpoint(self) -> str:
        return f"{self._base_url}/models/{self._model}:batchEmbedContents"

    def _build_request(self, texts: List[str], task_type: str) -> Dict[str, Any]:
        """Builds one batchEmbedContents body for the given texts."""
        requests: List[Dict[str, Any]] = []
        for text in texts:
            request: Dict[str, Any] = {
                "model": f"models/{self._model}",
                "content": {"parts": [{"text": text}]},
                "taskType": task_type,
            }
            if self._dimensions is not None:
                request["outputDimensionality"] = self._dimensions
            requests.append(request)
        return {"requests": requests}

    def _parse_response(self, payload: Any, expected: int) -> List[List[float]]:
        """Extracts vectors from a response body, verifying shape and count.

        A short or reordered batch would misalign every vector with its chunk,
        attaching the wrong text to the wrong embedding, so the count is checked
        rather than assumed.
        """
        if not isinstance(payload, dict):
            raise InvalidEmbeddingResponseError(
                f"Gemini returned a {type(payload).__name__}, expected a JSON object."
            )

        embeddings = payload.get("embeddings")
        if not isinstance(embeddings, list):
            raise InvalidEmbeddingResponseError(
                "Gemini response is missing the 'embeddings' array."
            )

        if len(embeddings) != expected:
            raise InvalidEmbeddingResponseError(
                f"Gemini returned {len(embeddings)} embeddings for {expected} texts. "
                "Vectors would no longer align with their source chunks."
            )

        vectors: List[List[float]] = []
        for index, entry in enumerate(embeddings):
            values = entry.get("values") if isinstance(entry, dict) else None
            if not isinstance(values, list) or not values:
                raise InvalidEmbeddingResponseError(
                    f"Gemini returned no embedding values at index {index}."
                )
            try:
                vectors.append([float(value) for value in values])
            except (TypeError, ValueError) as err:
                raise InvalidEmbeddingResponseError(
                    f"Gemini returned a non-numeric embedding value at index {index}."
                ) from err

        return vectors

    def _raise_for_status(self, response: httpx.Response) -> None:
        """Maps a non-2xx response onto the embedding exception hierarchy."""
        status_code = response.status_code
        if status_code < 400:
            return

        try:
            detail = response.json().get("error", {}).get("message", response.text)
        except Exception:
            detail = response.text

        # 429 and 5xx are the retryable ones. Everything else is a configuration
        # or request fault that a retry would only repeat.
        if status_code == 429:
            raise EmbeddingRateLimitError(
                f"Gemini rate limit exceeded: {detail}. The free tier has "
                "per-minute request and token limits."
            )
        if status_code >= 500:
            raise EmbeddingServerError(f"Gemini server error ({status_code}): {detail}")
        if status_code in (401, 403):
            raise EmbeddingError(f"Gemini authentication failed ({status_code}): {detail}")

        raise EmbeddingError(f"Gemini request failed ({status_code}): {detail}")

    async def _post_batch(self, texts: List[str], task_type: str) -> List[List[float]]:
        """Sends one batch with bounded exponential backoff on transient errors."""
        attempt = 0
        while True:
            try:
                response = await self._client.post(
                    self._endpoint,
                    json=self._build_request(texts, task_type),
                    headers={"x-goog-api-key": self._api_key},
                    timeout=self.timeout,
                )
                self._raise_for_status(response)

                try:
                    payload = response.json()
                except ValueError as err:
                    raise InvalidEmbeddingResponseError(
                        "Gemini returned a body that is not valid JSON."
                    ) from err

                return self._parse_response(payload, len(texts))

            except (EmbeddingRateLimitError, EmbeddingServerError, EmbeddingTimeoutError) as exc:
                await self._backoff(exc, attempt)
                attempt += 1

            except httpx.TimeoutException as err:
                exc = EmbeddingTimeoutError(
                    f"Gemini embedding request timed out after {self.timeout:.0f}s."
                )
                exc.__cause__ = err
                await self._backoff(exc, attempt)
                attempt += 1

            except httpx.HTTPError as err:
                exc = EmbeddingNetworkError(f"Gemini transport error: {str(err)}")
                exc.__cause__ = err
                await self._backoff(exc, attempt)
                attempt += 1

            except EmbeddingError:
                # Non-transient domain errors (auth, bad request, malformed
                # response) and exhausted retries propagate untouched.
                raise

            except Exception as err:
                logger.error("Unexpected error in Gemini embedding provider: %s", str(err))
                raise EmbeddingError(f"Unexpected embedding provider error: {str(err)}") from err

    async def _backoff(self, exc: EmbeddingError, attempt: int) -> None:
        """Sleeps before the next attempt, or re-raises once the budget is spent."""
        if attempt >= self.max_retries:
            logger.error(
                "Gemini embedding request failed: max retries (%d) reached.", self.max_retries
            )
            raise exc

        delay = min(30.0, self.backoff_factor ** attempt)
        logger.warning(
            "Transient Gemini embedding error: %s. Retrying attempt %d/%d in %.2fs...",
            exc.__class__.__name__,
            attempt + 1,
            self.max_retries,
            delay,
        )
        await asyncio.sleep(delay)

    async def _embed(self, texts: List[str], task_type: str) -> List[List[float]]:
        """Embeds texts with the given task type, splitting to the API's batch cap."""
        if not texts:
            return []

        vectors: List[List[float]] = []
        for start in range(0, len(texts), MAX_TEXTS_PER_REQUEST):
            window = texts[start : start + MAX_TEXTS_PER_REQUEST]
            vectors.extend(await self._post_batch(window, task_type))
        return vectors

    async def generate_embeddings(self, texts: List[str]) -> List[List[float]]:
        """Embeds stored passages, tagged as documents for retrieval."""
        return await self._embed(texts, TASK_TYPE_DOCUMENT)

    async def generate_query_embeddings(self, texts: List[str]) -> List[List[float]]:
        """Embeds search queries, tagged as queries for retrieval.

        Overridden rather than inherited: the base implementation would fall
        through to ``generate_embeddings`` and tag a query as a document, which
        silently harms ranking instead of failing.
        """
        return await self._embed(texts, TASK_TYPE_QUERY)


def _positive_float(explicit: Any, env_value: str | None, default: float) -> float:
    """Resolves a positive number from an argument, then the environment, then a default."""
    if explicit is not None:
        try:
            value = float(explicit)
            if value > 0:
                return value
        except (TypeError, ValueError):
            pass

    if env_value:
        try:
            value = float(env_value)
            if value > 0:
                return value
        except (TypeError, ValueError):
            logger.warning("Ignoring non-numeric value %r; using %s.", env_value, default)

    return default
