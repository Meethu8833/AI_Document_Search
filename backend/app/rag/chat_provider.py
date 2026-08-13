"""LLM Chat Provider abstractions and concrete implementations.

Defines the interface for interacting with LLM providers and implements:

* :class:`OllamaChatProvider` — the project default. Talks to a locally running
  Ollama server over HTTP, so generation is free, offline, and needs no API key.
* :class:`OpenAIChatProvider` — retained as an optional provider, selected with
  ``CHAT_PROVIDER=openai``.

Both translate vendor failures into the shared domain exception hierarchy and
share the same bounded exponential-backoff retry policy.
"""

import abc
import asyncio
import json
import logging
import os
from typing import Any, Dict, List, Literal, Optional
from pydantic import BaseModel, Field
import httpx
import openai
from openai import AsyncOpenAI

from app.utils.exceptions import (
    ChatAuthenticationError,
    ChatModelNotFoundError,
    ChatRateLimitError,
    ChatServerUnavailableError,
    ChatTransientError,
    ChatInvalidResponseError,
    ChatProviderError,
)

logger = logging.getLogger(__name__)


class ChatTurn(BaseModel):
    """A single prior turn of the conversation, replayed to the model.

    Carried as its own message rather than folded into the user prompt text:
    the chat APIs both providers speak already model a conversation as a list of
    role-tagged turns, and a small model follows that structure far more
    reliably than it follows a transcript pasted inside one string.
    """

    role: Literal["user", "assistant"] = Field(
        ...,
        description="Who produced this turn. System turns are the caller's to set, never history's."
    )
    content: str = Field(..., description="The verbatim text of the turn")


class ChatGeneration(BaseModel):
    """Schema representing the raw generated response from an LLM provider."""
    
    answer: str = Field(..., description="The generated textual answer")
    model: str = Field(..., description="The exact model identifier used for generation")
    prompt_tokens: Optional[int] = Field(default=None, description="Number of tokens in the input prompt")
    completion_tokens: Optional[int] = Field(default=None, description="Number of tokens in the generated completion")
    total_tokens: Optional[int] = Field(default=None, description="Total tokens consumed by the generation request")


class ChatProvider(abc.ABC):
    """Abstract interface representing a LLM provider for chat generations."""
    
    @abc.abstractmethod
    async def generate(
        self,
        system_prompt: str,
        user_prompt: str,
        history: Optional[List[ChatTurn]] = None,
    ) -> ChatGeneration:
        """Sends the system and user prompts to the LLM and returns the generation.

        Args:
            system_prompt: Grounding system instructions.
            user_prompt: Structured user query containing retrieved context.
            history: Earlier turns of this conversation, oldest first, replayed
                between the system prompt and the current question. Defaults to
                None, which sends a single-turn request exactly as before.

        Returns:
            ChatGeneration: Model output and token usage.

        Raises:
            ChatAuthenticationError: Authentication failure (e.g. invalid API key).
            ChatRateLimitError: Rate limit hit.
            ChatTransientError: Timeout, server, or connection error.
            ChatInvalidResponseError: Malformed response from the model.
            ChatProviderError: General non-transient API failure.
        """
        pass

    @property
    @abc.abstractmethod
    def model_name(self) -> str:
        """Returns the identifier string of the configured LLM model."""
        pass


class _TransientRetryMixin:
    """Shared bounded exponential-backoff policy for transient provider failures.

    Implementing providers must define ``max_retries`` and ``backoff_factor``.
    """

    max_retries: int
    backoff_factor: float

    @staticmethod
    def _compose_messages(
        system_prompt: str,
        user_prompt: str,
        history: Optional[List[ChatTurn]],
    ) -> List[Dict[str, str]]:
        """Lays out system, prior turns, then the current question.

        Ordering is what makes the replay legible: the model reads its
        instructions first, then the conversation as it actually happened, and
        finally the question it must answer now. Both providers speak the same
        role-tagged shape, so this is shared rather than duplicated.
        """
        messages: List[Dict[str, str]] = [{"role": "system", "content": system_prompt}]
        for turn in history or []:
            messages.append({"role": turn.role, "content": turn.content})
        messages.append({"role": "user", "content": user_prompt})
        return messages

    async def _handle_transient_error(self, exc: ChatProviderError, attempt: int) -> None:
        """Determines if a transient exception can be retried and applies bounded backoff."""
        if attempt >= self.max_retries:
            logger.error("LLM completion request failed: Max retries (%d) reached.", self.max_retries)
            raise exc

        # Calculate bounded backoff delay: capped at 30 seconds
        delay = min(30.0, self.backoff_factor ** attempt)
        logger.warning(
            "Transient provider error encountered: %s. Retrying attempt %d/%d in %.2fs...",
            exc.__class__.__name__,
            attempt + 1,
            self.max_retries,
            delay
        )
        await asyncio.sleep(delay)


class OpenAIChatProvider(_TransientRetryMixin, ChatProvider):
    """Concrete chat provider implementing the OpenAI Chat Completions API.

    Features transient error retry with bounded exponential backoff and timeout configuration.
    """

    def __init__(
        self,
        api_key: Optional[str] = None,
        model: Optional[str] = None,
        max_retries: int = 3,
        backoff_factor: float = 2.0,
        timeout: float = 30.0,
    ) -> None:
        """Initializes the OpenAIChatProvider.

        Args:
            api_key: OpenAI API key. Defaults to OPENAI_API_KEY environment variable.
            model: OpenAI chat model. Defaults to OPENAI_CHAT_MODEL env or 'gpt-4o-mini'.
            max_retries: Maximum number of retries for transient errors.
            backoff_factor: Multiplier for exponential backoff delay calculation.
            timeout: Finite timeout in seconds for LLM API requests.
        """
        self._api_key = api_key or os.getenv("OPENAI_API_KEY")
        if not self._api_key or self._api_key == "your_openai_key":
            raise ChatAuthenticationError("OpenAI API key is missing or empty.")

        self._model = model or os.getenv("OPENAI_CHAT_MODEL", "gpt-4o-mini")
        self.max_retries = max_retries
        self.backoff_factor = backoff_factor
        self.timeout = timeout

        # Initialize the AsyncOpenAI client
        self.client = AsyncOpenAI(api_key=self._api_key)

    @property
    def model_name(self) -> str:
        """Returns the configured model name."""
        return self._model

    async def generate(
        self,
        system_prompt: str,
        user_prompt: str,
        history: Optional[List[ChatTurn]] = None,
    ) -> ChatGeneration:
        """Executes LLM completions call with retry logic and error wrapping."""
        attempt = 0
        while True:
            try:
                logger.info(
                    "Sending chat completion request | model=%s | timeout=%.2fs | attempt=%d",
                    self._model,
                    self.timeout,
                    attempt + 1
                )
                
                response = await self.client.chat.completions.create(
                    model=self._model,
                    messages=self._compose_messages(system_prompt, user_prompt, history),
                    timeout=self.timeout
                )

                # 1. Validate response presence and structure
                if not response or not response.choices:
                    raise ChatInvalidResponseError("OpenAI returned an empty or invalid response.")

                choice = response.choices[0]
                answer = choice.message.content

                # 2. Validate answer content
                if answer is None or not isinstance(answer, str) or not answer.strip():
                    raise ChatInvalidResponseError(
                        "OpenAI returned a missing, empty, or whitespace-only answer."
                    )

                usage = getattr(response, "usage", None)
                prompt_tokens = usage.prompt_tokens if usage else None
                completion_tokens = usage.completion_tokens if usage else None
                total_tokens = usage.total_tokens if usage else None

                return ChatGeneration(
                    answer=answer,
                    model=self._model,
                    prompt_tokens=prompt_tokens,
                    completion_tokens=completion_tokens,
                    total_tokens=total_tokens
                )

            except openai.AuthenticationError as err:
                logger.error("OpenAI authentication failure: %s", str(err))
                raise ChatAuthenticationError(f"Authentication failed: {str(err)}") from err

            except openai.RateLimitError as err:
                exc = ChatRateLimitError(f"OpenAI rate limit hit: {str(err)}")
                await self._handle_transient_error(exc, attempt)
                attempt += 1

            except openai.APITimeoutError as err:
                exc = ChatTransientError(f"OpenAI API request timed out: {str(err)}")
                await self._handle_transient_error(exc, attempt)
                attempt += 1

            except openai.APIConnectionError as err:
                exc = ChatTransientError(f"OpenAI API connection error: {str(err)}")
                await self._handle_transient_error(exc, attempt)
                attempt += 1

            except openai.InternalServerError as err:
                exc = ChatTransientError(f"OpenAI internal server error: {str(err)}")
                await self._handle_transient_error(exc, attempt)
                attempt += 1

            except openai.APIStatusError as err:
                if err.status_code == 401 or err.status_code == 403:
                    logger.error("OpenAI authentication status error (%d): %s", err.status_code, err.message)
                    raise ChatAuthenticationError(f"Authentication failed ({err.status_code}): {err.message}") from err
                elif err.status_code == 429:
                    exc = ChatRateLimitError(f"OpenAI rate limit hit: {err.message}")
                    await self._handle_transient_error(exc, attempt)
                    attempt += 1
                elif err.status_code >= 500:
                    exc = ChatTransientError(f"OpenAI server error ({err.status_code}): {err.message}")
                    await self._handle_transient_error(exc, attempt)
                    attempt += 1
                else:
                    # Non-transient client errors (e.g. 400 Bad Request, 404 Not Found)
                    logger.error("OpenAI non-transient API status error (%d): %s", err.status_code, err.message)
                    raise ChatProviderError(f"API request failed ({err.status_code}): {err.message}") from err

            except openai.APIError as err:
                logger.error("OpenAI API error: %s", str(err))
                raise ChatProviderError(f"OpenAI API error: {str(err)}") from err

            except ChatInvalidResponseError:
                # Re-raise response validation errors immediately without retrying
                raise

            except Exception as err:
                logger.error("Unexpected error in OpenAI chat provider: %s", str(err))
                raise ChatProviderError(f"Unexpected provider error: {str(err)}") from err


# =====================================================================
# LOCAL OLLAMA CHAT PROVIDER (PROJECT DEFAULT)
# =====================================================================

DEFAULT_OLLAMA_BASE_URL = "http://localhost:11434"
DEFAULT_OLLAMA_CHAT_MODEL = "llama3.2:3b"
DEFAULT_OLLAMA_TIMEOUT = 120.0


class OllamaChatProvider(_TransientRetryMixin, ChatProvider):
    """Concrete chat provider backed by a locally running Ollama server.

    Generation runs entirely on the local machine: no API key, no quota, and no
    request to any vendor endpoint. The server is reached over its HTTP API
    (``POST /api/chat``) using ``httpx.AsyncClient``, which is already a project
    dependency and is natively async — so no thread offloading is needed and the
    FastAPI event loop is never blocked.

    Streaming is disabled: ``ChatGeneration`` is a single complete answer, and the
    non-streaming response carries the token counters in one payload.
    """

    def __init__(
        self,
        base_url: Optional[str] = None,
        model: Optional[str] = None,
        max_retries: int = 3,
        backoff_factor: float = 2.0,
        timeout: Optional[float] = None,
        temperature: float = 0.0,
        client: Optional[httpx.AsyncClient] = None,
    ) -> None:
        """Initializes the OllamaChatProvider.

        Args:
            base_url: Ollama server root URL. Defaults to OLLAMA_BASE_URL env or http://localhost:11434.
            model: Ollama model tag. Defaults to OLLAMA_CHAT_MODEL env or 'llama3.2:3b'.
            max_retries: Maximum number of retries for transient errors.
            backoff_factor: Multiplier for exponential backoff delay calculation.
            timeout: Request timeout in seconds. Defaults to OLLAMA_TIMEOUT env or 120.
                Local CPU inference is far slower than a hosted API, hence the generous default.
            temperature: Sampling temperature. Defaults to 0.0 to keep answers tightly
                grounded in the retrieved context.
            client: Optional pre-built AsyncClient (used by tests to inject a transport).
        """
        raw_base_url = base_url or os.getenv("OLLAMA_BASE_URL") or DEFAULT_OLLAMA_BASE_URL
        self._base_url = raw_base_url.rstrip("/")
        self._model = model or os.getenv("OLLAMA_CHAT_MODEL") or DEFAULT_OLLAMA_CHAT_MODEL

        if timeout is None:
            env_timeout = os.getenv("OLLAMA_TIMEOUT")
            timeout = float(env_timeout) if env_timeout else DEFAULT_OLLAMA_TIMEOUT

        self.max_retries = max_retries
        self.backoff_factor = backoff_factor
        self.timeout = timeout
        self.temperature = temperature

        # A single long-lived client keeps the connection pool warm across requests.
        self.client = client or httpx.AsyncClient(timeout=self.timeout)

    @property
    def model_name(self) -> str:
        """Returns the configured model name."""
        return self._model

    @property
    def base_url(self) -> str:
        """Returns the normalized Ollama server root URL."""
        return self._base_url

    @property
    def chat_url(self) -> str:
        """Returns the fully qualified Ollama chat completions endpoint."""
        return f"{self._base_url}/api/chat"

    def _build_payload(
        self,
        system_prompt: str,
        user_prompt: str,
        history: Optional[List[ChatTurn]] = None,
    ) -> Dict[str, Any]:
        """Builds the Ollama /api/chat request body.

        The grounded system/user prompts arrive verbatim from PromptBuilder and are
        mapped onto Ollama's message roles without alteration. Prior turns, when
        supplied, sit between them in conversation order.
        """
        return {
            "model": self._model,
            "messages": self._compose_messages(system_prompt, user_prompt, history),
            "stream": False,
            "options": {"temperature": self.temperature},
        }

    async def generate(
        self,
        system_prompt: str,
        user_prompt: str,
        history: Optional[List[ChatTurn]] = None,
    ) -> ChatGeneration:
        """Executes a local Ollama chat call with retry logic and error wrapping."""
        attempt = 0
        while True:
            try:
                logger.info(
                    "Sending Ollama chat request | model=%s | base_url=%s | timeout=%.2fs | attempt=%d",
                    self._model,
                    self._base_url,
                    self.timeout,
                    attempt + 1
                )

                response = await self.client.post(
                    self.chat_url,
                    json=self._build_payload(system_prompt, user_prompt, history),
                    timeout=self.timeout,
                )

                # 1. Translate HTTP status codes before touching the body
                if response.status_code >= 400:
                    self._raise_for_status(response, attempt)

                # 2. Parse and validate the payload
                return self._parse_generation(response)

            except httpx.ConnectError:
                exc = ChatServerUnavailableError(
                    f"Ollama server is unavailable at {self._base_url}. "
                    "Make sure Ollama is running (`ollama serve`)."
                )
                await self._handle_transient_error(exc, attempt)
                attempt += 1

            except httpx.TimeoutException:
                exc = ChatTransientError(
                    f"Ollama request timed out after {self.timeout:.0f}s "
                    f"(model={self._model}). Local generation may need a longer OLLAMA_TIMEOUT."
                )
                await self._handle_transient_error(exc, attempt)
                attempt += 1

            except httpx.HTTPError as err:
                # Remaining transport-level failures (protocol errors, read errors, ...)
                exc = ChatTransientError(f"Ollama transport error: {str(err)}")
                await self._handle_transient_error(exc, attempt)
                attempt += 1

            except _RetryableStatusError as err:
                await self._handle_transient_error(err.domain_error, attempt)
                attempt += 1

            except ChatProviderError:
                # Non-transient domain errors (model missing, invalid response, bad request)
                # and exhausted-retry errors propagate untouched.
                raise

            except Exception as err:
                logger.error("Unexpected error in Ollama chat provider: %s", str(err))
                raise ChatProviderError(f"Unexpected provider error: {str(err)}") from err

    def _raise_for_status(self, response: httpx.Response, attempt: int) -> None:
        """Maps a non-2xx Ollama response onto the domain exception hierarchy.

        Raises:
            ChatModelNotFoundError: The model tag is not installed on the server.
            ChatProviderError: Non-transient client error.
            _RetryableStatusError: Server-side error worth retrying.
        """
        detail = self._extract_error_detail(response)
        status_code = response.status_code

        # Ollama answers 404 with "model '<tag>' not found" when the tag was never pulled.
        if status_code == 404:
            logger.error("Ollama model not installed | model=%s | detail=%s", self._model, detail)
            raise ChatModelNotFoundError(
                f"Ollama model '{self._model}' is not installed. "
                f"Install it with `ollama pull {self._model}`."
            )

        if status_code >= 500:
            raise _RetryableStatusError(
                ChatTransientError(f"Ollama server error ({status_code}): {detail}")
            )

        logger.error("Ollama non-transient status error (%d): %s", status_code, detail)
        raise ChatProviderError(f"Ollama request failed ({status_code}): {detail}")

    @staticmethod
    def _extract_error_detail(response: httpx.Response) -> str:
        """Best-effort extraction of Ollama's JSON 'error' field, falling back to raw text."""
        try:
            body = response.json()
        except (json.JSONDecodeError, ValueError):
            return response.text.strip()
        if isinstance(body, dict) and body.get("error"):
            return str(body["error"])
        return response.text.strip()

    def _parse_generation(self, response: httpx.Response) -> ChatGeneration:
        """Normalizes an Ollama /api/chat payload into the shared ChatGeneration schema."""
        try:
            body = response.json()
        except (json.JSONDecodeError, ValueError) as err:
            raise ChatInvalidResponseError(
                "Ollama returned a non-JSON response body."
            ) from err

        if not isinstance(body, dict):
            raise ChatInvalidResponseError("Ollama returned an empty or invalid response.")

        message = body.get("message")
        if not isinstance(message, dict):
            raise ChatInvalidResponseError("Ollama returned an empty or invalid response.")

        answer = message.get("content")
        if answer is None or not isinstance(answer, str) or not answer.strip():
            raise ChatInvalidResponseError(
                "Ollama returned a missing, empty, or whitespace-only answer."
            )

        # Ollama reports token counts under different names than OpenAI, and omits
        # them entirely for some models. Missing counters stay None rather than 0,
        # so the API never reports invented usage figures.
        prompt_tokens = _coerce_token_count(body.get("prompt_eval_count"))
        completion_tokens = _coerce_token_count(body.get("eval_count"))
        if prompt_tokens is None and completion_tokens is None:
            total_tokens = None
        else:
            total_tokens = (prompt_tokens or 0) + (completion_tokens or 0)

        # The server echoes the resolved model tag; fall back to the configured one.
        model = body.get("model") if isinstance(body.get("model"), str) and body.get("model") else self._model

        return ChatGeneration(
            answer=answer,
            model=model,
            prompt_tokens=prompt_tokens,
            completion_tokens=completion_tokens,
            total_tokens=total_tokens,
        )


class _RetryableStatusError(Exception):
    """Internal signal carrying a retryable domain error out of status translation.

    Kept private to this module: it never escapes ``generate``, which either retries
    or re-raises the wrapped :class:`ChatProviderError`.
    """

    def __init__(self, domain_error: ChatProviderError) -> None:
        self.domain_error = domain_error
        super().__init__(str(domain_error))


def _coerce_token_count(value: Any) -> Optional[int]:
    """Returns a non-negative int token counter, or None when absent/unusable."""
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        return None
    count = int(value)
    return count if count >= 0 else None
