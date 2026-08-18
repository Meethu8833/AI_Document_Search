"""Chat provider backed by Google's Gemini generateContent REST API.

Exists because neither existing provider can run on a free host: the project
default talks to a local Ollama server, which has nowhere to run alongside a
free-tier container, and the OpenAI path bills per token. Gemini has a
rate-limited free tier and speaks plain HTTP, so this provider needs only
``httpx`` — already a dependency for the Ollama provider — and no new package.

Two shape differences from the OpenAI-style APIs the rest of the code models are
handled here rather than leaked to callers:

* There is no ``system`` role. The grounding instructions travel in a separate
  ``systemInstruction`` field, and folding them into the first user turn instead
  would measurably weaken how well the model obeys them.
* The assistant role is named ``model``, not ``assistant``.

A refusal is also reported differently: rather than an error status, the API
returns 200 with a ``finishReason`` such as ``SAFETY`` and no text. That would
surface as a confusing empty answer, so it is translated into an explicit error
below.
"""

import json
import logging
import os
from typing import Any, Dict, List, Optional

import httpx

from app.rag.chat_provider import (
    ChatGeneration,
    ChatProvider,
    ChatTurn,
    _coerce_token_count,
    _TransientRetryMixin,
)
from app.utils.exceptions import (
    ChatAuthenticationError,
    ChatInvalidResponseError,
    ChatModelNotFoundError,
    ChatProviderError,
    ChatRateLimitError,
    ChatTransientError,
)

logger = logging.getLogger(__name__)

DEFAULT_GEMINI_CHAT_MODEL = "gemini-3.6-flash"
DEFAULT_GEMINI_API_BASE_URL = "https://generativelanguage.googleapis.com/v1beta"
DEFAULT_TIMEOUT = 60.0
DEFAULT_MAX_RETRIES = 3
DEFAULT_BACKOFF_FACTOR = 2.0

# finishReason values that mean the model stopped without usable text. STOP and
# MAX_TOKENS still yield an answer; these do not.
_REFUSAL_FINISH_REASONS = {"SAFETY", "RECITATION", "PROHIBITED_CONTENT", "BLOCKLIST", "SPII"}


class GeminiChatProvider(_TransientRetryMixin, ChatProvider):
    """Generates chat completions through the Gemini REST API."""

    def __init__(
        self,
        api_key: str | None = None,
        model: str | None = None,
        base_url: str | None = None,
        timeout: float | None = None,
        max_retries: int | None = None,
        temperature: float | None = None,
    ) -> None:
        """Initializes the provider from explicit arguments or the environment.

        Args:
            api_key: Gemini API key. Defaults to GEMINI_API_KEY.
            model: Model id. Defaults to GEMINI_CHAT_MODEL, then
                ``gemini-3.6-flash``.
            base_url: API root. Defaults to GEMINI_API_BASE_URL.
            timeout: Per-request timeout in seconds. Defaults to GEMINI_TIMEOUT.
            max_retries: Retry budget for transient failures.
            temperature: Sampling temperature. Defaults to GEMINI_TEMPERATURE.

        Raises:
            ChatAuthenticationError: If no API key is configured. Raised at
                construction so a misconfigured deployment fails where the
                cause is visible, matching OpenAIChatProvider.
        """
        resolved_key = api_key or os.getenv("GEMINI_API_KEY") or ""
        if not resolved_key.strip():
            raise ChatAuthenticationError(
                "GEMINI_API_KEY is missing or empty. It is required when "
                "CHAT_PROVIDER=gemini. Create a key at "
                "https://aistudio.google.com/apikey"
            )
        self._api_key = resolved_key.strip()

        self._model = model or os.getenv("GEMINI_CHAT_MODEL") or DEFAULT_GEMINI_CHAT_MODEL
        self._base_url = (
            base_url or os.getenv("GEMINI_API_BASE_URL") or DEFAULT_GEMINI_API_BASE_URL
        ).rstrip("/")

        self.timeout = _positive_float(timeout, os.getenv("GEMINI_TIMEOUT"), DEFAULT_TIMEOUT)
        self.max_retries = int(
            _positive_float(max_retries, os.getenv("GEMINI_MAX_RETRIES"), DEFAULT_MAX_RETRIES)
        )
        self.backoff_factor = DEFAULT_BACKOFF_FACTOR

        # Temperature may legitimately be 0 (fully deterministic), which is why
        # this is not resolved with the positive-only helper above.
        resolved_temperature = temperature
        if resolved_temperature is None:
            env_temperature = os.getenv("GEMINI_TEMPERATURE")
            resolved_temperature = float(env_temperature) if env_temperature else None
        self._temperature = resolved_temperature

        self.client = httpx.AsyncClient(timeout=self.timeout)

    @property
    def model_name(self) -> str:
        return self._model

    @property
    def base_url(self) -> str:
        return self._base_url

    @property
    def generate_url(self) -> str:
        return f"{self._base_url}/models/{self._model}:generateContent"

    def _build_payload(
        self,
        system_prompt: str,
        user_prompt: str,
        history: Optional[List[ChatTurn]],
    ) -> Dict[str, Any]:
        """Translates the shared message shape into Gemini's request body.

        The shared ``_compose_messages`` helper is deliberately not reused here:
        it emits a ``system`` role in the message list, which this API rejects.
        """
        contents: List[Dict[str, Any]] = []
        for turn in history or []:
            # Gemini names the assistant role "model".
            role = "model" if turn.role == "assistant" else "user"
            contents.append({"role": role, "parts": [{"text": turn.content}]})

        contents.append({"role": "user", "parts": [{"text": user_prompt}]})

        payload: Dict[str, Any] = {
            "contents": contents,
            "systemInstruction": {"parts": [{"text": system_prompt}]},
        }

        if self._temperature is not None:
            payload["generationConfig"] = {"temperature": self._temperature}

        return payload

    async def generate(
        self,
        system_prompt: str,
        user_prompt: str,
        history: Optional[List[ChatTurn]] = None,
    ) -> ChatGeneration:
        """Executes a Gemini generateContent call with retry and error wrapping."""
        attempt = 0
        while True:
            try:
                logger.info(
                    "Sending Gemini chat request | model=%s | timeout=%.2fs | attempt=%d",
                    self._model,
                    self.timeout,
                    attempt + 1,
                )

                response = await self.client.post(
                    self.generate_url,
                    json=self._build_payload(system_prompt, user_prompt, history),
                    headers={"x-goog-api-key": self._api_key},
                    timeout=self.timeout,
                )

                if response.status_code >= 400:
                    self._raise_for_status(response)

                return self._parse_generation(response)

            except (ChatRateLimitError, ChatTransientError) as exc:
                await self._handle_transient_error(exc, attempt)
                attempt += 1

            except httpx.TimeoutException:
                exc = ChatTransientError(
                    f"Gemini request timed out after {self.timeout:.0f}s (model={self._model})."
                )
                await self._handle_transient_error(exc, attempt)
                attempt += 1

            except httpx.HTTPError as err:
                exc = ChatTransientError(f"Gemini transport error: {str(err)}")
                await self._handle_transient_error(exc, attempt)
                attempt += 1

            except ChatProviderError:
                # Non-transient domain errors and exhausted retries propagate.
                raise

            except Exception as err:
                logger.error("Unexpected error in Gemini chat provider: %s", str(err))
                raise ChatProviderError(f"Unexpected provider error: {str(err)}") from err

    def _raise_for_status(self, response: httpx.Response) -> None:
        """Maps a non-2xx Gemini response onto the domain exception hierarchy."""
        detail = self._extract_error_detail(response)
        status_code = response.status_code

        if status_code == 429:
            raise ChatRateLimitError(
                f"Gemini rate limit exceeded: {detail}. The free tier enforces "
                "per-minute request and token limits."
            )

        if status_code >= 500:
            raise ChatTransientError(f"Gemini server error ({status_code}): {detail}")

        if status_code in (401, 403):
            raise ChatAuthenticationError(
                f"Gemini authentication failed ({status_code}): {detail}"
            )

        if status_code == 404:
            raise ChatModelNotFoundError(
                f"Gemini model '{self._model}' was not found. Check GEMINI_CHAT_MODEL."
            )

        logger.error("Gemini non-transient status error (%d): %s", status_code, detail)
        raise ChatProviderError(f"Gemini request failed ({status_code}): {detail}")

    @staticmethod
    def _extract_error_detail(response: httpx.Response) -> str:
        """Best-effort extraction of the API's error message, falling back to raw text."""
        try:
            body = response.json()
        except (json.JSONDecodeError, ValueError):
            return response.text.strip()
        if isinstance(body, dict):
            error = body.get("error")
            if isinstance(error, dict) and error.get("message"):
                return str(error["message"])
        return response.text.strip()

    def _parse_generation(self, response: httpx.Response) -> ChatGeneration:
        """Normalizes a generateContent payload into the shared ChatGeneration schema."""
        try:
            body = response.json()
        except (json.JSONDecodeError, ValueError) as err:
            raise ChatInvalidResponseError("Gemini returned a non-JSON response body.") from err

        if not isinstance(body, dict):
            raise ChatInvalidResponseError("Gemini returned an empty or invalid response.")

        # A prompt blocked before generation carries no candidates at all.
        prompt_feedback = body.get("promptFeedback")
        if isinstance(prompt_feedback, dict) and prompt_feedback.get("blockReason"):
            raise ChatProviderError(
                f"Gemini blocked the prompt (reason: {prompt_feedback['blockReason']})."
            )

        candidates = body.get("candidates")
        if not isinstance(candidates, list) or not candidates:
            raise ChatInvalidResponseError("Gemini returned no candidates.")

        candidate = candidates[0]
        if not isinstance(candidate, dict):
            raise ChatInvalidResponseError("Gemini returned an invalid candidate.")

        # Checked before the text: a refusal returns 200 with an empty body, and
        # reporting "empty answer" would hide why the model actually stopped.
        finish_reason = candidate.get("finishReason")
        if isinstance(finish_reason, str) and finish_reason.upper() in _REFUSAL_FINISH_REASONS:
            raise ChatProviderError(
                f"Gemini stopped without producing an answer (finishReason: {finish_reason})."
            )

        answer = self._extract_text(candidate)
        if not answer or not answer.strip():
            raise ChatInvalidResponseError(
                "Gemini returned a missing, empty, or whitespace-only answer."
            )

        usage = body.get("usageMetadata")
        usage = usage if isinstance(usage, dict) else {}
        prompt_tokens = _coerce_token_count(usage.get("promptTokenCount"))
        completion_tokens = _coerce_token_count(usage.get("candidatesTokenCount"))
        total_tokens = _coerce_token_count(usage.get("totalTokenCount"))
        if total_tokens is None and not (prompt_tokens is None and completion_tokens is None):
            total_tokens = (prompt_tokens or 0) + (completion_tokens or 0)

        model = body.get("modelVersion")
        model = model if isinstance(model, str) and model else self._model

        return ChatGeneration(
            answer=answer,
            model=model,
            prompt_tokens=prompt_tokens,
            completion_tokens=completion_tokens,
            total_tokens=total_tokens,
        )

    @staticmethod
    def _extract_text(candidate: Dict[str, Any]) -> str:
        """Joins the text parts of a candidate's content into one answer string."""
        content = candidate.get("content")
        if not isinstance(content, dict):
            return ""

        parts = content.get("parts")
        if not isinstance(parts, list):
            return ""

        # A response may arrive split across several text parts; concatenating
        # them is what reassembles the full answer.
        texts = [
            part["text"]
            for part in parts
            if isinstance(part, dict) and isinstance(part.get("text"), str)
        ]
        return "".join(texts)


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
