"""LLM Chat Provider abstractions and concrete implementations.

Defines the interface for interacting with LLM providers and implements
the OpenAI Chat Completions provider with custom error translation and retry logic.
"""

import abc
import asyncio
import logging
import os
from typing import Optional
from pydantic import BaseModel, Field
import openai
from openai import AsyncOpenAI

from app.utils.exceptions import (
    ChatAuthenticationError,
    ChatRateLimitError,
    ChatTransientError,
    ChatInvalidResponseError,
    ChatProviderError,
)

logger = logging.getLogger(__name__)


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
    ) -> ChatGeneration:
        """Sends the system and user prompts to the LLM and returns the generation.

        Args:
            system_prompt: Grounding system instructions.
            user_prompt: Structured user query containing retrieved context.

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


class OpenAIChatProvider(ChatProvider):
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
                    messages=[
                        {"role": "system", "content": system_prompt},
                        {"role": "user", "content": user_prompt}
                    ],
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
