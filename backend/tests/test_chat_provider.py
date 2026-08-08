import os
import pytest
from unittest.mock import AsyncMock, MagicMock, patch

import openai
from app.rag.chat_provider import OpenAIChatProvider, ChatGeneration
from app.utils.exceptions import (
    ChatAuthenticationError,
    ChatRateLimitError,
    ChatTransientError,
    ChatInvalidResponseError,
    ChatProviderError,
)


@pytest.fixture(autouse=True)
def mock_env(monkeypatch):
    """Fixture to ensure environment variables are set during tests."""
    monkeypatch.setenv("OPENAI_API_KEY", "test-chat-api-key")
    monkeypatch.setenv("OPENAI_CHAT_MODEL", "gpt-4o-mini")


@pytest.fixture
def mock_async_openai():
    """Fixture to mock AsyncOpenAI client constructor and completions endpoint."""
    with patch("app.rag.chat_provider.AsyncOpenAI") as mock_class:
        mock_client = MagicMock()
        mock_client.chat = MagicMock()
        mock_client.chat.completions = MagicMock()
        mock_client.chat.completions.create = AsyncMock()
        mock_class.return_value = mock_client
        yield mock_client


def make_openai_mock_response(content: str, model: str = "gpt-4o-mini", prompt_tokens=10, completion_tokens=20):
    """Helper to construct a mock OpenAI ChatCompletion response."""
    class MockMessage:
        def __init__(self, text):
            self.content = text

    class MockChoice:
        def __init__(self, text):
            self.message = MockMessage(text)

    class MockUsage:
        def __init__(self, p_t, c_t):
            self.prompt_tokens = p_t
            self.completion_tokens = c_t
            self.total_tokens = p_t + c_t

    class MockResponse:
        def __init__(self, text, model_name, p_t, c_t):
            self.choices = [MockChoice(text)]
            self.model = model_name
            self.usage = MockUsage(p_t, c_t)

    return MockResponse(content, model, prompt_tokens, completion_tokens)


# =====================================================================
# 1. INITIALIZATION AND CONFIGURATION TESTS
# =====================================================================

def test_provider_initialization_defaults():
    """Verify provider loads API key and model from environment by default."""
    provider = OpenAIChatProvider()
    assert provider.model_name == "gpt-4o-mini"
    assert provider._api_key == "test-chat-api-key"
    assert provider.max_retries == 3
    assert provider.backoff_factor == 2.0
    assert provider.timeout == 30.0


def test_provider_initialization_overrides():
    """Verify provider respects custom inputs in its constructor."""
    provider = OpenAIChatProvider(
        api_key="custom-key",
        model="gpt-4",
        max_retries=5,
        backoff_factor=1.5,
        timeout=15.0
    )
    assert provider.model_name == "gpt-4"
    assert provider._api_key == "custom-key"
    assert provider.max_retries == 5
    assert provider.backoff_factor == 1.5
    assert provider.timeout == 15.0


def test_provider_missing_api_key(monkeypatch):
    """Verify authentication error raises if API key is missing or is set to placeholder."""
    monkeypatch.delenv("OPENAI_API_KEY", raising=False)
    with pytest.raises(ChatAuthenticationError) as exc_info:
        OpenAIChatProvider()
    assert "API key is missing" in str(exc_info.value)

    # Verify placeholder value is also treated as missing key
    monkeypatch.setenv("OPENAI_API_KEY", "your_openai_key")
    with pytest.raises(ChatAuthenticationError):
        OpenAIChatProvider()


# =====================================================================
# 2. SUCCESS PATH GENERATION
# =====================================================================

@pytest.mark.anyio
async def test_generate_completion_success(mock_async_openai):
    """Verify successful completions call maps response and token usage correctly."""
    mock_async_openai.chat.completions.create.return_value = make_openai_mock_response(
        content="This is the answer.",
        model="gpt-4o-mini",
        prompt_tokens=15,
        completion_tokens=25
    )

    provider = OpenAIChatProvider()
    res = await provider.generate("System prompt", "User prompt")

    assert isinstance(res, ChatGeneration)
    assert res.answer == "This is the answer."
    assert res.model == "gpt-4o-mini"
    assert res.prompt_tokens == 15
    assert res.completion_tokens == 25
    assert res.total_tokens == 40

    mock_async_openai.chat.completions.create.assert_awaited_once_with(
        model="gpt-4o-mini",
        messages=[
            {"role": "system", "content": "System prompt"},
            {"role": "user", "content": "User prompt"}
        ],
        timeout=30.0
    )


# =====================================================================
# 3. RESPONSE VALIDATION
# =====================================================================

@pytest.mark.anyio
async def test_generate_completion_invalid_response(mock_async_openai):
    """Verify error raises if OpenAI returns empty choices list."""
    mock_response = MagicMock()
    mock_response.choices = []
    mock_async_openai.chat.completions.create.return_value = mock_response

    provider = OpenAIChatProvider()
    with pytest.raises(ChatInvalidResponseError) as exc_info:
        await provider.generate("System prompt", "User prompt")
    assert "empty or invalid response" in str(exc_info.value)


@pytest.mark.anyio
async def test_generate_completion_empty_answer(mock_async_openai):
    """Verify error raises if OpenAI returns None, empty, or whitespace-only answer."""
    provider = OpenAIChatProvider()

    # None case
    mock_async_openai.chat.completions.create.return_value = make_openai_mock_response(None)
    with pytest.raises(ChatInvalidResponseError):
        await provider.generate("System prompt", "User prompt")

    # Empty string case
    mock_async_openai.chat.completions.create.return_value = make_openai_mock_response("")
    with pytest.raises(ChatInvalidResponseError):
        await provider.generate("System prompt", "User prompt")

    # Whitespace-only case
    mock_async_openai.chat.completions.create.return_value = make_openai_mock_response("   \n  ")
    with pytest.raises(ChatInvalidResponseError):
        await provider.generate("System prompt", "User prompt")


# =====================================================================
# 4. TRANSIENT ERRORS AND RETRY LOGIC (EXPONENTIAL BACKOFF)
# =====================================================================

@pytest.mark.anyio
async def test_retry_on_rate_limit_429(mock_async_openai):
    """Verify retry logic on RateLimitError (429) returns successfully on subsequent attempt."""
    rate_limit_err = openai.RateLimitError(
        message="Rate limit reached",
        response=MagicMock(status_code=429),
        body=None
    )
    mock_async_openai.chat.completions.create.side_effect = [
        rate_limit_err,
        rate_limit_err,
        make_openai_mock_response("Success after retry")
    ]

    provider = OpenAIChatProvider(max_retries=3, backoff_factor=0.001)
    res = await provider.generate("System prompt", "User prompt")

    assert res.answer == "Success after retry"
    assert mock_async_openai.chat.completions.create.call_count == 3


@pytest.mark.anyio
async def test_retry_on_timeout(mock_async_openai):
    """Verify timeout exception triggers retry."""
    timeout_err = openai.APITimeoutError(
        request=MagicMock()
    )
    mock_async_openai.chat.completions.create.side_effect = [
        timeout_err,
        make_openai_mock_response("Success after timeout")
    ]

    provider = OpenAIChatProvider(max_retries=2, backoff_factor=0.001)
    res = await provider.generate("System prompt", "User prompt")

    assert res.answer == "Success after timeout"
    assert mock_async_openai.chat.completions.create.call_count == 2


@pytest.mark.anyio
async def test_retry_on_connection_error(mock_async_openai):
    """Verify network connection exception triggers retry."""
    conn_err = openai.APIConnectionError(
        message="Connection failed",
        request=MagicMock()
    )
    mock_async_openai.chat.completions.create.side_effect = [
        conn_err,
        make_openai_mock_response("Success after connection error")
    ]

    provider = OpenAIChatProvider(max_retries=2, backoff_factor=0.001)
    res = await provider.generate("System prompt", "User prompt")

    assert res.answer == "Success after connection error"
    assert mock_async_openai.chat.completions.create.call_count == 2


@pytest.mark.anyio
async def test_retry_on_server_error_5xx(mock_async_openai):
    """Verify HTTP 5xx server status errors trigger retry."""
    server_err = openai.InternalServerError(
        message="Internal server error",
        response=MagicMock(status_code=500),
        body=None
    )
    mock_async_openai.chat.completions.create.side_effect = [
        server_err,
        make_openai_mock_response("Success after server error")
    ]

    provider = OpenAIChatProvider(max_retries=2, backoff_factor=0.001)
    res = await provider.generate("System prompt", "User prompt")

    assert res.answer == "Success after server error"
    assert mock_async_openai.chat.completions.create.call_count == 2


@pytest.mark.anyio
async def test_retry_failure_exceeds_max(mock_async_openai):
    """Verify rate limit error raises ChatRateLimitError if retries are exhausted."""
    rate_limit_err = openai.RateLimitError(
        message="Rate limit reached",
        response=MagicMock(status_code=429),
        body=None
    )
    mock_async_openai.chat.completions.create.side_effect = [
        rate_limit_err,
        rate_limit_err,
        rate_limit_err,
        rate_limit_err
    ]

    provider = OpenAIChatProvider(max_retries=2, backoff_factor=0.001)
    with pytest.raises(ChatRateLimitError) as exc_info:
        await provider.generate("System prompt", "User prompt")
    assert "rate limit hit" in str(exc_info.value)
    assert mock_async_openai.chat.completions.create.call_count == 3


@pytest.mark.anyio
async def test_transient_failure_exceeds_max(mock_async_openai):
    """Verify server error raises ChatTransientError if retries are exhausted."""
    server_err = openai.InternalServerError(
        message="Internal server error",
        response=MagicMock(status_code=503),
        body=None
    )
    mock_async_openai.chat.completions.create.side_effect = [
        server_err,
        server_err,
        server_err
    ]

    provider = OpenAIChatProvider(max_retries=2, backoff_factor=0.001)
    with pytest.raises(ChatTransientError) as exc_info:
        await provider.generate("System prompt", "User prompt")
    assert "internal server error" in str(exc_info.value)
    assert mock_async_openai.chat.completions.create.call_count == 3


# =====================================================================
# 5. NON-TRANSIENT ERRORS (IMMEDIATE FAILURE)
# =====================================================================

@pytest.mark.anyio
async def test_no_retry_on_auth_error_401(mock_async_openai):
    """Verify authentication errors (HTTP 401) fail immediately without retrying."""
    auth_err = openai.AuthenticationError(
        message="Invalid API Key",
        response=MagicMock(status_code=401),
        body=None
    )
    mock_async_openai.chat.completions.create.side_effect = auth_err

    provider = OpenAIChatProvider(max_retries=3, backoff_factor=0.001)
    with pytest.raises(ChatAuthenticationError) as exc_info:
        await provider.generate("System prompt", "User prompt")
    assert "Authentication failed" in str(exc_info.value)
    assert mock_async_openai.chat.completions.create.call_count == 1


@pytest.mark.anyio
async def test_no_retry_on_bad_request_400(mock_async_openai):
    """Verify client-side errors like HTTP 400 Bad Request fail immediately without retrying."""
    bad_request_err = openai.BadRequestError(
        message="Invalid model parameter",
        response=MagicMock(status_code=400),
        body=None
    )
    mock_async_openai.chat.completions.create.side_effect = bad_request_err

    provider = OpenAIChatProvider(max_retries=3, backoff_factor=0.001)
    with pytest.raises(ChatProviderError) as exc_info:
        await provider.generate("System prompt", "User prompt")
    assert "API request failed" in str(exc_info.value)
    assert mock_async_openai.chat.completions.create.call_count == 1
