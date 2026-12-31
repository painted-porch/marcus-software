"""
Unit tests for OpenAI Provider.

This module tests the OpenAI GPT provider integration, ensuring robust
handling of API calls, response parsing, and error scenarios without
making actual API requests.

Notes
-----
All external API calls are mocked to ensure fast, reliable tests that
don't depend on external services or consume API quotas.
"""

from unittest.mock import AsyncMock, Mock, patch

import httpx
import pytest

from marcus_software.planner import settings
from marcus_software.planner.providers.openai_provider import OpenAIProvider

pytestmark = pytest.mark.unit


class TestOpenAIProviderInitialization:
    """Test suite for OpenAI provider initialization"""

    def test_initialization_with_api_key(self):
        """Test provider initializes successfully with API key"""
        from unittest.mock import Mock

        mock_config = Mock()
        mock_config.ai.provider = "openai"
        mock_config.ai.openai_api_key = "test-api-key"
        mock_config.ai.model = "gpt-3.5-turbo"
        mock_config.ai.max_tokens = 2048
        mock_config.ai.temperature = 0.1

        with patch(
            "marcus_software.planner.settings.get_config", return_value=mock_config
        ):
            provider = OpenAIProvider()

            assert provider.api_key == "test-api-key"
            assert provider.base_url == "https://api.openai.com/v1"
            assert provider.model == "gpt-3.5-turbo"  # Default model
            assert provider.max_tokens == 2048
            assert provider.timeout == 30.0
            assert provider.client is not None

    def test_initialization_with_custom_model(self):
        """Test provider uses custom model from environment"""
        from unittest.mock import Mock

        mock_config = Mock()
        mock_config.ai.provider = "openai"
        mock_config.ai.openai_api_key = "test-api-key"
        mock_config.ai.model = "gpt-4"
        mock_config.ai.max_tokens = 2048

        with patch(
            "marcus_software.planner.settings.get_config", return_value=mock_config
        ):
            provider = OpenAIProvider()

            assert provider.model == "gpt-4"

    def test_openai_default_model_used_when_none(self):
        """Test provider uses gpt-3.5-turbo when model is None"""
        from unittest.mock import Mock

        mock_config = Mock()
        mock_config.ai.provider = "openai"
        mock_config.ai.openai_api_key = "test-api-key"
        mock_config.ai.model = None
        mock_config.ai.max_tokens = 2048

        with patch(
            "marcus_software.planner.settings.get_config", return_value=mock_config
        ):
            provider = OpenAIProvider()

            assert provider.model == "gpt-3.5-turbo"

    def test_claude_model_replaced_with_openai_default(self):
        """Test provider replaces Claude model with OpenAI default"""
        from unittest.mock import Mock

        mock_config = Mock()
        mock_config.ai.provider = "openai"
        mock_config.ai.openai_api_key = "test-api-key"
        mock_config.ai.model = "claude-3-haiku-20240307"  # Claude model
        mock_config.ai.max_tokens = 2048

        with patch(
            "marcus_software.planner.settings.get_config", return_value=mock_config
        ):
            provider = OpenAIProvider()

            # Should replace Claude model with OpenAI default
            assert provider.model == "gpt-3.5-turbo"

    def test_custom_openai_model_preserved(self):
        """Test provider preserves custom GPT model"""
        from unittest.mock import Mock

        mock_config = Mock()
        mock_config.ai.provider = "openai"
        mock_config.ai.openai_api_key = "test-api-key"
        mock_config.ai.model = "gpt-4-turbo"  # Custom OpenAI model
        mock_config.ai.max_tokens = 2048

        with patch(
            "marcus_software.planner.settings.get_config", return_value=mock_config
        ):
            provider = OpenAIProvider()

            # Should preserve custom OpenAI model
            assert provider.model == "gpt-4-turbo"

    def test_initialization_without_api_key(self):
        """Test provider raises error without API key"""
        from unittest.mock import Mock

        mock_config = Mock()
        mock_config.ai.provider = "openai"
        mock_config.ai.openai_api_key = None

        with patch(
            "marcus_software.planner.settings.get_config", return_value=mock_config
        ):
            with patch.dict("os.environ", {}, clear=True):
                with pytest.raises(
                    ValueError,
                    match="OpenAI API key not found in config or environment",
                ):
                    OpenAIProvider()

    def test_http_client_configuration(self):
        """Test HTTP client is configured correctly"""
        mock_config = Mock()
        mock_config.ai.openai_api_key = "test-api-key"
        mock_config.ai.model = "gpt-3.5-turbo"
        mock_config.ai.max_tokens = 2048

        with patch(
            "marcus_software.planner.settings.get_config",
            return_value=mock_config,
        ):
            provider = OpenAIProvider()

            headers = provider.client.headers
            assert headers["Authorization"] == "Bearer test-api-key"
            assert headers["Content-Type"] == "application/json"
            assert provider.client is not None


class TestOpenAIProviderAPICall:
    """Test suite for OpenAI API call functionality"""

    @pytest.fixture
    def provider(self):
        """Create provider instance with mocked configuration"""
        # Reset global config cache
        settings._settings = None

        mock_config = Mock()
        mock_config.ai.provider = "openai"
        mock_config.ai.openai_api_key = "test-api-key"
        mock_config.ai.model = "gpt-3.5-turbo"
        mock_config.ai.max_tokens = 2048
        mock_config.ai.temperature = 0.1

        with patch(
            "marcus_software.planner.settings.get_config", return_value=mock_config
        ):
            yield OpenAIProvider()

        # Reset config cache after test
        settings._settings = None

    async def test_call_openai_success(self, provider):
        """Test successful OpenAI API call"""
        messages = [{"role": "user", "content": "test message"}]

        mock_response = Mock()
        mock_response.json.return_value = {
            "choices": [{"message": {"content": "test response"}}]
        }
        mock_response.raise_for_status = Mock()

        provider.client.post = AsyncMock(return_value=mock_response)

        result = await provider._call_openai(messages)

        assert result == "test response"

        # Verify the API call was made correctly
        provider.client.post.assert_called_once_with(
            f"{provider.base_url}/chat/completions",
            json={
                "model": provider.model,
                "messages": messages,
                "max_tokens": provider.max_tokens,
                "temperature": 0.1,
            },
        )

    async def test_call_openai_timeout(self, provider):
        """Test OpenAI API call timeout"""
        messages = [{"role": "user", "content": "test message"}]

        provider.client.post = AsyncMock(side_effect=httpx.TimeoutException("Timeout"))

        with pytest.raises(Exception, match="OpenAI API request timed out"):
            await provider._call_openai(messages)

    async def test_call_openai_http_error(self, provider):
        """Test OpenAI API HTTP error"""
        messages = [{"role": "user", "content": "test message"}]

        mock_response = Mock()
        mock_response.status_code = 401
        error = httpx.HTTPStatusError(
            "Unauthorized", request=Mock(), response=mock_response
        )

        provider.client.post = AsyncMock(side_effect=error)

        with pytest.raises(Exception, match="OpenAI API error: 401"):
            await provider._call_openai(messages)

    async def test_call_openai_generic_error(self, provider):
        """Test OpenAI API generic error"""
        messages = [{"role": "user", "content": "test message"}]

        provider.client.post = AsyncMock(side_effect=Exception("Generic error"))

        with pytest.raises(Exception, match="OpenAI API call failed: Generic error"):
            await provider._call_openai(messages)


class TestOpenAIProviderComplete:
    """Test suite for complete method functionality"""

    @pytest.fixture
    def provider(self):
        """Create provider instance with mocked configuration"""
        # Reset global config cache
        settings._settings = None

        mock_config = Mock()
        mock_config.ai.provider = "openai"
        mock_config.ai.openai_api_key = "test-api-key"
        mock_config.ai.model = "gpt-3.5-turbo"
        mock_config.ai.max_tokens = 2048
        mock_config.ai.temperature = 0.1

        with patch(
            "marcus_software.planner.settings.get_config", return_value=mock_config
        ):
            yield OpenAIProvider()

        # Reset config cache after test
        settings._settings = None

    async def test_complete_success(self, provider):
        """Test successful completion generation"""
        prompt = "Analyze this PRD and provide structured output"
        expected_response = "Here is the structured analysis of the PRD..."

        mock_response = Mock()
        mock_response.json.return_value = {
            "choices": [{"message": {"content": expected_response}}]
        }
        mock_response.raise_for_status = Mock()

        provider.client.post = AsyncMock(return_value=mock_response)

        result = await provider.complete(prompt, max_tokens=2000)

        assert result == expected_response

        # Verify API call was made correctly
        provider.client.post.assert_called_once_with(
            f"{provider.base_url}/chat/completions",
            json={
                "model": provider.model,
                "messages": [{"role": "user", "content": prompt}],
                "max_tokens": 2000,
                "temperature": 0.1,
            },
        )

    async def test_complete_custom_max_tokens(self, provider):
        """Test completion with custom max tokens"""
        prompt = "Short response please"
        expected_response = "Brief answer"
        custom_max_tokens = 500

        mock_response = Mock()
        mock_response.json.return_value = {
            "choices": [{"message": {"content": expected_response}}]
        }
        mock_response.raise_for_status = Mock()

        provider.client.post = AsyncMock(return_value=mock_response)

        result = await provider.complete(prompt, max_tokens=custom_max_tokens)

        assert result == expected_response
        assert provider.max_tokens == custom_max_tokens

        # Verify max_tokens was updated
        provider.client.post.assert_called_once()
        call_args = provider.client.post.call_args[1]["json"]
        assert call_args["max_tokens"] == custom_max_tokens

    async def test_complete_api_error(self, provider):
        """Test completion with API error propagates exception"""
        prompt = "Test prompt"

        provider.client.post = AsyncMock(
            side_effect=httpx.TimeoutException("Request timed out")
        )

        with pytest.raises(Exception) as exc_info:
            await provider.complete(prompt)

        assert "OpenAI API request timed out" in str(exc_info.value)

    async def test_complete_http_error(self, provider):
        """Test completion with HTTP error"""
        prompt = "Test prompt"

        mock_response = Mock()
        mock_response.status_code = 429
        error = httpx.HTTPStatusError(
            "Rate limited", request=Mock(), response=mock_response
        )

        provider.client.post = AsyncMock(side_effect=error)

        with pytest.raises(Exception) as exc_info:
            await provider.complete(prompt)

        assert "OpenAI API error: 429" in str(exc_info.value)

    async def test_complete_preserves_max_tokens_state(self, provider):
        """Test that complete method preserves max_tokens state correctly"""
        prompt = "Test prompt"
        custom_max_tokens = 1000

        mock_response = Mock()
        mock_response.json.return_value = {
            "choices": [{"message": {"content": "Response"}}]
        }
        mock_response.raise_for_status = Mock()

        provider.client.post = AsyncMock(return_value=mock_response)

        # Call with custom max_tokens
        await provider.complete(prompt, max_tokens=custom_max_tokens)

        # Verify max_tokens was updated
        assert provider.max_tokens == custom_max_tokens

    async def test_complete_uses_call_openai_internally(self, provider):
        """Test that complete method uses _call_openai internally"""
        prompt = "Test prompt"
        expected_response = "Test response"

        # Mock _call_openai instead of client.post to test internal call
        provider._call_openai = AsyncMock(return_value=expected_response)

        result = await provider.complete(prompt)

        assert result == expected_response
        provider._call_openai.assert_called_once()

        # Verify the messages format passed to _call_openai
        call_args = provider._call_openai.call_args[0][0]
        assert len(call_args) == 1
        assert call_args[0]["role"] == "user"
        assert call_args[0]["content"] == prompt
