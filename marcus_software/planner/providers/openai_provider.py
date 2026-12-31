"""
OpenAI Provider for Marcus AI.

Implements semantic task analysis using OpenAI's GPT models as a fallback
or alternative to Anthropic Claude.

This provider integrates with OpenAI's API to provide:
- Task semantic analysis
- Dependency inference
- Enhanced descriptions
- Effort estimation
- Blocker analysis

Classes
-------
OpenAIProvider
    OpenAI GPT provider implementation

Notes
-----
Requires OPENAI_API_KEY environment variable.
Model selection via OPENAI_MODEL environment variable.
"""

import logging
import os
import time
from typing import Dict, List

import httpx

from marcus_software.planner.costs import get_recorder

from .base_provider import (
    BaseLLMProvider,
)

logger = logging.getLogger(__name__)


class OpenAIProvider(BaseLLMProvider):
    """

    OpenAI GPT provider for semantic AI analysis.

    Provides fallback capability when Anthropic is unavailable
    or alternative AI perspective for comparison.

    Parameters
    ----------
    None

    Attributes
    ----------
    api_key : str
        OpenAI API key from environment
    base_url : str
        OpenAI API base URL
    model : str
        GPT model to use (default: gpt-3.5-turbo)
    max_tokens : int
        Maximum tokens for responses
    timeout : float
        API request timeout in seconds
    client : httpx.AsyncClient
        Async HTTP client for API calls

    Raises
    ------
    ValueError
        If OPENAI_API_KEY is not set

    Examples
    --------
    >>> provider = OpenAIProvider()
    >>> analysis = await provider.analyze_task(task, context)
    """

    def __init__(self) -> None:
        # Get configuration from centralized config
        from marcus_software.planner.settings import get_config

        config = get_config()
        self.api_key = config.ai.openai_api_key or os.getenv("OPENAI_API_KEY")
        if not self.api_key:
            raise ValueError("OpenAI API key not found in config or environment")

        self.base_url = "https://api.openai.com/v1"
        # Use OpenAI-specific default when model is not set or is a Claude model
        if not config.ai.model or config.ai.model.startswith("claude"):
            self.model = "gpt-3.5-turbo"
        else:
            self.model = config.ai.model
        self.max_tokens = config.ai.max_tokens
        self.temperature = config.ai.temperature  # Read temperature from config
        self.timeout = 30.0

        # HTTP client
        self.client = httpx.AsyncClient(
            headers={
                "Authorization": f"Bearer {self.api_key}",
                "Content-Type": "application/json",
            },
            timeout=self.timeout,
        )

        logger.info(f"OpenAI provider initialized with model: {self.model}")

    async def _call_openai(self, messages: List[Dict[str, str]]) -> str:
        """Make API call to OpenAI.

        Records the token usage to the planner cost store on success
        (parity with AnthropicProvider / LocalLLMProvider — without
        this hook every OpenAI fallback during Marcus's decomposition /
        analysis path silently went uncounted, leaving cost data missing
        the entire 'planner' role for accounts that aren't on Anthropic).
        """
        payload = {
            "model": self.model,
            "messages": messages,
            "max_tokens": self.max_tokens,
            "temperature": self.temperature,
        }

        start = time.monotonic()
        try:
            response = await self.client.post(
                f"{self.base_url}/chat/completions", json=payload
            )
            response.raise_for_status()

            data = response.json()
            latency_ms = int((time.monotonic() - start) * 1000)
            # OpenAI-compatible servers return a usage object with
            # prompt_tokens / completion_tokens. Cache fields are
            # absent for non-Anthropic backends; record_planner_call
            # defaults them to 0.
            usage = data.get("usage") or {}
            try:
                get_recorder().record_planner_call(
                    operation="analyze",
                    provider="openai",
                    model=str(data.get("model", self.model)),
                    input_tokens=int(usage.get("prompt_tokens", 0)),
                    output_tokens=int(usage.get("completion_tokens", 0)),
                    latency_ms=latency_ms,
                    request_id=str(data.get("id")) if data.get("id") else None,
                )
            except Exception:  # pragma: no cover - recorder must never raise
                logger.exception("OpenAI cost recording failed")
            return str(data["choices"][0]["message"]["content"])

        except httpx.TimeoutException:
            raise Exception("OpenAI API request timed out")
        except httpx.HTTPStatusError as e:
            raise Exception(f"OpenAI API error: {e.response.status_code}")
        except Exception as e:
            raise Exception(f"OpenAI API call failed: {str(e)}")

    async def complete(self, prompt: str, max_tokens: int = 2000) -> str:
        """
        Generate a completion for the given prompt.

        Args
        ----
            prompt: The prompt to complete
            max_tokens: Maximum tokens in response

        Returns
        -------
            The completion text
        """
        messages = [{"role": "user", "content": prompt}]

        self.max_tokens = max_tokens

        try:
            response = await self._call_openai(messages)
            return response
        except Exception as e:
            logger.error(f"OpenAI completion failed: {e}")
            raise
