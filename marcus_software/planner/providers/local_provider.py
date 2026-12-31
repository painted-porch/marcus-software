"""
Local LLM Provider for Marcus AI.

Implements support for local models via Ollama or other OpenAI-compatible servers.
This provider enables running Marcus with complete local AI inference, removing
dependency on external API services.

Classes
-------
LocalLLMProvider
    Local model provider supporting Ollama and OpenAI-compatible endpoints

Notes
-----
Requires a local LLM server running (e.g., Ollama, llama.cpp server, etc.)
Model selection via MARCUS_LOCAL_LLM_PATH environment variable.
Base URL configurable via MARCUS_LOCAL_LLM_URL (defaults to Ollama).

Examples
--------
>>> # With Ollama running locally
>>> os.environ['MARCUS_LOCAL_LLM_PATH'] = 'codellama:13b'
>>> os.environ['MARCUS_LLM_PROVIDER'] = 'local'
>>> provider = LocalLLMProvider('codellama:13b')
"""

import logging
import os
import re
import time
from typing import Optional

import httpx

from marcus_software.planner.costs import get_recorder

from .base_provider import (
    BaseLLMProvider,
)

logger = logging.getLogger(__name__)

# Reasoning-distilled models (deepseek-r1, qwq, etc.) emit ``<think>...</think>``
# blocks before their structured output.  Marcus's downstream parsers expect
# clean JSON, so we strip the leading reasoning prefix here.
#
# Anchored to the response prefix only (Codex P2 review on PR #489): a global
# substitution would corrupt response payloads that legitimately quote the
# tags inside JSON string values — for example a task description about
# handling reasoning blocks would otherwise have its content silently
# removed.  We only strip the reasoning prefix that precedes the structured
# output, never tags embedded inside it.
_LEADING_THINK_BLOCK = re.compile(
    r"\A\s*(?:<think>.*?</think>\s*)+",
    re.DOTALL | re.IGNORECASE,
)


def _strip_reasoning_blocks(content: str) -> str:
    """Remove leading ``<think>...</think>`` reasoning prefix from a response.

    Reasoning-distilled models (deepseek-r1 family, qwq, etc.) emit a
    chain-of-thought reasoning block before their structured output.
    Marcus's JSON parsers cannot consume that prefix.  This strip removes
    well-formed reasoning blocks that appear at the start of the response
    (one or more, possibly separated by whitespace).  Tags that appear
    inside the structured output — for example inside a JSON string value
    that legitimately mentions ``<think>...</think>`` — are NOT stripped.
    Malformed (unclosed) ``<think>`` tags are also left untouched so the
    failure surfaces in parsing rather than being hidden.

    Parameters
    ----------
    content : str
        Raw model response.

    Returns
    -------
    str
        Response with leading ``<think>...</think>`` reasoning prefix
        removed and surrounding whitespace trimmed.  Embedded tags inside
        the actual payload are preserved.
    """
    stripped = _LEADING_THINK_BLOCK.sub("", content)
    if stripped != content:
        logger.debug(
            "Stripped %d char(s) of leading <think>...</think> reasoning prefix",
            len(content) - len(stripped),
        )
    return stripped.strip()


class LocalLLMProvider(BaseLLMProvider):
    """

    Local LLM provider for semantic AI analysis.

    Supports Ollama and other OpenAI-compatible local inference servers.
    Optimized for coding and reasoning tasks with models like CodeLlama,
    DeepSeek-Coder, or Mixtral.

    Parameters
    ----------
    model_name : str
        Name of the model to use (e.g., 'codellama:13b', 'deepseek-coder:6.7b')

    Attributes
    ----------
    base_url : str
        Local LLM server URL (default: http://localhost:11434/v1 for Ollama)
    model : str
        Model identifier for the local server
    max_tokens : int
        Maximum tokens for responses
    timeout : float
        API request timeout in seconds
    client : httpx.AsyncClient
        Async HTTP client for API calls

    Examples
    --------
    >>> provider = LocalLLMProvider('codellama:13b')
    >>> analysis = await provider.analyze_task(task, context)
    """

    def __init__(self, model_name: str) -> None:
        """
        Initialize local LLM provider.

        Parameters
        ----------
        model_name : str
            Model to use (e.g., 'codellama:13b')
        """
        # Get configuration from centralized config
        from marcus_software.planner.settings import get_config

        config = get_config()

        # Support different local LLM servers - config first, env var as override
        self.base_url: str = config.ai.local_url or "http://localhost:11434/v1"
        env_url = os.getenv("MARCUS_LOCAL_LLM_URL")
        if env_url:
            self.base_url = env_url

        self.model = model_name
        self.max_tokens = config.ai.max_tokens
        self.temperature = config.ai.temperature  # Read temperature from config
        self.timeout = 120.0  # Longer timeout for local inference

        # Get API key from config or env var
        api_key: str = config.ai.local_key or "none"
        env_key = os.getenv("MARCUS_LOCAL_LLM_KEY")
        if env_key:
            api_key = env_key

        # HTTP client for OpenAI-compatible API
        self.client = httpx.AsyncClient(
            headers={
                "Content-Type": "application/json",
                # Ollama doesn't require auth, but some servers might
                "Authorization": f"Bearer {api_key}",
            },
            timeout=self.timeout,
            base_url=self.base_url,
        )

        logger.info(
            f"Local LLM provider initialized with model: {self.model} "
            f"at {self.base_url}"
        )

    async def complete(
        self,
        prompt: str,
        max_tokens: Optional[int] = None,
        temperature: float | None = None,
    ) -> str:
        """
        Complete text using local LLM for direct access.

        Parameters
        ----------
        prompt : str
            The prompt to complete
        max_tokens : int, optional
            Maximum tokens to generate. ``None`` (default) uses
            ``self.max_tokens`` which is sourced from
            ``config.ai.max_tokens`` at provider construction. Pass an
            explicit value only when a single call needs a tighter or
            looser budget than the project default.
        temperature : float, optional
            Sampling temperature (0.0-1.0). If None, uses config value.

        Returns
        -------
        str
            The completion text
        """
        if max_tokens is None:
            max_tokens = self.max_tokens
        if temperature is None:
            temperature = self.temperature
        return await self._call_local_llm(prompt, max_tokens, temperature)

    async def _call_local_llm(
        self, prompt: str, max_tokens: Optional[int] = None, temperature: float = 0.7
    ) -> str:
        """
        Make a request to the local LLM server.

        Parameters
        ----------
        prompt : str
            The prompt to send
        max_tokens : int, optional
            Max tokens to generate
        temperature : float
            Sampling temperature

        Returns
        -------
        str
            The model's response

        Raises
        ------
        Exception
            If the API call fails
        """
        if max_tokens is None:
            max_tokens = self.max_tokens

        # OpenAI-compatible format
        request_data = {
            "model": self.model,
            "messages": [
                {
                    "role": "system",
                    "content": "You are an AI assistant helping with software "
                    "development task analysis. Provide clear, structured "
                    "responses focusing on practical implementation details.",
                },
                {"role": "user", "content": prompt},
            ],
            "max_tokens": max_tokens,
            "temperature": temperature,
            "stream": False,
        }

        start = time.monotonic()
        try:
            response = await self.client.post("/chat/completions", json=request_data)
            response.raise_for_status()

            data = response.json()
            content = data["choices"][0]["message"]["content"]
            if not isinstance(content, str):
                raise Exception(f"Expected string response, got {type(content)}")
            # OpenAI-compatible servers (incl. local Ollama) usually return
            # a usage object. Cache fields are absent for non-Anthropic
            # backends; record_planner_call defaults them to 0.
            usage = data.get("usage") or {}
            get_recorder().record_planner_call(
                operation="analyze",
                provider=self._cost_provider_name(),
                model=self.model,
                input_tokens=int(usage.get("prompt_tokens", 0)),
                output_tokens=int(usage.get("completion_tokens", 0)),
                latency_ms=int((time.monotonic() - start) * 1000),
                request_id=str(data.get("id")) if data.get("id") else None,
            )
            return _strip_reasoning_blocks(content)

        except httpx.HTTPStatusError as e:
            if e.response.status_code == 404:
                # Try Ollama's native API format
                return await self._call_ollama_native(prompt, max_tokens, temperature)
            raise Exception(
                f"Local LLM API error: {e.response.status_code} - {e.response.text}"
            )

        except Exception as e:
            logger.error(f"Local LLM call failed: {e}")
            raise

    def _cost_provider_name(self) -> str:
        """Return the provider tag for cost events. Subclasses (cloud) override."""
        return "local"

    async def _call_ollama_native(
        self, prompt: str, max_tokens: int, temperature: float
    ) -> str:
        """
        Fallback to Ollama's native API format.

        Some Ollama installations might not have OpenAI compatibility enabled.
        """
        # Ollama native endpoint
        native_url = self.base_url.replace("/v1", "")

        request_data = {
            "model": self.model,
            "prompt": prompt,
            "stream": False,
            "options": {
                "num_predict": max_tokens,
                "temperature": temperature,
            },
        }

        try:
            response = await self.client.post(
                f"{native_url}/api/generate", json=request_data
            )
            response.raise_for_status()
            data = response.json()
            response_text = data["response"]
            if not isinstance(response_text, str):
                raise Exception(f"Expected string response, got {type(response_text)}")
            return _strip_reasoning_blocks(response_text)

        except Exception as e:
            logger.error(f"Ollama native API call failed: {e}")
            raise Exception(f"Failed to connect to local LLM server: {str(e)}")
