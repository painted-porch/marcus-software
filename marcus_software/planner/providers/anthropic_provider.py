"""
Anthropic Claude Provider for Marcus AI.

Implements semantic task analysis, dependency inference, and intelligent
enhancement using Anthropic's Claude models.
"""

import logging
import os
import time

import httpx

from marcus_software.planner.costs import get_recorder

from .base_provider import (
    BaseLLMProvider,
)

logger = logging.getLogger(__name__)


class AnthropicProvider(BaseLLMProvider):
    """

    Anthropic Claude provider for semantic AI analysis.

    Uses Claude to provide intelligent task analysis, dependency inference,
    and project understanding while maintaining safety and reliability.
    """

    def __init__(self, api_key: str | None = None) -> None:
        """Initialize the Anthropic provider.

        Parameters
        ----------
        api_key : str, optional
            Explicit Anthropic API key. If omitted, falls back to
            ``config.ai.anthropic_api_key`` then ``CLAUDE_API_KEY`` env var.
            ``ANTHROPIC_API_KEY`` is intentionally NOT consulted: setting it
            in the parent shell switches Claude Code from subscription billing
            to API billing, so Marcus uses ``CLAUDE_API_KEY`` to avoid
            interfering with Claude Code subprocesses Marcus spawns.

        Raises
        ------
        ValueError
            If no API key is provided and none is discoverable from config
            or ``CLAUDE_API_KEY``.
        """
        # Get configuration from centralized config
        from marcus_software.planner.settings import DEFAULT_MODEL, get_config

        config = get_config()
        self.api_key = (
            api_key or config.ai.anthropic_api_key or os.getenv("CLAUDE_API_KEY")
        )
        if not self.api_key:
            raise ValueError(
                "Anthropic API key not found. Pass api_key explicitly, set "
                "ai.anthropic_api_key in config_marcus.json, or export "
                "CLAUDE_API_KEY in your environment."
            )

        self.base_url = "https://api.anthropic.com/v1"
        self.model = config.ai.model or DEFAULT_MODEL
        self.max_tokens = config.ai.max_tokens
        self.temperature = config.ai.temperature  # Read temperature from config
        self.timeout = 120.0

        # HTTP client with proper headers
        # Disable HTTP/2 to avoid connection issues in Docker environments
        self.client = httpx.AsyncClient(
            headers={
                "x-api-key": self.api_key,
                "content-type": "application/json",
                "anthropic-version": "2023-06-01",
            },
            timeout=self.timeout,
            http2=False,
        )

        logger.info(f"Anthropic provider initialized with model: {self.model}")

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
        self.max_tokens = max_tokens
        return await self._call_claude(prompt)

    async def _call_claude(self, prompt: str, operation: str = "analyze") -> str:
        """
        Make API call to Claude.

        Args
        ----
            prompt: Prompt to send to Claude
            operation: Logical operation name recorded with the cost event
                (e.g. ``'parse_prd'``, ``'analyze_blocker'``). Defaults to
                ``'analyze'`` so legacy callers still record something useful.

        Returns
        -------
            Claude's response text

        Notes
        -----
        After a successful response, this method captures the four token
        fields from ``data["usage"]`` (``input_tokens``,
        ``cache_creation_input_tokens``, ``cache_read_input_tokens``,
        ``output_tokens``) and records a planner-side ``token_events`` row
        via :func:`marcus_software.planner.costs.get_recorder`. The
        recorder is best-effort: it never raises into the caller.
        """
        payload = {
            "model": self.model,
            "max_tokens": self.max_tokens,
            "temperature": self.temperature,
            "messages": [{"role": "user", "content": prompt}],
        }

        start = time.monotonic()
        try:
            response = await self.client.post(f"{self.base_url}/messages", json=payload)
            response.raise_for_status()

            data = response.json()
            latency_ms = int((time.monotonic() - start) * 1000)
            usage = data.get("usage") or {}
            get_recorder().record_planner_call(
                operation=operation,
                provider="anthropic",
                model=str(data.get("model", self.model)),
                input_tokens=int(usage.get("input_tokens", 0)),
                cache_creation_tokens=int(usage.get("cache_creation_input_tokens", 0)),
                cache_creation_1h_tokens=int(
                    (usage.get("cache_creation") or {}).get(
                        "ephemeral_1h_input_tokens", 0
                    )
                    or 0
                ),
                cache_read_tokens=int(usage.get("cache_read_input_tokens", 0)),
                output_tokens=int(usage.get("output_tokens", 0)),
                latency_ms=latency_ms,
                request_id=str(data.get("id")) if data.get("id") else None,
            )
            return str(data["content"][0]["text"])

        except httpx.TimeoutException:
            raise Exception("Claude API request timed out")
        except httpx.HTTPStatusError as e:
            raise Exception(
                f"Claude API error: {e.response.status_code} - {e.response.text}"
            )
        except Exception as e:
            raise Exception(f"Claude API call failed: {str(e)}")
