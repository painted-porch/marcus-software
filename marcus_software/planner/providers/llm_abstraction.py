"""
The one place where the planner asks a language model.

Which model, and with which key, is in the ``ai`` section of the configuration
(``settings``). When it names a provider, only that one is ever asked: a key of
another provider lying about in the environment is no licence to use it
(painted-porch/marcus#531).
"""

import logging
import os
from typing import Any, Dict, List, Optional

from .base_provider import (
    BaseLLMProvider,
)

logger = logging.getLogger(__name__)


class LLMAbstraction:
    """
    A language model, whoever provides it.

    A provider is reached for the first time when the first question is asked.
    """

    def __init__(self) -> None:
        self.providers: Dict[str, BaseLLMProvider] = {}

        # Get provider from config first, then env var as override
        from marcus_software.planner.settings import get_config

        config = get_config()
        self.current_provider = config.ai.provider or "anthropic"

        # Build fallback list based on available providers
        self.fallback_providers: List[str] = []

        # Initialize providers (deferred to avoid circular imports)
        self.providers = {}
        self._providers_initialized = False

        # Performance tracking initialized after providers load
        self.provider_stats: Dict[str, Dict[str, Any]] = {}

        logger.info(
            f"LLM abstraction initialized with primary provider: "
            f"{self.current_provider}"
        )

    def _initialize_providers(self) -> None:
        """
        Initialize available LLM providers.

        Uses lazy loading to avoid circular imports. Providers are only
        initialized when first needed.

        Notes
        -----
        Failed provider initialization is logged but doesn't stop the system.
        At least one provider must initialize successfully.
        """
        if self._providers_initialized:
            return

        logger.debug("Starting provider initialization...")

        from marcus_software.planner.settings import get_config

        config = get_config()

        # Provider lockdown (Marcus #531). When the user explicitly sets
        # ``config.ai.provider``, ONLY that provider initializes. Other
        # providers never enter ``self.providers`` and never become
        # fallback candidates — even if their credentials happen to be
        # present in config or in the environment.
        #
        # The earlier code gated only the ENV-VAR fallback by
        # ``configured_provider``, but left the init block gated only
        # on key validity. Config substitution (``"openai_api_key":
        # "${OPENAI_API_KEY}"`` in config_marcus.json) put a real OpenAI
        # key into ``config.ai.openai_api_key`` whenever the env var was
        # exported in the user's shell — so OpenAI silently joined the
        # fallback chain even when ``provider: anthropic`` was set, and
        # cascaded billing to OpenAI when Anthropic momentarily failed.
        #
        # ``ai.enabled: false`` is a promise that nothing asks a model, so a
        # valid key alone is no licence either (painted-porch/marcus#905).
        if not bool(getattr(config.ai, "enabled", True)):
            logger.info(
                "LLM abstraction: ai.enabled is false; no provider initialised "
                "and no provider call will be made"
            )
            raise RuntimeError(
                "AI is disabled by configuration (ai.enabled=false): no LLM "
                "provider is initialised and no provider call is made"
            )

        configured_provider = config.ai.provider or ""

        def _allowed(name: str) -> bool:
            """Return True iff ``name`` may initialize under the current config.

            When ``configured_provider`` is set, only the matching name
            is allowed. When it's empty (legacy auto-discovery), every
            provider with valid credentials is allowed.
            """
            return not configured_provider or configured_provider == name

        # ----- Anthropic -----------------------------------------------------
        if _allowed("anthropic"):
            anthropic_key = config.ai.anthropic_api_key or ""
            if not anthropic_key:
                anthropic_key = os.getenv("CLAUDE_API_KEY", "").strip()

            if (
                anthropic_key
                and anthropic_key.startswith("sk-ant-")
                and len(anthropic_key) > 10
                and anthropic_key != "sk-ant-your-api-key-here"
            ):
                try:
                    from .anthropic_provider import AnthropicProvider

                    # Pass key directly to the provider — never write into
                    # os.environ. ANTHROPIC_API_KEY in the env would force
                    # Claude Code subprocesses (Epictetus, project creator,
                    # workers, monitor) to bill the API instead of using the
                    # user's Claude Code subscription.
                    self.providers["anthropic"] = AnthropicProvider(
                        api_key=anthropic_key
                    )
                    self.fallback_providers.append("anthropic")
                    logger.info("Successfully initialized Anthropic provider")
                except Exception as e:
                    logger.warning(f"Failed to initialize Anthropic provider: {e}")
            else:
                logger.debug(
                    f"Skipping Anthropic provider - no valid API key configured "
                    f"(key present: {bool(anthropic_key)})"
                )

        # ----- OpenAI --------------------------------------------------------
        if _allowed("openai"):
            openai_key = config.ai.openai_api_key or ""
            if not openai_key:
                openai_key = os.getenv("OPENAI_API_KEY", "").strip()

            if (
                openai_key
                and openai_key.startswith("sk-")
                and len(openai_key) > 10
                and openai_key != "sk-your-openai-key-here"
            ):
                try:
                    from .openai_provider import OpenAIProvider

                    # Temporarily set env var for the provider
                    os.environ["OPENAI_API_KEY"] = openai_key
                    self.providers["openai"] = OpenAIProvider()
                    self.fallback_providers.append("openai")
                    logger.info("Successfully initialized OpenAI provider")
                except Exception as e:
                    logger.warning(f"Failed to initialize OpenAI provider: {e}")
            else:
                logger.debug(
                    f"Skipping OpenAI provider - no valid API key configured "
                    f"(key present: {bool(openai_key)})"
                )
        elif config.ai.openai_api_key or os.getenv("OPENAI_API_KEY", "").strip():
            # Diagnostic only: user has an OpenAI key available somewhere
            # but `config.ai.provider` excludes openai. Tell them loudly
            # so they know we deliberately ignored the key.
            logger.info(
                "OpenAI key present but provider=%r — OpenAI deliberately "
                "NOT initialized. To use OpenAI, set ai.provider='openai' "
                "in config_marcus.json.",
                configured_provider,
            )

        # ----- Cloud ---------------------------------------------------------
        # Cloud was already gated correctly (only inits when explicitly
        # configured), so the existing check stays. Comment kept for
        # consistency with the rewritten anthropic/openai blocks above.
        if _allowed("cloud") and configured_provider == "cloud":
            cloud_key = config.ai.cloud_api_key or ""
            if not cloud_key:
                cloud_key = os.getenv("MARCUS_CLOUD_LLM_KEY", "").strip()

            cloud_url = config.ai.cloud_url or ""
            if not cloud_url:
                cloud_url = os.getenv("MARCUS_CLOUD_LLM_URL", "").strip()

            cloud_model = config.ai.model or ""

            if cloud_key and cloud_url and cloud_model:
                try:
                    from .cloud_provider import CloudLLMProvider

                    self.providers["cloud"] = CloudLLMProvider(
                        model=cloud_model,
                        api_key=cloud_key,
                        url=cloud_url,
                    )
                    self.fallback_providers.append("cloud")
                    logger.info(
                        "Successfully initialized cloud LLM provider: "
                        "model=%s url=%s",
                        cloud_model,
                        cloud_url,
                    )
                except Exception as e:
                    logger.warning("Failed to initialize cloud LLM provider: %s", e)
            else:
                logger.debug(
                    "Skipping cloud provider — missing key=%s url=%s model=%s",
                    bool(cloud_key),
                    bool(cloud_url),
                    bool(cloud_model),
                )

        # ----- Local ---------------------------------------------------------
        if _allowed("local"):
            local_model_path = config.ai.local_model or ""
            if not local_model_path:
                local_model_path = os.getenv("MARCUS_LOCAL_LLM_PATH", "").strip()

            if local_model_path:
                try:
                    from .local_provider import LocalLLMProvider

                    self.providers["local"] = LocalLLMProvider(local_model_path)
                    self.fallback_providers.append("local")
                    logger.info(
                        f"Successfully initialized local LLM provider "
                        f"with model: {local_model_path}"
                    )
                except Exception as e:
                    logger.warning(f"Failed to initialize local LLM provider: {e}")

        # Hard-fail when the user explicitly set a provider and it didn't
        # initialize. The earlier code logged a warning and silently
        # cascaded to whichever provider happened to be available — that
        # caused real cost rows to land under the "wrong" provider after a
        # silent fallback. Surface the gap immediately. (Marcus #531)
        if configured_provider and configured_provider not in self.providers:
            raise RuntimeError(
                f"config.ai.provider={configured_provider!r} is set but the "
                f"provider failed to initialize. Refusing to silently fall "
                f"back to another provider. Check that the corresponding "
                f"credentials are present and valid in config_marcus.json "
                f"or the matching environment variable, then restart Marcus."
            )

        # Initialize provider stats only for successfully loaded providers
        self.provider_stats = {
            provider: {"requests": 0, "failures": 0, "avg_response_time": 0.0}
            for provider in self.providers.keys()
        }

        # Ensure we have at least one provider
        if not self.providers:
            raise RuntimeError(
                "No LLM providers could be initialized. "
                "Please check your AI configuration."
            )

        # Ensure current provider is available, otherwise use first available
        if self.current_provider not in self.providers:
            self.current_provider = list(self.providers.keys())[0]
            logger.warning(
                f"Requested provider not available, using {self.current_provider}"
            )

        self._providers_initialized = True
        logger.info(f"Initialized providers: {list(self.providers.keys())}")

    async def _execute_with_fallback(self, method_name: str, **kwargs: Any) -> Any:
        """
        Execute method with automatic provider fallback.

        Tries the primary provider first, then falls back to alternatives
        in order if the primary fails.

        Parameters
        ----------
        method_name : str
            Name of the provider method to call
        **kwargs
            Arguments to pass to the method

        Returns
        -------
        Any
            Result from the first successful provider

        Raises
        ------
        Exception
            If all providers fail with details of each failure

        Notes
        -----
        Updates provider statistics for intelligent future selection.
        Marks results with fallback_used=True when not using primary.
        """
        # Ensure providers are initialized
        self._initialize_providers()

        providers_to_try = [self.current_provider] + [
            p for p in self.fallback_providers if p != self.current_provider
        ]

        last_exception = None

        for provider_name in providers_to_try:
            if provider_name not in self.providers:
                continue

            provider = self.providers[provider_name]

            try:
                logger.debug(f"Trying {method_name} with provider: {provider_name}")

                # Track request
                self.provider_stats[provider_name]["requests"] += 1

                # Execute method
                method = getattr(provider, method_name)
                result = await method(**kwargs)

                # Mark fallback usage if not primary
                if hasattr(result, "fallback_used"):
                    result.fallback_used = provider_name != self.current_provider

                logger.debug(
                    f"Successfully executed {method_name} with {provider_name}"
                )
                return result

            except Exception as e:
                logger.warning(
                    f"Provider {provider_name} failed for {method_name}: {e}"
                )
                self.provider_stats[provider_name]["failures"] += 1
                last_exception = e
                continue

        # All providers failed
        available_providers = list(self.providers.keys())
        logger.error(
            f"All available providers {available_providers} failed for {method_name}"
        )

        # Provide a more helpful error message
        if not available_providers:
            raise Exception(
                "No AI providers are configured. "
                "Please check your API keys in config_marcus.json. "
                "Make sure keys start with 'sk-ant-' for Anthropic or 'sk-' for OpenAI."
            )
        elif len(available_providers) == 1:
            provider_name = available_providers[0]
            error_msg = f"{provider_name.capitalize()} API error: {last_exception}"
            if "401" in str(last_exception):
                error_msg += (
                    f". Please check that your {provider_name} API key in "
                    f"config_marcus.json is valid and not expired."
                )
            elif "API key" in str(last_exception):
                error_msg = (
                    f"Invalid {provider_name} API key. Please check that your "
                    f"API key in config_marcus.json is correct and starts with "
                    f"'{'sk-ant-' if provider_name == 'anthropic' else 'sk-'}'."
                )
        else:
            error_msg = f"All LLM providers failed. Last error: {last_exception}"

        raise Exception(error_msg)

    async def analyze(
        self, prompt: str, context: Any, *, operation: Optional[str] = None
    ) -> str:
        """
        Analyze content using LLM.

        Parameters
        ----------
        prompt : str
            The prompt to analyze.
        context : Any
            Analysis context (may carry ``max_tokens`` override).
        operation : str, optional
            Logical operation label to attach to the cost event. When
            provided, the recorder's active PlannerContext is shadowed
            with an ``operation_override`` for the duration of the call,
            so ``token_events.operation`` records ``operation`` instead
            of whatever default the provider stamps. Used for per-call
            drill-down in the Cato cost dashboard. See
            ``src/cost_tracking/operations.py`` for the canonical
            taxonomy and human-readable descriptions.

        Returns
        -------
        str
            Analysis result as string.
        """
        # Ensure providers are initialized before trying to use them
        self._initialize_providers()

        # Pass max_tokens through ONLY if the caller explicitly attached it
        # to ``context``.  Otherwise let the provider use its configured
        # default (sourced from ``config.ai.max_tokens``).  Previously this
        # method hardcoded 2000, which silently overrode the user's config
        # — a problem for reasoning-distilled models whose <think> blocks
        # alone exceed 2000 tokens before any structured output appears.
        kwargs: Dict[str, Any] = {"prompt": prompt}
        if hasattr(context, "max_tokens"):
            kwargs["max_tokens"] = context.max_tokens

        if operation:
            # Scope the recorder's active context with operation_override
            # so the resulting token_events row is tagged correctly. Local
            # import avoids cost_tracking import at module load.
            from marcus_software.planner.costs import get_recorder

            with get_recorder().operation_context(operation):
                result = await self._execute_with_fallback("complete", **kwargs)
        else:
            result = await self._execute_with_fallback("complete", **kwargs)
        return result  # type: ignore
