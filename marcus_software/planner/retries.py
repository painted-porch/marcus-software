"""Asking a language model again when it fails, and several things at once."""

import asyncio
import logging
import random
from dataclasses import dataclass
from functools import wraps
from typing import Any, Awaitable, Callable, List, Optional

logger = logging.getLogger(__name__)


@dataclass
class RetryConfig:
    """How often to ask, and how long to wait in between, in seconds."""

    max_attempts: int = 3
    base_delay: float = 1.0
    max_delay: float = 60.0
    exponential_base: float = 2.0
    jitter: bool = True


def with_retry(
    config: Optional[RetryConfig] = None,
) -> Callable[[Callable[..., Awaitable[Any]]], Callable[..., Awaitable[Any]]]:
    """
    Make a coroutine function ask again when it raises, waiting longer each time.

    Parameters
    ----------
    config : Optional[RetryConfig]
        How often and how long; the defaults when None.

    Returns
    -------
    Callable
        The decorator. The last error is raised when every attempt has failed.
    """
    rule = config or RetryConfig()

    def decorator(ask: Callable[..., Awaitable[Any]]) -> Callable[..., Awaitable[Any]]:
        @wraps(ask)
        async def asking(*args: Any, **kwargs: Any) -> Any:
            for attempt in range(1, rule.max_attempts + 1):
                try:
                    return await ask(*args, **kwargs)
                except Exception as error:
                    if attempt == rule.max_attempts:
                        logger.error(f"{ask.__name__} failed {attempt} time(s)")
                        raise
                    delay = min(
                        rule.base_delay * rule.exponential_base ** (attempt - 1),
                        rule.max_delay,
                    )
                    if rule.jitter:
                        delay *= 0.5 + random.random()
                    logger.debug(
                        f"{ask.__name__} failed ({error}); again in {delay:.2f}s"
                    )
                    await asyncio.sleep(delay)

        return asking

    return decorator


async def together(*asks: Awaitable[Any]) -> List[Any]:
    """
    Wait for all of them, and leave none running when one fails.

    ``asyncio.gather`` raises the first error and lets the others go on. They
    would cost money for nothing, and could write their documents over those of
    whatever is tried next.

    Parameters
    ----------
    *asks : Awaitable[Any]
        What to wait for.

    Returns
    -------
    List[Any]
        The answers, in the order given.
    """
    running = [asyncio.ensure_future(ask) for ask in asks]
    try:
        return await asyncio.gather(*running)
    except BaseException:
        for ask in running:
            ask.cancel()
        await asyncio.gather(*running, return_exceptions=True)
        raise
