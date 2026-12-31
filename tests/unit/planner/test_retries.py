"""Unit tests for asking a model again, and several times at once (``retries``)."""

import asyncio
from typing import Any, List
from unittest.mock import AsyncMock

import pytest

from marcus_software.planner import retries
from marcus_software.planner.retries import RetryConfig, together, with_retry

pytestmark = pytest.mark.unit


@pytest.fixture
def waits(monkeypatch: pytest.MonkeyPatch) -> List[float]:
    """How long it would have waited."""
    waited: List[float] = []

    async def sleep(seconds: float) -> None:
        waited.append(seconds)

    monkeypatch.setattr(retries.asyncio, "sleep", sleep)
    return waited


async def test_it_asks_again_and_waits_longer(waits: List[float]) -> None:
    """The answer of the attempt that succeeds counts."""
    ask = AsyncMock(side_effect=[OSError(), OSError(), "yes"], __name__="ask")

    answer = await with_retry(RetryConfig(jitter=False))(ask)()

    assert (answer, waits) == ("yes", [1.0, 2.0])


async def test_the_last_error_is_raised(waits: List[float]) -> None:
    """After as many attempts as were asked for."""
    ask = AsyncMock(side_effect=[OSError("a"), OSError("b")], __name__="ask")

    with pytest.raises(OSError, match="b"):
        await with_retry(RetryConfig(max_attempts=2))(ask)()


async def test_answers_come_in_the_order_asked() -> None:
    """Whichever is first."""

    async def after(turns: int) -> int:
        for _ in range(turns):
            await asyncio.sleep(0)
        return turns

    assert await together(after(3), after(1)) == [3, 1]


async def test_one_failure_stops_the_others_before_it_is_told() -> None:
    """Also those inside another. They went on, and wrote over what came next."""
    done: List[str] = []

    async def slow(name: str) -> None:
        try:
            await asyncio.sleep(0.01)
            done.append(f"{name} wrote")
        finally:
            done.append(f"{name} ended")

    async def fail() -> Any:
        await asyncio.sleep(0)
        await asyncio.sleep(0)
        raise OSError("model is down")

    with pytest.raises(OSError):
        await together(together(slow("one"), slow("two")), fail())
    ended = list(done)
    await asyncio.sleep(0.03)

    assert sorted(done) == sorted(ended) == ["one ended", "two ended"]
