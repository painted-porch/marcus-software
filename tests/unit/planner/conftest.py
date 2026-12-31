"""What every test of the planner gets: no model, no network and no Marcus."""

import inspect
import socket
import subprocess
from typing import Any, Awaitable, Callable, Iterator, Optional, Union
from unittest.mock import AsyncMock

import pytest

from marcus_software.planner import costs, settings


@pytest.fixture(autouse=True)
def nothing_outside(monkeypatch: pytest.MonkeyPatch) -> Iterator[None]:
    """
    Keep a test from asking a real model, whatever is in the environment.

    The planner is told that there is no model. A test that puts a stand-in in
    a provider's place turns it on itself. A connection to anywhere fails.

    What users can do with the product (``MARCUS_OUTCOME_COVERAGE``) is not
    asked for, as most tests are about something else. It is asked for every
    user, so ``test_a_whole_plan.py`` turns it on.
    """
    for name in ("CLAUDE_API_KEY", "ANTHROPIC_API_KEY", "OPENAI_API_KEY"):
        monkeypatch.delenv(name, raising=False)
    monkeypatch.delenv("MARCUS_CONFIG", raising=False)
    monkeypatch.setenv("MARCUS_OUTCOME_COVERAGE", "false")
    monkeypatch.setattr(
        settings, "_settings", settings.Settings(settings.AISettings(enabled=False))
    )
    monkeypatch.setattr(costs, "_calls", costs.Calls())

    def refuse(*_: Any, **__: Any) -> None:
        raise AssertionError("a unit test reached out of its process")

    monkeypatch.setattr(socket.socket, "connect", refuse)
    monkeypatch.setattr(subprocess, "Popen", refuse)
    yield


def make_analyze_mock(
    side_effect: Optional[Callable[..., Union[str, Awaitable[str]]]] = None,
    return_value: Optional[str] = None,
) -> AsyncMock:
    """
    Stand in for ``LLMAbstraction.analyze``.

    Parameters
    ----------
    side_effect : Optional[Callable]
        Answers a prompt and its context, whatever else ``analyze`` is given.
    return_value : Optional[str]
        One answer to everything, in place of ``side_effect``.

    Returns
    -------
    AsyncMock
        For ``client.analyze``.
    """
    if side_effect is None:
        return AsyncMock(return_value=return_value or "")

    async def answer(prompt: Any, context: Any, **_: Any) -> str:
        result = side_effect(prompt, context)
        return await result if inspect.isawaitable(result) else result

    return AsyncMock(side_effect=answer)
