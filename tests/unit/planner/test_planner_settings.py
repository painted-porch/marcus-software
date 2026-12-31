"""Unit tests for which language model the planner asks (``settings``)."""

import json
from pathlib import Path
from typing import Any

import pytest

from marcus_software.planner import settings

pytestmark = pytest.mark.unit


def _file(folder: Path, **ai: Any) -> str:
    path = folder / "config.json"
    path.write_text(json.dumps({"ai": ai, "kanban": {"provider": "sqlite"}}))
    return str(path)


def test_the_servers_file_says_which_model(tmp_path: Path) -> None:
    """Its other sections, and words the planner does not know, are not read."""
    ai = settings.load(_file(tmp_path, provider="local", local_model="m", new=1)).ai

    assert (ai.provider, ai.local_model, ai.enabled) == ("local", "m", True)
    assert settings.get_config().ai is ai


def test_a_key_can_be_the_name_of_a_variable(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Or be left out, and then it is looked for in the environment."""
    monkeypatch.setenv("MINE", "sk-ant-mine")
    monkeypatch.setenv("CLAUDE_API_KEY", "sk-ant-theirs")

    named = settings.load(_file(tmp_path, anthropic_api_key="${MINE}")).ai
    unnamed = settings.load(_file(tmp_path)).ai

    assert (named.anthropic_api_key, unnamed.anthropic_api_key) == (
        "sk-ant-mine",
        "sk-ant-theirs",
    )


def test_another_programs_key_is_not_used(monkeypatch: pytest.MonkeyPatch) -> None:
    """``ANTHROPIC_API_KEY`` is Claude Code's; using it would bill its owner."""
    monkeypatch.setenv("ANTHROPIC_API_KEY", "sk-ant-other")

    assert settings.load().ai.anthropic_api_key is None


@pytest.mark.parametrize(("said", "on"), [("false", False), ("TRUE", True)])
def test_the_environment_can_turn_the_model_off(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, said: str, on: bool
) -> None:
    """Whatever the file says, as for the server."""
    monkeypatch.setenv("MARCUS_AI_ENABLED", said)

    assert settings.load(_file(tmp_path, enabled=not on)).ai.enabled is on


def test_a_file_that_is_named_must_be_there(monkeypatch: pytest.MonkeyPatch) -> None:
    """Going on with the defaults would ask another model than was meant."""
    monkeypatch.setenv("MARCUS_CONFIG", "/nowhere/config.json")

    with pytest.raises(FileNotFoundError):
        settings.load()


def test_a_word_that_is_neither_true_nor_false_is_refused(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """It could mean either, and one of them costs money."""
    monkeypatch.setenv("MARCUS_AI_ENABLED", "maybe")

    with pytest.raises(ValueError, match="maybe"):
        settings.load()
