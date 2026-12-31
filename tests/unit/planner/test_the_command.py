"""Unit tests for ``python -m marcus_software.planner``."""

import json
from pathlib import Path
from typing import Any, Dict, List, Type

import pytest

from marcus_software.planner import __main__ as command
from marcus_software.planner.costs import get_recorder
from marcus_software.planner.errors import BusinessLogicError

pytestmark = pytest.mark.unit

URL = ["--url", "http://localhost:1/mcp"]


@pytest.fixture
def done(monkeypatch: pytest.MonkeyPatch) -> List[Any]:
    """What the command had done, in place of doing it."""
    calls: List[Any] = []

    def do(name: str) -> Any:
        def act(_board: Any, _planner: Any, *given: Any) -> Dict[str, Any]:
            calls.append((name, *given))
            return {"success": True, "project_id": "p-1"}

        return act

    monkeypatch.setattr(command, "open_board", lambda url: url)
    monkeypatch.setattr(command, "NaturalLanguageProjectCreator", lambda size: size)
    monkeypatch.setattr(command, "make_project", do("make"))
    monkeypatch.setattr(command, "add_to_project", do("add"))
    return calls


def test_a_new_project(done: List[Any], tmp_path: Path, capsys: Any) -> None:
    """The answer is JSON on standard output, for a program to read."""
    (tmp_path / "what.md").write_text("Build a to-do app")
    root = tmp_path / "todo"

    status = command.main(
        [*URL, "--name", "todo", "--project-root", str(root)]
        + ["--options", '{"complexity": "prototype"}', f"@{tmp_path}/what.md"]
    )

    assert (status, json.loads(capsys.readouterr().out)["project_id"]) == (0, "p-1")
    assert done == [
        ("make", "Build a to-do app", "todo", str(root), {"complexity": "prototype"})
    ]
    assert root.is_dir()


def test_more_work_for_a_project(done: List[Any], tmp_path: Path) -> None:
    """Named by its id."""
    command.main([*URL, "--add-to", "p-1", "--project-root", str(tmp_path), "Search"])

    assert done == [("add", "Search", "p-1", str(tmp_path), {})]


@pytest.mark.parametrize("error", [BusinessLogicError, Exception])
def test_a_failure_says_why_and_what_it_cost(
    done: List[Any],
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: Any,
    error: Type[Exception],
) -> None:
    """There is no project to charge the calls to, so they are told here."""

    def fail(*_: Any) -> None:
        get_recorder().record_planner_call(operation="ask", provider="p", model="m")
        raise error("too vague")

    monkeypatch.setattr(command, "make_project", fail)

    status = command.main(
        [*URL, "--name", "todo", "--project-root", str(tmp_path), "Something"]
    )

    told = json.loads(capsys.readouterr().out)
    assert (status, told["success"], told["error"]) == (1, False, "too vague")
    assert [call["api"] for call in told["cost"]] == ["ask"]


@pytest.mark.parametrize(
    "wrong",
    [
        ["--name", "a", "--add-to", "p", "Build"],
        ["Build"],
        ["--name", "a", " "],
        ["--name", "a", "--options", "[]", "Build"],
        ["--name", "a", "@/nowhere"],
        ["--name", "a", "--options", '{"complexity": "huge"}', "Build"],
        ["--name", "a", "--options", '{"deployment": "moon"}', "Build"],
        ["--name", "a", "--options", '{"decomposer": "magic"}', "Build"],
    ],
)
def test_a_wrong_call_is_refused_before_anything(
    done: List[Any], tmp_path: Path, wrong: List[str]
) -> None:
    """A model costs money."""
    with pytest.raises(SystemExit) as status:
        command.main([*URL, "--project-root", str(tmp_path), *wrong])

    assert (status.value.code, done) == (2, [])
