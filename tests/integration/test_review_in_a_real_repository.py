"""
The review of a builder's code with real programs: git, pytest, and a stand-in
``claude`` on the PATH that writes down how it was called. No model is asked.
"""

from __future__ import annotations

import json
import subprocess
from pathlib import Path
from types import SimpleNamespace

import pytest

from marcus_software.validation.claude_code import ClaudeCode
from marcus_software.validation.work_analyzer import Checkout, WorkAnalyzer

pytestmark = pytest.mark.integration

CARD = SimpleNamespace(
    id="c",
    name="Add",
    description="Add two numbers.",
    completion_criteria=["add(2, 3) is 5"],
    acceptance_criteria=[],
)


def git(where: Path, *args: str) -> str:
    """Run git and return what it prints."""
    return subprocess.run(
        ["git", "-C", str(where), "-c", "user.name=t", "-c", "user.email=t@x", *args],
        capture_output=True,
        text=True,
        check=True,
    ).stdout.strip()


def commit(where: Path, name: str, text: str = "x = 1\n") -> str:
    """Commit one file and return the commit."""
    (where / name).write_text(text)
    git(where, "add", name)
    git(where, "commit", "-q", "-m", name)
    return git(where, "rev-parse", "HEAD")


@pytest.fixture
def repo(tmp_path: Path) -> Path:
    """A project with one commit on main."""
    root = tmp_path / "project"
    root.mkdir()
    git(root, "init", "-q", "-b", "main")
    commit(root, "start.py")
    return root


@pytest.fixture
def builder(repo: Path, tmp_path: Path) -> Path:
    """A builder's folder, on a branch of its own."""
    git(repo, "worktree", "add", "-q", "-b", "marcus/a", str(tmp_path / "a"))
    return tmp_path / "a"


def checked_out(repo: Path, builder: Path, baseline: str | None = None) -> Checkout:
    """The builder's commit in a folder of its own, as the verifier makes it."""
    where = repo.parent / "check"
    git(repo, "worktree", "add", "-q", "--detach", str(where), "marcus/a")
    return Checkout(where, baseline)


def read(checkout: Checkout) -> list[str]:
    """The files the reviewer reads."""
    evidence = WorkAnalyzer(ClaudeCode()).gather_evidence(CARD, checkout)
    return sorted(f.relative_path for f in evidence.source_files)


class TestWhichFilesAreTheBuilders:
    """The review reads the card's work and no other card's."""

    def test_what_came_from_main_is_left_out(self, repo: Path, builder: Path) -> None:
        """A builder takes in main in the middle of a card."""
        commit(builder, "mine.py")
        commit(repo, "theirs.py")
        git(builder, "merge", "-q", "--no-edit", "main")
        commit(builder, "più tardi.py")

        assert read(checked_out(repo, builder)) == ["mine.py", "più tardi.py"]

    def test_a_builder_that_committed_nothing_wrote_nothing(
        self, repo: Path, builder: Path
    ) -> None:
        """With its start known, the files that were there are not its own."""
        start = git(builder, "rev-parse", "HEAD")

        assert read(checked_out(repo, builder, start)) == []

    @pytest.mark.parametrize("name", ["schema.sql", "deploy.sh", "settings.yaml"])
    def test_work_it_cannot_read_is_not_a_fault(
        self, repo: Path, builder: Path, name: str
    ) -> None:
        """The builder did its card in a kind of file the review does not read."""
        commit(builder, name)

        result = WorkAnalyzer(ClaudeCode()).validate_implementation_task(
            CARD, checked_out(repo, builder)
        )

        assert (result.passed, result.issues, name in result.unanswered) == (
            True,
            [],
            True,
        )

    def test_a_deletion_is_not_a_fault(self, repo: Path, builder: Path) -> None:
        """A card can ask for code to be removed."""
        git(builder, "rm", "-q", "start.py")
        git(builder, "commit", "-q", "-m", "gone")

        result = WorkAnalyzer(ClaudeCode()).validate_implementation_task(
            CARD, checked_out(repo, builder)
        )

        assert (result.passed, "start.py" in result.unanswered) == (True, True)

    def test_a_builder_that_changed_nothing_does_not_pass(
        self, repo: Path, builder: Path
    ) -> None:
        """No work is not the same as work nobody can read."""
        start = git(repo, "rev-parse", "main")

        result = WorkAnalyzer(ClaudeCode()).validate_implementation_task(
            CARD, checked_out(repo, builder, start)
        )

        assert (result.passed, result.unanswered) == (False, "")

    def test_work_already_on_main_is_measured_from_its_start(
        self, repo: Path, builder: Path
    ) -> None:
        """A check that runs again after the work has landed."""
        start = git(builder, "rev-parse", "HEAD")
        commit(builder, "mine.py")
        git(repo, "merge", "-q", "marcus/a")

        assert read(checked_out(repo, builder, start)) == ["mine.py"]

    def test_with_nothing_to_measure_from_everything_is_read(
        self, repo: Path, builder: Path
    ) -> None:
        """Work on main itself, and nobody knows where it starts."""
        assert read(checked_out(repo, builder)) == ["start.py"]


class TestTheWholeReview:
    """From a commit to a verdict, with the stand-in for the model."""

    @pytest.mark.parametrize(("quoted", "passed"), [("a - b", False), ("a * b", True)])
    def test_a_fault_counts_when_the_code_says_so(
        self,
        repo: Path,
        builder: Path,
        seen: Path,
        monkeypatch: pytest.MonkeyPatch,
        quoted: str,
        passed: bool,
    ) -> None:
        """A fault that quotes code which is not there is an invented one."""
        commit(builder, "calc.py", "def add(a, b):\n    return a - b\n")
        monkeypatch.setenv(
            "ANSWER",
            "❌ CRITERION 1: add(2, 3) is 5\n   SEVERITY: CRITICAL\n"
            f"   EVIDENCE: calc.py:2\n   QUOTE: `return {quoted}`\n"
            "VALIDATION RESULT: FAIL",
        )
        model = ClaudeCode()

        result = WorkAnalyzer(model).validate_implementation_task(
            CARD, checked_out(repo, builder)
        )

        call = json.loads(seen.read_text())
        assert result.passed is passed
        assert ("return a - b" in call["stdin"], call["files"]) == (True, [])
        assert len(model.take_costs()) == 1

    @pytest.mark.parametrize(("body", "passed"), [("a - b", False), ("a + b", True)])
    def test_the_projects_own_tests_decide(
        self,
        repo: Path,
        builder: Path,
        seen: Path,
        monkeypatch: pytest.MonkeyPatch,
        body: str,
        passed: bool,
    ) -> None:
        """Whatever the model says."""
        commit(builder, "pyproject.toml", "[project]\nname = 'calc'\nversion = '0'\n")
        commit(builder, "calc.py", f"def add(a, b):\n    return {body}\n")
        commit(
            builder,
            "test_calc.py",
            "from calc import add\n\n\ndef test_add():\n    assert add(2, 3) == 5\n",
        )
        monkeypatch.setenv("ANSWER", "VALIDATION RESULT: PASS")

        result = WorkAnalyzer(ClaudeCode()).validate_implementation_task(
            CARD, checked_out(repo, builder)
        )

        assert result.passed is passed, result.ai_reasoning

    @pytest.mark.parametrize(
        "test_file",
        ["tests/test_acceptance.py", "feature area/(new)/test_calc.py"],
        ids=["named after no source file", "spaces and brackets in the path"],
    )
    @pytest.mark.parametrize(("body", "passed"), [("a - b", False), ("a + b", True)])
    def test_a_test_the_builder_wrote_is_run(
        self,
        repo: Path,
        builder: Path,
        seen: Path,
        monkeypatch: pytest.MonkeyPatch,
        test_file: str,
        body: str,
        passed: bool,
    ) -> None:
        """Whatever it is called and wherever it is."""
        (builder / test_file).parent.mkdir(parents=True)
        commit(builder, "pyproject.toml", "[tool.pytest.ini_options]\npythonpath='.'\n")
        commit(builder, "calc.py", f"def add(a, b):\n    return {body}\n")
        commit(
            builder,
            test_file,
            "from calc import add\n\n\ndef test_add():\n    assert add(2, 3) == 5\n",
        )
        monkeypatch.setenv("ANSWER", "VALIDATION RESULT: PASS")

        result = WorkAnalyzer(ClaudeCode()).validate_implementation_task(
            CARD, checked_out(repo, builder)
        )

        assert (result.passed, result.tests_passed) == (
            passed,
            passed,
        ), result.ai_reasoning

    def test_a_pytest_function_is_run_in_a_project_with_a_setup_py(
        self,
        repo: Path,
        builder: Path,
        seen: Path,
        monkeypatch: pytest.MonkeyPatch,
    ) -> None:
        """How a project is packaged does not say how it is tested.

        ``unittest`` would run the class, skip the function, and pass.
        """
        commit(builder, "setup.py", "from setuptools import setup\n\nsetup()\n")
        commit(
            builder,
            "test_calc.py",
            "import unittest\n\n\nclass Old(unittest.TestCase):\n"
            "    def test_fine(self): ...\n\n\ndef test_new():\n    assert False\n",
        )
        monkeypatch.setenv("ANSWER", "VALIDATION RESULT: PASS")

        result = WorkAnalyzer(ClaudeCode()).validate_implementation_task(
            CARD, checked_out(repo, builder)
        )

        assert (result.passed, "1 failed, 1 passed" in result.ai_reasoning) == (
            False,
            True,
        )
