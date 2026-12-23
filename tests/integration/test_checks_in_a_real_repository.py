"""
Integration tests: the verifier's checks run in a real git repository.

A repository is made in pytest's temporary directory with a baseline commit
and a builder's commit on a branch. ``check_work`` then checks the builder's
commit with the real ``git`` command and real shell commands, as it does on a
software-building run. Nothing reaches a network or a model.
"""

import subprocess  # nosec B404 - the test's own git fixture
import sys
import time
from pathlib import Path
from typing import Tuple

import pytest

from marcus_software.verifier import Plan, check_work, run_command

pytestmark = pytest.mark.integration


def _git(repo: Path, *args: str) -> str:
    done = subprocess.run(  # nosec B603 B607 - fixed git argv
        ["git", "-C", str(repo), "-c", "user.name=t", "-c", "user.email=t@x", *args],
        capture_output=True,
        text=True,
        check=True,
    )
    return done.stdout.strip()


@pytest.fixture
def repo(tmp_path: Path) -> Tuple[Path, str, str]:
    """A repository with a baseline and a builder's commit that adds a test."""
    root = tmp_path / "project"
    root.mkdir()
    _git(root, "init", "-q", "-b", "main")
    (root / "README.md").write_text("start\n")
    _git(root, "add", "README.md")
    _git(root, "commit", "-q", "-m", "start")
    baseline = _git(root, "rev-parse", "HEAD")
    _git(root, "checkout", "-q", "-b", "marcus/builder")
    (root / "parser.py").write_text("def parse(s):\n    return s.split(',')\n")
    _git(root, "add", "parser.py")
    _git(root, "commit", "-q", "-m", "parser")
    head = _git(root, "rev-parse", "HEAD")
    _git(root, "checkout", "-q", "main")
    return root, baseline, head


CHECK = "python -c \"import parser; assert parser.parse('a,b') == ['a', 'b']\""


def test_the_builders_commit_passes_its_check(repo: Tuple[Path, str, str]) -> None:
    """The command runs at the builder's commit, not at the checkout's main."""
    root, baseline, head = repo

    verdict = check_work(root, Plan("y", head, baseline, (CHECK,)))

    assert (verdict.passed, verdict.commit, verdict.checks[0].exit_code) == (
        True,
        head,
        0,
    )


def test_the_branch_name_resolves_to_its_tip(repo: Tuple[Path, str, str]) -> None:
    """A builder that names only its branch is checked at the branch's tip."""
    root, baseline, head = repo

    assert (
        check_work(root, Plan("y", "marcus/builder", baseline, (CHECK,))).commit == head
    )


def test_a_failing_command_fails(repo: Tuple[Path, str, str]) -> None:
    """A check that exits non-zero fails the verdict and keeps its output."""
    root, baseline, head = repo

    verdict = check_work(
        root, Plan("y", head, baseline, ("python -c 'raise SystemExit(3)'",))
    )

    assert (verdict.passed, verdict.checks[0].exit_code) == (False, 3)


def test_the_baseline_itself_is_not_work(repo: Tuple[Path, str, str]) -> None:
    """Checking the claim's own baseline finds no commits and fails."""
    root, baseline, _ = repo

    assert check_work(root, Plan("y", baseline, baseline, (CHECK,))).passed is False


def test_no_worktree_is_left_behind(repo: Tuple[Path, str, str]) -> None:
    """The checkout made for the checks is removed and forgotten by git."""
    root, baseline, head = repo

    check_work(root, Plan("y", head, baseline, (CHECK,)))

    assert _git(root, "worktree", "list").count("\n") == 0


def test_a_timed_out_command_leaves_no_process_behind(tmp_path: Path) -> None:
    """Codex P2 on #5: the timeout stops the command's children, not only the shell.

    The command starts a child that writes a marker after 1.5 s, then waits.
    It is stopped at 0.5 s; two seconds later the marker must not exist.
    """
    marker = tmp_path / "marker"
    child = tmp_path / "child.py"
    child.write_text(
        "import pathlib, time\n"
        "time.sleep(1.5)\n"
        f"pathlib.Path({str(marker)!r}).write_text('late')\n"
    )
    parent = tmp_path / "parent.py"
    parent.write_text(
        "import subprocess, sys, time\n"
        f"subprocess.Popen([sys.executable, {str(child)!r}])\n"
        "time.sleep(5)\n"
    )
    command = f"{sys.executable} {parent}"

    result = run_command(command, tmp_path, timeout=0.5)
    time.sleep(2.0)

    assert (result.exit_code, marker.exists()) == (-1, False)


def test_output_that_is_not_text_is_kept_not_fatal(tmp_path: Path) -> None:
    """Codex P2 on #5: a byte the encoding cannot read does not crash the check."""
    command = (
        f"{sys.executable} -c \"import os; os.write(1, bytes([255])); print('ok')\""
    )

    result = run_command(command, tmp_path, timeout=30)

    assert (
        result.exit_code,
        "ok" in result.output_tail,
        "�" in result.output_tail,
    ) == (
        0,
        True,
        True,
    )


def test_with_no_command_a_card_with_no_work_still_fails(
    repo: Tuple[Path, str, str],
) -> None:
    """The light check can fail: there must be a commit since the claim (#969)."""
    root, baseline, head = repo

    worked = check_work(root, Plan("y", head, baseline, ()))
    idle = check_work(root, Plan("y", baseline, baseline, ()))
    missing = check_work(root, Plan("y", "no-such-commit", baseline, ()))

    assert (worked.passed, idle.passed, missing.passed) == (True, False, False)


class TestWhoseWorkItIs:
    """A card needs a commit of its builder's own (marcus#970).

    The kernel refused a completion without one while the builder still held
    the card. It no longer looks at git, so the verifier has to.
    """

    def _other_card_lands(self, root: Path, name: str = "other.py") -> str:
        """Put another card on main as the verifier's landing does."""
        (root / name).write_text("other\n")
        _git(root, "add", name)
        _git(root, "commit", "-q", "-m", "Land task other (checked by verifier-p)")
        return _git(root, "rev-parse", "HEAD")

    def _builder(self, root: Path, start: str) -> None:
        _git(root, "checkout", "-q", "-B", "marcus/builder", start)

    def test_taking_main_in_is_not_work(self, repo: Tuple[Path, str, str]) -> None:
        """A builder that only fast-forwarded to main wrote nothing."""
        root, baseline, _ = repo
        landed = self._other_card_lands(root)

        verdict = check_work(root, Plan("y", landed, baseline, (CHECK,)))

        assert (verdict.passed, verdict.checks, "no commits" in verdict.reasons[0]) == (
            False,
            (),
            True,
        )

    def test_a_merge_of_main_that_settled_nothing_is_not_work(
        self, repo: Tuple[Path, str, str]
    ) -> None:
        """An empty-handed merge commit is git's own, not the builder's."""
        root, start, _ = repo
        self._builder(root, start)
        baseline = _git(root, "commit-tree", "HEAD^{tree}", "-p", "HEAD", "-m", "fresh")
        _git(root, "reset", "-q", "--hard", baseline)
        _git(root, "checkout", "-q", "main")
        self._other_card_lands(root)
        _git(root, "checkout", "-q", "marcus/builder")
        _git(root, "merge", "-q", "--no-edit", "main")

        verdict = check_work(root, Plan("y", "marcus/builder", baseline, ()))

        assert (verdict.passed, "no commits" in verdict.reasons[0]) == (False, True)

    def test_a_merge_git_did_alone_in_one_file_is_not_work(
        self, repo: Tuple[Path, str, str]
    ) -> None:
        """Both sides changed the file and git put them together (Codex P2 on #11)."""
        root, _, _ = repo
        lines = [f"line {n}\n" for n in range(20)]
        (root / "shared.py").write_text("".join(lines))
        _git(root, "add", "-A")
        _git(root, "commit", "-q", "-m", "shared")
        self._builder(root, "main")
        (root / "shared.py").write_text("".join(["mine\n"] + lines[1:]))
        _git(root, "commit", "-q", "-am", "an earlier attempt")
        baseline = _git(root, "rev-parse", "HEAD")
        _git(root, "checkout", "-q", "main")
        (root / "shared.py").write_text("".join(lines[:-1] + ["theirs\n"]))
        _git(root, "commit", "-q", "-am", "Land task other (checked by verifier-p)")
        _git(root, "checkout", "-q", "marcus/builder")
        _git(root, "merge", "-q", "--no-edit", "main")

        assert not check_work(root, Plan("y", "marcus/builder", baseline, ())).passed

    def test_a_merge_that_settled_a_conflict_is_work(
        self, repo: Tuple[Path, str, str]
    ) -> None:
        """A card sent back for a conflict may need nothing but the merge."""
        root, start, _ = repo
        self._builder(root, start)
        (root / "shared.py").write_text("mine\n")
        _git(root, "add", "-A")
        _git(root, "commit", "-q", "-m", "attempt")
        baseline = _git(root, "rev-parse", "HEAD")
        _git(root, "checkout", "-q", "main")
        self._other_card_lands(root, "shared.py")
        _git(root, "checkout", "-q", "marcus/builder")
        with pytest.raises(subprocess.CalledProcessError):
            _git(root, "merge", "-q", "--no-edit", "main")
        (root / "shared.py").write_text("both\n")
        _git(root, "add", "-A")
        _git(root, "commit", "-q", "-m", "settled")

        assert check_work(root, Plan("y", "marcus/builder", baseline, ())).passed

    def test_a_builder_that_commits_on_main_itself_has_worked(
        self, repo: Tuple[Path, str, str]
    ) -> None:
        """Without the launcher an agent may have no branch of its own."""
        root, baseline, _ = repo
        (root / "direct.py").write_text("mine\n")
        _git(root, "add", "-A")
        _git(root, "commit", "-q", "-m", "direct")

        assert check_work(root, Plan("y", "main", baseline, ())).passed

    def test_without_a_baseline_nothing_is_said_about_whose_it_is(
        self, repo: Tuple[Path, str, str]
    ) -> None:
        """No record of where the claim started: the commit is checked as it is."""
        root, _, head = repo

        assert check_work(root, Plan("y", head, None, ())).passed
