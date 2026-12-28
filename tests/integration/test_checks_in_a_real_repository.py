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


class TestWhereTheWorkStarts:
    """The verifier finds the start itself, from the launcher's record (marcus#971).

    The kernel used to send it. The session script now names the commit each
    card starts from, ``refs/marcus/start/<branch>/<chore>``.
    """

    BRANCH = "marcus/builder"

    def _start(self, root: Path, chore: int, branch: str = BRANCH) -> str:
        """
        Start a card on main's files and name the commit, as the launcher does.

        A branch with commits of its own gets a new one for the start, so no
        start is ever a commit some card reported.
        """
        _git(root, "checkout", "-q", branch)
        if _git(root, "rev-list", branch, "--not", "main"):
            fresh = _git(
                root,
                "commit-tree",
                "main^{tree}",
                "-p",
                branch,
                "-p",
                "main",
                "-m",
                "Start the next card from main",
            )
            _git(root, "reset", "-q", "--hard", fresh)
        _git(root, "update-ref", f"refs/marcus/start/{branch}/{chore}", branch)
        return _git(root, "rev-parse", branch)

    def _commit(self, root: Path, branch: str, name: str) -> str:
        _git(root, "checkout", "-q", branch)
        (root / name).write_text(f"{name}\n")
        _git(root, "add", name)
        _git(root, "commit", "-q", "-m", name)
        return _git(root, "rev-parse", "HEAD")

    def _two_cards(self, root: Path) -> Tuple[str, str, str]:
        """One branch, two cards; returns the second start and both commits."""
        _git(root, "branch", "-f", self.BRANCH, "main")
        self._start(root, 1)
        first = self._commit(root, self.BRANCH, "first.py")
        second_start = self._start(root, 2)
        second = self._commit(root, self.BRANCH, "second.py")
        return second_start, first, second

    def test_the_latest_start_the_work_descends_from_is_the_cards_own(
        self, repo: Tuple[Path, str, str]
    ) -> None:
        """The first card's commit is not measured from the second card's start."""
        root, start, _ = repo
        second_start, first, second = self._two_cards(root)

        found = [
            check_work(root, Plan("y", commit, None, (), branch=self.BRANCH)).baseline
            for commit in (first, second)
        ]

        assert found == [start, second_start]

    def test_a_start_wins_over_the_kernels_baseline(
        self, repo: Tuple[Path, str, str]
    ) -> None:
        """On a kernel that still sends one, the launcher's record is used."""
        root, start, _ = repo
        second_start, _, second = self._two_cards(root)

        verdict = check_work(root, Plan("y", second, start, (), branch=self.BRANCH))

        assert verdict.baseline == second_start

    def test_a_builder_that_committed_nothing_is_caught_without_the_kernel(
        self, repo: Tuple[Path, str, str]
    ) -> None:
        """An earlier card's commit on the branch does not stand in for work."""
        root, _, _ = repo
        self._two_cards(root)
        third_start = self._start(root, 3)
        _git(root, "checkout", "-q", "main")

        verdict = check_work(root, Plan("y", third_start, None, (), branch=self.BRANCH))

        assert (verdict.passed, "no commits" in verdict.reasons[0]) == (False, True)

    def test_another_builders_start_is_not_used(
        self, repo: Tuple[Path, str, str]
    ) -> None:
        """Two builders, one repository: each card is measured on its own branch."""
        root, start, _ = repo
        _git(root, "branch", "-f", self.BRANCH, "main")
        self._start(root, 1)
        mine = self._commit(root, self.BRANCH, "mine.py")
        _git(root, "update-ref", "refs/marcus/start/marcus/other/7", mine)
        done = self._commit(root, self.BRANCH, "more.py")

        verdict = check_work(root, Plan("y", done, None, (), branch=self.BRANCH))

        assert verdict.baseline == start

    @pytest.mark.parametrize("other", ["marcus/aaa", "marcus/zzz"])
    def test_without_a_branch_another_builders_start_is_not_taken_for_it(
        self, repo: Tuple[Path, str, str], other: str
    ) -> None:
        """
        The builder names only its commit (Codex P2 on #12).

        Its second card started afresh after unfinished work, then it took in
        a main on which another builder's card started. Both starts are in
        its history and neither comes before the other; whichever name sorts
        first must not decide. It wrote nothing, so its card must fail.
        """
        root, _, _ = repo
        self._two_cards(root)
        own_start = self._start(root, 3)
        self._commit(root, "main", "landed.py")
        _git(root, "commit", "-q", "--amend", "-m", "Land task z (checked by v)")
        landed = _git(root, "rev-parse", "main")
        _git(root, "update-ref", f"refs/marcus/start/{other}/1", landed)
        _git(root, "checkout", "-q", self.BRANCH)
        _git(root, "merge", "-q", "--no-edit", "main")
        idle = _git(root, "rev-parse", "HEAD")

        verdict = check_work(root, Plan("y", idle, None, ()))

        assert (verdict.passed, verdict.baseline) == (False, own_start)

    def test_with_no_start_it_is_where_the_work_left_main(
        self, repo: Tuple[Path, str, str]
    ) -> None:
        """No launcher and no kernel record: the last commit shared with main."""
        root, start, head = repo

        assert check_work(root, Plan("y", head, None, (CHECK,))).baseline == start

    def test_work_on_main_itself_has_no_known_start(
        self, repo: Tuple[Path, str, str]
    ) -> None:
        """All of it is shared with main, so nothing can be said about it."""
        root, _, _ = repo
        direct = self._commit(root, "main", "direct.py")

        verdict = check_work(root, Plan("y", direct, None, (), branch="main"))

        assert (verdict.passed, verdict.baseline) == (True, None)


class TestAHashWithAWrongEnd:
    """A builder copied the start of its commit's hash and made up the rest (#19)."""

    BRANCH = "marcus/builder"

    @staticmethod
    def _wrong_end(commit: str) -> str:
        """Keep the seven characters git shows, and change all the others."""
        return commit[:7] + "".join("0" if c != "0" else "1" for c in commit[7:])

    def test_the_builders_own_commit_is_checked(
        self, repo: Tuple[Path, str, str]
    ) -> None:
        """The one commit on its branch that starts the same way is the work."""
        root, baseline, head = repo
        reported = self._wrong_end(head)

        verdict = check_work(
            root, Plan("y", reported, baseline, (CHECK,), branch=self.BRANCH)
        )

        assert (verdict.passed, verdict.commit, verdict.reported) == (
            True,
            head,
            reported,
        )

    def test_another_branchs_commit_is_not_taken_for_it(
        self, repo: Tuple[Path, str, str]
    ) -> None:
        """The commit is another builder's: sent back, with this branch's last."""
        root, baseline, head = repo
        _git(root, "branch", "marcus/other", baseline)

        verdict = check_work(
            root,
            Plan("y", self._wrong_end(head), baseline, (CHECK,), branch="marcus/other"),
        )

        assert (verdict.passed, baseline in verdict.reasons[0]) == (False, True)

    def test_an_earlier_cards_commit_is_not_taken_for_it(
        self, repo: Tuple[Path, str, str]
    ) -> None:
        """A branch holds every card of a session: only this card's commits count."""
        root, _, first = repo
        _git(root, "update-ref", f"refs/marcus/start/{self.BRANCH}/2", first)
        _git(root, "checkout", "-q", self.BRANCH)
        _git(root, "commit", "-q", "--allow-empty", "-m", "second")

        verdict = check_work(
            root, Plan("y", self._wrong_end(first), None, (CHECK,), branch=self.BRANCH)
        )

        assert (verdict.passed, verdict.checks) == (False, ())

    def test_the_reason_says_where_the_work_is(
        self, repo: Tuple[Path, str, str]
    ) -> None:
        """Nothing starts that way: the next builder is told the branch and its last."""
        root, baseline, head = repo

        reason = check_work(
            root, Plan("y", "f" * 40, baseline, (CHECK,), branch=self.BRANCH)
        ).reasons[0]

        assert (self.BRANCH in reason, head in reason) == (True, True)

    @pytest.mark.parametrize("reported", ["abc", "HEAD~99", "--all", "zzzzzzzzzz"])
    def test_only_a_hash_is_compared(
        self, repo: Tuple[Path, str, str], reported: str
    ) -> None:
        """Fewer than seven characters, or no hash at all, is never matched."""
        root, baseline, _ = repo

        verdict = check_work(
            root, Plan("y", reported, baseline, (CHECK,), branch=self.BRANCH)
        )

        assert (verdict.passed, verdict.checks) == (False, ())
