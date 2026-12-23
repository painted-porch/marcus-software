"""
Integration tests: the verifier lands checked work on ``main`` (marcus#968).

Real git, no kernel. Each test builds a repository the way a run leaves it:
``main`` checked out in the project folder, builders' commits on their own
branches in their own worktrees. Kernels before contract 2.13.0 landed work too
(marcus#969), so several tests put such a landing on ``main`` first.
"""

import subprocess  # nosec B404 - the test's own git fixture
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import pytest

from marcus_software.landing import GitLanding

pytestmark = pytest.mark.integration


class Project:
    """A project repository with ``main`` checked out, and builders beside it."""

    def __init__(self, root: Path) -> None:
        self.root = root
        self.repo = root / "project"
        self.repo.mkdir()
        self.git(self.repo, "init", "-q", "-b", "main")
        self.write(self.repo, {"README.md": "start\n"})
        self.start = self.commit(self.repo, "start")

    def git(self, where: Path, *args: str) -> str:
        """Run git with an identity of the test's own."""
        return subprocess.run(  # nosec B603 B607
            ["git", "-C", str(where), "-c", "user.name=t", "-c", "user.email=t@x"]
            + list(args),
            capture_output=True,
            text=True,
            check=True,
        ).stdout.strip()

    def write(self, where: Path, files: Dict[str, Optional[str]]) -> None:
        """Write each file, or delete it when its text is None."""
        for name, text in files.items():
            path = where / name
            if text is None:
                path.unlink()
                continue
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_text(text)

    def commit(self, where: Path, message: str) -> str:
        """Commit everything and return the commit."""
        self.git(where, "add", "-A")
        self.git(where, "commit", "-q", "--allow-empty", "-m", message)
        return self.git(where, "rev-parse", "HEAD")

    def builder(self, name: str) -> Path:
        """A builder's worktree on ``marcus/<name>``, cut from ``main``."""
        where = self.root / name
        self.git(self.repo, "worktree", "add", "-q", str(where), "-b", f"marcus/{name}")
        return where

    def work(self, where: Path, files: Dict[str, Optional[str]]) -> str:
        """Commit a builder's files and return the commit."""
        self.write(where, files)
        return self.commit(where, "work")

    def kernel_lands(
        self, card: str, baseline: str, tip: str, files: Dict[str, Optional[str]]
    ) -> None:
        """Put a card on ``main`` as the kernel does: one commit, its own message."""
        self.write(self.repo, files)
        self.git(self.repo, "add", "-A")
        self.git(
            self.repo,
            "commit",
            "-q",
            "-m",
            f"Land task {card} from marcus/a (agent a)",
            "-m",
            f"Range {baseline[:8]}..{tip[:8]} on marcus/a, 1 file(s), 1 commit(s):",
        )

    @property
    def main(self) -> str:
        """The commit ``main`` is at."""
        return self.git(self.repo, "rev-parse", "main")

    def on_main(self, name: str) -> Optional[str]:
        """A file's text on ``main``, or None when it is not there."""
        if name not in self.git(self.repo, "ls-tree", "-r", "--name-only", "main"):
            return None
        return self.git(self.repo, "show", f"main:{name}")

    @property
    def clean(self) -> bool:
        """Whether the project folder matches ``main`` exactly."""
        return self.git(self.repo, "status", "--porcelain") == ""


@pytest.fixture
def project(tmp_path: Path) -> Project:
    """A new project repository."""
    return Project(tmp_path)


def _landing(project: Project) -> GitLanding:
    return GitLanding(project.repo, "verifier-p", sleep=lambda seconds: None)


class TestLanding:
    """A pass puts the checked work on ``main``, and only that work."""

    def test_a_pass_puts_the_cards_files_on_main(self, project: Project) -> None:
        """The files arrive on main and in the project folder, in one commit."""
        a = project.builder("a")
        commit = project.work(a, {"parser.py": "one\n"})

        landed = _landing(project).land("x", project.start, commit)

        assert (
            landed.status,
            landed.main == project.main,
            project.on_main("parser.py"),
            (project.repo / "parser.py").read_text(),
            project.clean,
        ) == ("landed", True, "one", "one\n", True)

    def test_a_second_landing_changes_nothing(self, project: Project) -> None:
        """The issue's own rule: the same range twice moves main once."""
        a = project.builder("a")
        commit = project.work(a, {"parser.py": "one\n"})
        landing = _landing(project)
        landing.land("x", project.start, commit)
        before = project.main

        again = landing.land("x", project.start, commit)

        assert (again.status, project.main) == ("already_landed", before)

    def test_only_the_checked_commit_lands_not_the_branch_tip(
        self, project: Project
    ) -> None:
        """The builder has moved on to its next card; that work is not checked."""
        a = project.builder("a")
        checked = project.work(a, {"parser.py": "one\n"})
        project.work(a, {"next_card.py": "unchecked\n", "parser.py": "two\n"})

        _landing(project).land("x", project.start, checked)

        assert (project.on_main("parser.py"), project.on_main("next_card.py")) == (
            "one",
            None,
        )

    def test_earlier_unlanded_work_on_the_branch_stays_out(
        self, project: Project
    ) -> None:
        """A refused card's commits sit before the baseline (marcus#730)."""
        a = project.builder("a")
        baseline = project.work(a, {"refused.py": "bad\n"})
        commit = project.work(a, {"good.py": "good\n"})

        _landing(project).land("y", baseline, commit)

        assert (project.on_main("good.py"), project.on_main("refused.py")) == (
            "good",
            None,
        )

    def test_a_rename_and_a_deletion_land(self, project: Project) -> None:
        """Both ends of a rename: the new name arrives, the old one goes."""
        project.write(project.repo, {"old.py": "same\n", "gone.py": "x\n"})
        project.commit(project.repo, "two files")
        a = project.builder("a")
        baseline = project.main
        commit = project.work(a, {"old.py": None, "gone.py": None, "new.py": "same\n"})

        _landing(project).land("x", baseline, commit)

        assert [project.on_main(n) for n in ("old.py", "gone.py", "new.py")] == [
            None,
            None,
            "same",
        ]

    def test_names_git_reads_as_patterns_and_binary_files_land(
        self, project: Project
    ) -> None:
        """``[id].tsx`` is one file, not a pattern; bytes arrive unchanged."""
        a = project.builder("a")
        project.work(project.repo, {"other.txt": "main moved\n"})
        (a / "app").mkdir()
        (a / "app" / "[id].tsx").write_text("page\n")
        (a / "logo.bin").write_bytes(bytes(range(256)))
        commit = project.commit(a, "page and logo")

        landed = _landing(project).land("x", project.start, commit)

        assert (
            landed.status,
            (project.repo / "app" / "[id].tsx").read_text(),
            (project.repo / "logo.bin").read_bytes() == bytes(range(256)),
        ) == ("landed", "page\n", True)

    def test_a_name_that_is_also_a_pattern_brings_no_other_file(
        self, project: Project
    ) -> None:
        """As a pattern ``[id].tsx`` matches ``d.tsx``, which was refused."""
        a = project.builder("a")
        baseline = project.work(a, {"app/d.tsx": "refused\n"})
        project.work(project.repo, {"other.txt": "main moved\n"})
        project.git(a, "merge", "-q", "main", "-m", "take main")
        commit = project.work(a, {"app/[id].tsx": "page\n"})
        project.work(project.repo, {"other.txt": "main moved again\n"})

        _landing(project).land("x", baseline, commit)

        listed = project.git(project.repo, "ls-tree", "-r", "--name-only", "main")
        assert ("app/[id].tsx" in listed, "app/d.tsx" in listed) == (True, False)


class TestConcurrentWork:
    """``main`` moved while the card was being built."""

    def test_another_sessions_edit_to_the_same_file_survives(
        self, project: Project
    ) -> None:
        """Two sessions change different ends of one file; main has both."""
        lines = [f"line {n}\n" for n in range(20)]
        project.write(project.repo, {"shared.py": "".join(lines)})
        base = project.commit(project.repo, "shared")
        a = project.builder("a")
        commit = project.work(a, {"shared.py": "".join(["A\n"] + lines[1:])})
        project.work(project.repo, {"shared.py": "".join(lines[:-1] + ["B\n"])})

        landed = _landing(project).land("x", base, commit)

        text = project.on_main("shared.py") or ""
        assert (landed.status, text.startswith("A\n"), text.endswith("B")) == (
            "landed",
            True,
            True,
        )

    def test_a_conflict_changes_nothing_and_names_the_file(
        self, project: Project
    ) -> None:
        """Both sessions changed the same line: main stays as it was."""
        project.write(project.repo, {"shared.py": "start\n"})
        base = project.commit(project.repo, "shared")
        a = project.builder("a")
        commit = project.work(a, {"shared.py": "mine\n"})
        project.work(project.repo, {"shared.py": "theirs\n"})
        before = project.main

        landed = _landing(project).land("x", base, commit)

        assert (
            landed.status,
            "shared.py" in landed.detail,
            project.main,
            project.clean,
        ) == ("conflict", True, before, True)

    def test_a_deleted_file_another_session_changed_is_a_conflict(
        self, project: Project
    ) -> None:
        """Deleting it would lose their edit, so a person or agent decides."""
        project.write(project.repo, {"shared.py": "start\n"})
        base = project.commit(project.repo, "shared")
        a = project.builder("a")
        commit = project.work(a, {"shared.py": None})
        project.work(project.repo, {"shared.py": "theirs\n"})

        landed = _landing(project).land("x", base, commit)

        assert (landed.status, project.on_main("shared.py")) == ("conflict", "theirs")


class TestFilesAnEarlierCardAdded:
    """One builder's second card, on files its first card added.

    The first card's file reached ``main`` as a landing commit, not as the
    builder's own, so what git finds in common can be from before the file
    existed.
    """

    def _second_card(self, project: Project) -> Tuple[Path, str, str]:
        """The builder takes main mid-card, then renames its first card's file.

        The first card lands only after that, so what main and the branch last
        shared has no such file.
        """
        a = project.builder("a")
        first = project.work(a, {"old.py": "same\n"})
        project.work(project.repo, {"other.txt": "main moved\n"})
        project.git(a, "merge", "-q", "main", "-m", "take main")
        commit = project.work(a, {"old.py": None, "new.py": "same\n"})
        project.kernel_lands("first", project.start, first, {"old.py": "same\n"})
        return a, first, commit

    def test_a_change_to_it_is_not_a_conflict(self, project: Project) -> None:
        """Nobody else touched the file, so there is nothing to settle (Codex P2)."""
        a = project.builder("a")
        first = project.work(a, {"model.py": "v1\n"})
        project.kernel_lands("first", project.start, first, {"model.py": "v1\n"})
        second = project.work(a, {"model.py": "v2\n"})

        landed = _landing(project).land("second", first, second)

        assert (landed.status, project.on_main("model.py")) == ("landed", "v2")

    def test_a_change_another_session_also_made_is_still_a_conflict(
        self, project: Project
    ) -> None:
        """The same line, changed twice since the claim started."""
        a = project.builder("a")
        first = project.work(a, {"model.py": "v1\n"})
        project.kernel_lands("first", project.start, first, {"model.py": "v1\n"})
        second = project.work(a, {"model.py": "v2\n"})
        project.work(project.repo, {"model.py": "theirs\n"})

        landed = _landing(project).land("second", first, second)

        assert (landed.status, project.on_main("model.py")) == ("conflict", "theirs")

    def test_main_taken_mid_card_is_not_merged_twice(self, project: Project) -> None:
        """The builder built on main's new line; main then moved elsewhere."""
        project.write(project.repo, {"shared.py": "one\ntwo\nthree\n"})
        baseline = project.commit(project.repo, "shared")
        a = project.builder("a")
        project.work(project.repo, {"shared.py": "ONE\ntwo\nthree\n"})
        project.git(a, "merge", "-q", "main", "-m", "take main")
        commit = project.work(a, {"shared.py": "ONE\nTWO\nthree\n"})
        project.work(project.repo, {"other.txt": "main moved\n"})

        landed = _landing(project).land("x", baseline, commit)

        assert (landed.status, project.on_main("shared.py")) == (
            "landed",
            "ONE\nTWO\nthree",
        )

    def test_a_rename_of_it_removes_the_old_name(self, project: Project) -> None:
        """Main must not keep both."""
        _, baseline, commit = self._second_card(project)

        _landing(project).land("second", baseline, commit)

        assert (project.on_main("old.py"), project.on_main("new.py")) == (None, "same")

    def test_an_edit_made_to_it_since_is_not_deleted(self, project: Project) -> None:
        """Another session changed the file the card removes: a conflict."""
        _, baseline, commit = self._second_card(project)
        project.work(project.repo, {"old.py": "improved\n"})

        landed = _landing(project).land("second", baseline, commit)

        assert (
            landed.status,
            "old.py" in landed.detail,
            project.on_main("old.py"),
        ) == (
            "conflict",
            True,
            "improved",
        )


class TestWorkTheKernelAlreadyLanded:
    """The kernel merges on a builder's close until marcus#969."""

    def test_work_the_kernel_landed_is_left_alone(self, project: Project) -> None:
        """Same content on main: nothing to do."""
        a = project.builder("a")
        commit = project.work(a, {"parser.py": "one\n"})
        project.kernel_lands("x", project.start, commit, {"parser.py": "one\n"})
        before = project.main

        landed = _landing(project).land("x", project.start, commit)

        assert (landed.status, project.main) == ("already_landed", before)

    def test_work_the_kernel_landed_and_another_card_then_changed_is_left_alone(
        self, project: Project
    ) -> None:
        """The later edit is newer; landing again would conflict with it."""
        a = project.builder("a")
        commit = project.work(a, {"parser.py": "one\n"})
        project.kernel_lands("x", project.start, commit, {"parser.py": "one\n"})
        project.work(project.repo, {"parser.py": "one, improved\n"})
        before = project.main

        landed = _landing(project).land("x", project.start, commit)

        assert (landed.status, project.main) == ("already_landed", before)

    def test_a_redone_card_lands_although_its_first_attempt_did(
        self, project: Project
    ) -> None:
        """A landing record counts only for the commit it holds."""
        a = project.builder("a")
        first = project.work(a, {"parser.py": "broken\n"})
        project.kernel_lands("x", project.start, first, {"parser.py": "broken\n"})
        project.git(a, "merge", "-q", "main", "-m", "take main")
        baseline = project.git(a, "rev-parse", "HEAD")
        second = project.work(a, {"parser.py": "fixed\n"})

        landed = _landing(project).land("x", baseline, second)

        assert (landed.status, project.on_main("parser.py")) == ("landed", "fixed")

    def test_a_builder_that_worked_on_main_itself_is_already_landed(
        self, project: Project
    ) -> None:
        """Its commit is on main."""
        commit = project.work(project.repo, {"parser.py": "one\n"})

        landed = _landing(project).land("x", project.start, commit)

        assert landed.status == "already_landed"


class TestRejectedAttempts:
    """With no kernel merge, a fix must bring the rejected attempt's files along."""

    def test_a_fix_lands_with_the_files_only_the_first_attempt_wrote(
        self, project: Project
    ) -> None:
        """Attempt 1 wrote two files, attempt 2 fixed one; main needs both."""
        a = project.builder("a")
        first = project.work(a, {"model.py": "model\n", "view.py": "broken\n"})
        landing = _landing(project)
        landing.remember_rejected("x", project.start, first)
        second = project.work(a, {"view.py": "fixed\n"})

        _landing(project).land("x", first, second)  # a new process: read from git

        assert (project.on_main("model.py"), project.on_main("view.py")) == (
            "model",
            "fixed",
        )

    def test_a_rejected_attempt_the_kernel_landed_is_not_counted_again(
        self, project: Project
    ) -> None:
        """Its files are on main, so only the fix is left to land (Codex P2)."""
        a = project.builder("a")
        first = project.work(a, {"model.py": "broken\n"})
        project.kernel_lands("x", project.start, first, {"model.py": "broken\n"})
        landing = _landing(project)
        landing.remember_rejected("x", project.start, first)
        second = project.work(a, {"model.py": "fixed\n"})

        landed = landing.land("x", first, second)

        assert (landed.status, project.on_main("model.py")) == ("landed", "fixed")

    def test_another_card_worked_between_the_attempts_stays_out(
        self, project: Project
    ) -> None:
        """The two attempts land, not everything between them."""
        a = project.builder("a")
        first = project.work(a, {"model.py": "model\n", "view.py": "broken\n"})
        landing = _landing(project)
        landing.remember_rejected("x", project.start, first)
        between = project.work(a, {"other_card.py": "unchecked\n"})
        second = project.work(a, {"view.py": "fixed\n"})

        landing.land("x", between, second)

        assert (project.on_main("model.py"), project.on_main("other_card.py")) == (
            "model",
            None,
        )

    def test_an_attempt_by_another_builder_is_not_mixed_in(
        self, project: Project
    ) -> None:
        """The redo does not contain the rejected commit, so none of it lands."""
        a, b = project.builder("a"), project.builder("b")
        first = project.work(a, {"abandoned.py": "x\n"})
        landing = _landing(project)
        landing.remember_rejected("x", project.start, first)
        second = project.work(b, {"view.py": "fixed\n"})

        landing.land("x", project.start, second)

        assert (project.on_main("view.py"), project.on_main("abandoned.py")) == (
            "fixed",
            None,
        )

    def test_another_builders_rejected_attempt_cannot_delete_a_file(
        self, project: Project
    ) -> None:
        """It touched a file this builder never had; main keeps the file."""
        a, b = project.builder("a"), project.builder("b")
        earlier = project.work(a, {"kept.py": "v1\n"})
        project.kernel_lands("earlier", project.start, earlier, {"kept.py": "v1\n"})
        rejected = project.work(a, {"kept.py": "broken\n"})
        landing = _landing(project)
        landing.remember_rejected("x", earlier, rejected)
        redone = project.work(b, {"view.py": "fixed\n"})

        landing.land("x", project.start, redone)

        assert (project.on_main("kept.py"), project.on_main("view.py")) == (
            "v1",
            "fixed",
        )


class TestASessionThatStartedAfreshFromMain:
    """The launcher starts each card on main's files (marcus#969).

    It adds a commit whose parents are the branch's tip and ``main`` and whose
    files are ``main``'s, so a rejected attempt is in the history of the same
    builder's next one but not in its files.
    """

    def _rejected_then_fresh(self, project: Project) -> Tuple[Path, GitLanding, str]:
        """A builder's rejected attempt, then a fresh start; returns its baseline."""
        a = project.builder("a")
        first = project.work(a, {"README.md": "broken\n", "extra.py": "attempt\n"})
        landing = _landing(project)
        landing.remember_rejected("x", project.start, first)
        self._fresh(project, a)
        return a, landing, project.git(a, "rev-parse", "HEAD")

    def _fresh(self, project: Project, where: Path) -> None:
        tip = project.git(
            where, "commit-tree", "main^{tree}", "-p", "HEAD", "-p", "main", "-m", "m"
        )
        project.git(where, "reset", "-q", "--hard", tip)

    def test_only_the_fix_lands_when_the_attempt_was_not_brought_back(
        self, project: Project
    ) -> None:
        """The attempt's other files are not the builder's work any more."""
        a, landing, baseline = self._rejected_then_fresh(project)
        fix = project.work(a, {"app.py": "fixed\n"})

        result = landing.land("x", baseline, fix)

        assert (
            result.status,
            project.on_main("app.py"),
            project.on_main("extra.py"),
            project.on_main("README.md"),
        ) == ("landed", "fixed", None, "start")

    def test_the_attempt_lands_with_the_fix_when_it_was_brought_back(
        self, project: Project
    ) -> None:
        """A builder that cherry-picks its attempt and repairs it lands both."""
        a, landing, baseline = self._rejected_then_fresh(project)
        project.git(a, "cherry-pick", "marcus/a^1")
        fix = project.work(a, {"README.md": "fixed\n"})

        result = landing.land("x", baseline, fix)

        assert (
            result.status,
            project.on_main("extra.py"),
            project.on_main("README.md"),
        ) == ("landed", "attempt", "fixed")

    def test_another_sessions_files_of_the_same_names_are_left_alone(
        self, project: Project
    ) -> None:
        """main moves after the fresh start; the old attempt decides nothing there."""
        a, landing, baseline = self._rejected_then_fresh(project)
        project.work(
            project.repo, {"extra.py": "another's\n", "README.md": "another's\n"}
        )
        fix = project.work(a, {"app.py": "fixed\n"})

        result = landing.land("x", baseline, fix)

        assert (
            result.status,
            project.on_main("app.py"),
            project.on_main("extra.py"),
            project.on_main("README.md"),
        ) == ("landed", "fixed", "another's", "another's")


class TestTheProjectFolder:
    """The folder ``main`` is checked out in is other programs' too."""

    def test_files_in_the_way_are_set_aside_not_lost(self, project: Project) -> None:
        """An install left an untracked file and an edit where the card's files go."""
        project.write(project.repo, {"lock.json": "v1\n"})
        base = project.commit(project.repo, "lock")
        a = project.builder("a")
        commit = project.work(a, {"lock.json": "v2\n", "report.txt": "built\n"})
        project.write(project.repo, {"lock.json": "local\n", "report.txt": "stray\n"})

        landed = _landing(project).land("x", base, commit)

        kept = {p.name: p.read_text() for p in _files(landed.set_aside)}
        assert (
            landed.status,
            project.on_main("lock.json"),
            project.clean,
            kept,
        ) == ("landed", "v2", True, {"lock.json": "local\n", "report.txt": "stray\n"})

    def test_a_staged_version_is_kept_beside_the_edited_one(
        self, project: Project
    ) -> None:
        """One file, two uncommitted versions: neither is lost (Codex P1)."""
        project.write(project.repo, {"model.py": "v1\n"})
        base = project.commit(project.repo, "model")
        commit = project.work(project.builder("a"), {"model.py": "v2\n"})
        project.write(project.repo, {"model.py": "staged\n"})
        project.git(project.repo, "add", "model.py")
        project.write(project.repo, {"model.py": "edited\n"})

        landed = _landing(project).land("x", base, commit)

        assert (
            landed.status,
            sorted(p.read_text() for p in _files(landed.set_aside)),
            project.clean,
        ) == ("landed", ["edited\n", "staged\n"], True)

    def test_unrelated_uncommitted_files_are_untouched(self, project: Project) -> None:
        """Only the card's own paths matter."""
        a = project.builder("a")
        commit = project.work(a, {"parser.py": "one\n"})
        project.write(project.repo, {"README.md": "edited\n", "notes.txt": "mine\n"})

        landed = _landing(project).land("x", project.start, commit)

        assert (
            landed.status,
            (project.repo / "README.md").read_text(),
            (project.repo / "notes.txt").read_text(),
            landed.set_aside,
        ) == ("landed", "edited\n", "mine\n", None)

    def test_main_moving_under_the_landing_is_retried(self, project: Project) -> None:
        """Another landing gets in first: this one is rebuilt on top of it."""
        a = project.builder("a")
        commit = project.work(a, {"parser.py": "one\n"})
        landing = _landing(project)
        advance, moves = landing._advance, iter([True])

        def moved_first(old: str, new: str) -> Optional[str]:
            if next(moves, False):
                project.work(project.repo, {"other.py": "theirs\n"})
            return advance(old, new)

        landing._advance = moved_first  # type: ignore[method-assign]
        landed = landing.land("x", project.start, commit)

        assert (
            landed.status,
            project.on_main("parser.py"),
            project.on_main("other.py"),
        ) == ("landed", "one", "theirs")

    def test_main_checked_out_nowhere_still_moves(self, project: Project) -> None:
        """No folder to update: the branch alone goes forward."""
        a = project.builder("a")
        commit = project.work(a, {"parser.py": "one\n"})
        project.git(project.repo, "checkout", "-q", "-b", "elsewhere")

        landed = _landing(project).land("x", project.start, commit)

        assert (landed.status, project.on_main("parser.py")) == ("landed", "one")

    def test_no_main_branch_is_a_failure_that_says_so(self, project: Project) -> None:
        """Nothing is guessed about where work should go."""
        a = project.builder("a")
        commit = project.work(a, {"parser.py": "one\n"})
        project.git(project.repo, "branch", "-m", "main", "trunk")

        landed = _landing(project).land("x", project.start, commit)

        assert (landed.status, "main" in landed.detail) == ("failed", True)


def _files(folder: Optional[str]) -> List[Path]:
    return [p for p in Path(folder).rglob("*") if p.is_file()] if folder else []
