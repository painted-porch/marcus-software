"""
The verifier: claims check cards, lands good work and sends the rest back.

Verification is a card (painted-porch/marcus, decided 2026-11-13). A builder
closes an ``implement`` card on its own evidence; a ``verify`` card that
depends on it is offered to a different agent, never the builder nor the
builder's vendor (ADR-0013 K12). This module is that agent, for software.

What it checks comes from the verify card's ``inputs``:

- ``verification_commands``: the commands to run, written on the verify card
  when the board was set up. They are part of the task contract, never the
  builder's choice: a builder that chose its own checker's tests could game
  them (the Multi-Agency Proclamation, v2, after painted-porch/marcus#636).
  The kernel's handoff never overwrites a key the verify card already holds,
  so the builder's evidence cannot replace them.
- ``commit`` (or, failing that, ``branch``): the builder's work, from the
  implement card's evidence, which the kernel's handoff copies in.
- ``baseline_commit.<implement card id>``: the commit the builder's claim
  started from, which the kernel writes in from contract 2.8.0
  (painted-porch/marcus#962). Older kernels send none and the work is still
  checked, without the range test.

The commands run at the builder's commit in a fresh detached worktree, so the
builders' own checkouts are never touched. When every command exits 0 the
verifier puts the work on ``main`` (``marcus_software.landing``, marcus#968)
and then closes the card with ``{"verdict": "passed", "checks": [...], ...}``.
When a command fails, or the work conflicts with ``main``, it lands nothing
and sends the builder's card back while it still holds its own (marcus#965).

With ``--review`` it also reviews an ``implement`` card's code, once the commands
have passed (``marcus_software.review``, marcus#975): the card's own tests
decide, and where it has none, a model does. What the card asks for is written
on the verify card at setup, as ``checked_card``, from kernel contract 2.19.0.
That is the only use of a model here, and it is off by default, because it uses
somebody's Claude subscription.
"""

from __future__ import annotations

import argparse
import json
import logging
import re
import shutil
import subprocess  # nosec B404 - the verifier runs git and the card's commands
import sys
import tempfile
import time
from dataclasses import dataclass, replace
from functools import partial
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Protocol, Sequence, Tuple

from marcus_software.commands import (
    CannotCheck,
    CheckResult,
    Runner,
    missing_program,
    run_command,
)
from marcus_software.landing import (
    LANDING_SUBJECT,
    MAIN,
    GitLanding,
    Lander,
    Landing,
)
from marcus_software.product import Start, Starter, start_product, starts_in
from marcus_software.review import CodeReview, Review, Reviewing
from marcus_software.validation.claude_code import REVIEW_MODEL, ClaudeCode

logger = logging.getLogger(__name__)

#: The check that follows a builder's implement card.
VERIFY_TYPE = "verify"
#: The product check that follows an integration card (marcus#967); its close
#: reports its runs as ``probes``, the field that type requires.
VERIFY_PRODUCT_TYPE = "verify-product"
#: Every check this agent takes, with the input in which setup names the card
#: it checks. Documentation and design cards have one too, because a check is
#: what puts a card's work on ``main`` once the kernel stops (marcus#969).
CHECKED_CARD_KEYS: Dict[str, str] = {
    VERIFY_TYPE: "implement_card",
    VERIFY_PRODUCT_TYPE: "integration_card",
    "verify-documentation": "documentation_card",
    "verify-design": "design_card",
}
#: Every card type this agent checks.
CHECK_TYPES: Tuple[str, ...] = tuple(CHECKED_CARD_KEYS)
#: The role and skills it registers with (contract 2.7.0 offers by role).
ROLE = "verifier"
SKILLS: Tuple[str, ...] = ("verify",)
#: The verify card's input that lists the commands to run.
COMMANDS_KEY = "verification_commands"
#: The verify card's input that says what the card it checks asks for: its
#: name, description, labels and criteria (marcus#975).
ASKED_FOR_KEY = "checked_card"
#: The prefix of the kernel's baseline keys (contract 2.8.0).
BASELINE_PREFIX = "baseline_commit."
#: Seconds one command may run.
COMMAND_TIMEOUT = 900.0
#: Seconds between two tries of a check that waits for a person, when the board
#: does not say.
PARKED_SECONDS = 300.0
#: What the board answers when the card is no longer this agent's to park.
LOST_CLAIM = ("not_task_holder", "task_not_held", "task_not_found")
#: The defect kind a failed check reports with the redo.
DEFECT_TYPE = "implementation_gap"
#: Where the launcher names the commit each card starts from (marcus#971), as
#: ``<branch>/<chore>`` under this.
START_REFS = "refs/marcus/start"

#: How much of a commit's hash git shows in its short form. A model that saw
#: only this has been known to make up the rest (#19).
SHORT_HASH = 7
#: Where the launcher keeps files a session left uncommitted when its card
#: ended (marcus#970): one commit per card, on the commit the session was at.
LEFTOVER_REFS = "refs/marcus/leftover"
#: Why a card whose builder committed nothing fails. The kernel closes such a
#: card like any other from contract 2.14.0, so this is where it is caught.
NO_WORK = (
    "no commits of the builder's own since the card started, so there is no "
    "work to check. If the builder left its files uncommitted, the launcher kept "
    f"them: `git for-each-ref --sort=-creatordate {LEFTOVER_REFS}` lists them, and "
    "`git cherry-pick` brings one back"
)
#: The kernel's refusal of a redo past its bound (three redos per card).
REDO_LIMIT = "max_redo_count_exceeded"


class PlanError(ValueError):
    """
    The verify card does not say enough to check anything; the message says why.

    Parameters
    ----------
    message : str
        Why.
    fault : str
        ``builder`` when the builder's evidence is missing or malformed, so
        sending the work back can fix it; ``setup`` when the card itself was
        set up without what it needs, which no redo can fix.
    """

    def __init__(self, message: str, fault: str = "setup") -> None:
        super().__init__(message)
        self.fault = fault


@dataclass(frozen=True)
class Plan:
    """
    What one verify card asks for.

    Parameters
    ----------
    card_id : str
        The verify card.
    commit : str
        The builder's commit, or its branch when it named no commit.
    baseline : Optional[str]
        The commit the builder's claim started from, when the kernel sent
        one. It is used only when the launcher recorded no start (marcus#971).
    commands : Tuple[str, ...]
        The verification commands, in order.
    branch : str
        The branch the builder named, on which its card's start is recorded;
        empty when it named none.
    checked : str
        The card this one checks; empty when it names none.
    asked_for : Optional[Dict[str, Any]]
        What that card asks for, when setup wrote it here: its work can then
        be reviewed (marcus#975).
    starts : Tuple[Start, ...]
        How the builder says its product is started; only on the check of an
        integration card (marcus#980).
    """

    card_id: str
    commit: str
    baseline: Optional[str]
    commands: Tuple[str, ...]
    branch: str = ""
    checked: str = ""
    asked_for: Optional[Dict[str, Any]] = None
    starts: Tuple[Start, ...] = ()


@dataclass(frozen=True)
class Verdict:
    """
    The outcome of checking one card's work.

    Parameters
    ----------
    passed : bool
        Every command exited 0 and the commit was the builder's own work.
    commit : str
        The commit checked, resolved to its full id when it could be.
    baseline : Optional[str]
        The baseline it was checked against, when there was one.
    checks : Tuple[CheckResult, ...]
        Each command's run; empty when nothing could run.
    reasons : Tuple[str, ...]
        Why it did not pass; empty when it passed.
    review : Optional[Review]
        What the review of the code found; None when there was none.
    reported : str
        What the builder reported, when no such commit exists and the one
        checked was found by the start of its hash (#19); empty otherwise.
    """

    passed: bool
    commit: str
    baseline: Optional[str]
    checks: Tuple[CheckResult, ...]
    reasons: Tuple[str, ...]
    review: Optional[Review] = None
    reported: str = ""

    def to_evidence(self) -> Dict[str, Any]:
        """Return the verdict as the close's evidence."""
        return {
            "verdict": "passed" if self.passed else "rejected",
            "checks": [check.to_evidence() for check in self.checks],
            "commit": self.commit,
            **({"reported": self.reported} if self.reported else {}),
            "baseline": self.baseline,
            "reasons": list(self.reasons),
            **({"review": self.review.to_evidence()} if self.review else {}),
        }


def plan_for(task: Dict[str, Any]) -> Plan:
    """
    Read what a verify card asks to be checked.

    Parameters
    ----------
    task : Dict[str, Any]
        The card as a pull offers it, with its ``inputs``.

    Returns
    -------
    Plan
        The card, the commit, the baseline and the commands.

    Raises
    ------
    PlanError
        When the commands, or the commit to check, are missing or malformed,
        or the card carries more than one baseline and names no card.
    """
    inputs = task.get("inputs") or {}
    commands = inputs.get(COMMANDS_KEY)
    # An empty list is setup saying there is nothing to run: the work is still
    # checked to be real and landed (marcus#969). A missing one is a mistake.
    if not isinstance(commands, list) or not all(
        isinstance(c, str) and c.strip() for c in commands
    ):
        raise PlanError(
            f"the card's inputs carry no {COMMANDS_KEY} list of commands; they are "
            "written on the verify card when the board is set up"
        )
    branch = inputs.get("branch")
    commit = inputs.get("commit") or branch
    if not isinstance(commit, str) or not commit.strip():
        raise PlanError(
            "the card's inputs name no commit or branch to check; the builder's "
            "evidence carries them through the handoff",
            fault="builder",
        )
    baselines = {
        key: value
        for key, value in inputs.items()
        if key.startswith(BASELINE_PREFIX) and isinstance(value, str) and value
    }
    named = named_card_of(task)
    if named is not None:
        # The kernel's handoff is cumulative: on a chain (B after A), B's
        # inputs hold A's baseline and B's close hands them on, so B's check
        # carries both. The card names the card it checks; only that card's
        # baseline counts, and no other card's stands in for it.
        baseline = baselines.get(BASELINE_PREFIX + named)
    elif len(baselines) > 1:
        raise PlanError(
            f"the card carries {len(baselines)} baselines "
            f"({', '.join(sorted(baselines))}) and names no card it checks"
        )
    else:
        baseline = next(iter(baselines.values()), None)
    for name, ref in (("commit", commit.strip()), ("baseline", baseline)):
        if ref is not None and (ref.startswith("-") or any(ch.isspace() for ch in ref)):
            # The builder writes the commit; git would read a leading '-' as
            # an option rather than a revision.
            raise PlanError(
                f"the {name} {ref!r} would be read by git as an option",
                fault="builder" if name == "commit" else "setup",
            )
    try:
        starts = (
            starts_in(inputs) if task.get("task_type") == VERIFY_PRODUCT_TYPE else ()
        )
    except ValueError as error:
        raise PlanError(
            f"the evidence does not say how the product is started: {error}",
            fault="builder",
        ) from error
    # Only an implement card's work is reviewed. The handoff carries this key
    # down to the cards after it as well, so another check can hold one that is
    # not its own; a verify card's was written on it at setup and stays.
    asked_for = (
        inputs.get(ASKED_FOR_KEY) if task.get("task_type") == VERIFY_TYPE else None
    )
    return Plan(
        str(task.get("id", "")),
        commit.strip(),
        baseline,
        tuple(c.strip() for c in commands),
        branch.strip() if isinstance(branch, str) else "",
        implement_card_of(task) or "",
        asked_for if isinstance(asked_for, dict) else None,
        starts,
    )


class Git(Protocol):
    """The git questions ``check_work`` asks."""

    def resolve(self, repo: Path, ref: str) -> Optional[str]:
        """Return the commit id ``ref`` names, or None."""

    def starts_like(self, repo: Path, reported: str, branch: str) -> Optional[str]:
        """Return the card's one commit whose hash starts like ``reported``."""

    def is_ancestor(self, repo: Path, older: str, newer: str) -> bool:
        """Say whether ``older`` is an ancestor of ``newer``."""

    def has_own_work(self, repo: Path, baseline: str, commit: str) -> bool:
        """Say whether the builder committed anything itself since ``baseline``."""

    def recorded_start(self, repo: Path, commit: str, branch: str) -> Optional[str]:
        """Return where the launcher says this work's card started, or None."""

    def left_main_at(self, repo: Path, commit: str) -> Optional[str]:
        """Return the last commit the work shares with ``main``, or None."""

    def add_worktree(self, repo: Path, where: Path, commit: str) -> None:
        """Check ``commit`` out, detached, at ``where``."""

    def remove_worktree(self, repo: Path, where: Path) -> None:
        """Remove the worktree at ``where``."""

    def folder_of(self, repo: Path, branch: str) -> Optional[Path]:
        """Return the folder a branch is checked out in, or None."""


class RealGit:
    """``Git`` by running the ``git`` command."""

    def _git(self, repo: Path, *args: str) -> subprocess.CompletedProcess[str]:
        return subprocess.run(  # nosec B603 B607 - fixed git argv, no shell
            ["git", "-C", str(repo), *args],
            capture_output=True,
            text=True,
            timeout=120,
            check=False,
        )

    def resolve(self, repo: Path, ref: str) -> Optional[str]:
        """Return the commit id ``ref`` names, or None."""
        done = self._git(repo, "rev-parse", "--verify", "--quiet", f"{ref}^{{commit}}")
        out = done.stdout.strip()
        return out if done.returncode == 0 and out else None

    def starts_like(self, repo: Path, reported: str, branch: str) -> Optional[str]:
        """
        Return the card's one commit whose hash starts like ``reported``.

        A builder on a small model saw ``8d53e0e`` and reported a full hash
        whose other 33 characters it had made up, and its good work was sent
        back (#19). Only the commits its own branch has gained since the card
        started are looked at, so no other card's work is taken for this one.

        Parameters
        ----------
        repo : Path
            The project's git repository.
        reported : str
            What the builder reported, which names no commit.
        branch : str
            The branch it named, or an empty string.

        Returns
        -------
        Optional[str]
            None when ``reported`` is no hash, when it named no branch the
            repository has, and when no commit or more than one fits.
        """
        if not re.fullmatch(rf"[0-9a-f]{{{SHORT_HASH},}}", reported.lower()):
            return None
        tip = self.resolve(repo, f"refs/heads/{branch}") if branch else None
        if tip is None:
            return None
        start = self.recorded_start(repo, tip, branch)
        listed = self._git(repo, "rev-list", tip, "--not", MAIN, *filter(None, [start]))
        found = [
            commit
            for commit in listed.stdout.split()
            if commit.startswith(reported.lower()[:SHORT_HASH])
        ]
        return found[0] if len(found) == 1 else None

    def is_ancestor(self, repo: Path, older: str, newer: str) -> bool:
        """Say whether ``older`` is an ancestor of ``newer``."""
        return (
            self._git(repo, "merge-base", "--is-ancestor", older, newer).returncode == 0
        )

    def has_own_work(self, repo: Path, baseline: str, commit: str) -> bool:
        """
        Say whether the builder committed anything itself since ``baseline``.

        Other cards' work reaches a builder as landing commits on ``main``,
        and a merge that brings them in is git's own unless its result is not
        the one git makes alone. Neither is this card's work. Anything else
        is, on whatever branch the builder committed it.

        Parameters
        ----------
        repo : Path
            The project's git repository.
        baseline : str
            Where the claim started.
        commit : str
            The commit the builder reported.

        Returns
        -------
        bool
            True when there is work to check, or git could not say.
        """
        span = (commit, "--not", baseline, "--")
        commits = self._git(repo, "log", "--no-merges", "--format=%H %s", *span)
        if commits.returncode != 0 or any(
            not subject.startswith(LANDING_SUBJECT)
            or not self.is_ancestor(repo, sha, MAIN)
            for sha, _, subject in (
                line.partition(" ") for line in commits.stdout.splitlines()
            )
        ):
            return True
        merges = ("log", "--merges", "--name-only", "--format=")
        settled = self._git(repo, *merges, "--diff-merges=remerge", *span)
        if settled.returncode != 0:
            # Git before 2.35 cannot redo the merge to compare. This names a
            # file both sides changed as well, so it errs towards "work".
            settled = self._git(repo, *merges, "--diff-merges=combined", *span)
        return settled.returncode != 0 or bool(settled.stdout.strip())

    def recorded_start(self, repo: Path, commit: str, branch: str) -> Optional[str]:
        """
        Return where the launcher says this work's card started, or None.

        A session keeps one branch for all its cards and each card starts
        where the script put the branch, so of the branch's starts the work
        descends from, its own is the one that descends from all the others.

        When the builder named no branch with a start, every branch's starts
        are looked at. Another session's start is in this work's history only
        because the builder took ``main`` in, so it is on ``main``. This
        session's own is not, unless its branch held nothing of its own then,
        and in that case nothing of its own is before it. So starts that are
        not on ``main`` come first (Codex P2 on #12).

        Parameters
        ----------
        repo : Path
            The project's git repository.
        commit : str
            The commit the builder reported.
        branch : str
            The branch it named, or an empty string.

        Returns
        -------
        Optional[str]
            The start's commit id; None too when the starts do not lie in one
            line, so that which of them is the card's cannot be told.
        """
        for folder in ([f"{START_REFS}/{branch}/"] if branch else []) + [START_REFS]:
            listed = self._git(
                repo,
                "for-each-ref",
                f"--merged={commit}",
                "--format=%(objectname)",
                folder,
            )
            found = listed.stdout.split() if listed.returncode == 0 else []
            own = [start for start in found if not self.is_ancestor(repo, start, MAIN)]
            starts = own or found
            for start in starts:
                if all(self.is_ancestor(repo, other, start) for other in starts):
                    return start
        return None

    def left_main_at(self, repo: Path, commit: str) -> Optional[str]:
        """
        Return the last commit the work shares with ``main``, or None.

        Parameters
        ----------
        repo : Path
            The project's git repository.
        commit : str
            The commit the builder reported.

        Returns
        -------
        Optional[str]
            None when there is none, and when the work is on ``main`` itself:
            all of it is shared then, so that says nothing about its start.
        """
        done = self._git(repo, "merge-base", MAIN, commit)
        shared = done.stdout.strip()
        return shared if done.returncode == 0 and shared != commit else None

    def add_worktree(self, repo: Path, where: Path, commit: str) -> None:
        """Check ``commit`` out, detached, at ``where``."""
        done = self._git(repo, "worktree", "add", "--detach", str(where), commit)
        if done.returncode != 0:
            raise RuntimeError(f"git worktree add failed: {done.stderr.strip()}")

    def remove_worktree(self, repo: Path, where: Path) -> None:
        """Remove the worktree at ``where``, and its record."""
        self._git(repo, "worktree", "remove", "--force", str(where))
        shutil.rmtree(where, ignore_errors=True)
        self._git(repo, "worktree", "prune")

    def folder_of(self, repo: Path, branch: str) -> Optional[Path]:
        """Return the folder a branch is checked out in, or None."""
        folder: Optional[str] = None
        for line in self._git(
            repo, "worktree", "list", "--porcelain"
        ).stdout.splitlines():
            if line.startswith("worktree "):
                folder = line[len("worktree ") :]
            elif line == f"branch refs/heads/{branch}" and folder is not None:
                return Path(folder)
        return None


def lend_packages(where: Path, builder: Optional[Path]) -> None:
    """
    Let a JavaScript project's tests find the packages its builder installed.

    The checkout is new, so nothing is installed in it unless a command did
    that. The builder's packages are linked, never copied or written to: the
    commands have run by then, and only tests follow.

    Parameters
    ----------
    where : Path
        The checkout.
    builder : Optional[Path]
        The builder's own folder, when it is known.
    """
    packages = where / "node_modules"
    if (
        builder is None
        or packages.exists()
        or not (where / "package.json").exists()
        or not (builder / "node_modules").is_dir()
    ):
        return
    packages.symlink_to((builder / "node_modules").resolve(), target_is_directory=True)


def _named_folder(
    starts: Sequence[Start], repo: Path, builder: Optional[Path]
) -> Optional[str]:
    """
    Say when a start command goes to a folder of the project's by its path.

    It would start what is in that folder and not the commit that is checked.
    Builders do this: one wrote ``cd <its folder> && npm test`` (the 0.4.2 run).

    Parameters
    ----------
    starts : Sequence[Start]
        How the product is started.
    repo : Path
        The project's git repository.
    builder : Optional[Path]
        The builder's own folder, when it is known.

    Returns
    -------
    Optional[str]
        The reason to send the work back, or None.
    """
    for one in starts:
        for folder in (repo, *([builder] if builder is not None else [])):
            if str(folder) in f"{one.command} {one.probe}":
                return (
                    f"{one.command!r} names the folder {folder}. The product is "
                    "started in a clean checkout of your commit, so write the "
                    "command as it is typed at the top of the project"
                )
    return None


def check_work(
    repo: Path,
    plan: Plan,
    *,
    git: Optional[Git] = None,
    run: Runner = run_command,
    timeout: float = COMMAND_TIMEOUT,
    reviewing: Optional[Reviewing] = None,
    start: Starter = start_product,
) -> Verdict:
    """
    Check one card's work: the builder's commit, then every command at it.

    Parameters
    ----------
    repo : Path
        The project's git repository, which holds the builders' commits.
    plan : Plan
        What the card asks for.
    git : Optional[Git]
        How git is asked; the real ``git`` command by default.
    run : Runner
        How a command is run; tests pass a stand-in.
    timeout : float
        Seconds each command may run.
    reviewing : Optional[Reviewing]
        What reviews the code, once every command has passed; none by default.
    start : Starter
        How the product is started; tests pass a stand-in.

    Returns
    -------
    Verdict
        Passed only when the commit holds the builder's own work since its
        card started, every command exited 0, and the review does not send it
        back. Its baseline is that start:
        the launcher's record of it, else the kernel's (on a kernel that
        still sends one), else where the work left ``main``.

    Raises
    ------
    CannotCheck
        When the machine keeps the check from being made: the commit cannot be
        checked out, a program that setup's command names is not installed, or
        another program answers in the product's place.
    """
    git = git if git is not None else RealGit()
    commit = git.resolve(repo, plan.commit)
    if commit is None:
        commit = git.starts_like(repo, plan.commit, plan.branch)
        if commit is None:
            tip = git.resolve(repo, f"refs/heads/{plan.branch}")
            where_it_is = (
                f"; the last commit on {plan.branch}, the branch the builder "
                f"named, is {tip}"
                if tip
                else ""
            )
            return Verdict(
                False,
                plan.commit,
                plan.baseline,
                (),
                (f"the repository has no commit {plan.commit!r}{where_it_is}",),
            )
        logger.warning(
            "the builder reported %s, which does not exist; checking %s, the one "
            "commit on %s that starts the same way",
            plan.commit,
            commit,
            plan.branch,
        )
        verdict = check_work(
            repo,
            replace(plan, commit=commit),
            git=git,
            run=run,
            timeout=timeout,
            reviewing=reviewing,
            start=start,
        )
        return replace(verdict, reported=plan.commit)
    baseline = git.recorded_start(repo, commit, plan.branch)
    if baseline is None and plan.baseline is not None:
        baseline = git.resolve(repo, plan.baseline) or plan.baseline
    if baseline is None:
        baseline = git.left_main_at(repo, commit)
    if baseline is not None:
        if baseline == commit:
            return Verdict(False, commit, baseline, (), (NO_WORK,))
        if not git.is_ancestor(repo, baseline, commit):
            return Verdict(
                False,
                commit,
                baseline,
                (),
                (
                    f"commit {commit} does not descend from the claim's "
                    f"baseline {baseline}",
                ),
            )
        if not git.has_own_work(repo, baseline, commit):
            return Verdict(False, commit, baseline, (), (NO_WORK,))
    where = Path(tempfile.mkdtemp(prefix=f"verify-{plan.card_id or 'card'}-"))
    checks: List[CheckResult] = []
    try:
        try:
            git.add_worktree(repo, where, commit)
        except Exception as error:  # noqa: BLE001 - the commit exists, so not its fault
            raise CannotCheck(
                f"could not check {commit} out: {error}",
                f"Look at the disk and the permissions of {where.parent} and of "
                f"{repo} on the verifier's machine.",
            ) from error
        for command in plan.commands:
            checks.append(run(command, where, timeout))
            missing = missing_program(checks[-1])
            if missing is not None:
                raise CannotCheck(
                    f"the check command {command!r} needs {missing!r}, which is "
                    "not installed on the verifier's machine",
                    f"Install {missing!r} there, or correct the commands of the "
                    "run's verification settings.",
                )
        outside = _named_folder(plan.starts, repo, git.folder_of(repo, plan.branch))
        if plan.starts and outside is None:
            lend_packages(where, git.folder_of(repo, plan.branch))
            checks.extend(start(one, where) for one in plan.starts)
        failed = tuple(c.reason for c in checks if c.exit_code != 0)
        if outside is not None:
            failed += (outside,)
        review: Optional[Review] = None
        if reviewing is not None and plan.asked_for is not None and not failed:
            lend_packages(where, git.folder_of(repo, plan.branch))
            review = reviewing.review(
                where, baseline, plan.checked or plan.card_id, plan.asked_for
            )
            failed = tuple(review.reasons()) if review is not None else ()
    finally:
        git.remove_worktree(repo, where)
    return Verdict(not failed, commit, baseline, tuple(checks), failed, review)


def named_card_of(task: Dict[str, Any]) -> Optional[str]:
    """
    Return the card a check card names, as setup wrote it.

    The key is chosen by the card's type, never by which key is present: the
    kernel's handoff is cumulative, so a verify card's ``implement_card``
    rides down through the integration card to its verify-product card.

    Parameters
    ----------
    task : Dict[str, Any]
        The check card, with its ``task_type`` and ``inputs``.

    Returns
    -------
    Optional[str]
        The input :data:`CHECKED_CARD_KEYS` gives for its type; None when
        setup did not write it.
    """
    key = CHECKED_CARD_KEYS.get(str(task.get("task_type")), "implement_card")
    named = (task.get("inputs") or {}).get(key)
    if isinstance(named, str) and named.strip():
        return named.strip()
    return None


def implement_card_of(task: Dict[str, Any]) -> Optional[str]:
    """
    Return the id of the implement card a verify card checks, when it says.

    Parameters
    ----------
    task : Dict[str, Any]
        The verify card as a pull offers it.

    Returns
    -------
    Optional[str]
        The card its inputs name for its type, written at setup; else the card
        named by its one kernel baseline key; else None. A verifier card's
        context names no other card, so nothing else can say.
    """
    inputs = task.get("inputs") or {}
    named = named_card_of(task)
    if named is not None:
        return named
    from_baselines = [
        key[len(BASELINE_PREFIX) :] for key in inputs if key.startswith(BASELINE_PREFIX)
    ]
    return from_baselines[0] if len(from_baselines) == 1 else None


class Agent(Protocol):
    """The parts of the toolkit's ``BoardAgent`` the verifier uses."""

    agent_id: str
    task: Optional[Dict[str, Any]]
    lease_epoch: Optional[int]

    def board(self, tool: str, args: Dict[str, Any]) -> Dict[str, Any]:
        """Call one tool and return its reply."""

    def decide(self, what: str, why: str) -> Dict[str, Any]:
        """Record a decision against the held card."""

    def pull(
        self, absorb: bool = False, max_asks: Optional[int] = None
    ) -> Dict[str, Any]:
        """Ask for work."""

    def report(self, status: str, message: str, **kwargs: Any) -> Dict[str, Any]:
        """Report on the held card."""


@dataclass(frozen=True)
class Outcome:
    """
    What one pull came to.

    Parameters
    ----------
    status : str
        ``passed``; ``rejected`` (sent back for redo); ``declined`` (could
        not be verified); ``cannot_send_back``; ``cannot_land`` (passed, but
        could not be put on ``main``) and ``cannot_check``, both on a board
        that cannot hold a card for a person; ``claim_lost``;
        ``not_a_verify_card``; ``retry``, ``drained``, ``error`` or
        ``holding``.
    card_id : Optional[str]
        The card it concerned, if any.
    detail : Any
        The verdict, the reason, or the board's reply.
    """

    status: str
    card_id: Optional[str] = None
    detail: Any = None

    def to_json(self) -> Dict[str, Any]:
        """Return the outcome as one JSON-ready record."""
        detail = self.detail
        if isinstance(detail, Verdict):
            detail = detail.to_evidence()
        return {"status": self.status, "card": self.card_id, "detail": detail}


#: The outcomes after which ``run`` stops.
STOPPING = (
    "drained",
    "error",
    "not_a_verify_card",
    "holding",
    "cannot_land",
    "cannot_check",
)


def _said(review: Review) -> str:
    """Return what a review came to, in one sentence for the card's close."""
    if review.result == "not_done":
        return f"Nobody reviewed the code: {review.why}."
    if review.result == "objected":
        return (
            f"The review found {len(review.faults)} faults, which are in the "
            f"evidence; it does not decide, because {review.why}."
        )
    return "The review found no fault."


def _cannot_land(verdict: Verdict, landing: Landing) -> CannotCheck:
    """Say that checked work could not be put on ``main``."""
    return CannotCheck(
        f"the checks passed at {verdict.commit}, but the work could not be put on "
        f"{MAIN}: {landing.detail}",
        "Look at the project's repository on the verifier's machine; the reason "
        "says what git refused.",
    )


class Verifier:
    """
    Pull verify cards, land the good work on ``main`` and send the rest back.

    Parameters
    ----------
    agent : Agent
        A registered or registrable agent shell (``marcus_software.kernel.open_agent``).
    repo : Path
        The project's git repository.
    check : Callable[[Path, Plan], Verdict]
        How one card's work is checked; ``check_work`` by default.
    lander : Optional[Lander]
        How passing work reaches ``main``; ``GitLanding`` by default.
    take_costs : Callable[[], List[Dict[str, Any]]]
        Hands over what the check spent on models, for the board's ledger;
        nothing by default, since a check without a review spends nothing.
    sleep : Callable[[float], None]
        How it waits for a person; tests pass a stand-in.
    """

    def __init__(
        self,
        agent: Agent,
        repo: Path,
        check: Callable[[Path, Plan], Verdict] = check_work,
        lander: Optional[Lander] = None,
        take_costs: Callable[[], List[Dict[str, Any]]] = list,
        sleep: Callable[[float], None] = time.sleep,
    ) -> None:
        self.agent = agent
        self.sleep = sleep
        self.take_costs = take_costs
        self.repo = repo
        self.check = check
        self.lander: Lander = (
            lander if lander is not None else GitLanding(repo, agent.agent_id)
        )

    def verify_one(
        self, absorb: bool = True, max_asks: Optional[int] = None
    ) -> Outcome:
        """
        Pull one card and deal with it.

        Parameters
        ----------
        absorb : bool
            Wait out "ask again" replies.
        max_asks : Optional[int]
            Stop waiting after this many asks.

        Returns
        -------
        Outcome
            What happened.
        """
        pulled = self.agent.pull(absorb=absorb, max_asks=max_asks)
        status = pulled.get("status")
        if status != "assigned":
            return Outcome(str(status), detail=pulled.get("reply"))
        task = pulled.get("task") or {}
        card_id = task.get("id")
        if task.get("task_type") not in CHECK_TYPES:
            # No tool in the kernel contract lets an agent hand a card back;
            # leaving it untouched lets its claim lapse to the board. A
            # project keeps such cards from a verifier with offered_to_roles.
            return Outcome(
                "not_a_verify_card",
                card_id,
                f"offered a {task.get('task_type')!r} card; the project should offer "
                f"it only to builders (offered_to_roles, kernel contract 2.7.0)",
            )
        try:
            plan = plan_for(task)
        except PlanError as error:
            if error.fault == "builder":
                return self._send_back(task, card_id, [str(error)], str(error))
            return self._decline(
                card_id, f"The card cannot be verified as it was set up: {error}"
            )
        while True:
            try:
                verdict = self.check(self.repo, plan)
                break
            except CannotCheck as problem:
                stopped = self._wait_for_a_person(card_id, problem)
                if stopped is not None:
                    return stopped
        self._report_costs(card_id)
        card = implement_card_of(task) or str(card_id)
        if not verdict.passed:
            self.lander.remember_rejected(card, verdict.baseline, verdict.commit)
            review = verdict.review
            by_the_model = review is not None and review.only_the_model
            sent = self._send_back(
                task, card_id, list(verdict.reasons), verdict, give_up=not by_the_model
            )
            if review is None or sent.status != "redo_limit":
                return sent
            # A model's word alone never ends a card (marcus_software.review).
            overruled = review.overruled(
                "the card was sent back the most times allowed, and its commands pass"
            )
            verdict = replace(verdict, passed=True, reasons=(), review=overruled)
            self.agent.decide(
                f"Let the work on {card} through",
                f"{overruled.why}; only the " "model that reviewed it objects",
            )
        # Before the close, never after: the close opens the cards that build
        # on this work, and they start from main (marcus#968).
        landing = self.lander.land(card, verdict.baseline, verdict.commit)
        while landing.status == "failed":
            stopped = self._wait_for_a_person(card_id, _cannot_land(verdict, landing))
            if stopped is not None:
                if stopped.status == "cannot_check":
                    evidence = {
                        **verdict.to_evidence(),
                        "landing": landing.to_evidence(),
                    }
                    evidence["why"] = landing.detail
                    return Outcome("cannot_land", card_id, evidence)
                return stopped
            landing = self.lander.land(card, verdict.baseline, verdict.commit)
        evidence = {**verdict.to_evidence(), "landing": landing.to_evidence()}
        if landing.status == "conflict":
            self.lander.remember_rejected(card, verdict.baseline, verdict.commit)
            return self._send_back(
                task,
                card_id,
                [
                    f"the checks passed at {verdict.commit}, but the work "
                    f"conflicts with what is now on main: {landing.detail}. Merge "
                    f"main into the work ({verdict.commit}), settle the conflict, "
                    "commit, and close the card again"
                ],
                evidence,
            )
        started = ""
        if task.get("task_type") == VERIFY_PRODUCT_TYPE:
            evidence["probes"] = evidence["checks"]
            if not plan.starts:
                started = (
                    " Nobody but its builder has started the product: the "
                    "integration card's evidence names no start_command."
                )
        ran = (
            f"Passed {len(verdict.checks)} checks at"
            if verdict.checks
            else "No check command was set for this card. There is work at"
        )
        reviewed = f" {_said(verdict.review)}" if verdict.review else ""
        reply = self.agent.report(
            "completed",
            f"{ran} {verdict.commit}; {landing.status.replace('_', ' ')} on main."
            f"{started}{reviewed}",
            evidence=evidence,
        )
        if reply.get("success") is False:
            return Outcome("error", card_id, reply)
        return Outcome("passed", card_id, evidence)

    def _wait_for_a_person(
        self, card_id: Optional[str], problem: CannotCheck
    ) -> Optional[Outcome]:
        """
        Keep the card while a person puts right what stops the check.

        It is neither sent back nor closed: the work is not at fault, and a
        close would say that it is on ``main``.

        Parameters
        ----------
        card_id : Optional[str]
            The held check card.
        problem : CannotCheck
            What is wrong, and what the person has to do.

        Returns
        -------
        Optional[Outcome]
            None when it is time to try again. ``claim_lost`` when the card is
            no longer this agent's. ``cannot_check`` from a board that cannot
            hold a card for a person (before contract 2.23.0): the card's
            progress says why, and the run stops as it did before.
        """
        reply = self.agent.board(
            "request_task_park",
            {
                "agent_id": self.agent.agent_id,
                "task_id": card_id,
                "reason": problem.reason,
                "operator_action": problem.operator_action,
            },
        )
        if reply.get("status") == "parked":
            logger.warning(
                "WAITING FOR A PERSON on %s: %s. %s",
                card_id,
                problem.reason,
                problem.operator_action,
            )
            self.sleep(float(reply.get("retry_after_seconds") or PARKED_SECONDS))
            return None
        if reply.get("error") in LOST_CLAIM:
            self._forget_hold()
            return Outcome("claim_lost", card_id, problem.reason)
        self.agent.report(
            "in_progress",
            f"A person has to act: {problem.reason}. {problem.operator_action}",
            progress=90,
        )
        return Outcome("cannot_check", card_id, problem.reason)

    def _report_costs(self, card_id: Optional[str]) -> None:
        """
        Put what the check spent on the board's ledger, against this card.

        It is reported while the card is held, since the board charges a card
        only for the agent that holds it. A ledger that cannot be written to
        is logged, and is no reason to lose a verdict.
        """
        costs = self.take_costs()
        if not costs:
            return
        call = {"agent_id": self.agent.agent_id, "task_id": card_id, "cost": costs}
        try:
            reply = self.agent.board("report_cost", call)
        except Exception as error:  # noqa: BLE001 - see above
            logger.warning(
                "The cost of reviewing %s was not reported: %s", card_id, error
            )
            return
        if reply.get("success") is False:
            logger.warning("The cost of reviewing %s was refused: %s", card_id, reply)

    def _send_back(
        self,
        task: Dict[str, Any],
        card_id: Optional[str],
        reasons: List[str],
        detail: Any,
        give_up: bool = True,
    ) -> Outcome:
        """
        Send failed work back while this agent still holds its verify card.

        The order is load-bearing (painted-porch/marcus#965): a close releases
        the holder and the kernel refuses a redo from an agent holding
        nothing, so the reasons are logged and the redo requested before
        anything else. From contract 2.9.0 the kernel resets this verify card
        with the redo and releases the claim on it, so the card is offered
        again only once the work is redone. At the redo bound the card is
        declined instead: it could not be verified.

        Parameters
        ----------
        task : Dict[str, Any]
            The verify card.
        card_id : Optional[str]
            Its id.
        reasons : List[str]
            Why the work failed.
        detail : Any
            The verdict or reason kept on the outcome.
        give_up : bool
            Whether to decline this card when the kernel will not have the
            work redone any more. When False the card stays held, for the
            caller to close.

        Returns
        -------
        Outcome
            ``rejected``, ``declined``, ``cannot_send_back`` or ``error``;
            ``redo_limit`` instead of ``declined`` when ``give_up`` is False.
        """
        implement = implement_card_of(task)
        why = "; ".join(reasons)
        if implement is None:
            self.agent.report(
                "in_progress",
                f"Verification failed ({why}) but the card names no implement "
                "card to send back: setup wrote none and there is no single "
                "kernel baseline key.",
                progress=50,
            )
            return Outcome("cannot_send_back", card_id, detail)
        self.agent.decide(
            f"Sent {implement} back for redo", f"verification failed: {why}"
        )
        reply = self.agent.board(
            "request_task_redo",
            {
                "agent_id": self.agent.agent_id,
                "task_id": implement,
                "reason": f"Verification failed: {why}",
                "defect_type": DEFECT_TYPE,
            },
        )
        if reply.get("success") is True:
            if card_id in (reply.get("verifiers_reset") or []):
                self._forget_hold()
            # Before contract 2.9.0 the kernel leaves this card held; its
            # claim lapses back to the board.
            return Outcome("rejected", card_id, detail)
        if reply.get("error") == REDO_LIMIT and not give_up:
            return Outcome("redo_limit", card_id, detail)
        if reply.get("error") == REDO_LIMIT:
            return self._decline(
                card_id,
                f"{implement} was sent back the most times allowed and still "
                f"fails verification: {why}",
            )
        return Outcome("error", card_id, reply)

    def _decline(self, card_id: Optional[str], reason: str) -> Outcome:
        """
        Decline the held verify card: it could not be verified, terminally.

        Parameters
        ----------
        card_id : Optional[str]
            The verify card.
        reason : str
            Why.

        Returns
        -------
        Outcome
            ``declined``, or ``error`` with the kernel's refusal.
        """
        self.agent.decide(f"Declined {card_id}", reason)
        reply = self.agent.board(
            "request_task_decline",
            {"agent_id": self.agent.agent_id, "task_id": card_id, "reason": reason},
        )
        if reply.get("success") is False:
            return Outcome("error", card_id, reply)
        self._forget_hold()
        return Outcome("declined", card_id, reason)

    def _forget_hold(self) -> None:
        """Drop the agent's own record of the card the kernel has released."""
        self.agent.task = None
        self.agent.lease_epoch = None

    def run(
        self,
        max_asks: Optional[int] = None,
        limit: Optional[int] = None,
        on_outcome: Optional[Callable[[Outcome], None]] = None,
    ) -> List[Outcome]:
        """
        Verify cards until the board drains, or something stops the run.

        Parameters
        ----------
        max_asks : Optional[int]
            Stop waiting for work after this many asks per pull.
        limit : Optional[int]
            Stop after this many pulls.
        on_outcome : Optional[Callable[[Outcome], None]]
            Called with each outcome as soon as it happens, so a run's log
            shows each card when it is worked rather than when the board
            drains (marcus#967).

        Returns
        -------
        List[Outcome]
            One per pull, in order.
        """
        outcomes: List[Outcome] = []
        while limit is None or len(outcomes) < limit:
            outcome = self.verify_one(absorb=True, max_asks=max_asks)
            outcomes.append(outcome)
            if on_outcome is not None:
                on_outcome(outcome)
            if outcome.status in STOPPING or outcome.status == "retry":
                break
        return outcomes


def main(argv: Optional[Sequence[str]] = None) -> int:
    """
    Run the verifier from the command line.

    Parameters
    ----------
    argv : Optional[Sequence[str]]
        The arguments; ``sys.argv`` by default.

    Returns
    -------
    int
        0 when every pull ended passed, retry or drained; 1 otherwise.
    """
    from marcus_software.kernel import open_agent

    parser = argparse.ArgumentParser(prog="python -m marcus_software.verifier")
    parser.add_argument("--url", required=True, help="the Marcus server's MCP endpoint")
    parser.add_argument("--project-id", required=True)
    parser.add_argument("--agent-id", default="verifier")
    parser.add_argument(
        "--repo", required=True, type=Path, help="the project's git repository"
    )
    parser.add_argument("--max-asks", type=int, default=None)
    parser.add_argument("--limit", type=int, default=None)
    parser.add_argument(
        "--review",
        action="store_true",
        help="also review each implement card's code: run its own tests, and ask a "
        "model through Claude Code (uses your Claude subscription)",
    )
    parser.add_argument(
        "--review-model", default=REVIEW_MODEL, help="the model that reviews"
    )
    args = parser.parse_args(argv)
    agent = open_agent(
        args.url, args.agent_id, args.project_id, role=ROLE, skills=SKILLS
    )

    def print_line(outcome: Outcome) -> None:
        print(json.dumps(outcome.to_json(), default=str), flush=True)

    if args.review:
        review = CodeReview(ClaudeCode(model=args.review_model))
        worker = Verifier(
            agent,
            args.repo.resolve(),
            check=partial(check_work, reviewing=review),
            take_costs=review.take_costs,
        )
    else:
        worker = Verifier(agent, args.repo.resolve())
    outcomes = worker.run(
        max_asks=args.max_asks, limit=args.limit, on_outcome=print_line
    )
    good = {"passed", "retry", "drained"}
    return 0 if all(o.status in good for o in outcomes) else 1


if __name__ == "__main__":
    sys.exit(main())
