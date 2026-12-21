"""
Unit tests for the verifier agent (painted-porch/marcus#964): the passing path.

The verifier claims a ``verify`` card, reads what it must check from the
card's ``inputs``, runs the verification commands at the builder's commit in a
fresh worktree, and closes the card with a passing verdict and the checks it
ran. Git, the commands and the board are all stand-ins here.
"""

from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import pytest

from marcus_software import verifier
from marcus_software.verifier import (
    CheckResult,
    Plan,
    PlanError,
    Verdict,
    Verifier,
    check_work,
    plan_for,
)

pytestmark = pytest.mark.unit

BASE = "b" * 40
HEAD = "c" * 40


def _verify_task(**inputs: Any) -> Dict[str, Any]:
    """A verify card as a pull offers it."""
    return {
        "id": "y",
        "name": "Check the parser",
        "task_type": "verify",
        "inputs": inputs,
    }


class TestPlanFor:
    """What a verify card's inputs say to check."""

    def test_the_commands_commit_and_baseline_are_read_from_inputs(self) -> None:
        """Commands are the card's own; commit is the builder's; baseline the kernel's."""
        task = _verify_task(
            verification_commands=["pytest -q", "ruff check ."],
            commit=HEAD,
            branch="marcus/builder",
            **{"baseline_commit.x": BASE},
        )

        assert plan_for(task) == Plan("y", HEAD, BASE, ("pytest -q", "ruff check ."))

    def test_the_branch_stands_in_when_no_commit_is_given(self) -> None:
        """A builder that names only its branch is checked at the branch's tip."""
        task = _verify_task(verification_commands=["pytest"], branch="marcus/builder")

        assert plan_for(task).commit == "marcus/builder"

    def test_a_kernel_without_baselines_gives_none(self) -> None:
        """Kernels before contract 2.8.0 hand over no baseline; checking still works."""
        task = _verify_task(verification_commands=["pytest"], commit=HEAD)

        assert plan_for(task).baseline is None

    def test_no_commands_cannot_be_verified(self) -> None:
        """Without the setup-written commands there is nothing to run."""
        with pytest.raises(PlanError, match="verification_commands"):
            plan_for(_verify_task(commit=HEAD))

    def test_commands_must_be_a_list_of_strings(self) -> None:
        """One bare string is refused, so no command is split or guessed."""
        with pytest.raises(PlanError, match="verification_commands"):
            plan_for(_verify_task(verification_commands="pytest", commit=HEAD))

    def test_no_commit_or_branch_cannot_be_verified(self) -> None:
        """The builder's evidence must say what to check out."""
        with pytest.raises(PlanError, match="commit"):
            plan_for(_verify_task(verification_commands=["pytest"]))

    def test_two_baselines_are_refused(self) -> None:
        """A verify card checks one implement card; two baselines are ambiguous."""
        task = _verify_task(
            verification_commands=["pytest"],
            commit=HEAD,
            **{"baseline_commit.x": BASE, "baseline_commit.w": "d" * 40},
        )

        with pytest.raises(PlanError, match="baseline"):
            plan_for(task)


class FakeGit:
    """Answers the git questions ``check_work`` asks, from fixed facts."""

    def __init__(
        self,
        refs: Optional[Dict[str, str]] = None,
        ancestors: Optional[List[Tuple[str, str]]] = None,
    ) -> None:
        self.refs = refs if refs is not None else {HEAD: HEAD, BASE: BASE}
        self.ancestors = ancestors if ancestors is not None else [(BASE, HEAD)]
        self.checked_out: List[str] = []
        self.removed: List[Path] = []

    def resolve(self, repo: Path, ref: str) -> Optional[str]:
        return self.refs.get(ref)

    def is_ancestor(self, repo: Path, older: str, newer: str) -> bool:
        return (older, newer) in self.ancestors

    def add_worktree(self, repo: Path, where: Path, commit: str) -> None:
        self.checked_out.append(commit)

    def remove_worktree(self, repo: Path, where: Path) -> None:
        self.removed.append(where)


def _runner(exit_codes: Dict[str, int]) -> Any:
    """A command runner that answers each command with a fixed exit code."""
    ran: List[Tuple[str, Path]] = []

    def run(command: str, cwd: Path, timeout: float) -> CheckResult:
        ran.append((command, cwd))
        return CheckResult(command, exit_codes.get(command, 0), 0.1, f"ran {command}")

    run.ran = ran  # type: ignore[attr-defined]
    return run


class TestCheckWork:
    """Running the commands at the builder's commit."""

    def test_every_command_passing_is_a_pass(self, tmp_path: Path) -> None:
        """Two commands exit 0 at the builder's commit: the verdict passes."""
        git, run = FakeGit(), _runner({})

        verdict = check_work(
            tmp_path, Plan("y", HEAD, BASE, ("pytest", "ruff")), git=git, run=run
        )

        assert (verdict.passed, git.checked_out, [c for c, _ in run.ran]) == (
            True,
            [HEAD],
            ["pytest", "ruff"],
        )

    def test_a_failing_command_fails_and_the_rest_still_run(
        self, tmp_path: Path
    ) -> None:
        """Every command's result is kept, for the rejection that step 3.4 sends."""
        run = _runner({"pytest": 1})

        verdict = check_work(
            tmp_path, Plan("y", HEAD, BASE, ("pytest", "ruff")), git=FakeGit(), run=run
        )

        assert (verdict.passed, [c.exit_code for c in verdict.checks]) == (
            False,
            [1, 0],
        )

    def test_the_worktree_is_removed_after_the_checks(self, tmp_path: Path) -> None:
        """No checkout is left behind, pass or fail."""
        git = FakeGit()

        check_work(
            tmp_path, Plan("y", HEAD, None, ("pytest",)), git=git, run=_runner({})
        )

        assert len(git.removed) == 1

    def test_a_commit_the_repository_does_not_have_fails(self, tmp_path: Path) -> None:
        """Nothing runs when the builder's commit cannot be found."""
        run = _runner({})

        verdict = check_work(
            tmp_path, Plan("y", "nope", None, ("pytest",)), git=FakeGit(), run=run
        )

        assert (verdict.passed, run.ran, "nope" in verdict.reasons[0]) == (
            False,
            [],
            True,
        )

    def test_no_commits_since_the_baseline_fails(self, tmp_path: Path) -> None:
        """The builder's commit is the claim's baseline: there is no work to pass."""
        verdict = check_work(
            tmp_path, Plan("y", BASE, BASE, ("pytest",)), git=FakeGit(), run=_runner({})
        )

        assert (verdict.passed, "no commits" in verdict.reasons[0]) == (False, True)

    def test_a_commit_that_does_not_descend_from_the_baseline_fails(
        self, tmp_path: Path
    ) -> None:
        """Work that does not start from the claim's baseline is not this card's."""
        git = FakeGit(ancestors=[])

        verdict = check_work(
            tmp_path, Plan("y", HEAD, BASE, ("pytest",)), git=git, run=_runner({})
        )

        assert (verdict.passed, "descend" in verdict.reasons[0]) == (False, True)

    def test_the_evidence_names_the_verdict_checks_and_commits(
        self, tmp_path: Path
    ) -> None:
        """The close carries what the verify type requires, and the range checked."""
        verdict = check_work(
            tmp_path, Plan("y", HEAD, BASE, ("pytest",)), git=FakeGit(), run=_runner({})
        )

        evidence = verdict.to_evidence()
        assert (
            evidence["verdict"],
            [c["command"] for c in evidence["checks"]],
            evidence["commit"],
            evidence["baseline"],
        ) == ("passed", ["pytest"], HEAD, BASE)


class FakeAgent:
    """The parts of the toolkit's BoardAgent the verifier uses."""

    def __init__(self, pulls: List[Dict[str, Any]]) -> None:
        self.pulls = list(pulls)
        self.reports: List[Dict[str, Any]] = []

    def pull(
        self, absorb: bool = False, max_asks: Optional[int] = None
    ) -> Dict[str, Any]:
        return self.pulls.pop(0)

    def report(self, status: str, message: str, **kwargs: Any) -> Dict[str, Any]:
        self.reports.append({"status": status, "message": message, **kwargs})
        return {"success": True}


def _passing(repo: Path, plan: Plan) -> Verdict:
    return Verdict(
        True, plan.commit, plan.baseline, (CheckResult("pytest", 0, 0.1, ""),), ()
    )


def _failing(repo: Path, plan: Plan) -> Verdict:
    return Verdict(
        False,
        plan.commit,
        plan.baseline,
        (CheckResult("pytest", 1, 0.1, "E"),),
        ("pytest exited 1",),
    )


ASSIGNED = {
    "status": "assigned",
    "task": _verify_task(verification_commands=["pytest"], commit=HEAD),
}


class TestVerifier:
    """One pull, one check, one report."""

    def test_good_work_is_closed_passed(self, tmp_path: Path) -> None:
        """The card closes as completed with the passing verdict as evidence."""
        agent = FakeAgent([ASSIGNED])

        outcome = Verifier(agent, tmp_path, check=_passing).verify_one()

        assert (
            outcome.status,
            agent.reports[0]["status"],
            agent.reports[0]["evidence"]["verdict"],
        ) == ("passed", "completed", "passed")

    def test_failing_work_is_not_closed(self, tmp_path: Path) -> None:
        """Step 3.4 builds the rejection; until then the card is not closed passed."""
        agent = FakeAgent([ASSIGNED])

        outcome = Verifier(agent, tmp_path, check=_failing).verify_one()

        assert (outcome.status, [r["status"] for r in agent.reports]) == (
            "failed",
            ["in_progress"],
        )

    def test_a_card_that_cannot_be_planned_is_not_closed(self, tmp_path: Path) -> None:
        """No commands on the card: nothing is run and nothing is passed."""
        agent = FakeAgent([{"status": "assigned", "task": _verify_task(commit=HEAD)}])

        outcome = Verifier(agent, tmp_path, check=_passing).verify_one()

        assert (outcome.status, [r["status"] for r in agent.reports]) == (
            "cannot_verify",
            ["in_progress"],
        )

    def test_a_card_of_another_type_is_left_alone(self, tmp_path: Path) -> None:
        """The verifier never closes, passes or touches work it does not check."""
        task = {"id": "x", "task_type": "implement", "inputs": {}}
        agent = FakeAgent([{"status": "assigned", "task": task}])

        outcome = Verifier(agent, tmp_path, check=_passing).verify_one()

        assert (outcome.status, agent.reports) == ("not_a_verify_card", [])

    def test_a_drained_board_ends_the_run(self, tmp_path: Path) -> None:
        """No work and none coming: the verifier says so and reports nothing."""
        agent = FakeAgent([{"status": "drained", "reply": {}}])

        assert (
            Verifier(agent, tmp_path, check=_passing).verify_one().status == "drained"
        )

    def test_run_stops_when_the_board_is_drained(self, tmp_path: Path) -> None:
        """Two cards passed, then the board drains: two outcomes and a stop."""
        agent = FakeAgent([ASSIGNED, ASSIGNED, {"status": "drained", "reply": {}}])

        outcomes = Verifier(agent, tmp_path, check=_passing).run()

        assert [o.status for o in outcomes] == ["passed", "passed", "drained"]


def test_the_verifier_registers_as_a_verifier() -> None:
    """The role a kernel from contract 2.7.0 offers verify cards to."""
    assert (verifier.ROLE, verifier.SKILLS) == ("verifier", ("verify",))


@pytest.mark.parametrize("field", ["commit", "branch"])
def test_a_ref_that_git_would_read_as_an_option_is_refused(field: str) -> None:
    """The builder writes the ref; one starting with '-' never reaches git."""
    task = _verify_task(verification_commands=["pytest"], **{field: "--output=/tmp/x"})

    with pytest.raises(PlanError, match="option"):
        plan_for(task)


def test_a_baseline_that_git_would_read_as_an_option_is_refused() -> None:
    """The same rule for the baseline key."""
    task = _verify_task(
        verification_commands=["pytest"], commit=HEAD, **{"baseline_commit.x": "-x"}
    )

    with pytest.raises(PlanError, match="option"):
        plan_for(task)


class BrokenCheckoutGit(FakeGit):
    """A repository where the worktree cannot be made."""

    def add_worktree(self, repo: Path, where: Path, commit: str) -> None:
        raise RuntimeError("git worktree add failed: disk full")


def test_a_checkout_that_fails_is_a_failed_verdict(tmp_path: Path) -> None:
    """Nothing runs, nothing passes, and the reason is kept."""
    run = _runner({})

    verdict = check_work(
        tmp_path, Plan("y", HEAD, BASE, ("pytest",)), git=BrokenCheckoutGit(), run=run
    )

    assert (verdict.passed, run.ran, "disk full" in verdict.reasons[0]) == (
        False,
        [],
        True,
    )
