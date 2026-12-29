"""
Unit tests for the verifier agent (painted-porch/marcus#964): the passing path.

The verifier claims a ``verify`` card, reads what it must check from the
card's ``inputs``, runs the verification commands at the builder's commit in a
fresh worktree, and closes the card with a passing verdict and the checks it
ran. Git, the commands and the board are all stand-ins here.
"""

from dataclasses import replace
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple
from unittest.mock import patch

import pytest

from marcus_software import verifier
from marcus_software.commands import CannotCheck
from marcus_software.landing import Landing
from marcus_software.review import Review
from marcus_software.validation.validation_models import (
    ValidationIssue,
    ValidationSeverity,
)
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

        assert plan_for(task) == Plan(
            "y", HEAD, BASE, ("pytest -q", "ruff check ."), "marcus/builder", "x"
        )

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

    def test_the_named_cards_baseline_is_used_when_upstream_ones_ride_along(
        self,
    ) -> None:
        """The kernel's handoff carries upstream baselines down a chain.

        B after A: B's inputs hold A's baseline, and B's close hands its
        inputs on, so B's verify card carries both. The card names B, so B's
        baseline is the one that counts.
        """
        task = _verify_task(
            verification_commands=["pytest"],
            commit=HEAD,
            implement_card="x",
            **{"baseline_commit.x": BASE, "baseline_commit.w": "d" * 40},
        )

        assert plan_for(task).baseline == BASE

    def test_a_product_check_uses_its_integration_cards_baseline(self) -> None:
        """A verify-product card names its card as ``integration_card``.

        The upstream verify card's ``implement_card`` rides down to it through
        the integration card's handoff, as a live check showed; the type says
        which name is the card's own.
        """
        task = {
            **_verify_task(
                verification_commands=["pytest"],
                commit=HEAD,
                integration_card="i",
                implement_card="x",
                **{"baseline_commit.i": BASE, "baseline_commit.x": "d" * 40},
            ),
            "task_type": "verify-product",
        }

        assert plan_for(task).baseline == BASE

    def test_a_verify_card_ignores_an_integration_card_name(self) -> None:
        """A verify card's own name is ``implement_card``, whatever else rides along."""
        task = _verify_task(
            verification_commands=["pytest"],
            commit=HEAD,
            implement_card="x",
            integration_card="i",
            **{"baseline_commit.x": BASE, "baseline_commit.i": "d" * 40},
        )

        assert plan_for(task).baseline == BASE

    def test_no_baseline_for_the_named_card_gives_none(self) -> None:
        """Another card's baseline is never used in place of the named one's."""
        task = _verify_task(
            verification_commands=["pytest"],
            commit=HEAD,
            implement_card="x",
            **{"baseline_commit.w": "d" * 40},
        )

        assert plan_for(task).baseline is None


class FakeGit:
    """Answers the git questions ``check_work`` asks, from fixed facts."""

    def __init__(
        self,
        refs: Optional[Dict[str, str]] = None,
        ancestors: Optional[List[Tuple[str, str]]] = None,
        own_work: bool = True,
        start: Optional[str] = None,
        left_main: Optional[str] = None,
    ) -> None:
        self.own_work = own_work
        self.start = start
        self.left_main = left_main
        self.refs = refs if refs is not None else {HEAD: HEAD, BASE: BASE}
        self.ancestors = ancestors if ancestors is not None else [(BASE, HEAD)]
        self.checked_out: List[str] = []
        self.removed: List[Path] = []
        self.folders: Dict[str, Path] = {}
        self.like: Dict[Tuple[str, str], str] = {}

    def resolve(self, repo: Path, ref: str) -> Optional[str]:
        return self.refs.get(ref)

    def starts_like(self, repo: Path, reported: str, branch: str) -> Optional[str]:
        return self.like.get((reported, branch))

    def is_ancestor(self, repo: Path, older: str, newer: str) -> bool:
        return (older, newer) in self.ancestors

    def has_own_work(self, repo: Path, baseline: str, commit: str) -> bool:
        return self.own_work

    def recorded_start(self, repo: Path, commit: str, branch: str) -> Optional[str]:
        return self.start

    def left_main_at(self, repo: Path, commit: str) -> Optional[str]:
        return self.left_main

    def add_worktree(self, repo: Path, where: Path, commit: str) -> None:
        self.checked_out.append(commit)

    def remove_worktree(self, repo: Path, where: Path) -> None:
        self.removed.append(where)

    def folder_of(self, repo: Path, branch: str) -> Optional[Path]:
        return self.folders.get(branch)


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

    def test_the_evidence_says_what_the_builder_reported(self, tmp_path: Path) -> None:
        """A commit found by the start of its hash is told apart from one named (#19)."""
        git = FakeGit()
        git.like = {("bad", "marcus/a"): HEAD}

        verdict = check_work(
            tmp_path,
            Plan("y", "bad", BASE, ("pytest",), branch="marcus/a"),
            git=git,
            run=_runner({}),
        )

        assert (verdict.commit, verdict.to_evidence()["reported"]) == (HEAD, "bad")

    def test_a_commit_that_exists_is_not_said_to_be_reported_wrong(
        self, tmp_path: Path
    ) -> None:
        """The usual evidence is unchanged."""
        verdict = check_work(
            tmp_path, Plan("y", HEAD, BASE, ("pytest",)), git=FakeGit(), run=_runner({})
        )

        assert "reported" not in verdict.to_evidence()

    def test_no_commits_since_the_baseline_fails(self, tmp_path: Path) -> None:
        """The builder's commit is the claim's baseline: there is no work to pass."""
        verdict = check_work(
            tmp_path, Plan("y", BASE, BASE, ("pytest",)), git=FakeGit(), run=_runner({})
        )

        assert (verdict.passed, "no commits" in verdict.reasons[0]) == (False, True)

    @pytest.mark.parametrize(
        ("start", "kernels", "left_main", "used"),
        [
            ("s" * 40, "k" * 40, "m" * 40, "s" * 40),
            (None, "k" * 40, "m" * 40, "k" * 40),
            (None, None, "m" * 40, "m" * 40),
            (None, None, None, None),
        ],
    )
    def test_where_the_work_starts_is_asked_in_order(
        self,
        tmp_path: Path,
        start: Optional[str],
        kernels: Optional[str],
        left_main: Optional[str],
        used: Optional[str],
    ) -> None:
        """The launcher's record, then the kernel's, then main (marcus#971)."""
        git = FakeGit(
            ancestors=[(c * 40, HEAD) for c in "skm"], start=start, left_main=left_main
        )

        verdict = check_work(
            tmp_path, Plan("y", HEAD, kernels, ("pytest",)), git=git, run=_runner({})
        )

        assert (verdict.passed, verdict.baseline) == (True, used)

    def test_only_other_cards_work_since_the_baseline_fails(
        self, tmp_path: Path
    ) -> None:
        """The builder took main in and wrote nothing (marcus#970): nothing runs."""
        run = _runner({})

        verdict = check_work(
            tmp_path,
            Plan("y", HEAD, BASE, ("pytest",)),
            git=FakeGit(own_work=False),
            run=run,
        )

        assert (verdict.passed, run.ran, "no commits" in verdict.reasons[0]) == (
            False,
            [],
            True,
        )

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


REDO_RESETS_Y = {"success": True, "task_id": "x", "verifiers_reset": ["y"]}


class FakeAgent:
    """The parts of the toolkit's BoardAgent the verifier uses.

    Parameters
    ----------
    pulls : List[Dict[str, Any]]
        One entry per ``pull``.
    replies : Optional[Dict[str, Dict[str, Any]]]
        The reply each tool called through ``board`` gives.
    """

    def __init__(
        self,
        pulls: List[Dict[str, Any]],
        replies: Optional[Dict[str, Dict[str, Any]]] = None,
    ) -> None:
        self.pulls = list(pulls)
        self.replies = replies or {
            "request_task_redo": REDO_RESETS_Y,
            "request_task_decline": {"success": True, "status": "declined"},
        }
        self.reports: List[Dict[str, Any]] = []
        self.calls: List[Tuple[str, Dict[str, Any]]] = []
        self.agent_id = "verifier"
        self.task: Optional[Dict[str, Any]] = None
        self.lease_epoch: Optional[int] = None

    def pull(
        self, absorb: bool = False, max_asks: Optional[int] = None
    ) -> Dict[str, Any]:
        pulled = self.pulls.pop(0)
        if pulled.get("status") == "assigned":
            self.task = {"id": pulled["task"]["id"]}
            self.lease_epoch = 1
        return pulled

    def report(self, status: str, message: str, **kwargs: Any) -> Dict[str, Any]:
        self.reports.append({"status": status, "message": message, **kwargs})
        self.calls.append(("report", {"status": status}))
        if status != "in_progress":
            self.task = None
        return {"success": True}

    def decide(self, what: str, why: str, **kwargs: Any) -> Dict[str, Any]:
        self.calls.append(
            ("log_decision", {"what": what, "why": why, "held": self.task})
        )
        return {"success": True}

    def board(self, tool: str, args: Dict[str, Any]) -> Dict[str, Any]:
        self.calls.append((tool, dict(args)))
        return dict(self.replies.get(tool, {"success": True}))


class FakeLander:
    """Answers each landing with one result and records what it was asked."""

    def __init__(self, landing: Landing = Landing("landed", "m" * 40, 2)) -> None:
        self.landing = landing
        self.landed: List[Tuple[str, Optional[str], str]] = []
        self.rejected: List[Tuple[str, Optional[str], str]] = []

    def land(self, card: str, baseline: Optional[str], commit: str) -> Landing:
        self.landed.append((card, baseline, commit))
        return self.landing

    def remember_rejected(
        self, card: str, baseline: Optional[str], commit: str
    ) -> None:
        self.rejected.append((card, baseline, commit))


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
    "task": _verify_task(
        verification_commands=["pytest"], commit=HEAD, **{"baseline_commit.x": BASE}
    ),
}


class TestVerifier:
    """One pull, one check, one report."""

    def test_good_work_is_closed_passed(self, tmp_path: Path) -> None:
        """The card closes as completed with the passing verdict as evidence."""
        agent = FakeAgent([ASSIGNED])

        outcome = Verifier(
            agent, tmp_path, check=_passing, lander=FakeLander()
        ).verify_one()

        assert (
            outcome.status,
            agent.reports[0]["status"],
            agent.reports[0]["evidence"]["verdict"],
        ) == ("passed", "completed", "passed")

    def test_a_card_of_another_type_is_left_alone(self, tmp_path: Path) -> None:
        """The verifier never closes, passes or touches work it does not check."""
        task = {"id": "x", "task_type": "implement", "inputs": {}}
        agent = FakeAgent([{"status": "assigned", "task": task}])

        outcome = Verifier(
            agent, tmp_path, check=_passing, lander=FakeLander()
        ).verify_one()

        assert (outcome.status, agent.reports) == ("not_a_verify_card", [])

    def test_a_drained_board_ends_the_run(self, tmp_path: Path) -> None:
        """No work and none coming: the verifier says so and reports nothing."""
        agent = FakeAgent([{"status": "drained", "reply": {}}])

        assert (
            Verifier(agent, tmp_path, check=_passing, lander=FakeLander())
            .verify_one()
            .status
            == "drained"
        )

    def test_run_stops_when_the_board_is_drained(self, tmp_path: Path) -> None:
        """Two cards passed, then the board drains: two outcomes and a stop."""
        agent = FakeAgent([ASSIGNED, ASSIGNED, {"status": "drained", "reply": {}}])

        outcomes = Verifier(agent, tmp_path, check=_passing, lander=FakeLander()).run()

        assert [o.status for o in outcomes] == ["passed", "passed", "drained"]

    def test_each_outcome_is_handed_on_as_it_happens(self, tmp_path: Path) -> None:
        """A run's log shows each card when it is worked, not when the board drains.

        A zero-spend live check of the kernel's launcher (marcus#967) saw
        ``logs/verifier.log`` stay empty for the whole run, because the
        command line printed every outcome only at the end.
        """
        agent = FakeAgent([ASSIGNED, {"status": "drained", "reply": {}}])
        seen: List[str] = []

        def on_outcome(outcome: Any) -> None:
            seen.append(f"{outcome.status} after {len(agent.reports)} report(s)")

        Verifier(agent, tmp_path, check=_passing, lander=FakeLander()).run(
            on_outcome=on_outcome
        )

        assert seen == ["passed after 1 report(s)", "drained after 1 report(s)"]


def test_the_command_line_prints_each_outcome_as_it_happens(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    """``main`` prints a card's line as soon as the run hands it over."""
    printed: List[str] = []

    def fake_run(self: Any, **kwargs: Any) -> List[Any]:
        first = verifier.Outcome("passed", "y")
        kwargs["on_outcome"](first)
        printed.append(capsys.readouterr().out)
        return [first]

    with (
        patch("marcus_software.kernel.open_agent", return_value=FakeAgent([])),
        patch.object(verifier.Verifier, "run", fake_run),
    ):
        verifier.main(["--url", "u", "--project-id", "p", "--repo", str(tmp_path)])

    assert '"status": "passed"' in printed[0] and capsys.readouterr().out == ""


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


def test_a_checkout_that_fails_is_nobodys_verdict(tmp_path: Path) -> None:
    """Nothing runs and nothing is judged: the commit is there, the disk is not."""
    run = _runner({})

    with pytest.raises(CannotCheck, match="disk full"):
        check_work(
            tmp_path,
            Plan("y", HEAD, BASE, ("pytest",)),
            git=BrokenCheckoutGit(),
            run=run,
        )

    assert run.ran == []


def _tools(agent: FakeAgent) -> List[str]:
    return [tool for tool, _ in agent.calls]


class TestRejection:
    """Failed work goes back while the verifier still holds its card (marcus#965)."""

    def test_failed_work_is_sent_back_with_its_reasons(self, tmp_path: Path) -> None:
        """Reasons logged, then X redone, all while Y is still held; Y never closes."""
        agent = FakeAgent([ASSIGNED])

        outcome = Verifier(
            agent, tmp_path, check=_failing, lander=FakeLander()
        ).verify_one()

        assert (outcome.status, _tools(agent)) == (
            "rejected",
            ["log_decision", "request_task_redo"],
        )

    def test_the_reasons_are_logged_while_the_card_is_held(
        self, tmp_path: Path
    ) -> None:
        """A decision is recorded against the card the agent holds: Y."""
        agent = FakeAgent([ASSIGNED])

        Verifier(agent, tmp_path, check=_failing, lander=FakeLander()).verify_one()

        logged = agent.calls[0][1]
        assert (logged["held"], "pytest exited 1" in logged["why"]) == (
            {"id": "y"},
            True,
        )

    def test_the_redo_names_the_implement_card_and_the_defect(
        self, tmp_path: Path
    ) -> None:
        """X comes from the baseline key; the defect is the implementation's."""
        agent = FakeAgent([ASSIGNED])

        Verifier(agent, tmp_path, check=_failing, lander=FakeLander()).verify_one()

        redo = agent.calls[1][1]
        assert (
            redo["task_id"],
            redo["agent_id"],
            redo["defect_type"],
            "pytest exited 1" in redo["reason"],
        ) == ("x", "verifier", "implementation_gap", True)

    def test_the_implement_card_input_names_the_card_to_send_back(
        self, tmp_path: Path
    ) -> None:
        """A card set up with ``implement_card`` needs no baseline to name X."""
        task = _verify_task(
            verification_commands=["pytest"], commit=HEAD, implement_card="build-7"
        )
        agent = FakeAgent([{"status": "assigned", "task": task}])

        Verifier(agent, tmp_path, check=_failing, lander=FakeLander()).verify_one()

        assert agent.calls[1][1]["task_id"] == "build-7"

    def test_a_reset_card_is_no_longer_held(self, tmp_path: Path) -> None:
        """The kernel released Y with the redo, so the agent forgets it."""
        agent = FakeAgent([ASSIGNED])

        Verifier(agent, tmp_path, check=_failing, lander=FakeLander()).verify_one()

        assert (agent.task, agent.lease_epoch) == (None, None)

    def test_an_older_kernel_keeps_the_card_held(self, tmp_path: Path) -> None:
        """Before contract 2.9.0 the redo does not reset Y; the claim lapses."""
        agent = FakeAgent(
            [ASSIGNED],
            replies={"request_task_redo": {"success": True, "task_id": "x"}},
        )

        outcome = Verifier(
            agent, tmp_path, check=_failing, lander=FakeLander()
        ).verify_one()

        assert (outcome.status, agent.task) == ("rejected", {"id": "y"})

    def test_at_the_redo_limit_the_card_is_declined(self, tmp_path: Path) -> None:
        """The fourth rejection cannot send X back; Y could not be verified."""
        agent = FakeAgent(
            [ASSIGNED],
            replies={
                "request_task_redo": {
                    "success": False,
                    "error": "max_redo_count_exceeded",
                },
                "request_task_decline": {"success": True, "status": "declined"},
            },
        )

        outcome = Verifier(
            agent, tmp_path, check=_failing, lander=FakeLander()
        ).verify_one()

        decline = agent.calls[-1]
        assert (outcome.status, decline[0], decline[1]["task_id"], agent.task) == (
            "declined",
            "request_task_decline",
            "y",
            None,
        )

    def test_a_redo_the_board_refused_keeps_the_card(self, tmp_path: Path) -> None:
        """A retryable refusal is neither a rejection nor a decline."""
        agent = FakeAgent(
            [ASSIGNED],
            replies={
                "request_task_redo": {
                    "success": False,
                    "error": "board_write_failed",
                    "retryable": True,
                }
            },
        )

        outcome = Verifier(
            agent, tmp_path, check=_failing, lander=FakeLander()
        ).verify_one()

        assert (
            outcome.status,
            "request_task_decline" in _tools(agent),
            agent.task,
        ) == (
            "error",
            False,
            {"id": "y"},
        )

    def test_no_card_to_send_back_is_reported_not_guessed(self, tmp_path: Path) -> None:
        """Without ``implement_card`` or a baseline key, nothing is sent back."""
        task = _verify_task(verification_commands=["pytest"], commit=HEAD)
        agent = FakeAgent([{"status": "assigned", "task": task}])

        outcome = Verifier(
            agent, tmp_path, check=_failing, lander=FakeLander()
        ).verify_one()

        assert (outcome.status, "request_task_redo" in _tools(agent)) == (
            "cannot_send_back",
            False,
        )

    def test_a_builder_that_named_no_commit_is_sent_back(self, tmp_path: Path) -> None:
        """The builder's evidence is missing what to check: the builder's to fix."""
        task = _verify_task(
            verification_commands=["pytest"], **{"baseline_commit.x": BASE}
        )
        agent = FakeAgent([{"status": "assigned", "task": task}])

        outcome = Verifier(
            agent, tmp_path, check=_passing, lander=FakeLander()
        ).verify_one()

        assert (outcome.status, agent.calls[1][1]["task_id"]) == ("rejected", "x")

    def test_a_card_set_up_without_commands_is_declined(self, tmp_path: Path) -> None:
        """Setup wrote no commands: no redo can fix that, so Y is declined."""
        task = _verify_task(commit=HEAD, **{"baseline_commit.x": BASE})
        agent = FakeAgent([{"status": "assigned", "task": task}])

        outcome = Verifier(
            agent, tmp_path, check=_passing, lander=FakeLander()
        ).verify_one()

        assert (
            outcome.status,
            _tools(agent)[-1],
            "request_task_redo" in _tools(agent),
        ) == (
            "declined",
            "request_task_decline",
            False,
        )

    def test_the_run_goes_on_after_sending_work_back(self, tmp_path: Path) -> None:
        """A rejection releases Y, so the verifier pulls again and passes the rework."""
        agent = FakeAgent([ASSIGNED, ASSIGNED, {"status": "drained", "reply": {}}])
        verdicts = iter([_failing, _passing])

        def check(repo: Path, plan: Plan) -> Verdict:
            return next(verdicts)(repo, plan)

        outcomes = Verifier(agent, tmp_path, check=check, lander=FakeLander()).run()

        assert [o.status for o in outcomes] == ["rejected", "passed", "drained"]


def _product_task(**inputs: Any) -> Dict[str, Any]:
    """A verify-product card as a pull offers it (marcus#967)."""
    return {
        "id": "vp",
        "name": "Verify: Integrate the CLI",
        "task_type": "verify-product",
        "inputs": inputs,
    }


PRODUCT = {
    "status": "assigned",
    "task": _product_task(
        verification_commands=["python -m app --smoke"],
        commit=HEAD,
        integration_card="i",
    ),
}


class TestVerifyProduct:
    """The verifier also takes verify-product cards (marcus#967)."""

    def test_a_verify_product_card_is_checked_and_closed(self, tmp_path: Path) -> None:
        """The product check closes with the verdict and its runs as probes."""
        agent = FakeAgent([PRODUCT])

        outcome = Verifier(
            agent, tmp_path, check=_passing, lander=FakeLander()
        ).verify_one()

        evidence = agent.reports[0]["evidence"]
        assert (outcome.status, evidence["verdict"], len(evidence["probes"])) == (
            "passed",
            "passed",
            1,
        )

    def test_a_failed_product_check_sends_the_integration_card_back(
        self, tmp_path: Path
    ) -> None:
        """The card named by ``integration_card`` is the one redone."""
        agent = FakeAgent([PRODUCT])

        outcome = Verifier(
            agent, tmp_path, check=_failing, lander=FakeLander()
        ).verify_one()

        assert (outcome.status, agent.calls[1][1]["task_id"]) == ("rejected", "i")

    def test_a_ridden_along_implement_card_is_not_sent_back(
        self, tmp_path: Path
    ) -> None:
        """The upstream ``implement_card`` that reached the product check is not its card."""
        product = {
            "status": "assigned",
            "task": _product_task(
                verification_commands=["python -m app --smoke"],
                commit=HEAD,
                integration_card="i",
                implement_card="x",
            ),
        }
        agent = FakeAgent([product])

        Verifier(agent, tmp_path, check=_failing, lander=FakeLander()).verify_one()

        assert agent.calls[1][1]["task_id"] == "i"

    def test_a_verify_cards_close_carries_no_probes(self, tmp_path: Path) -> None:
        """Only the product check reports probes; a verify card reports checks."""
        agent = FakeAgent([ASSIGNED])

        Verifier(agent, tmp_path, check=_passing, lander=FakeLander()).verify_one()

        assert "probes" not in agent.reports[0]["evidence"]


class TestLandingTheWork:
    """A pass puts the work on ``main`` before the card closes (marcus#968)."""

    def test_passing_work_is_landed_and_the_close_says_so(self, tmp_path: Path) -> None:
        """The builder's card, its baseline and the commit that was checked."""
        agent, lander = FakeAgent([ASSIGNED]), FakeLander()

        outcome = Verifier(agent, tmp_path, _passing, lander).verify_one()

        assert (
            outcome.status,
            lander.landed,
            agent.reports[0]["evidence"]["landing"],
        ) == (
            "passed",
            [("x", BASE, HEAD)],
            {"status": "landed", "main": "m" * 40, "paths": 2},
        )

    def test_the_work_is_landed_before_the_card_is_closed(self, tmp_path: Path) -> None:
        """The close opens the next card, which must find the work on main."""
        agent, lander = FakeAgent([ASSIGNED]), FakeLander()
        reports_at_landing: List[int] = []
        land = lander.land

        def noted(card: str, baseline: Optional[str], commit: str) -> Landing:
            reports_at_landing.append(len(agent.reports))
            return land(card, baseline, commit)

        lander.land = noted  # type: ignore[method-assign]
        Verifier(agent, tmp_path, _passing, lander).verify_one()

        assert (reports_at_landing, len(agent.reports)) == ([0], 1)

    def test_failed_work_is_not_landed_but_is_remembered(self, tmp_path: Path) -> None:
        """The fix that follows must bring this attempt's files along."""
        agent, lander = FakeAgent([ASSIGNED]), FakeLander()

        Verifier(agent, tmp_path, _failing, lander).verify_one()

        assert (lander.landed, lander.rejected) == ([], [("x", BASE, HEAD)])

    def test_a_conflict_sends_the_work_back_and_says_what_to_do(
        self, tmp_path: Path
    ) -> None:
        """Only a builder can settle it, so the card goes back with the reason."""
        agent = FakeAgent([ASSIGNED])
        lander = FakeLander(Landing("conflict", "m" * 40, detail="parser.py: clash"))

        outcome = Verifier(agent, tmp_path, _passing, lander).verify_one()

        redo = next(args for tool, args in agent.calls if tool == "request_task_redo")
        assert (
            outcome.status,
            all(t in redo["reason"] for t in ("parser.py: clash", "main", HEAD)),
            agent.reports,
            lander.rejected,
        ) == ("rejected", True, [], [("x", BASE, HEAD)])

    def test_a_landing_that_could_not_be_made_never_closes_the_card(
        self, tmp_path: Path
    ) -> None:
        """Not the builder's fault, so it is not sent back; the run stops and says so."""
        agent = FakeAgent([ASSIGNED, ASSIGNED])
        lander = FakeLander(Landing("failed", detail="main could not be moved"))

        outcomes = Verifier(agent, tmp_path, _passing, lander).run()

        assert (
            [o.status for o in outcomes],
            [r["status"] for r in agent.reports],
            "main could not be moved" in agent.reports[0]["message"],
        ) == (["cannot_land"], ["in_progress"], True)

    def test_an_integration_cards_work_is_landed_too(self, tmp_path: Path) -> None:
        """The product check lands the card named by ``integration_card``."""
        agent, lander = FakeAgent([PRODUCT]), FakeLander()

        Verifier(agent, tmp_path, _passing, lander).verify_one()

        assert [card for card, _, _ in lander.landed] == ["i"]


def _check(task_type: str, **inputs: Any) -> Dict[str, Any]:
    """A check card of a type, as a pull offers it."""
    return {
        "status": "assigned",
        "task": {
            **_verify_task(commit=HEAD, **inputs),
            "task_type": task_type,
        },
    }


class TestEveryBuildersCardLands:
    """Once the kernel stops merging, a check is what lands a card (marcus#969)."""

    @pytest.mark.parametrize(
        ("task_type", "key"),
        [
            ("verify", "implement_card"),
            ("verify-product", "integration_card"),
            ("verify-documentation", "documentation_card"),
            ("verify-design", "design_card"),
        ],
    )
    def test_each_check_type_lands_the_card_it_names(
        self, tmp_path: Path, task_type: str, key: str
    ) -> None:
        """A name that rode down from an upstream check is never used."""
        others = {
            k: "upstream"
            for k in (
                "implement_card",
                "integration_card",
                "documentation_card",
                "design_card",
            )
            if k != key
        }
        card = _check(task_type, verification_commands=["true"], **{key: "c"}, **others)
        agent, lander = FakeAgent([card]), FakeLander()

        outcome = Verifier(agent, tmp_path, _passing, lander).verify_one()

        assert (outcome.status, [c for c, _, _ in lander.landed]) == ("passed", ["c"])

    def test_an_empty_command_list_is_a_check_with_nothing_to_run(self) -> None:
        """Setup wrote the list and left it empty: the work is still landed."""
        card = _check("verify-documentation", verification_commands=[])["task"]

        assert plan_for(card).commands == ()

    @pytest.mark.parametrize("commands", [None, "pytest", [""], [1]])
    def test_a_missing_or_malformed_list_is_still_refused(self, commands: Any) -> None:
        """Only an explicit empty list says that nothing is to be run."""
        with pytest.raises(PlanError, match="verification_commands"):
            plan_for(_check("verify", verification_commands=commands)["task"])

    def test_the_close_says_when_no_command_was_run(self, tmp_path: Path) -> None:
        """The record must not read as if the work had been tested."""

        def nothing_run(repo: Path, plan: Plan) -> Verdict:
            return Verdict(True, plan.commit, plan.baseline, (), ())

        card = _check("verify", verification_commands=[], implement_card="x")
        agent = FakeAgent([card])

        Verifier(agent, tmp_path, nothing_run, FakeLander()).verify_one()

        report = agent.reports[0]
        assert (
            report["evidence"]["checks"],
            "No check command" in report["message"],
        ) == (
            [],
            True,
        )


ASKED_FOR = {"name": "Build the parser", "labels": ["implement"]}


class FakeReview:
    """Gives one review, and records when and of what it was asked."""

    def __init__(self, review: Optional[Review] = None) -> None:
        self.answer = review
        self.asked: List[Tuple[Optional[str], str, Dict[str, Any]]] = []
        self.packages: List[bool] = []

    def review(
        self, root: Path, baseline: Optional[str], card_id: str, card: Dict[str, Any]
    ) -> Optional[Review]:
        self.asked.append((baseline, card_id, card))
        self.packages.append((root / "node_modules" / "jest").exists())
        return self.answer

    def take_costs(self) -> List[Dict[str, Any]]:
        return []


FAULT = ValidationIssue(
    severity=ValidationSeverity.CRITICAL,
    issue="It does not split",
    evidence="parser.py:2",
    remediation="Split it",
    criterion="c",
)
OBJECTED = Review("objected", "none", (FAULT,), sends_back=True)
OVERRULED = Review("objected", "passed", (FAULT,), why="its tests pass")


class TestTheReview:
    """A verify card that says what its card asks for has the code reviewed."""

    def _check(
        self, tmp_path: Path, review: FakeReview, code: int = 0, **inputs: Any
    ) -> Verdict:
        """Check one card whose one command ends with ``code``."""
        plan = plan_for(
            _verify_task(
                **{
                    "verification_commands": ["pytest"],
                    "commit": HEAD,
                    "branch": "marcus/a",
                    "implement_card": "x",
                    "baseline_commit.x": BASE,
                    "checked_card": ASKED_FOR,
                }
                | inputs
            )
        )
        return check_work(
            tmp_path,
            plan,
            git=FakeGit(),
            run=_runner({"pytest": code}),
            reviewing=review,
        )

    def test_it_is_asked_about_the_builders_card(self, tmp_path: Path) -> None:
        """With the commit its work starts from, and what setup wrote."""
        review = FakeReview()

        self._check(tmp_path, review)

        assert review.asked == [(BASE, "x", ASKED_FOR)]

    def test_a_failed_command_needs_no_review(self, tmp_path: Path) -> None:
        """The work goes back anyway, and a model costs something."""
        review = FakeReview()

        verdict = self._check(tmp_path, review, code=1)

        assert (verdict.passed, review.asked) == (False, [])

    def test_a_board_that_does_not_say_what_was_asked_has_none(
        self, tmp_path: Path
    ) -> None:
        """A kernel from before contract 2.19.0 does not write it."""
        review = FakeReview()

        verdict = self._check(tmp_path, review, checked_card=None)

        assert (verdict.passed, review.asked) == (True, [])

    @pytest.mark.parametrize(
        ("answer", "passed", "reasons"),
        [
            (OBJECTED, False, 1),
            (OVERRULED, True, 0),
            (None, True, 0),
        ],
    )
    def test_what_it_says_is_the_verdict(
        self, tmp_path: Path, answer: Optional[Review], passed: bool, reasons: int
    ) -> None:
        """And its findings are in the evidence either way."""
        verdict = self._check(tmp_path, FakeReview(answer))

        assert (verdict.passed, len(verdict.reasons)) == (passed, reasons)
        assert verdict.to_evidence().get("review") == (
            answer.to_evidence() if answer else None
        )

    def test_only_implement_cards_are_reviewed(self) -> None:
        """The handoff carries the key down to the checks of other cards."""
        task = _product_task(
            verification_commands=[], commit=HEAD, checked_card=ASKED_FOR
        )

        assert plan_for(task).asked_for is None

    def test_the_builders_packages_are_lent(self, tmp_path: Path) -> None:
        """A new checkout has none, and every JavaScript test would fail."""
        builder = tmp_path / "builder"
        (builder / "node_modules" / "jest").mkdir(parents=True)
        git = FakeGit()
        git.folders["marcus/a"] = builder
        review = FakeReview()
        plan = plan_for(
            _verify_task(
                verification_commands=["touch"],
                commit=HEAD,
                branch="marcus/a",
                checked_card=ASKED_FOR,
            )
        )

        def writes_a_package(command: str, cwd: Path, timeout: float) -> CheckResult:
            (cwd / "package.json").write_text("{}")
            return CheckResult(command, 0, 0.1, "")

        check_work(tmp_path, plan, git=git, run=writes_a_package, reviewing=review)

        assert (review.packages, (builder / "node_modules" / "jest").exists()) == (
            [True],
            True,
        )

    def test_installed_packages_are_left_alone(self, tmp_path: Path) -> None:
        """A command may have installed them, and those are the right ones."""
        for folder in ("where/node_modules/own", "builder/node_modules/jest"):
            (tmp_path / folder).mkdir(parents=True)
        (tmp_path / "where" / "package.json").write_text("{}")

        verifier.lend_packages(tmp_path / "where", tmp_path / "builder")

        assert not (tmp_path / "where" / "node_modules").is_symlink()


class TestTheModelNeverEndsACard:
    """At the redo limit a model's word alone lets the work through (marcus#975)."""

    LIMIT = {
        "request_task_redo": {"success": False, "error": "max_redo_count_exceeded"},
        "request_task_decline": {"success": True, "status": "declined"},
    }

    def _verify(
        self, tmp_path: Path, review: Review, lander: FakeLander
    ) -> Tuple[Any, FakeAgent]:
        """Verify one card that the review rejects and the kernel will not redo."""
        agent = FakeAgent([ASSIGNED], replies=self.LIMIT)

        def check(repo: Path, plan: Plan) -> Verdict:
            passed = _passing(repo, plan)
            return replace(
                passed, passed=False, reasons=("It does not split",), review=review
            )

        return Verifier(agent, tmp_path, check, lander).verify_one(), agent

    def test_the_work_lands_and_the_card_closes(self, tmp_path: Path) -> None:
        """Its commands passed; only the model objected."""
        lander = FakeLander()

        outcome, agent = self._verify(tmp_path, OBJECTED, lander)

        assert (
            outcome.status,
            lander.landed,
            "request_task_decline" in _tools(agent),
        ) == (
            "passed",
            [("x", BASE, HEAD)],
            False,
        )

    def test_the_evidence_keeps_the_fault_and_says_why(self, tmp_path: Path) -> None:
        """A reader sees that the model was overruled, and over what."""
        _, agent = self._verify(tmp_path, OBJECTED, FakeLander())

        evidence = agent.reports[-1]["evidence"]
        assert (
            evidence["verdict"],
            len(evidence["review"]["faults"]),
            "most times allowed" in evidence["review"]["why"],
        ) == ("passed", 1, True)

    def test_failing_tests_still_end_it(self, tmp_path: Path) -> None:
        """The card's own tests are no opinion."""
        failed = Review("tests_failed", "failed", (FAULT,), sends_back=True)
        lander = FakeLander()

        outcome, _ = self._verify(tmp_path, failed, lander)

        assert (outcome.status, lander.landed) == ("declined", [])


class TestWhatTheReviewCost:
    """The board's ledger hears of it, against the check card."""

    COST = [{"seq": "s/m", "model": "m"}]

    def _verify(self, tmp_path: Path, replies: Dict[str, Any]) -> Tuple[Any, FakeAgent]:
        """Verify one card whose review cost something."""
        agent = FakeAgent(
            [ASSIGNED], replies={"request_task_redo": REDO_RESETS_Y, **replies}
        )
        outcome = Verifier(
            agent,
            tmp_path,
            check=_passing,
            lander=FakeLander(),
            take_costs=lambda: list(self.COST),
        ).verify_one()
        return outcome, agent

    def test_it_is_reported_while_the_card_is_held(self, tmp_path: Path) -> None:
        """The board charges a card only for the agent that holds it."""
        _, agent = self._verify(tmp_path, {})

        assert agent.calls[0] == (
            "report_cost",
            {"agent_id": "verifier", "task_id": "y", "cost": self.COST},
        )

    def test_a_refused_report_does_not_lose_the_verdict(self, tmp_path: Path) -> None:
        """The work was checked, whatever the ledger says."""
        outcome, _ = self._verify(tmp_path, {"report_cost": {"success": False}})

        assert outcome.status == "passed"

    def test_nothing_spent_is_nothing_reported(self, tmp_path: Path) -> None:
        """Without a review there is no call."""
        agent = FakeAgent([ASSIGNED])

        Verifier(agent, tmp_path, check=_passing, lander=FakeLander()).verify_one()

        assert "report_cost" not in _tools(agent)


@pytest.mark.parametrize(
    ("review", "said"),
    [
        (OVERRULED, "found 1 faults"),
        (Review("clear", "passed"), "found no fault"),
        (Review("not_done", "none", why="not signed in"), "Nobody reviewed"),
    ],
)
def test_the_close_says_what_the_review_came_to(
    tmp_path: Path, review: Review, said: str
) -> None:
    """In words, for whoever reads the board."""
    agent = FakeAgent([ASSIGNED])

    def check(repo: Path, plan: Plan) -> Verdict:
        return replace(_passing(repo, plan), review=review)

    Verifier(agent, tmp_path, check=check, lander=FakeLander()).verify_one()

    assert said in agent.reports[-1]["message"]


@pytest.mark.parametrize("asked", [[], ["--review", "--review-model", "m"]])
def test_a_review_has_to_be_asked_for(tmp_path: Path, asked: List[str]) -> None:
    """It spends somebody's subscription, so it is off unless switched on."""
    with (
        patch("marcus_software.kernel.open_agent", return_value=FakeAgent([])),
        patch.object(verifier, "ClaudeCode") as claude,
        patch.object(verifier.Verifier, "run", return_value=[]),
    ):
        verifier.main(
            ["--url", "u", "--project-id", "p", "--repo", str(tmp_path), *asked]
        )

    assert [call.kwargs for call in claude.call_args_list] == (
        [{"model": "m"}] if asked else []
    )
