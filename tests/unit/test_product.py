"""
Unit tests: what the builder says starts its product, and who is at fault when
a check cannot be made (painted-porch/marcus#980). No process is started.
"""

from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import pytest

from marcus_software.commands import CannotCheck, CheckResult, missing_program
from marcus_software.landing import Landing
from marcus_software.product import Start, starts_in
from marcus_software.verifier import (
    Plan,
    PlanError,
    Verdict,
    Verifier,
    check_work,
    plan_for,
)

from .test_verifier import (
    ASSIGNED,
    HEAD,
    PRODUCT,
    FakeAgent,
    FakeGit,
    FakeLander,
    _passing,
    _product_task,
    _runner,
)

pytestmark = pytest.mark.unit

PARKED = {"success": True, "status": "parked", "retry_after_seconds": 300}
DISK_FULL = CannotCheck("the disk is full", "make room")


class TestReadingTheEvidence:
    """``starts_in`` reads what the handoff copied from the builder's close."""

    @pytest.mark.parametrize(
        ("inputs", "expected"),
        [
            ({}, ()),
            ({"start_command": None, "verifications": None}, ()),
            ({"start_command": " npm run check "}, (Start("npm run check"),)),
            (
                {"start_command": "npm start", "readiness_probe": "curl -f :3000"},
                (Start("npm start", "curl -f :3000"),),
            ),
            (
                {
                    "start_command": "a",
                    "verifications": [
                        {"name": "again", "command": "a"},
                        {"command": "b", "readiness_probe": "p"},
                    ],
                },
                (Start("a"), Start("b", "p")),
            ),
        ],
    )
    def test_each_way_is_read_once(
        self, inputs: Dict[str, Any], expected: Tuple[Start, ...]
    ) -> None:
        """Nothing named is no way; the same command twice is one."""
        assert starts_in(inputs) == expected

    @pytest.mark.parametrize(
        "inputs",
        [
            {"start_command": ["npm", "start"]},
            {"start_command": "npm start", "readiness_probe": 3000},
            {"verifications": "npm test"},
            {"verifications": ["npm test"]},
            {"verifications": [{"name": "no command"}]},
        ],
    )
    def test_what_cannot_be_read_goes_back_to_the_builder(
        self, inputs: Dict[str, Any]
    ) -> None:
        """It is the builder's evidence, so a redo can put it right."""
        task = _product_task(verification_commands=[], commit=HEAD, **inputs)

        with pytest.raises(PlanError) as refused:
            plan_for(task)

        assert refused.value.fault == "builder"

    def test_only_the_product_check_starts_the_product(self) -> None:
        """The handoff carries evidence further down than the card it is for."""
        inputs = {"start_command": "npm start"}
        product = _product_task(verification_commands=[], commit=HEAD, **inputs)
        other = {**product, "task_type": "verify-documentation"}

        assert (len(plan_for(product).starts), plan_for(other).starts) == (1, ())


class TestTheProductIsStarted:
    """``check_work`` starts it after setup's commands, and never instead."""

    def _check(
        self, codes: Dict[str, int], starts: Tuple[Start, ...], folder: str = "/b"
    ) -> Tuple[Verdict, List[str]]:
        git = FakeGit()
        git.folders = {"marcus/a": Path(folder)}
        seen: List[str] = []

        def start(one: Start, where: Path) -> CheckResult:
            seen.append(one.command)
            code = codes.get(one.command, 0)
            return CheckResult(one.command, code, 0.1, "", by_builder=True)

        plan = Plan("y", HEAD, None, ("npm test",), branch="marcus/a", starts=starts)
        verdict = check_work(
            Path("/repo"), plan, git=git, run=_runner(codes), start=start
        )
        return verdict, seen

    def test_setups_command_still_decides(self) -> None:
        """An easy start command does not buy a pass."""
        verdict, _ = self._check({"npm test": 1}, (Start("true"),))

        assert (verdict.passed, verdict.reasons) == (
            False,
            ("'npm test' exited 1",),
        )

    def test_a_product_that_does_not_start_fails(self) -> None:
        """The tests pass and the product does not run: the case this is for."""
        verdict, seen = self._check({"npm start": 1}, (Start("npm start"),))

        assert (verdict.passed, seen, verdict.reasons) == (
            False,
            ["npm start"],
            ("'npm start' exited 1",),
        )

    def test_the_evidence_says_who_named_each_command(self) -> None:
        """A reader can tell the contract's checks from the builder's."""
        verdict, _ = self._check({}, (Start("npm start"),))

        checks = verdict.to_evidence()["checks"]
        assert [c.get("named_by") for c in checks] == [None, "builder"]

    @pytest.mark.parametrize("folder", ["/repo", "/run/worktrees/a"])
    def test_a_command_that_goes_to_a_folder_of_the_project_is_not_run(
        self, folder: str
    ) -> None:
        """It would start what is there, and not the commit that lands."""
        verdict, seen = self._check(
            {}, (Start(f"cd {folder} && npm start"),), "/run/worktrees/a"
        )

        assert (verdict.passed, seen, "clean checkout" in verdict.reasons[0]) == (
            False,
            [],
            True,
        )


class TestWhoseFaultItIs:
    """The machine's faults are not sent back to a builder."""

    @pytest.mark.parametrize(
        ("command", "output", "missing"),
        [
            ("no-such-tool --all", "/bin/sh: no-such-tool: command not found", True),
            ("no-such-tool --all", "/bin/sh: 1: no-such-tool: not found", True),
            ("a; no-such-tool", "bash: line 1: no-such-tool: command not found", True),
            (
                "/opt/none/python -m x",
                "sh: /opt/none/python: No such file or directory",
                True,
            ),
            ("npm test", "sh: no-such-tool: command not found", False),
            (
                "npm run no-such-tool",
                "sh: no-such-tool: command not found",
                False,
            ),
            (
                "if [ -f x ]; then A=1 no-such-tool; fi",
                "/bin/sh: no-such-tool: command not found",
                True,
            ),
            (
                "cat < no-such-tool",
                "sh: no-such-tool: command not found",
                False,
            ),
            ("./run.sh", "/bin/sh: ./run.sh: No such file or directory", False),
        ],
    )
    def test_a_program_that_setups_command_names(
        self, command: str, output: str, missing: bool
    ) -> None:
        """Missing here, it is the machine's; inside the project, the project's."""
        found = missing_program(CheckResult(command, 127, 0.1, output))

        assert (found is not None) is missing

    def test_another_exit_status_says_nothing_about_programs(self) -> None:
        """A test that prints the words is still a failed test."""
        output = "sh: no-such-tool: command not found"

        assert missing_program(CheckResult("no-such-tool", 1, 0.1, output)) is None

    def test_a_missing_program_stops_the_check(self) -> None:
        """No verdict is given on work that nothing has looked at."""

        def run(command: str, cwd: Path, timeout: float) -> CheckResult:
            return CheckResult(command, 127, 0.1, "/bin/sh: no-tool: command not found")

        git = FakeGit()
        with pytest.raises(CannotCheck) as problem:
            check_work(
                Path("/repo"), Plan("y", HEAD, None, ("no-tool",)), git=git, run=run
            )

        assert ("no-tool" in problem.value.operator_action, len(git.removed)) == (
            True,
            1,
        )


class _Check:
    """A check that cannot be made a number of times, and then passes."""

    def __init__(self, times: int) -> None:
        self.times = times

    def __call__(self, repo: Path, plan: Plan) -> Verdict:
        if self.times:
            self.times -= 1
            raise DISK_FULL
        return _passing(repo, plan)


class TestWaitingForAPerson:
    """The verifier keeps its card and tries again (marcus#979)."""

    def _verifier(
        self,
        reply: Optional[Dict[str, Any]],
        times: int = 0,
        lander: Optional[FakeLander] = None,
    ) -> Tuple[Verifier, FakeAgent, List[float]]:
        agent = FakeAgent([ASSIGNED], {"request_task_park": reply} if reply else None)
        slept: List[float] = []
        worker = Verifier(
            agent,
            Path("/repo"),
            _Check(times),
            lander or FakeLander(),
            sleep=slept.append,
        )
        return worker, agent, slept

    def test_it_parks_the_card_until_the_check_can_be_made(self) -> None:
        """Twice the disk is full, then the card closes as usual."""
        worker, agent, slept = self._verifier(PARKED, times=2)

        outcome = worker.verify_one()

        parked = [args for tool, args in agent.calls if tool == "request_task_park"]
        assert (outcome.status, slept, parked[0], len(parked)) == (
            "passed",
            [300.0, 300.0],
            {
                "agent_id": "verifier",
                "task_id": "y",
                "reason": "the disk is full",
                "operator_action": "make room",
            },
            2,
        )

    def test_nothing_is_sent_back(self) -> None:
        """The builder keeps its attempts."""
        worker, agent, _ = self._verifier(PARKED, times=1)

        worker.verify_one()

        assert "request_task_redo" not in [tool for tool, _ in agent.calls]

    def test_work_that_cannot_land_waits_too(self) -> None:
        """``main`` cannot be moved until somebody puts the repository right."""

        class Second(FakeLander):
            def land(self, card: str, baseline: Optional[str], commit: str) -> Landing:
                super().land(card, baseline, commit)
                stuck = Landing("failed", detail="main is locked")
                return stuck if len(self.landed) == 1 else self.landing

        worker, agent, slept = self._verifier(PARKED, lander=Second())

        outcome = worker.verify_one()

        assert (outcome.status, slept, agent.reports[-1]["status"]) == (
            "passed",
            [300.0],
            "completed",
        )

    def test_a_board_without_the_tool_stops_the_run_and_says_why(self) -> None:
        """Before contract 2.23.0: the reason is on the card's progress."""
        worker, agent, slept = self._verifier(
            {"rpc_error": "Unknown tool: request_task_park"}, times=1
        )

        outcomes = worker.run()

        assert (
            [o.status for o in outcomes],
            slept,
            "make room" in agent.reports[0]["message"],
        ) == (["cannot_check"], [], True)

    def test_a_card_that_is_no_longer_its_own_is_let_go(self) -> None:
        """Another verifier has it by now, or it was sent back."""
        worker, agent, slept = self._verifier(
            {"success": False, "error": "not_task_holder"}, times=1
        )

        outcome = worker.verify_one()

        assert (outcome.status, agent.task, slept, agent.reports) == (
            "claim_lost",
            None,
            [],
            [],
        )


def test_a_product_nobody_else_started_is_said_to_be() -> None:
    """The integration card named no command: the close does not hide it."""
    agent = FakeAgent([PRODUCT])

    Verifier(agent, Path("/repo"), _passing, FakeLander()).verify_one()

    assert "Nobody but its builder has started" in agent.reports[0]["message"]
