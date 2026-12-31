"""
Integration tests: a described project gets on a real Marcus board.

The planner runs whole, on a model whose answers are fixed, so this costs
nothing. The server is the one from ``conftest.py``. Its board, history and
costs are then read as an agent would read them.

The planner needs kernel contract 5.0.0. On an older kernel these tests are
skipped, but for the one of what it says there.
"""

import json
import os
import re
from pathlib import Path
from typing import Any, Dict, List

import pytest
from marcus_toolkit import server as kernel_server

from marcus_software.kernel import Board, open_board
from marcus_software.planner import __main__ as command
from marcus_software.planner import costs
from tests import a_model

pytestmark = pytest.mark.integration

CHECKS = {"verification_cards": {"commands": ["pytest -q"]}}


def _contract() -> tuple[int, ...]:
    """Read the version in the checkout; the server does not say it."""
    source = Path(os.environ["MARCUS_CHECKOUT"], "src/marcus_mcp/kernel_contract.py")
    stated = re.search(r'KERNEL_CONTRACT_VERSION = "([\d.]+)"', source.read_text())
    assert stated
    return tuple(int(part) for part in stated[1].split("."))


class _Project:
    """One project the command made, and what Marcus says of it."""

    def __init__(self, board: Board, reply: Dict[str, Any], root: Path) -> None:
        self.board, self.reply, self.root = board, reply, root
        self.id = str(reply["project_id"])

    def history(self, what: str) -> List[Dict[str, Any]]:
        """Marcus's record of the project."""
        asked = {"project_id": self.id, "query_type": what}
        return list(self.board.call("query_project_history", asked)["data"])

    def cards(self) -> Dict[str, Dict[str, Any]]:
        """The project's cards, by name."""
        return {card["name"]: card for card in self.history("tasks")}

    def build(self, count: int) -> Dict[str, Dict[str, Any]]:
        """Take and finish cards as an agent does; return what it was given."""
        me = {"agent_id": "builder"}
        self.board.call(
            "register_agent",
            {**me, "name": "B", "role": "Developer", "project_id": self.id},
        )
        given = {}
        for _ in range(count):
            task = self.board.call("request_next_task", me)["task"]
            given[task["name"]] = task
            done = self.board.call(
                "report_task_progress",
                {**me, "task_id": task["id"], "status": "completed", "progress": 100},
            )
            assert done["success"], done
        return given

    def context(self, card: str) -> Dict[str, Any]:
        """What an agent is told that takes the card."""
        asked = {"task_id": self.cards()[card]["task_id"]}
        return dict(self.board.call("get_task_context", asked)["context"])


@pytest.fixture
def plan(
    running_kernel: kernel_server.ServerUnderTest,
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
    capsys: Any,
) -> Any:
    """Run the command, as a user would, and return its project."""
    a_model.install(monkeypatch)
    monkeypatch.setattr(costs, "_calls", costs.Calls())

    def run(*target: str, **options: Any) -> _Project:
        if _contract() < (5, 0, 0):
            pytest.skip("the planner needs kernel contract 5.0.0")
        root = tmp_path / "work"
        capsys.readouterr()
        status = command.main(
            ["--url", running_kernel.url, *target, "--project-root", str(root)]
            + ["--options", json.dumps(options), a_model.DESCRIPTION]
        )
        reply = json.loads(capsys.readouterr().out)
        assert status == 0, reply
        return _Project(open_board(running_kernel.url), reply, root)

    return run


@pytest.mark.parametrize("strategy", ["feature_based", "contract_first"])
def test_every_planned_card_is_on_the_board(plan: Any, strategy: str) -> None:
    """With a check for each that makes code, and nothing to warn of."""
    project = plan("--name", f"new {strategy}", decomposer=strategy, **CHECKS)
    cards = project.cards()

    assert "warnings" not in project.reply
    assert project.reply["planned"]["strategy"] == strategy
    assert (
        sum(name.startswith("Implement") for name in cards)
        == sum(name.startswith("Verify: Implement") for name in cards)
        > 1
    )


def test_all_that_the_model_planned_is_asked_of_somebody(
    plan: Any, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Three cards for each domain: what a builder is given names all three."""
    real = a_model.answer

    def answer(operation: Any, prompt: str) -> str:
        given = real(operation, prompt)
        if operation != "generate_contracts":
            return given
        cards = [
            {
                **card,
                "name": f"{card['name']} {step}",
                "description": f"People can {step} in {card['name']}",
                "acceptance_criteria": [f"{step} works in {card['name']}"],
            }
            for card in json.loads(given)["tasks"]
            for step in ("add", "list", "delete")
        ]
        return json.dumps({"tasks": cards})

    monkeypatch.setattr(a_model, "answer", answer)
    project = plan("--name", "nine", decomposer="contract_first")
    counted = project.reply["planned"]["cards"]
    given = project.build(3)

    for domain in ("Implement Accounts", "Implement Card Management"):
        told = json.dumps(given[domain])
        for step in ("add", "list", "delete"):
            assert re.search(rf"People can {step} in Implement part \d", told)
            assert re.search(rf"{step} works in Implement part \d", told)
    assert (counted["written_by_the_model"], len(counted["joined_to_another"])) == (
        6,
        4,
    )
    # Marcus adds a card of its own, about the project.
    assert counted["sent_to_the_board"] == len(project.reply["task_ids"]) - 1


def test_a_builder_is_pointed_to_the_designs(plan: Any) -> None:
    """The documents, with how to use them, and the decisions behind them."""
    project = plan("--name", "designs", decomposer="feature_based")
    card = next(n for n in project.cards() if n.startswith("Implement Card board"))
    papers = {a["filename"]: a for a in project.context(card)["artifacts"]}

    contracts = next(n for n in papers if n.endswith("interface-contracts.md"))
    assert papers[contracts]["usage_guidance"].startswith("COORDINATION REFERENCE")
    assert {a["agent_id"] for a in project.history("artifacts")} == {
        f"planner-{project.id}"
    }
    assert {d["what"] for d in project.history("decisions")} == {
        "Keep cards in one table"
    }


def test_work_is_added_to_a_project_that_is_not_open(plan: Any) -> None:
    """Its cards, designs and author are that project's, not the open one's."""
    first = plan("--name", "first", decomposer="feature_based")
    before = set(first.cards())
    papers = len(first.history("artifacts"))
    other = plan("--name", "second", decomposer="feature_based")
    others = set(other.cards())

    more = plan("--add-to", first.id, decomposer="feature_based")

    assert set(more.cards()) > before
    assert len(more.history("artifacts")) > papers
    assert set(other.cards()) == others


def test_what_the_planning_cost_is_on_record(
    plan: Any, running_kernel: kernel_server.ServerUnderTest
) -> None:
    """Under the project, and by no call that Marcus made."""
    project = plan("--name", "costs", decomposer="feature_based")
    spent = project.board.call("get_cost_summary", {"project_id": project.id})

    calls = spent["totals"]["events"]
    assert calls > 5 and spent["totals"]["total_tokens"] == calls * 110
    assert kernel_server.model_calls_in_log(running_kernel.log_path) == 0


def test_an_older_kernel_is_told_apart_before_a_model_is_asked(
    running_kernel: kernel_server.ServerUnderTest,
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
    capsys: Any,
) -> None:
    """It says no version. Any kernel does for this: the version is taken away."""
    asked = a_model.install(monkeypatch)
    call = Board.call

    def without_version(self: Board, name: str, arguments: Any = None) -> Any:
        reply = call(self, name, arguments)
        return {k: v for k, v in reply.items() if k != "contract_version"}

    monkeypatch.setattr(Board, "call", without_version)
    status = command.main(
        ["--url", running_kernel.url, "--name", "x", "--project-root", str(tmp_path)]
        + [a_model.DESCRIPTION]
    )

    assert (status, asked) == (1, [])
    assert "Update Marcus" in json.loads(capsys.readouterr().out)["error"]
