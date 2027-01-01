"""Unit tests for how a plan gets on a Marcus board (``on_the_board``)."""

import asyncio
from typing import Any, Dict, List, Optional, Tuple
from unittest.mock import AsyncMock

import pytest

from marcus_software.kernel import MarcusClientError
from marcus_software.planner.costs import get_recorder
from marcus_software.planner.nlp_tools import Plan
from marcus_software.planner.on_the_board import (
    NotOnTheBoard,
    add_to_project,
    make_project,
)

pytestmark = pytest.mark.unit

SPECS = [
    {"name": "Design it", "task_type": "design-record", "status": "done"},
    {"name": "Build it", "depends_on": ["Design it"]},
]
DOCUMENT = {
    "filename": "it.md",
    "content": "How it works",
    "artifact_type": "design",
    "description": "The design",
    "artifact_role": "implementation_spec",
}
DECISIONS = [
    {"what": "One file", "why": "it is small", "impact": "every command"},
    {"what": "No reason given"},
]


class _Planner:
    """Has its plan ready; ``paid`` says that it asks a model once."""

    def __init__(self, paid: bool = False) -> None:
        self.asked: Dict[str, Any] = {}
        self.paid = paid

    async def plan(
        self,
        description: str,
        project_name: str,
        project_root: str,
        options: Optional[Dict[str, Any]] = None,
        names_in_use: Optional[Any] = None,
    ) -> Plan:
        self.asked = {"name": project_name, "in use": names_in_use, "options": options}
        if self.paid:
            get_recorder().record_planner_call(operation="ask", provider="p", model="m")
        design = {"artifacts": [DOCUMENT], "decisions": DECISIONS}
        return Plan([dict(s) for s in SPECS], "feature_based", {"Design it": design})


class _Marcus:
    """Notes every call, and answers what the test says."""

    def __init__(self, **answers: Any) -> None:
        self.calls: List[Tuple[str, Dict[str, Any]]] = []
        self.answers = {
            "ping": {"success": True, "contract_version": "5.0.0"},
            "create_project": {"success": True, "project_id": "p-1", "task_ids": []},
            "create_tasks": {"success": True, "tasks": []},
            "get_project_status": {
                "success": True,
                "project": {"name": "Cards - Main Board"},
            },
            "query_project_history": {"success": True, "data": [{"name": "Old card"}]},
            **answers,
        }

    def call(self, name: str, arguments: Optional[Dict[str, Any]] = None) -> Any:
        self.calls.append((name, arguments or {}))
        answer = self.answers.get(name, {"success": True})
        if isinstance(answer, Exception):
            raise answer
        return answer

    def asked(self, name: str) -> Dict[str, Any]:
        """What the one call of this tool was given."""
        (given,) = [arguments for tool, arguments in self.calls if tool == name]
        return given


def _make(marcus: Any, paid: bool = False, **options: Any) -> Any:
    return make_project(marcus, _Planner(paid), "Build it", "Cards", "/work", options)


def test_the_cards_go_with_the_options_they_came_with() -> None:
    """Marcus gets a list of ready-made cards, as from any extension."""
    marcus = _Marcus()

    reply = _make(marcus, verification_cards={"commands": ["pytest"]})

    sent = marcus.asked("create_project")
    assert (sent["project_name"], sent["description"]) == ("Cards", "Build it")
    assert sent["options"]["verification_cards"] == {"commands": ["pytest"]}
    assert [card["name"] for card in sent["options"]["tasks"]] == [
        "Design it",
        "Build it",
    ]
    assert (reply["project_id"], reply["planned"]["strategy"]) == (
        "p-1",
        "feature_based",
    )


def test_the_reply_says_what_became_of_the_models_cards() -> None:
    """Nine written and one kept was only in the log (painted-porch/marcus#1211)."""
    planner = _Planner()
    plan = asyncio.run(planner.plan("", "", ""))
    plan.cards_written, plan.cards_joined = 2, ["Implement List"]
    planner.plan = AsyncMock(return_value=plan)  # type: ignore[method-assign]

    reply = make_project(_Marcus(), planner, "Build it", "Cards", "/work")

    assert reply["planned"]["cards"] == {
        "written_by_the_model": 2,
        "joined_to_another": ["Implement List"],
        "sent_to_the_board": 2,
    }


def test_marcus_hears_which_way_the_cards_were_planned() -> None:
    """Not the way that was asked for: that one can fall back."""
    marcus = _Marcus()

    _make(marcus, decomposer="contract_first")

    assert marcus.asked("create_project")["options"]["decomposer"] == "feature_based"


@pytest.mark.parametrize("version", ["4.3.0", None])
@pytest.mark.parametrize("task", [make_project, add_to_project])
def test_a_marcus_that_is_too_old_is_no_reason_to_ask_a_model(
    version: Any, task: Any
) -> None:
    """It would refuse the cards once they were paid for."""
    said = {"success": True, **({"contract_version": version} if version else {})}
    marcus, planner = _Marcus(ping=said), _Planner()

    with pytest.raises(NotOnTheBoard, match="5.0.0.*(4.3.0|older)"):
        task(marcus, planner, "Build it", "Cards", "/work")

    assert (planner.asked, [tool for tool, _ in marcus.calls]) == ({}, ["ping"])


@pytest.mark.parametrize("version", ["5.0.0", "5.12.1", "6.0.0"])
def test_a_newer_marcus_is_fine(version: str) -> None:
    """What it takes from a planner is only ever added to."""
    marcus = _Marcus(ping={"success": True, "contract_version": version})

    assert _make(marcus)["success"] is True


def test_a_design_is_filed_on_its_own_card() -> None:
    """By the id the planner gave it, in its project, with how to use it."""
    marcus = _Marcus()

    _make(marcus)

    cards = marcus.asked("create_project")["options"]["tasks"]
    filed = marcus.asked("log_artifact")
    assert "id" not in cards[1]
    assert filed["task_id"] == cards[0]["id"] == marcus.asked("log_decision")["task_id"]
    assert (filed["project_root"], filed["agent_id"]) == ("/work", "planner-p-1")
    assert filed["guidance"].startswith("IMPLEMENTATION GUIDE")


def test_only_a_decision_with_its_reason_is_filed() -> None:
    """In the words Marcus takes a reason and an impact from."""
    marcus = _Marcus()

    _make(marcus)

    assert marcus.asked("log_decision")["decision"] == (
        "One file because it is small. This affects every command"
    )


def test_what_the_planning_cost_is_reported_once() -> None:
    """As a planner's, which holds no card."""
    marcus, again = _Marcus(), _Marcus()

    _make(marcus, paid=True)
    _make(again)

    given = marcus.asked("report_cost")
    assert (given["controller"], [c["api"] for c in given["cost"]]) == (True, ["ask"])
    assert "report_cost" not in [tool for tool, _ in again.calls]


def test_what_could_not_be_reported_stays_with_its_project() -> None:
    """It was charged to the next project the process planned."""
    refusing = _Marcus(register_agent={"success": False, "error": "full"})
    later = _Marcus()

    reply = _make(refusing, paid=True)
    _make(later)

    assert [call["api"] for call in reply["cost"]] == ["ask"]
    assert "report_cost" not in [tool for tool, _ in later.calls]


def test_a_refused_cost_report_does_not_keep_the_designs_back() -> None:
    """The agents need them; the costs are in the reply."""
    marcus = _Marcus(report_cost={"success": False, "error": "full"})

    reply = _make(marcus, paid=True)

    assert marcus.asked("log_artifact")["filename"] == "it.md"
    assert len(reply["cost"]) == 1 and "``cost``" in reply["warnings"][0]


def test_a_document_that_fails_does_not_lose_the_costs() -> None:
    """They are reported first."""
    marcus = _Marcus(log_artifact=MarcusClientError("gone"))

    reply = _make(marcus, paid=True)

    assert len(marcus.asked("report_cost")["cost"]) == 1
    assert "cost" not in reply


def test_a_plan_that_failed_is_not_charged_to_the_next_project() -> None:
    """Whoever asked for it can take its calls, until the next plan starts."""
    with pytest.raises(NotOnTheBoard):
        _make(_Marcus(create_project={"success": False, "error": "no"}), paid=True)
    left = list(get_recorder().made)
    marcus = _Marcus()

    _make(marcus)

    assert [call["api"] for call in left] == ["ask"]
    assert "report_cost" not in [tool for tool, _ in marcus.calls]


def test_work_is_added_to_the_project_that_is_there() -> None:
    """Under the name it was made by, and with no name used twice."""
    marcus, planner = _Marcus(), _Planner()

    add_to_project(marcus, planner, "Add it", "p-1", "/work")  # type: ignore[arg-type]

    sent = marcus.asked("create_tasks")
    assert (planner.asked["name"], planner.asked["in use"]) == ("Cards", ["Old card"])
    assert (sent["project_id"], len(sent["options"]["tasks"])) == ("p-1", 2)
    assert marcus.asked("log_artifact")["agent_id"] == "planner-p-1"


@pytest.mark.parametrize(
    "error", ["no room", {"message": "no room", "code": "X"}], ids=["text", "object"]
)
def test_a_refusal_is_told_in_marcuss_words(error: Any) -> None:
    """Nothing is filed for a project that is not there."""
    marcus = _Marcus(create_project={"success": False, "error": error})

    with pytest.raises(NotOnTheBoard, match="refused the cards: no room"):
        _make(marcus)

    assert [tool for tool, _ in marcus.calls] == ["ping", "create_project"]


def test_an_unknown_project_is_no_reason_to_ask_a_model() -> None:
    """It costs money, and the cards would have nowhere to go."""
    marcus = _Marcus(get_project_status={"success": False, "error": "unknown"})
    planner = _Planner()

    with pytest.raises(NotOnTheBoard):
        add_to_project(marcus, planner, "Add it", "p-2", "/work")  # type: ignore[arg-type]

    assert planner.asked == {}


@pytest.mark.parametrize(
    ("answers", "told"),
    [
        ({"log_artifact": {"success": False, "error": "full"}}, "it.md"),
        ({"log_decision": {"success": False, "error": "full"}}, "One file"),
        ({"register_agent": {"success": False, "error": "full"}}, "full"),
        ({"register_agent": MarcusClientError("gone")}, "gone"),
    ],
)
def test_what_cannot_be_filed_is_a_warning(answers: Any, told: str) -> None:
    """The cards are on the board, and Marcus's own warnings stay."""
    created = {"success": True, "project_id": "p-1", "warnings": ["Marcus says so"]}

    reply = _make(_Marcus(create_project=created, **answers))

    assert reply["success"] is True
    assert reply["warnings"][0] == "Marcus says so"
    assert told in reply["warnings"][1] and "/work/docs" in reply["warnings"][1]
