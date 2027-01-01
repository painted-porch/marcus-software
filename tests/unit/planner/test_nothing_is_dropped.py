"""
Unit tests: what the model planned is on the board, whatever card it is on.

The model wrote nine cards for one part of a design and the planner kept the
first. What the other eight asked for was gone, and the plan was called complete
(painted-porch/marcus#1211).
"""

import json
import subprocess
from pathlib import Path
from typing import Any, Dict, List

import pytest

from marcus_software.planner.nlp_tools import NaturalLanguageProjectCreator, Plan
from tests import a_model

pytestmark = pytest.mark.unit

TODO = "docs/{}/todo-items-{}.md"
MODEL = TODO.format("specifications", "data-models")
API = TODO.format("api", "api-contracts")
DESIGN = TODO.format("architecture", "architecture")

#: The nine of the run of 2026-12-29, in short.
NINE = [
    ("Implement Todo Data Model", MODEL, "a todo has an id and a title"),
    ("Implement Todo Persistence", API, "todos are there after a restart"),
    ("Implement Add Todo", API, "add prints the new todo"),
    ("Implement List Todos", API, "list prints every todo"),
    ("Implement Mark Complete", API, "complete marks a todo as done"),
    ("Implement Delete Todo", API, "delete removes a todo"),
    ("Implement Filter by Status", API, "list can show only what is done"),
    ("Implement Command Line", DESIGN, "every command has a help text"),
    ("Implement Todo Tests", DESIGN, "every command has a test"),
]


def _card(name: str, file: str, criterion: str, **more: Any) -> Dict[str, Any]:
    return {
        "name": name,
        "description": f"What {name[10:].lower()} is for",
        "responsibility": f"owns {name[10:]}",
        "contract_file": file,
        "product_intent": f"People need {name[10:].lower()}",
        "provides": name[10:],
        "requires": "None",
        "estimated_minutes": 10,
        "acceptance_criteria": [criterion],
        **more,
    }


class _Model:
    """Finds ``domains`` and writes ``cards`` for them."""

    def __init__(self) -> None:
        self.domains: List[str] = ["Todo Items"]
        self.cards: List[Any] = [_card(*nine) for nine in NINE]
        self.others: Dict[str, Any] = {}

    def answer(self, operation: Any, prompt: str) -> str:
        """Answer the two questions these tests are about."""
        if operation == "discover_domains":
            ids = [feature[0] for feature in a_model.FEATURES]
            count = len(self.domains)
            return json.dumps(
                {
                    "domains": [
                        {"name": name, "feature_ids": ids[n::count], "rationale": "-"}
                        for n, name in enumerate(self.domains)
                    ]
                }
            )
        if operation == "generate_contracts":
            return json.dumps({"tasks": self.cards})
        if operation in self.others:
            return json.dumps(self.others[operation])
        return self.real(operation, prompt)

    real: Any = staticmethod(a_model.answer)


@pytest.fixture
def model(monkeypatch: pytest.MonkeyPatch) -> _Model:
    """The model of the whole plan, with one domain and nine cards."""
    monkeypatch.setattr(
        subprocess, "run", lambda *a, **_: subprocess.CompletedProcess(a, 0, b"", b"")
    )
    made = _Model()
    monkeypatch.setattr(a_model, "answer", made.answer)
    a_model.install(monkeypatch)
    return made


async def _plan(root: Path) -> Plan:
    return await NaturalLanguageProjectCreator().plan(
        a_model.DESCRIPTION, "Todo", str(root), {"decomposer": "contract_first"}
    )


def _by_name(plan: Plan) -> Dict[str, Any]:
    return {card["name"]: card for card in plan.specs}


async def test_nine_cards_of_one_domain_are_one_card_that_asks_for_all(
    tmp_path: Path, model: _Model
) -> None:
    """One builder has the domain's code, and is told of all nine parts."""
    cards = _by_name(await _plan(tmp_path))
    card = cards["Implement Todo Items"]

    assert not {name for name, *_ in NINE} & set(cards)
    for name, _, criterion in NINE:
        assert f"{name}: What {name[10:].lower()} is for" in card["description"]
        assert criterion in card["acceptance_criteria"]
    assert card["description"].startswith("All of Todo Items, in 9 parts: Todo Data")
    assert card["estimated_hours"] == 1.5
    assert "People need add todo. People need list todos." in card["description"]


async def test_the_reply_says_how_many_cards_the_model_wrote(
    tmp_path: Path, model: _Model
) -> None:
    """And which of them are a part of another card now."""
    plan = await _plan(tmp_path)

    assert plan.cards_written == 9
    assert plan.cards_joined == [name for name, *_ in NINE[1:]]


async def test_a_card_that_asks_for_nothing_new_leaves_no_trace(
    tmp_path: Path, model: _Model
) -> None:
    """A real duplicate changes nothing, not even the card's name."""
    model.cards = [model.cards[2], {**model.cards[2], "contract_file": DESIGN}]
    card = _by_name(await _plan(tmp_path))["Implement Add Todo"]

    assert card["description"].startswith("What add todo is for\n\n<!--")
    assert card["acceptance_criteria"].count("add prints the new todo") == 1


async def test_a_domain_asked_for_twice_is_one_card_whatever_the_number(
    tmp_path: Path, model: _Model
) -> None:
    """Two cards for two domains were not looked at: both could be of one."""
    model.domains = ["Todo Items", "Reports"]
    model.cards = model.cards[:2]
    cards = _by_name(await _plan(tmp_path))

    assert "Implement Todo Items" in cards
    assert "Implement Todo Persistence" not in cards


def _two_domains(model: _Model, *more: Dict[str, Any]) -> None:
    model.domains = ["Game Engine", "Game Presentation"]
    model.cards = [
        _card(f"Implement {n}", f"docs/api/{f}-api-contracts.md", f"{n} works")
        for n, f in (("Engine", "game-engine"), ("Screen", "game-presentation"))
    ] + list(more)


async def test_what_joins_two_domains_is_asked_of_the_card_that_joins_them(
    tmp_path: Path, model: _Model
) -> None:
    """The engine's builder has no screen yet, and would write one."""
    _two_domains(
        model,
        _card(
            "Integrate Engine and Presentation",
            "docs/architecture/game-engine-architecture.md",
            "the screen follows the engine",
        ),
    )
    plan = await _plan(tmp_path)
    cards = _by_name(plan)
    (joins,) = [card for name, card in cards.items() if name.startswith("Compose")]

    assert "Integrate Engine and Presentation: What" in joins["description"]
    assert "Why: People need " in joins["description"]
    assert "the screen follows the engine" in joins["acceptance_criteria"]
    assert "Integrate" not in cards["Implement Engine"]["description"]
    assert "Integrate Engine and Presentation" not in cards
    assert plan.cards_joined == ["Integrate Engine and Presentation"]


async def test_a_card_of_no_domain_stays_and_waits_for_the_domains(
    tmp_path: Path, model: _Model
) -> None:
    """It was dropped. It names no place, so nobody may work beside it."""
    _two_domains(model, _card("Implement High Scores", "", "ten scores are kept"))
    card = _by_name(await _plan(tmp_path))["Implement High Scores"]

    assert {"Implement Engine", "Implement Screen"} <= set(card["depends_on"])
    assert card["acceptance_criteria"][0] == "ten scores are kept"
    assert "do not write it again" in card["description"]


async def test_a_missing_function_is_not_asked_of_the_shared_setup(
    tmp_path: Path, model: _Model
) -> None:
    """The setup was first in the list, so it got all of them (2026-12-29)."""
    model.cards = model.cards[:1]
    model.others["outcome_gap_fill"] = {
        "tasks": [
            {
                "name": "Implement Printing",
                "description": "Print every todo",
                "responsibility": f"implements Print from {API}",
            }
        ]
    }
    cards = _by_name(await _plan(tmp_path))
    asked = {
        name: " ".join(card.get("completion_criteria", []))
        for name, card in cards.items()
    }

    assert "Implement Printing" not in asked["Project Setup"]
    assert "Implement Printing" in asked["Implement Todo Data Model"]


async def test_a_missing_function_is_asked_of_the_domain_it_names(
    tmp_path: Path, model: _Model
) -> None:
    """And not of the first card."""
    _two_domains(model)
    model.others["outcome_gap_fill"] = {
        "tasks": [
            {
                "name": "Implement Printing",
                "description": "Print the board",
                "responsibility": "implements Print from "
                "game-presentation-api-contracts.md",
            }
        ]
    }
    cards = _by_name(await _plan(tmp_path))
    criteria = cards["Implement Screen"]["completion_criteria"]

    assert any("Implement Printing" in criterion for criterion in criteria)
