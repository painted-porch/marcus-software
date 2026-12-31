"""
Unit tests: a description becomes a list of cards, through all of the planner.

The other tests of the planner stop at one of its stages. This one has caught
what they could not (painted-porch/marcus#1235).
"""

import json
import subprocess
from pathlib import Path
from typing import Any, Dict, List

import pytest

from marcus_software.planner.errors import BusinessLogicError
from marcus_software.planner.nlp_tools import NaturalLanguageProjectCreator, Plan
from marcus_software.planner.planned_cards import names_apart
from tests import a_model

pytestmark = pytest.mark.unit

#: What a seed spec may hold (kernel contract 4.3.0, section 4).
KEYS = set(
    "name description id task_type inputs depends_on labels priority "
    "estimated_hours completion_criteria acceptance_criteria source_type "
    "source_context status".split()
)


@pytest.fixture(autouse=True)
def model(monkeypatch: pytest.MonkeyPatch) -> Any:
    """The model that answers, and no git for the first files' commit."""
    monkeypatch.setattr(
        subprocess, "run", lambda *a, **_: subprocess.CompletedProcess(a, 0, b"", b"")
    )
    return a_model.install(monkeypatch)


async def _plan(root: Path, **options: Any) -> Plan:
    planner = NaturalLanguageProjectCreator(options.get("complexity", "standard"))
    return await planner.plan(a_model.DESCRIPTION, "Cards", str(root), options)


@pytest.mark.parametrize("strategy", ["feature_based", "contract_first"])
@pytest.mark.parametrize("complexity", ["prototype", "standard", "enterprise"])
async def test_the_plan_can_be_sent_to_marcus(
    tmp_path: Path, strategy: str, complexity: str
) -> None:
    """Plain data, with the keys Marcus knows, and every dependency in it."""
    plan = await _plan(tmp_path, decomposer=strategy, complexity=complexity)
    names = [card["name"] for card in plan.specs]
    waits = {dep for card in plan.specs for dep in card.get("depends_on", [])}

    assert plan.made_by == strategy
    assert json.loads(json.dumps(plan.specs)) == plan.specs
    assert set().union(*plan.specs) <= KEYS
    assert len(set(names)) == len(names) and waits <= set(names)
    assert max(len(json.dumps(c.get("source_context"))) for c in plan.specs) < 1000


async def test_every_card_can_be_reached(tmp_path: Path) -> None:
    """A circle would leave cards that nobody can ever start."""
    plan = await _plan(tmp_path)
    left: Dict[str, Any] = {
        card["name"]: set(card.get("depends_on", [])) for card in plan.specs
    }

    while free := [name for name, waits in left.items() if not waits & set(left)]:
        for name in free:
            del left[name]

    assert left == {}


async def test_what_a_user_can_do_has_a_card(tmp_path: Path) -> None:
    """The model planned no card for printing, so one is made for it."""
    plan = await _plan(tmp_path)

    assert "Implement Printing" in [card["name"] for card in plan.specs]
    assert (plan.coverage_before_fill, plan.coverage_after_fill) == (0.5, 1.0)


async def test_the_designs_are_in_the_folder_and_in_the_plan(tmp_path: Path) -> None:
    """The cards that build find them there."""
    plan = await _plan(tmp_path)
    written = {path.name for path in tmp_path.glob("docs/**/*.md")}
    planned = {d["filename"] for x in plan.designs.values() for d in x["artifacts"]}

    assert set(plan.designs) == {"Design Card Management", "Design Accounts"}
    assert planned == written and len(written) == 8


async def test_one_description_gives_one_plan(tmp_path: Path, model: Any) -> None:
    """Whatever the order Python keeps a set in."""
    plans = [await _plan(tmp_path / str(n)) for n in (1, 2)]
    criteria = [[c.get("acceptance_criteria") for c in p.specs] for p in plans]

    assert criteria[0] == criteria[1]


async def test_a_planner_does_not_mix_two_projects(tmp_path: Path) -> None:
    """The second got no designs: those of the first were taken for its own."""
    planner = NaturalLanguageProjectCreator()
    for folder, strategy in (("one", "contract_first"), ("two", "feature_based")):
        await planner.plan(
            a_model.DESCRIPTION,
            folder,
            str(tmp_path / folder),
            {"decomposer": strategy},
        )

    assert len(list(tmp_path.glob("two/docs/**/*.md"))) == 8


async def test_a_design_is_not_written_through_a_link_that_leads_out(
    tmp_path: Path, model: Any
) -> None:
    """No model is asked for a document that has no place."""
    (tmp_path / "work").mkdir()
    (tmp_path / "elsewhere").mkdir()
    (tmp_path / "work/docs").symlink_to(tmp_path / "elsewhere")

    with pytest.raises(BusinessLogicError, match="docs"):
        await _plan(tmp_path / "work", decomposer="feature_based")

    assert list((tmp_path / "elsewhere").iterdir()) == []
    assert "generate_design_artifact" not in {operation for operation, _ in model}


async def test_two_domains_of_one_id_both_get_their_design(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """One's design had the other's scope, and two cards had one name."""
    real = a_model.answer

    def answer(operation: Any, prompt: str) -> str:
        given = real(operation, prompt)
        if operation != "discover_domains":
            return given
        return given.replace("Card Management", "User Accounts").replace(
            '"Accounts"', '"User_Accounts"'
        )

    monkeypatch.setattr(a_model, "answer", answer)

    plan = await _plan(tmp_path, decomposer="feature_based")

    designs = [c for c in plan.specs if c["name"].startswith("Design ")]
    names = [card["name"] for card in plan.specs]
    assert len(designs) == len({card["description"] for card in designs}) == 2
    assert len(names) == len(set(names))


def test_names_that_give_one_file_are_told_apart() -> None:
    """A design's documents are named after its card."""
    names = ["Design Pay/Refund", "Design Pay Refund", "Design pay-refund"]

    assert names_apart(names) == [
        "Design Pay/Refund",
        "Design Pay Refund (2)",
        "Design pay-refund (3)",
    ]


@pytest.mark.parametrize("strategy", ["feature_based", "contract_first"])
async def test_a_document_of_the_users_is_kept(tmp_path: Path, strategy: str) -> None:
    """A design that would have its name gets a number, in all its documents."""
    mine = tmp_path / "docs/architecture/accounts-architecture.md"
    mine.parent.mkdir(parents=True)
    mine.write_text("mine")

    plan = await _plan(tmp_path, decomposer=strategy)

    assert mine.read_text() == "mine"
    assert "Design Accounts (2)" in plan.designs
    assert len(list(tmp_path.glob("docs/**/accounts-(2)-*.md"))) == 4


#: Far into a document, where the fields of an item are.
FIELDS = "completed: true or false. Never a status."


def _with_long_designs(monkeypatch: pytest.MonkeyPatch) -> None:
    """Have the model write designs that open with a page of overview."""
    real = a_model.answer

    def answer(operation: Any, prompt: str) -> str:
        if operation == "generate_design_artifact":
            return "# A design\n\n" + "It is about cards. " * 40 + FIELDS
        return real(operation, prompt)

    monkeypatch.setattr(a_model, "answer", answer)


def _asked(model: Any, operation: str) -> List[str]:
    return [prompt for asked, prompt in model if asked == operation]


async def test_shared_and_builders_cards_are_written_from_the_same_designs(
    tmp_path: Path, model: Any, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The shared card's question saw 300 characters, and invented the fields.

    In a real run it asked for ``status`` and the builder's card for
    ``completed`` (painted-porch/marcus#1197).
    """
    _with_long_designs(monkeypatch)

    await _plan(tmp_path, decomposer="contract_first")

    (shared,) = _asked(model, "align_foundation_tasks")
    (builders,) = _asked(model, "generate_contracts")
    assert shared.count(FIELDS) == builders.count(FIELDS) == 8


async def test_what_is_shared_is_chosen_without_the_designs(
    tmp_path: Path, model: Any, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A model that saw them whole put the builders' work in the shared cards."""
    _with_long_designs(monkeypatch)

    await _plan(tmp_path, decomposer="contract_first")

    (chosen,) = _asked(model, "synthesize_foundation_tasks")
    assert FIELDS not in chosen


SHARED = "It starts and shows completed"


@pytest.mark.parametrize(
    ("reply", "kept"),
    [
        ([{"description": "The folders", "acceptance_criteria": [SHARED]}], False),
        ([{"description": "Folders", "acceptance_criteria": [SHARED, "More"]}], True),
        ([{"description": "Folders", "acceptance_criteria": []}], True),
        ([{"description": "", "acceptance_criteria": [SHARED]}], True),
        ([{"description": "Folders", "acceptance_criteria": 42}], True),
        ([{"description": "Folders", "acceptance_criteria": SHARED}], True),
        ([{"description": "Folders"}], True),
        ([SHARED], True),
        ([{"description": "Folders", "acceptance_criteria": [SHARED]}] * 2, True),
        ([], True),
        ("nonsense", True),
    ],
    ids=[
        "reworded",
        "grown",
        "shrunk",
        "blank",
        "a number",
        "a text",
        "nothing",
        "no card",
        "a card more",
        "none",
        "no list",
    ],
)
async def test_shared_cards_are_reworded_and_never_grow(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, reply: Any, kept: bool
) -> None:
    """An answer that adds or drops anything is not used at all."""
    real = a_model.answer
    monkeypatch.setattr(
        a_model,
        "answer",
        lambda operation, prompt: (
            json.dumps({"foundation_tasks": reply})
            if operation == "align_foundation_tasks"
            else real(operation, prompt)
        ),
    )

    plan = await _plan(tmp_path, decomposer="contract_first")

    (card,) = [c for c in plan.specs if c.get("source_type") == "pre_fork_synthesis"]
    assert card["name"] == "Project Setup"
    assert (SHARED not in card["acceptance_criteria"]) is kept
    assert "log_artifact" in card["description"]


async def test_a_model_that_fails_leaves_the_shared_cards_as_they_were(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The project is planned all the same."""
    real = a_model.answer

    def answer(operation: Any, prompt: str) -> str:
        if operation == "align_foundation_tasks":
            raise RuntimeError("model is down")
        return real(operation, prompt)

    monkeypatch.setattr(a_model, "answer", answer)

    plan = await _plan(tmp_path, decomposer="contract_first")

    assert plan.made_by == "contract_first"
    assert "Project Setup" in [card["name"] for card in plan.specs]


async def test_designs_that_come_later_keep_to_the_shared_cards(
    tmp_path: Path, model: Any
) -> None:
    """Feature by feature, the shared cards are there before any design."""
    await _plan(tmp_path, decomposer="feature_based")

    designs = _asked(model, "generate_design_artifact")
    (shared,) = _asked(model, "synthesize_foundation_tasks")
    assert len(designs) == 8
    assert all("the project starts" in prompt for prompt in designs)
    assert "contract" not in shared.lower()


async def test_a_plan_without_shared_cards_says_nothing_of_them(
    tmp_path: Path, model: Any, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Most small projects have none."""
    real = a_model.answer
    monkeypatch.setattr(
        a_model,
        "answer",
        lambda operation, prompt: (
            '{"foundation_tasks": []}'
            if operation == "synthesize_foundation_tasks"
            else real(operation, prompt)
        ),
    )

    await _plan(tmp_path, decomposer="feature_based")

    assert not any(
        "Already agreed" in prompt
        for prompt in _asked(model, "generate_design_artifact")
    )
