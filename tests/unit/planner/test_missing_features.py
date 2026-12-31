"""
Unit tests: a feature that no card delivers gets a card that fits the others.

Its card used to be offered at once, beside the cards whose work it needs. In a
real run the builder of the command line wrote adding, listing and completing
anew, while two others built exactly that (painted-porch/marcus#1196).
"""

import json
import subprocess
from pathlib import Path
from typing import Any, Dict, List

import pytest

from marcus_software.planner.nlp_tools import NaturalLanguageProjectCreator
from tests import a_model

pytestmark = pytest.mark.unit

CLI, DARK = "command-line interface", "dark mode"


class _Model:
    """Misses features, and says ``fits`` of how they fit in."""

    def __init__(self) -> None:
        self.missing: List[str] = [CLI]
        self.fits: Any = [
            {
                "feature": CLI,
                "uses": ["Implement part 1", "Implement part 2"],
                "acceptance_criteria": ["add, list and done work from a shell"],
            }
        ]
        self.asked: List[Any] = []

    def answer(self, operation: Any, prompt: str) -> str:
        """Answer the two questions about what is missing."""
        if operation == "extract_spec_features":
            return json.dumps(["search", *self.missing])
        if operation == "spec_coverage_confirm":
            return json.dumps(self.missing)
        if operation == "fit_missing_features":
            if isinstance(self.fits, Exception):
                raise self.fits
            return json.dumps(self.fits)
        return self.real(operation, prompt)

    real: Any = staticmethod(a_model.answer)


@pytest.fixture
def model(monkeypatch: pytest.MonkeyPatch) -> _Model:
    """The model of the whole plan, which finds something missing."""
    monkeypatch.setattr(
        subprocess, "run", lambda *a, **_: subprocess.CompletedProcess(a, 0, b"", b"")
    )
    made = _Model()
    monkeypatch.setattr(a_model, "answer", made.answer)
    made.asked = a_model.install(monkeypatch)
    return made


async def _plan(root: Path, strategy: str = "contract_first") -> Dict[str, Any]:
    plan = await NaturalLanguageProjectCreator().plan(
        a_model.DESCRIPTION, "Cards", str(root), {"decomposer": strategy}
    )
    return {card["name"]: card for card in plan.specs}


async def test_it_waits_for_the_cards_whose_work_it_uses(
    tmp_path: Path, model: _Model
) -> None:
    """And says which they are, and that they are to be called."""
    cards = await _plan(tmp_path)
    card = cards["Implement Command-Line Interface"]

    assert {"Implement part 1", "Implement part 2"} <= set(card["depends_on"])
    assert "Implement part 1: Build what docs" in card["description"]
    assert "do not write it again" in card["description"]
    assert card["acceptance_criteria"] == ["add, list and done work from a shell"]


async def test_the_card_that_joins_the_parts_waits_for_it(
    tmp_path: Path, model: _Model
) -> None:
    """They were built side by side too, and both start the product."""
    cards = await _plan(tmp_path)
    (joins,) = [card for name, card in cards.items() if name.startswith("Compose")]

    assert "Implement Command-Line Interface" in joins["depends_on"]


async def test_a_feature_that_uses_nothing_can_start_at_once(
    tmp_path: Path, model: _Model
) -> None:
    """Waiting costs time, so only what needs to waits."""
    model.missing = [DARK]
    model.fits = [{"feature": DARK, "uses": [], "acceptance_criteria": ["It is dark"]}]

    card = (await _plan(tmp_path))["Implement Dark Mode"]

    assert not [name for name in card["depends_on"] if name.startswith("Implement")]
    assert "do not write it again" not in card["description"]


@pytest.mark.parametrize(
    "fits",
    [
        RuntimeError("model is down"),
        "nonsense",
        [],
        [{"feature": "another one", "uses": []}],
        [{"feature": CLI, "uses": "all of them", "acceptance_criteria": 3}],
        [{"feature": CLI, "uses": ["No such card"]}],
        [CLI],
        [{"feature": [CLI], "uses": []}],
        [{"feature": {"name": CLI}, "uses": []}],
    ],
    ids=[
        *("down", "no list", "none", "other", "no lists", "unknown card"),
        *("no object", "a list for a name", "an object for a name"),
    ],
)
async def test_when_that_is_not_known_it_waits_for_every_builder(
    tmp_path: Path, model: _Model, fits: Any
) -> None:
    """A card that starts late costs less than work that is done twice."""
    model.fits = fits

    card = (await _plan(tmp_path))["Implement Command-Line Interface"]

    assert {"Implement part 1", "Implement part 2"} <= set(card["depends_on"])
    assert not [name for name in card["depends_on"] if name.startswith("Compose")]
    (criterion,) = card["acceptance_criteria"]
    assert CLI in criterion


async def test_nothing_is_asked_when_nothing_is_missing(
    tmp_path: Path, model: _Model
) -> None:
    """The usual project costs no question more."""
    model.missing = []

    await _plan(tmp_path)

    assert "fit_missing_features" not in {operation for operation, _ in model.asked}


@pytest.mark.parametrize("strategy", ["contract_first", "feature_based"])
async def test_every_card_can_still_be_reached(
    tmp_path: Path, model: _Model, strategy: str
) -> None:
    """No two cards wait for each other, in both ways of planning."""
    model.fits = "nonsense"
    left = {
        name: set(card.get("depends_on", []))
        for name, card in (await _plan(tmp_path, strategy)).items()
    }
    assert "Implement Command-Line Interface" in left

    while free := [name for name, waits in left.items() if not waits & set(left)]:
        for name in free:
            del left[name]

    assert left == {}


@pytest.mark.parametrize("feature", ["responsive design", "database setup"])
async def test_a_name_that_sounds_early_does_not_turn_the_order_round(
    tmp_path: Path, model: _Model, feature: str
) -> None:
    """Later steps guess an order from names: building waits for a design.

    So the parts waited for the card that uses them, and the circle was broken
    at the wrong end.
    """
    model.missing = [feature]
    model.fits = [{"feature": feature, "uses": ["Implement Card board"]}]

    cards = await _plan(tmp_path, "feature_based")

    name = f"Implement {feature.title()}"
    assert "Implement Card board" in cards[name]["depends_on"]
    waits, seen = ["Implement Card board"], set()
    while waits:
        seen.add(card := waits.pop())
        waits += [n for n in cards[card].get("depends_on", []) if n not in seen]
    assert name not in seen
