"""
Unit tests: the planner finishes its own work before it writes its cards (#991).

It wrote the designs and the project's first files after ``create_project`` had
replied, and then edited cards that were on the board. An extension can create
cards and not edit them, so a card is now complete when it appears.
"""

from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List, Optional
from unittest.mock import AsyncMock, patch

import pytest

from marcus_software.planner import nlp_tools
from marcus_software.planner.errors import BusinessLogicError
from marcus_software.planner.models import Priority, Task, TaskStatus

pytestmark = pytest.mark.unit

DESIGN: Dict[str, Dict[str, Any]] = {
    "Design the parser": {
        "artifacts": [
            {"filename": "a.md", "content": "x", "artifact_type": "architecture"}
        ],
        "decisions": [],
    }
}


def _card(card_id: str, name: str, **more: Any) -> Task:
    """Build a card as the planner holds it."""
    now = datetime.now(timezone.utc)
    fields = {
        "id": card_id,
        "name": name,
        "description": f"{name}.",
        "status": TaskStatus.TODO,
        "priority": Priority.HIGH,
        "assigned_to": None,
        "created_at": now,
        "updated_at": now,
        "due_date": None,
        "estimated_hours": 0.5,
    }
    return Task(**{**fields, **more})  # type: ignore[arg-type]


def _planned() -> List[Task]:
    """A design, and the build that waits for it."""
    return [
        _card("d", "Design the parser", labels=["design"]),
        _card("b", "Build the parser", labels=["implementation"], dependencies=["d"]),
    ]


def _models(
    design: Any = DESIGN, files: Any = (True, {"Build the parser": "src/parser.py"})
) -> Any:
    """Answer for the two model calls; an exception is raised."""

    def answer(given: Any) -> AsyncMock:
        failed = isinstance(given, Exception)
        return AsyncMock(
            side_effect=given if failed else None,
            return_value=None if failed else given,
        )

    return patch.multiple(
        nlp_tools,
        _generate_design_content=answer(design),
        _generate_project_scaffold=answer(files),
    )


async def _finish(cards: List[Task], made: Optional[Any] = None) -> Any:
    return await nlp_tools._finish_designs(cards, "d", "p", "/work", made)


class TestThePlannersOwnWork:
    """``_finish_designs``."""

    async def test_the_design_is_done_and_the_build_knows_its_file(self) -> None:
        """Both on the cards themselves, before any board has seen them."""
        design, build = _planned()

        with _models():
            content = await _finish([design, build])

        assert (content, design.status) == (DESIGN, TaskStatus.DONE)
        assert build.source_context == {
            "scaffold_path": "src/parser.py",
            "declared_files": ["src/parser.py"],
        }
        assert "<!-- MARCUS_SCAFFOLD_PATH: src/parser.py -->" in build.description

    async def test_a_design_that_fails_stops_the_project(self) -> None:
        """The build would wait for ever for a design that never came."""
        with _models(design=RuntimeError("model is down")):
            with pytest.raises(RuntimeError):
                await _finish(_planned())

    async def test_a_design_that_came_back_empty_is_named(self) -> None:
        """No error from the model, and no design either."""
        with _models(design={}):
            with pytest.raises(BusinessLogicError, match="Design the parser"):
                await _finish(_planned())

    async def test_without_the_first_files_the_project_goes_on(self) -> None:
        """Agents can start in an empty folder."""
        design, build = _planned()

        with _models(files=RuntimeError("model is down")):
            await _finish([design, build])

        assert (design.status, build.source_context) == (TaskStatus.DONE, None)

    async def test_designs_that_are_there_are_not_written_again(self) -> None:
        """Contract-first planning makes them; only another one is written."""
        cards = [*_planned(), _card("e", "Design the output", labels=["design"])]

        with _models(design={"Design the output": {"artifacts": []}}):
            content = await _finish(cards, DESIGN)
            asked = nlp_tools._generate_design_content.call_args.kwargs["tasks"]  # type: ignore[attr-defined]

        assert ([t.name for t in asked], len(content)) == (["Design the output"], 2)

    async def test_no_first_files_for_a_project_that_has_begun(self) -> None:
        """They would be written over the files that are there (#1164)."""
        design, build = _planned()

        with _models():
            await nlp_tools._finish_designs(
                [design, build], "d", "p", "/work", first_files=False
            )
            nlp_tools._generate_project_scaffold.assert_not_called()  # type: ignore[attr-defined]

        assert (design.status, build.source_context) == (TaskStatus.DONE, None)

    async def test_a_plan_without_designs_asks_no_model(self) -> None:
        """Nor does it get any first files, as before."""
        with _models():
            assert await _finish(_planned()[1:]) == {}
            nlp_tools._generate_project_scaffold.assert_not_called()  # type: ignore[attr-defined]


async def _plan(root: Path, cards: List[Task], **more: Any) -> nlp_tools.Plan:
    """Finish a plan of these cards; the model is a stand-in."""
    with patch.object(nlp_tools, "AdvancedPRDParser"):
        planner = nlp_tools.NaturalLanguageProjectCreator()
    vars(planner).update(
        _actual_decomposer="feature_based",
        _contract_first_cards={},
        _project_domain="cli",
        _project_structural_category="tool",
        _project_detected_tech_stack=["python"],
        _project_intent_fidelity_score=1.0,
        _project_coverage_before_fill=0.5,
        _project_coverage_after_fill=1.0,
    )
    with (
        patch.object(
            planner, "process_natural_language", AsyncMock(return_value=cards)
        ),
        patch.object(planner, "_augment_tasks", AsyncMock(return_value=cards)),
    ):
        return await planner.plan("d", "p", str(root), **more)


class TestThePlanIsComplete:
    """``plan``: no card has to be edited once it is on a board."""

    async def test_the_design_is_done_and_the_build_has_its_file(
        self, tmp_path: Path
    ) -> None:
        """The design comes with the plan, to be filed on its card."""
        with _models():
            plan = await _plan(tmp_path, _planned())
        design, build = plan.specs

        assert (design["status"], design["task_type"]) == ("done", "design-record")
        assert build["source_context"]["scaffold_path"] == "src/parser.py"
        assert build["depends_on"] == [design["name"]]
        assert plan.designs == DESIGN

    async def test_what_is_known_of_the_project_comes_with_it(
        self, tmp_path: Path
    ) -> None:
        """For whoever asked, and for statistics."""
        with _models():
            plan = await _plan(tmp_path, _planned())

        assert (plan.made_by, plan.domain, plan.structural_category) == (
            "feature_based",
            "cli",
            "tool",
        )
        assert (plan.detected_tech_stack, plan.intent_fidelity_score) == (["python"], 1)
        assert (plan.coverage_before_fill, plan.coverage_after_fill) == (0.5, 1.0)

    async def test_two_designs_of_one_name_both_come_with_it(
        self, tmp_path: Path
    ) -> None:
        """A design is filed on the card of its name, so names differ first."""
        cards = [*_planned(), _card("d2", "Design the parser", labels=["design"])]

        async def write(tasks: List[Task], **_: Any) -> Dict[str, Any]:
            return {t.name: {"artifacts": [t.id]} for t in tasks}

        with _models(), patch.object(nlp_tools, "_generate_design_content", write):
            plan = await _plan(tmp_path, cards)

        assert sorted(d["artifacts"] for d in plan.designs.values()) == [["d"], ["d2"]]
        assert set(plan.designs) <= {spec["name"] for spec in plan.specs}

    async def test_work_added_to_a_project_gets_no_file_and_a_name_of_its_own(
        self, tmp_path: Path
    ) -> None:
        """Its files are there already, and so is a card of that name."""
        with _models(design={"Design the parser (2)": {"artifacts": []}}):
            plan = await _plan(tmp_path, _planned(), names_in_use=["Design the parser"])
        design, build = plan.specs

        assert design["name"] == "Design the parser (2)"
        assert "source_context" not in build and "task_type" not in build

    async def test_a_description_that_gives_no_card_is_an_error(
        self, tmp_path: Path
    ) -> None:
        """Rather than a project with nothing in it."""
        with pytest.raises(BusinessLogicError, match="Failed to generate any tasks"):
            await _plan(tmp_path, [])
