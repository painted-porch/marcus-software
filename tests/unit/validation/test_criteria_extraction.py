"""Unit tests for WorkAnalyzer._extract_criteria and empty-criteria auto-pass.

Validates:
1. dict-form completion_criteria extracts the list, not the keys
2. list-form acceptance_criteria returned as-is
3. nested dict with 'criteria' key extracted correctly
4. empty / None criteria → empty list (triggers auto-pass)
5. _validate_with_ai returns auto-pass JSON when criteria is empty
6. a card with both lists is reviewed against both (#1167)
"""

import re
import threading
from types import SimpleNamespace
from unittest.mock import Mock

import pytest

from marcus_software.validation.validation_models import WorkEvidence
from marcus_software.validation.work_analyzer import WorkAnalyzer

pytestmark = pytest.mark.unit


def _make_task(
    task_id: str = "task-1",
    completion_criteria: object = None,
    acceptance_criteria: list | None = None,
) -> SimpleNamespace:
    """A card, with what the reviewer reads from it."""
    return SimpleNamespace(
        id=task_id,
        name="Test task",
        description="A test task",
        completion_criteria=completion_criteria,
        acceptance_criteria=acceptance_criteria or [],
    )


class TestExtractCriteria:
    """Tests for WorkAnalyzer._extract_criteria()."""

    @pytest.fixture
    def analyzer(self) -> WorkAnalyzer:
        """WorkAnalyzer instance with LLM mocked (pure method tests)."""
        return WorkAnalyzer(Mock())

    def test_dict_with_criteria_key_extracts_list(self, analyzer: WorkAnalyzer) -> None:
        """Dict completion_criteria with 'criteria' key returns the list, not keys."""
        task = _make_task(
            completion_criteria={
                "criteria": ["Feature A implemented", "Feature B implemented"],
                "type": "contract_first",
            }
        )
        result = analyzer._extract_criteria(task)
        assert result == [
            "Feature A implemented",
            "Feature B implemented",
        ], "_extract_criteria must return list values, not dict keys"

    def test_dict_with_items_key_extracts_list(self, analyzer: WorkAnalyzer) -> None:
        """Dict with 'items' key also supported."""
        task = _make_task(completion_criteria={"items": ["Criterion 1", "Criterion 2"]})
        result = analyzer._extract_criteria(task)
        assert result == ["Criterion 1", "Criterion 2"]

    def test_dict_without_known_key_extracts_first_list_value(
        self, analyzer: WorkAnalyzer
    ) -> None:
        """Unknown dict key — extract first list-typed value."""
        task = _make_task(
            completion_criteria={"custom_key": ["A", "B"], "string_key": "ignored"}
        )
        result = analyzer._extract_criteria(task)
        assert result == ["A", "B"]

    def test_list_completion_criteria_returned_as_is(
        self, analyzer: WorkAnalyzer
    ) -> None:
        """List-form completion_criteria (unusual but valid) returned directly."""
        task = _make_task(completion_criteria=["Criterion X", "Criterion Y"])
        result = analyzer._extract_criteria(task)
        assert result == ["Criterion X", "Criterion Y"]

    def test_none_completion_criteria_falls_back_to_acceptance_criteria(
        self, analyzer: WorkAnalyzer
    ) -> None:
        """None completion_criteria → fallback to acceptance_criteria."""
        task = _make_task(
            completion_criteria=None,
            acceptance_criteria=["AC 1", "AC 2"],
        )
        result = analyzer._extract_criteria(task)
        assert result == ["AC 1", "AC 2"]

    def test_empty_dict_falls_back_to_acceptance_criteria(
        self, analyzer: WorkAnalyzer
    ) -> None:
        """Empty dict (falsy) → fallback to acceptance_criteria."""
        task = _make_task(
            completion_criteria={},
            acceptance_criteria=["AC fallback"],
        )
        result = analyzer._extract_criteria(task)
        assert result == ["AC fallback"]

    @pytest.mark.parametrize(
        "completion", [["unit test A"], {"criteria": ["unit test A"]}]
    )
    def test_both_lists_are_returned_tests_first(
        self, analyzer: WorkAnalyzer, completion: object
    ) -> None:
        """What a user should see was dropped when tests were listed (#1167)."""
        task = _make_task(
            completion_criteria=completion,
            acceptance_criteria=["SUCCESS: the snake turns when a key is pressed"],
        )

        assert analyzer._extract_criteria(task) == [
            "unit test A",
            "SUCCESS: the snake turns when a key is pressed",
        ]

    def test_a_criterion_on_both_lists_is_returned_once(
        self, analyzer: WorkAnalyzer
    ) -> None:
        """The same words on both lists are one thing to check."""
        task = _make_task(
            completion_criteria=["Saves the file", "Has a test"],
            acceptance_criteria=["Saves the file", "Prints 3"],
        )

        assert analyzer._extract_criteria(task) == [
            "Saves the file",
            "Has a test",
            "Prints 3",
        ]

    def test_criteria_that_differ_only_in_case_are_both_kept(
        self, analyzer: WorkAnalyzer
    ) -> None:
        """The key ``a`` and the key ``A`` are two requirements."""
        wanted = ["Accept the key `a`", "Accept the key `A`"]
        task = _make_task(completion_criteria=None, acceptance_criteria=wanted)

        assert analyzer._extract_criteria(task) == wanted

    def test_none_both_returns_empty_list(self, analyzer: WorkAnalyzer) -> None:
        """No criteria anywhere → empty list."""
        task = _make_task(completion_criteria=None, acceptance_criteria=[])
        result = analyzer._extract_criteria(task)
        assert result == []

    def test_iterating_dict_keys_was_the_bug(self, analyzer: WorkAnalyzer) -> None:
        """Regression: old code did enumerate(criteria) where criteria was a dict.

        That gives dict KEYS ('criteria', 'type'), not the criterion strings.
        The fixed _extract_criteria must NOT return the keys.
        """
        task = _make_task(
            completion_criteria={
                "criteria": ["Real criterion"],
                "type": "contract_first",
            }
        )
        result = analyzer._extract_criteria(task)
        assert "criteria" not in result, "Must not return dict keys"
        assert "type" not in result, "Must not return dict keys"
        assert "Real criterion" in result


class TestValidateWithAIEmptyCriteria:
    """_validate_with_ai auto-passes when criteria is empty (no LLM call)."""

    @pytest.fixture
    def analyzer(self) -> WorkAnalyzer:
        """WorkAnalyzer with mocked LLM."""
        return WorkAnalyzer(Mock())

    def test_empty_criteria_auto_passes_without_llm_call(
        self, analyzer: WorkAnalyzer
    ) -> None:
        """When criteria is empty, _validate_with_ai returns pass JSON immediately."""
        task = _make_task(completion_criteria=None, acceptance_criteria=[])
        evidence = WorkEvidence(
            source_files=[],
            project_root="/tmp/test",  # nosec B108
        )

        # Patch LLM so any call would fail — auto-pass must NOT call it
        analyzer._reviewer = Mock()
        analyzer._reviewer.ask.side_effect = RuntimeError("LLM called")

        [response] = analyzer._validate_with_ai(task, evidence)

        import json

        parsed = json.loads(response)
        assert parsed["passed"] is True, (
            "_validate_with_ai must auto-pass when criteria is empty, "
            "not call the LLM (which would hallucinate issues)"
        )
        assert parsed["issues"] == []

    def test_with_criteria_calls_llm(self, analyzer: WorkAnalyzer) -> None:
        """Non-empty criteria → LLM is called (normal path)."""
        task = _make_task(acceptance_criteria=["Feature X must work"])
        evidence = WorkEvidence(
            source_files=[],
            project_root="/tmp/test",  # nosec B108
        )

        llm_response = '{"passed": true, "issues": [], "reasoning": "ok"}'
        analyzer._reviewer = Mock()
        analyzer._reviewer.ask.return_value = llm_response

        [response] = analyzer._validate_with_ai(task, evidence)

        analyzer._reviewer.ask.assert_called_once()
        assert response == llm_response


class TestTheReviewerSeesTheWholeCard:
    """What is sent to the model for a card with both lists (#1167)."""

    def _ask(
        self, tests: list[str], outcomes: list[str], answers: list[str] | None = None
    ) -> tuple[list[str], list[str]]:
        """Return the prompts the model gets, and its answers."""
        reviewer = Mock()
        reviewer.ask.side_effect = answers or ["VALIDATION RESULT: PASS"] * 50

        answer = WorkAnalyzer(reviewer)._validate_with_ai(
            _make_task(completion_criteria=tests, acceptance_criteria=outcomes),
            WorkEvidence(source_files=[], project_root="/x"),
        )

        return [call.args[0] for call in reviewer.ask.call_args_list], answer

    def test_both_lists_are_in_the_prompt(self) -> None:
        """Numbered as one list, since the model answers each by number."""
        prompts, _ = self._ask(["unit test A"], ["SUCCESS: the snake turns"])

        assert "1. unit test A\n2. SUCCESS: the snake turns" in prompts[0]

    def test_a_short_list_is_one_request(self) -> None:
        """Most cards: ten criteria or fewer."""
        prompts, _ = self._ask(["unit test A"], [f"it {n}" for n in range(9)])

        assert len(prompts) == 1

    def test_a_long_list_is_asked_ten_at_a_time(self) -> None:
        """Each criterion once, under its own number.

        Asked about 31 at once, a model passed faults it caught when it was
        asked about 9.
        """
        wanted = [f"outcome-{n}." for n in range(1, 32)]

        prompts, _ = self._ask([], wanted)

        asked = [
            [n for n, w in enumerate(wanted, 1) if f"\n{n}. {w}" in prompt]
            for prompt in prompts
        ]
        # They are asked at the same time, so in no order.
        assert sorted(asked) == [
            list(range(1, 11)),
            list(range(11, 21)),
            list(range(21, 31)),
            [31],
        ]

    @pytest.mark.parametrize(
        "fault",
        [
            "❌ CRITERION 2: b\n   EVIDENCE: a.py:1\nVALIDATION RESULT: FAIL",
            '{"passed": false, "issues": [{"issue": "CRITERION 2: b"}]}',
        ],
        ids=["text", "json"],
    )
    @pytest.mark.parametrize(
        "clean", ["VALIDATION RESULT: PASS", '{"passed": true, "issues": []}']
    )
    def test_a_fault_in_one_part_is_not_lost(self, fault: str, clean: str) -> None:
        """A part that passed does not cover a fault in another."""
        result = WorkAnalyzer(Mock())._read_answers([fault, clean])

        assert (result.passed, [issue.issue for issue in result.issues]) == (
            False,
            ["CRITERION 2: b"],
        )

    def test_the_parts_are_asked_at_the_same_time(self) -> None:
        """One after another, 31 criteria took up to six minutes."""
        together = threading.Barrier(4, timeout=5)
        reviewer = Mock()

        def answer(prompt: str) -> str:
            together.wait()
            first = re.findall(r"^(\d+)\. outcome", prompt, re.M)[0]
            return f"part {first}"

        reviewer.ask.side_effect = answer

        answers = WorkAnalyzer(reviewer)._validate_with_ai(
            _make_task(acceptance_criteria=[f"outcome {n}" for n in range(31)]),
            WorkEvidence(source_files=[], project_root="/x"),
        )

        assert answers == ["part 1", "part 11", "part 21", "part 31"]
