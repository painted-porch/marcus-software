"""Unit tests for :mod:`marcus_software.review`: what follows from a review."""

from __future__ import annotations

from dataclasses import replace
from pathlib import Path
from typing import Any
from unittest.mock import Mock

import pytest

from marcus_software.review import SENT_BACK_BY_THE_MODEL, CodeReview, Review
from marcus_software.validation.validation_models import (
    ValidationIssue,
    ValidationResult,
    ValidationSeverity,
)

pytestmark = pytest.mark.unit

CARD = {
    "name": "Build the parser",
    "description": "Split on commas.",
    "labels": ["implement"],
    "completion_criteria": ["unit test A"],
    "acceptance_criteria": ["'a,b' gives two parts"],
}


def fault(text: str = "CRITERION 1: it splits") -> ValidationIssue:
    """One fault."""
    return ValidationIssue(
        severity=ValidationSeverity.CRITICAL,
        issue=text,
        evidence="parser.py:2",
        remediation="Split it",
        criterion="c",
    )


def found(
    *faults: ValidationIssue, tests: bool | None = None, unanswered: str = ""
) -> ValidationResult:
    """What the analyzer says: the faults, and how the card's tests ended."""
    passed = tests is not False and not (faults and tests is None)
    return ValidationResult(
        passed=passed,
        issues=[] if passed else list(faults),
        ai_reasoning="",
        executed=tests is not None,
        tests_passed=tests,
        objections=[] if tests is False else list(faults),
        unanswered=unanswered,
    )


def review_all(*results: ValidationResult, card: Any = CARD) -> list[Review | None]:
    """Review the same card once for each result."""
    analyzer = Mock()
    analyzer.validate_implementation_task.side_effect = results
    reviewer = CodeReview(Mock(), analyzer)
    return [reviewer.review(Path("/r"), "base", "x", card) for _ in results]


class TestWhoDecides:
    """The tests where there are any, and otherwise the model."""

    @pytest.mark.parametrize(
        ("result", "expected"),
        [
            (found(), ("clear", "none", False)),
            (found(tests=True), ("clear", "passed", False)),
            (found(fault(), tests=True), ("objected", "passed", False)),
            (found(fault(), tests=False), ("tests_failed", "failed", True)),
            (found(fault()), ("objected", "none", True)),
            (found(unanswered="not signed in"), ("not_done", "none", False)),
        ],
        ids=[
            "nothing wrong",
            "tests pass",
            "tests pass, model objects",
            "tests fail",
            "no tests, model objects",
            "no answer",
        ],
    )
    def test_each_case(
        self, result: ValidationResult, expected: tuple[str, str, bool]
    ) -> None:
        """What it came to, and whether the work goes back."""
        [review] = review_all(result)

        assert review is not None
        assert (review.result, review.tests, review.sends_back) == expected

    def test_an_objection_that_does_not_decide_is_kept(self) -> None:
        """The close's evidence holds the fault, and why it was not obeyed."""
        [review] = review_all(found(fault(), tests=True))

        assert review is not None
        evidence = review.to_evidence()
        assert evidence["faults"] == [fault().to_dict()]
        assert "tests pass" in evidence["why"]

    def test_the_builder_is_told_what_to_do(self) -> None:
        """The fault, where it is, and the advice."""
        [review] = review_all(found(fault()))

        assert review is not None
        assert review.reasons() == [
            "CRITERION 1: it splits: parser.py:2 To do: Split it"
        ]

    @pytest.mark.parametrize("labels", [["spec_gap"], ["composition"], []])
    def test_a_cards_labels_do_not_matter(self, labels: list[str]) -> None:
        """Setup writes ``checked_card`` for a card that makes code, and no other.

        In the real run of 2026-12-27 the command line and the entry point went
        through unread, because the review did not know their labels (#16).
        """
        [review] = review_all(found(), card={**CARD, "labels": labels})

        assert review is not None and review.result == "clear"

    @pytest.mark.parametrize("empty", [None, [], [" "], {"criteria": [], "type": "x"}])
    def test_with_a_description_alone_an_objection_is_only_kept(
        self, empty: Any
    ) -> None:
        """What the model reads out of a sentence is no ground to refuse work."""
        card = {**CARD, "completion_criteria": empty, "acceptance_criteria": []}

        [review] = review_all(found(fault()), card=card)

        assert review is not None
        assert (review.result, review.sends_back, len(review.faults)) == (
            "objected",
            False,
            1,
        )
        assert "no criteria" in review.why

    def test_the_card_is_reviewed_as_setup_wrote_it(self) -> None:
        """Both its lists, and the commit its work starts from."""
        analyzer = Mock()
        analyzer.validate_implementation_task.return_value = found()

        CodeReview(Mock(), analyzer).review(Path("/r"), "base", "x", CARD)

        task, checkout = analyzer.validate_implementation_task.call_args.args
        assert (
            task.id,
            task.completion_criteria,
            task.acceptance_criteria,
            checkout.root,
            checkout.baseline,
        ) == ("x", ["unit test A"], ["'a,b' gives two parts"], Path("/r"), "base")


class TestAModelNeverEndsACard:
    """The kernel gives a card up after three; a model must not cause that."""

    def test_the_same_fault_again_is_overruled(self) -> None:
        """The builder has had its chance to answer it."""
        reviews = review_all(found(fault()), found(fault()))

        assert [r.sends_back for r in reviews if r] == [True, False]
        assert reviews[1] is not None and "same faults" in reviews[1].why

    def test_new_faults_each_time_end_too(self) -> None:
        """A model can always find something else."""
        reviews = review_all(*(found(fault(f"fault {n}")) for n in range(5)))

        assert [r.sends_back for r in reviews if r] == [
            n < SENT_BACK_BY_THE_MODEL for n in range(5)
        ]

    def test_failing_tests_are_never_overruled(self) -> None:
        """They are not an opinion."""
        reviews = review_all(*[found(fault(), tests=False)] * 5)

        assert all(r is not None and r.sends_back for r in reviews)

    def test_each_card_is_counted_by_itself(self) -> None:
        """One card's objections are not another's."""
        analyzer = Mock()
        analyzer.validate_implementation_task.return_value = found(fault())
        reviewer = CodeReview(Mock(), analyzer)

        sent = [reviewer.review(Path("/r"), None, card, CARD) for card in ("x", "y")]

        assert [r.sends_back for r in sent if r] == [True, True]


def test_a_fault_that_does_not_send_back_gives_no_reasons() -> None:
    """Reasons go to the builder, and it is not asked to do anything."""
    review = Review("objected", "passed", (fault(),), sends_back=False)

    assert (review.reasons(), replace(review, sends_back=True).reasons() != []) == (
        [],
        True,
    )
