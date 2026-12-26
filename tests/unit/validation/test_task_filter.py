"""Unit tests for :mod:`marcus_software.validation.task_filter`."""

from __future__ import annotations

from types import SimpleNamespace

import pytest

from marcus_software.validation.task_filter import should_validate_task

pytestmark = pytest.mark.unit


class TestWhichCardsAreReviewed:
    """A card is reviewed when its labels say that it makes working code."""

    @pytest.mark.parametrize(
        ("labels", "reviewed"),
        [
            (["implement"], True),
            (["Backend", "python"], True),
            (["design"], False),
            (["documentation"], False),
            (["python"], False),
            ([], False),
            (None, False),
        ],
    )
    def test_labels_decide(self, labels: list[str] | None, reviewed: bool) -> None:
        """Capitals do not matter; a card that says nothing is left alone."""
        assert should_validate_task(SimpleNamespace(labels=labels)) is reviewed

    def test_a_label_that_excludes_wins(self) -> None:
        """A card labelled both ways is not reviewed."""
        card = SimpleNamespace(labels=["implement", "testing"])

        assert should_validate_task(card) is False

    def test_a_card_without_labels_is_not_reviewed(self) -> None:
        """Something that has no labels at all is no error."""
        assert should_validate_task(object()) is False
