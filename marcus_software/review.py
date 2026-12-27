"""
The review of a builder's code, as the verifier uses it.

:class:`marcus_software.validation.work_analyzer.WorkAnalyzer` says what it
found. This says what the verifier does about it:

- the card's own tests decide; where there were none, the model does;
- a model that objects although the tests pass is heard and not obeyed: what
  it found goes into the check card's evidence;
- **a model's word alone never ends a card.** The kernel lets a card be sent
  back three times and then gives it up, and everything that waits for it. So
  when only the model objects, and it says the same thing again, has sent the
  card back :data:`SENT_BACK_BY_THE_MODEL` times, or the kernel will not have
  the card redone any more (failed commands count too), the work passes and
  the evidence says that it was overruled. The kernel's own review did the same
  after three refusals, since a model that insisted had stopped 64 cards for
  good (painted-porch/marcus, health report of 2026-04-26);
- a card that lists no criteria is judged by its description, and an objection
  to that is only kept;
- when the model cannot be asked, the work passes and the evidence says that
  nobody reviewed it.
"""

from __future__ import annotations

import logging
from dataclasses import dataclass, replace
from pathlib import Path
from types import SimpleNamespace
from typing import Any, Dict, List, Optional, Protocol, Tuple

from marcus_software.validation.claude_code import ClaudeCode
from marcus_software.validation.retry_tracker import RetryTracker
from marcus_software.validation.validation_models import (
    ValidationIssue,
    ValidationResult,
)
from marcus_software.validation.work_analyzer import Checkout, WorkAnalyzer

logger = logging.getLogger(__name__)

#: How often a card is sent back when only the model objects. One less than
#: the kernel allows, which leaves one for what a command finds.
SENT_BACK_BY_THE_MODEL = 2


@dataclass(frozen=True)
class Review:
    """
    What the review of one card came to.

    Parameters
    ----------
    result : str
        ``clear``: no fault. ``objected``: the model found faults.
        ``tests_failed``: the card's own tests fail. ``not_done``: the model
        could not be asked.
    tests : str
        The card's own tests: ``passed``, ``failed`` or ``none``.
    faults : Tuple[ValidationIssue, ...]
        What was found.
    sends_back : bool
        Whether the work goes back to its builder for it.
    why : str
        Why the model was not asked, or why it was overruled; else empty.
    """

    result: str
    tests: str
    faults: Tuple[ValidationIssue, ...] = ()
    sends_back: bool = False
    why: str = ""

    @property
    def only_the_model(self) -> bool:
        """Whether the work goes back on nothing but the model's word."""
        return self.sends_back and self.result == "objected"

    def overruled(self, why: str) -> Review:
        """Return this review with its faults kept and no longer decisive."""
        return replace(self, sends_back=False, why=why)

    def to_evidence(self) -> Dict[str, Any]:
        """Return the review as the ``review`` field of the close's evidence."""
        return {
            "result": self.result,
            "tests": self.tests,
            "faults": [fault.to_dict() for fault in self.faults],
            "why": self.why,
        }

    def reasons(self) -> List[str]:
        """Return what the builder is told, one reason for each fault."""
        if not self.sends_back:
            return []
        return [
            f"{fault.issue}: {fault.evidence} To do: {fault.remediation}"
            for fault in self.faults
        ]


class Reviewing(Protocol):
    """What the verifier needs from a review."""

    def review(
        self, root: Path, baseline: Optional[str], card_id: str, card: Dict[str, Any]
    ) -> Review:
        """Review one card's code."""

    def take_costs(self) -> List[Dict[str, Any]]:
        """Hand over what the reviews so far cost, once."""


class CodeReview:
    """
    Reviews cards, and remembers how often it sent each one back.

    Parameters
    ----------
    claude : Optional[ClaudeCode]
        The model; Claude Code with its default model unless given.
    analyzer : Optional[WorkAnalyzer]
        What finds the faults; tests pass a stand-in.
    """

    def __init__(
        self,
        claude: Optional[ClaudeCode] = None,
        analyzer: Optional[WorkAnalyzer] = None,
    ) -> None:
        self._claude = claude if claude is not None else ClaudeCode()
        self._analyzer = (
            analyzer if analyzer is not None else WorkAnalyzer(self._claude)
        )
        self._sent_back = RetryTracker()

    def take_costs(self) -> List[Dict[str, Any]]:
        """Hand over what the reviews so far cost, once."""
        return self._claude.take_costs()

    def review(
        self, root: Path, baseline: Optional[str], card_id: str, card: Dict[str, Any]
    ) -> Review:
        """
        Review one card's code.

        Parameters
        ----------
        root : Path
            The folder the builder's commit is checked out in.
        baseline : Optional[str]
            The commit the card's work starts from, when it is known.
        card_id : str
            The builder's card.
        card : Dict[str, Any]
            What it asks for, as setup wrote it on the check card: ``name``,
            ``description``, ``labels``, ``completion_criteria`` and
            ``acceptance_criteria``.

        Returns
        -------
        Review
            What the review came to. Every card is reviewed: setup writes what
            a card asks for only on the check of one that makes code (#16).
        """
        task = SimpleNamespace(
            id=card_id,
            name=card.get("name") or card_id,
            description=card.get("description") or "",
            labels=card.get("labels") or [],
            completion_criteria=card.get("completion_criteria"),
            acceptance_criteria=card.get("acceptance_criteria"),
        )
        found = self._analyzer.validate_implementation_task(
            task, Checkout(root, baseline)
        )
        tests = {True: "passed", False: "failed", None: "none"}[found.tests_passed]
        if found.unanswered:
            return Review("not_done", tests, why=found.unanswered)
        if found.tests_passed is False:
            return Review("tests_failed", tests, tuple(found.issues), sends_back=True)
        if found.passed:
            faults = tuple(found.objections)
            why = "the card's own tests pass, and they decide" if faults else ""
            return Review("objected" if faults else "clear", tests, faults, why=why)
        if not (task.completion_criteria or task.acceptance_criteria):
            overruled = "the card lists no criteria, only a description"
        else:
            overruled = self._heard_enough(card_id, found)
        return Review(
            "objected",
            tests,
            tuple(found.issues),
            sends_back=not overruled,
            why=overruled,
        )

    def _heard_enough(self, card_id: str, found: ValidationResult) -> str:
        """Say why the model is overruled this time, or count its objection."""
        if self._sent_back.is_retry_with_same_issues(card_id, found):
            return "the card was sent back for the same faults before"
        if self._sent_back.get_attempt_count(card_id) >= SENT_BACK_BY_THE_MODEL:
            return (
                f"the card was sent back {SENT_BACK_BY_THE_MODEL} times before on "
                "the model's word alone"
            )
        self._sent_back.record_attempt(card_id, found)
        return ""
