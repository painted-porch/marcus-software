"""Unit tests for :mod:`marcus_software.validation.claude_code`."""

from __future__ import annotations

import json
import subprocess
from pathlib import Path
from typing import Any

import pytest

from marcus_software.validation.claude_code import (
    ATTEMPTS,
    REVIEW_MODEL,
    ClaudeCode,
    ReviewerUnavailable,
)

pytestmark = pytest.mark.unit

USAGE = {
    "claude-haiku-4-5": {
        "inputTokens": 10,
        "outputTokens": 20,
        "cacheReadInputTokens": 30,
        "cacheCreationInputTokens": 40,
        "cacheCreationEphemeral1hInputTokens": 40,
        "costUSD": 0.01,
    }
}


def said(text: str = "VALIDATION RESULT: PASS", **more: Any) -> str:
    """What Claude Code prints for one answer."""
    return json.dumps(
        {
            "type": "result",
            "is_error": False,
            "result": text,
            "session_id": "s1",
            "modelUsage": USAGE,
            **more,
        }
    )


class Claude:
    """Stands in for the program: gives the next reply, and keeps each call."""

    def __init__(self, *replies: Any) -> None:
        self.replies, self.calls, self.folders = list(replies), [], []  # type: ignore[var-annotated]

    def __call__(self, argv: list[str], **options: Any) -> Any:
        """Run it."""
        self.calls.append((argv, options))
        self.folders.append(sorted(p.name for p in Path(options["cwd"]).iterdir()))
        reply = self.replies.pop(0)
        if isinstance(reply, Exception):
            raise reply
        code, out = reply if isinstance(reply, tuple) else (0, reply)
        return subprocess.CompletedProcess(argv, code, out, "it broke" if code else "")


def reviewer(*replies: Any) -> tuple[ClaudeCode, Claude, list[float]]:
    """A connection to a stand-in, the stand-in, and the waits it asked for."""
    program, waits = Claude(*replies), []  # type: ignore[var-annotated]
    return ClaudeCode(run=program, sleep=waits.append), program, waits


class TestAsking:
    """One question, one answer, from a program that can touch nothing."""

    def test_the_answer_is_the_text(self) -> None:
        """What the model said, without what the program says about it."""
        ask, _, _ = reviewer(said("✅ CRITERION 1: met"))

        assert ask.ask("Look at this.") == "✅ CRITERION 1: met"

    def test_the_prompt_goes_in_on_standard_input(self) -> None:
        """It holds a whole program's source, too long for a command line."""
        ask, program, _ = reviewer(said())

        ask.ask("the code")

        argv, options = program.calls[0]
        assert (options["input"], "the code" in " ".join(argv)) == ("the code", False)

    def test_the_model_can_be_chosen(self) -> None:
        """The one the paid test used, unless told otherwise."""
        chosen = []
        for more in ({}, {"model": "claude-sonnet-5-5"}):
            program = Claude(said())
            ClaudeCode(run=program, **more).ask("x")  # type: ignore[arg-type]
            argv = program.calls[0][0]
            chosen.append(argv[argv.index("--model") + 1])

        assert chosen == [REVIEW_MODEL, "claude-sonnet-5-5"]

    def test_it_has_no_tools_and_none_of_the_users_settings(self) -> None:
        """The code under review is another agent's text, and may give orders."""
        ask, program, _ = reviewer(said())

        ask.ask("x")

        argv = program.calls[0][0]
        assert (
            argv[argv.index("--tools") + 1],
            "--safe-mode" in argv,
            "--strict-mcp-config" in argv,
            "--no-session-persistence" in argv,
            any("dangerously" in word for word in argv),
        ) == ("", True, True, True, False)

    def test_it_runs_in_an_empty_folder(self) -> None:
        """The project's CLAUDE.md tells its reader to build, not to judge."""
        ask, program, _ = reviewer(said())

        ask.ask("x")

        assert program.folders == [[]]


class TestWhenItFails:
    """A network fails for a moment; a missing program does not come back."""

    @pytest.mark.parametrize(
        "failure",
        [
            (1, ""),
            "not a result",
            said(is_error=True),
            said(result=""),
            subprocess.TimeoutExpired("claude", 1),
        ],
        ids=["exit status", "no result", "error result", "empty answer", "too slow"],
    )
    def test_it_asks_again(self, failure: Any) -> None:
        """The second answer counts, after a wait."""
        ask, _, waits = reviewer(failure, said("fine"))

        assert (ask.ask("x"), len(waits)) == ("fine", 1)

    def test_it_gives_up_and_says_why(self) -> None:
        """The reason of the last try, so that somebody can act on it."""
        ask, program, _ = reviewer(*[(1, "")] * ATTEMPTS)

        with pytest.raises(ReviewerUnavailable, match="it broke"):
            ask.ask("x")
        assert len(program.calls) == ATTEMPTS

    def test_a_missing_program_is_not_asked_twice(self) -> None:
        """The message says what to install."""
        ask, program, _ = reviewer(FileNotFoundError("claude"))

        with pytest.raises(ReviewerUnavailable, match="Claude Code"):
            ask.ask("x")
        assert len(program.calls) == 1


class TestWhatItSpent:
    """Every answer's tokens, in the shape the kernel's report_cost takes."""

    def test_a_call_is_one_record(self) -> None:
        """The counts and the program's own figure (kernel contract, section 7)."""
        ask, _, _ = reviewer(said())
        ask.ask("x")

        [record] = ask.take_costs()

        assert record.pop("at")
        assert record == {
            "seq": "s1/claude-haiku-4-5",
            "provider": "anthropic",
            "model": "claude-haiku-4-5",
            "input_tokens": 10,
            "output_tokens": 20,
            "cache_read_tokens": 30,
            "cache_creation_tokens": 40,
            "cache_creation_1h_tokens": 40,
            "usd": 0.01,
            "priced_by": "claude-code",
            "api": "claude-code-session",
            "basis": "attested",
            "reported_by": "harness",
            "aggregate": True,
        }

    def test_costs_are_handed_over_once(self) -> None:
        """Whoever reports them would otherwise report them twice."""
        ask, _, _ = reviewer(said(), said(session_id="s2"))
        ask.ask("x")
        ask.ask("y")

        assert (len(ask.take_costs()), ask.take_costs()) == (2, [])

    def test_a_failed_answer_is_paid_for_too(self) -> None:
        """An answer that could not be used has used tokens."""
        ask, _, _ = reviewer(said(is_error=True), said(session_id="s2"))
        ask.ask("x")

        assert [r["seq"][:2] for r in ask.take_costs()] == ["s1", "s2"]

    @pytest.mark.parametrize("bad", [None, -1, 1.5, True, "10"])
    def test_a_count_that_makes_no_sense_is_left_out(self, bad: Any) -> None:
        """Read as zero it would understate what the review cost."""
        usage = {"m": {**USAGE["claude-haiku-4-5"], "inputTokens": bad}}
        ask, _, _ = reviewer(said(modelUsage=usage))
        ask.ask("x")

        assert ask.take_costs() == []
