"""
Ask a model one question, through Claude Code.

The reviewer needs a model to read a builder's code. In the kernel it used the
kernel's own model client and API key, which an extension may not import.
Here it runs Claude Code, the command-line tool the builders already work in,
once for each question (decided by Larry on 2026-12-26,
painted-porch/marcus#974). So a review needs no API key of its own: it is
signed in and paid for the way the builders are.

**The model can only answer.** The code under review is another agent's text,
and text can give orders. So Claude Code is started with no tools, without the
user's or the project's settings (``--safe-mode``), and in an empty folder:
the project's ``CLAUDE.md`` tells its reader to build, not to judge.

**What it spent** is kept for whoever holds the board connection to report
with the kernel's ``report_cost`` tool (kernel contract, section 7), in the
shape the launcher uses for a builder's session
(``dev-tools/experiments/runners/session_cost.py`` in painted-porch/marcus).
"""

from __future__ import annotations

import json
import logging
import subprocess  # nosec B404 - a fixed argument list, no shell
import tempfile
import threading
import time
from datetime import datetime, timezone
from typing import Any, Callable, Dict, List, Optional, Tuple

logger = logging.getLogger(__name__)

#: The model that reviews unless told otherwise. It is the kernel's: asked the
#: same way, it caught 15 of 15 planted faults on 2026-12-26 (marcus#1186).
REVIEW_MODEL = "claude-haiku-4-5-20251001"
#: Seconds one answer may take.
ANSWER_TIMEOUT = 300.0
#: How often a question is asked before giving up, and the seconds between.
ATTEMPTS = 3
PAUSES = (2.0, 10.0)
#: In place of Claude Code's own instructions, which are for a coding agent.
SYSTEM_PROMPT = "You review code. Answer exactly in the format you are asked for."
#: The kernel's name for each count, Claude Code's, and whether it must be there.
_COUNTS: Tuple[Tuple[str, str, bool], ...] = (
    ("input_tokens", "inputTokens", True),
    ("output_tokens", "outputTokens", True),
    ("cache_read_tokens", "cacheReadInputTokens", False),
    ("cache_creation_tokens", "cacheCreationInputTokens", False),
    ("cache_creation_1h_tokens", "cacheCreationEphemeral1hInputTokens", False),
)


class ReviewerUnavailable(RuntimeError):
    """The model gave no answer; the message says why."""


class ClaudeCode:
    """
    A model that answers questions, one Claude Code run for each.

    Parameters
    ----------
    model : str
        The model to ask, by the name Claude Code's ``--model`` takes.
    timeout : float
        Seconds one answer may take.
    run : Callable[..., subprocess.CompletedProcess[str]]
        How a program is started; tests pass a stand-in.
    sleep : Callable[[float], None]
        How a pause is waited out; tests pass a stand-in.
    """

    def __init__(
        self,
        model: str = REVIEW_MODEL,
        timeout: float = ANSWER_TIMEOUT,
        run: Callable[..., "subprocess.CompletedProcess[str]"] = subprocess.run,
        sleep: Callable[[float], None] = time.sleep,
    ) -> None:
        self.model = model
        self.timeout = timeout
        self._run = run
        self._sleep = sleep
        self._costs: List[Dict[str, Any]] = []
        # Several questions can be asked at once.
        self._lock = threading.Lock()

    def ask(self, prompt: str) -> str:
        """
        Ask one question and return the answer.

        Parameters
        ----------
        prompt : str
            The whole question, the code included.

        Returns
        -------
        str
            What the model said.

        Raises
        ------
        ReviewerUnavailable
            When Claude Code is not installed, or gave no usable answer in
            ``ATTEMPTS`` tries.
        """
        reason = ""
        for attempt in range(ATTEMPTS):
            if attempt:
                self._sleep(PAUSES[min(attempt, len(PAUSES)) - 1])
            try:
                answer, reason = self._ask_once(prompt)
            except FileNotFoundError as error:
                raise ReviewerUnavailable(
                    "the review needs Claude Code, and there is no `claude` program "
                    "on the PATH; see https://code.claude.com/docs"
                ) from error
            if answer:
                return answer
            logger.warning("Claude Code gave no answer (%s)", reason)
        raise ReviewerUnavailable(
            f"Claude Code gave no answer in {ATTEMPTS} tries: {reason}"
        )

    def take_costs(self) -> List[Dict[str, Any]]:
        """
        Hand over what the answers so far cost, once.

        Returns
        -------
        List[Dict[str, Any]]
            Records for the kernel's ``report_cost``, one for each answer and
            model. Those handed over are forgotten here.
        """
        with self._lock:
            costs, self._costs = self._costs, []
        return costs

    def _ask_once(self, prompt: str) -> Tuple[str, str]:
        """Ask one time; return the answer, or nothing and the reason."""
        with tempfile.TemporaryDirectory(prefix="marcus-review-") as empty:
            try:
                done = self._run(
                    [
                        "claude",
                        "--print",
                        "--output-format",
                        "json",
                        "--model",
                        self.model,
                        "--system-prompt",
                        SYSTEM_PROMPT,
                        "--tools",
                        "",
                        "--safe-mode",
                        "--strict-mcp-config",
                        "--no-session-persistence",
                    ],
                    input=prompt,
                    capture_output=True,
                    text=True,
                    cwd=empty,
                    timeout=self.timeout,
                )
            except subprocess.TimeoutExpired:
                return "", f"no answer within {self.timeout:.0f} seconds"
        result = _result(done.stdout)
        if result is None:
            said = (done.stderr or done.stdout).strip()[-300:]
            return "", f"exit status {done.returncode}: {said or 'it said nothing'}"
        with self._lock:
            self._costs += _cost_records(result)
        text = str(result.get("result") or "").strip()
        if done.returncode or result.get("is_error"):
            return "", text[-300:] or f"exit status {done.returncode}"
        return text, "" if text else "the answer was empty"


def _result(printed: str) -> Optional[Dict[str, Any]]:
    """
    Read the result Claude Code printed.

    Parameters
    ----------
    printed : str
        Everything it wrote to standard output.

    Returns
    -------
    Optional[Dict[str, Any]]
        The result object, or None when there is none. Lines before it, such
        as a notice of an update, are skipped.
    """
    for candidate in (printed, *reversed(printed.splitlines())):
        try:
            parsed = json.loads(candidate)
        except ValueError:
            continue
        if isinstance(parsed, dict) and parsed.get("type") == "result":
            return parsed
    return None


def _cost_records(result: Dict[str, Any]) -> List[Dict[str, Any]]:
    """
    Turn one answer's usage into records for ``report_cost``.

    Parameters
    ----------
    result : Dict[str, Any]
        The result object Claude Code printed.

    Returns
    -------
    List[Dict[str, Any]]
        One record for each model that used tokens. A model with a count that
        is missing or makes no sense is left out and logged: read as zero, it
        would understate what the review cost.
    """
    records: List[Dict[str, Any]] = []
    session = result.get("session_id")
    for model, usage in sorted((result.get("modelUsage") or {}).items()):
        counts = {
            kernel: _count(usage.get(theirs), required)
            for kernel, theirs, required in _COUNTS
        }
        if not session or None in counts.values():
            logger.warning("What %s used in a review could not be read", model)
            continue
        if not any(counts.values()):
            continue
        record: Dict[str, Any] = {
            # The kernel counts a call with the same seq once.
            "seq": f"{session}/{model}",
            "at": datetime.now(timezone.utc).isoformat(),
            "provider": "anthropic",
            "model": model,
            **counts,
        }
        usd = usage.get("costUSD")
        if isinstance(usd, (int, float)) and not isinstance(usd, bool) and usd >= 0:
            record.update(usd=usd, priced_by="claude-code")
        record.update(
            api="claude-code-session",
            basis="attested",
            reported_by="harness",
            aggregate=True,
        )
        records.append(record)
    return records


def _count(value: Any, required: bool) -> Optional[int]:
    """Return one token count, or None when it cannot be trusted."""
    if value is None:
        return None if required else 0
    if isinstance(value, bool) or not isinstance(value, int) or value < 0:
        return None
    return int(value)
