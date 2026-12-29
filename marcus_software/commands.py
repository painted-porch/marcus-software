"""
Run one shell command to its end, and leave nothing of it behind.

The verifier runs the commands a check card names, and the reviewer runs the
tests that go with a card's files. Both run code another agent wrote, so both
use this: the command has a time limit and a process group of its own, and the
whole group is stopped when it ends.
"""

from __future__ import annotations

import os
import re
import shlex
import shutil
import signal
import subprocess  # nosec B404 - the commands a card names, and its own tests
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable, Dict, Optional, Set

#: Characters of a command's output kept in the evidence.
OUTPUT_TAIL = 2000
#: The exit status with which a shell says that it found no such program.
NO_PROGRAM = 127
#: How the shells name it: ``sh: jq: command not found``, ``sh: 1: jq: not
#: found``, and for a path ``sh: /opt/x: No such file or directory``.
_NOT_FOUND = re.compile(
    r"^(?:\S*sh|env): (?:line \d+: |\d+: )?(\S+): "
    r"(?:command not found|not found|No such file or directory)\s*$",
    re.MULTILINE,
)

#: The shell's own words after which a program is named.
_BEFORE_A_PROGRAM = frozenset(
    "! { if then elif else while until do time exec command env".split()
)


class CannotCheck(Exception):
    """
    The machine, and not the work, keeps a check from being made.

    Sending the work back would blame its builder and use up the card's
    attempts, so a person is asked instead (painted-porch/marcus#979).

    Parameters
    ----------
    reason : str
        What is wrong.
    operator_action : str
        What a person has to do about it.
    """

    def __init__(self, reason: str, operator_action: str) -> None:
        super().__init__(reason)
        self.reason = reason
        self.operator_action = operator_action


@dataclass(frozen=True)
class CheckResult:
    """
    One command's run.

    Parameters
    ----------
    command : str
        The command as written on the card.
    exit_code : int
        Its exit status; -1 when it timed out or could not start.
    seconds : float
        How long it ran.
    output_tail : str
        The end of what it printed, stdout and stderr together.
    timed_out : bool
        True when it was stopped for taking too long.
    probe : str
        The command that showed that the program answers, when there was one.
    why : str
        What went wrong, when the exit status does not say it.
    by_builder : bool
        True for a command the builder named, false for one of setup's.
    """

    command: str
    exit_code: int
    seconds: float
    output_tail: str
    timed_out: bool = False
    probe: str = ""
    why: str = ""
    by_builder: bool = False

    @property
    def reason(self) -> str:
        """Why the check failed, as its builder is told."""
        return self.why or f"{self.command!r} exited {self.exit_code}"

    def to_evidence(self) -> Dict[str, Any]:
        """Return the check as one entry of the close's ``checks``."""
        return {
            "command": self.command,
            "exit_code": self.exit_code,
            "seconds": round(self.seconds, 3),
            "output_tail": self.output_tail,
            **({"readiness_probe": self.probe} if self.probe else {}),
            **({"why": self.why} if self.why else {}),
            **({"named_by": "builder"} if self.by_builder else {}),
        }


def programs_in(command: str) -> Set[str]:
    """
    Return the programs that a shell command line runs itself.

    A word counts where the shell expects a program: at the start, after ``;``,
    ``&&``, ``|`` and the like, and after words such as ``then``. In ``npm run
    lint`` that is ``npm``; ``lint`` belongs to the project (Codex P2 on #22).

    Parameters
    ----------
    command : str
        The command line.

    Returns
    -------
    Set[str]
        Their names as written; empty when the line cannot be read.
    """
    words = shlex.shlex(command.replace("\n", ";"), posix=True, punctuation_chars=True)
    words.whitespace_split = True
    programs: Set[str] = set()
    expected, a_file = True, False
    try:
        for word in words:
            if a_file:
                a_file = False
            elif set(word) <= set("();<>|&"):
                a_file = "<" in word or ">" in word
                expected = expected or not a_file
            elif expected and word not in _BEFORE_A_PROGRAM:
                if not re.match(r"[A-Za-z_]\w*=", word):
                    programs.add(word)
                    expected = False
    except ValueError:
        return set()
    return programs


def missing_program(result: CheckResult) -> Optional[str]:
    """
    Return the program a command names and this machine does not have.

    Only a program that the command itself runs counts. When ``npm test``
    fails because the project's own script calls one that is not there, that is
    the project's fault.

    Parameters
    ----------
    result : CheckResult
        The command's run.

    Returns
    -------
    Optional[str]
        The program, or None when the command failed for another reason.
    """
    if result.exit_code != NO_PROGRAM:
        return None
    named = programs_in(result.command)
    for program in _NOT_FOUND.findall(result.output_tail):
        gone = (
            not Path(program).exists()
            if program.startswith("/")
            else "/" not in program and shutil.which(program) is None
        )
        if program in named and gone:
            return str(program)
    return None


def run_command(
    command: str, cwd: Path, timeout: float, keep: int = OUTPUT_TAIL
) -> CheckResult:
    """
    Run one verification command in ``cwd`` through the shell.

    The command is written on the verify card when the board is set up, as a
    shell command line, so it is run as one. It reads nothing: a command that
    waits for somebody to type would only run out of time. It runs in a
    process group of its own, and that whole group is stopped when the command
    ends or times out, so no process it started outlives the check or the
    worktree (Codex P2 on marcus-software#5). Its output is read as bytes and
    decoded with replacement characters, so output the encoding cannot read is
    kept, not fatal.

    Parameters
    ----------
    command : str
        The command line.
    cwd : Path
        The worktree it runs in.
    timeout : float
        Seconds before it is stopped.
    keep : int
        Characters of its output to keep, from the end.

    Returns
    -------
    CheckResult
        Its exit status (-1 when it timed out or could not start), time and
        output tail.
    """
    started = time.monotonic()
    try:
        process = subprocess.Popen(  # nosec B602 - the card's own setup-written command
            command,
            shell=True,
            cwd=str(cwd),
            stdin=subprocess.DEVNULL,
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
            start_new_session=True,
        )
    except OSError as error:
        return CheckResult(
            command, -1, time.monotonic() - started, f"[could not start: {error}]"
        )
    timed_out = False
    try:
        captured, _ = process.communicate(timeout=timeout)
        code = process.returncode
        output = _text(captured)
    except subprocess.TimeoutExpired:
        stop_group(process)
        captured = _drain(process)
        code, timed_out = -1, True
        output = _text(captured) + f"\n[stopped after {timeout:g} s]"
    finally:
        stop_group(process)
    elapsed = time.monotonic() - started
    return CheckResult(command, code, elapsed, output[-keep:], timed_out)


def stop_group(process: "subprocess.Popen[bytes]") -> None:
    """Kill every process in the command's group; a group already gone is fine."""
    try:
        os.killpg(process.pid, signal.SIGKILL)
    except (ProcessLookupError, PermissionError):
        pass


def _drain(process: "subprocess.Popen[bytes]") -> bytes:
    """Read what a stopped command printed, and reap it."""
    try:
        captured, _ = process.communicate(timeout=10)
        return captured or b""
    except subprocess.TimeoutExpired:
        # A process that left the group still holds the pipe; give up on it.
        process.kill()
        return b""


def _text(value: Any) -> str:
    """Return captured output as text, whether it came back as bytes or str."""
    if value is None:
        return ""
    if isinstance(value, bytes):
        return value.decode(errors="replace")
    return str(value)


Runner = Callable[[str, Path, float], CheckResult]
