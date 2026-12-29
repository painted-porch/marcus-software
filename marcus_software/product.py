"""
Start the finished product, the way its builder says it is started.

The check of an ``integration`` card is the only one that sees the whole
product. Until painted-porch/marcus#980 it ran the same commands as every other
check, so nobody but the builder had ever started the thing that was built.

The builder says how, in the evidence it closes its card with:

- ``start_command``: a command that ends by itself, or, together with
  ``readiness_probe``, a program that keeps running. The probe is a command
  that succeeds once the program answers.
- ``verifications``: more of the same, a list of ``{"command": ...}`` with a
  ``readiness_probe`` where one is needed.

They run after the commands written on the check card at setup and never in
their place: a builder that chose its own check could choose an easy one
(marcus#636). What they add is that the product was started by somebody else,
at the commit that is about to land.
"""

from __future__ import annotations

import re
import subprocess  # nosec B404 - the command a builder says starts its product
import tempfile
import time
from dataclasses import dataclass, replace
from pathlib import Path
from typing import Any, Callable, List, Mapping, Tuple

from marcus_software.commands import (
    OUTPUT_TAIL,
    CannotCheck,
    CheckResult,
    run_command,
    stop_group,
)

#: The integration card's evidence that says how its product is started.
START_KEY = "start_command"
PROBE_KEY = "readiness_probe"
MORE_KEY = "verifications"
#: Seconds a command that ends by itself may take.
END_SECONDS = 300.0
#: Seconds a program that keeps running has until it answers.
READY_SECONDS = 60.0
#: Seconds one try of the probe may take, and the pause before the next.
PROBE_SECONDS = 5.0
PROBE_PAUSE = 0.5
#: A probe that asks over the network, where another program can answer.
_NETWORK = re.compile(r"localhost|127\.0\.0\.1|0\.0\.0\.0|\[::1\]|https?://|:\d{2,5}\b")


@dataclass(frozen=True)
class Start:
    """
    One way to start the product.

    Parameters
    ----------
    command : str
        The command line.
    probe : str
        What succeeds once the program answers; empty for a command that ends
        by itself.
    """

    command: str
    probe: str = ""


def _line(value: Any, name: str) -> str:
    """Return a command line, or an empty string for one that was not given."""
    if value is None:
        return ""
    if not isinstance(value, str):
        raise ValueError(f"{name} must be one command line, not {value!r}")
    return value.strip()


def starts_in(inputs: Mapping[str, Any]) -> Tuple[Start, ...]:
    """
    Read how the product is started from the check card's inputs.

    The kernel copies the builder's evidence there.

    Parameters
    ----------
    inputs : Mapping[str, Any]
        The check card's inputs.

    Returns
    -------
    Tuple[Start, ...]
        Each way once, in the builder's order; empty when it named none.

    Raises
    ------
    ValueError
        When what the builder wrote cannot be read as commands.
    """
    more = inputs.get(MORE_KEY)
    if more is None:
        more = []
    if not isinstance(more, list) or not all(isinstance(m, dict) for m in more):
        raise ValueError(f"{MORE_KEY} must be a list of objects with a command each")
    found: List[Start] = []
    first = _line(inputs.get(START_KEY), START_KEY)
    if first:
        found.append(Start(first, _line(inputs.get(PROBE_KEY), PROBE_KEY)))
    for entry in more:
        command = _line(entry.get("command"), f"a command in {MORE_KEY}")
        if not command:
            raise ValueError(f"an entry of {MORE_KEY} has no command: {dict(entry)!r}")
        found.append(Start(command, _line(entry.get(PROBE_KEY), PROBE_KEY)))
    return tuple(dict.fromkeys(found))


def start_product(start: Start, cwd: Path) -> CheckResult:
    """
    Start the product once in ``cwd``, and leave nothing of it running.

    Parameters
    ----------
    start : Start
        How.
    cwd : Path
        A clean checkout of the commit that is checked.

    Returns
    -------
    CheckResult
        Exit status 0 when the command ended well, or when the program
        answered; ``why`` says what went wrong otherwise.

    Raises
    ------
    CannotCheck
        When another program already answers the probe.
    """
    if start.probe:
        return _until_it_answers(start, cwd)
    done = replace(run_command(start.command, cwd, END_SECONDS), by_builder=True)
    if done.timed_out:
        return replace(
            done,
            why=f"{start.command!r} was still running after {END_SECONDS:g} s; a "
            f"program that keeps running needs a {PROBE_KEY} with it",
        )
    return done


def _until_it_answers(start: Start, cwd: Path) -> CheckResult:
    """Start a program that keeps running and wait until its probe succeeds."""

    def probe() -> CheckResult:
        return run_command(start.probe, cwd, PROBE_SECONDS)

    def result(code: int, why: str, output: str) -> CheckResult:
        return CheckResult(
            start.command,
            code,
            time.monotonic() - began,
            output[-OUTPUT_TAIL:],
            probe=start.probe,
            why=why,
            by_builder=True,
        )

    began = time.monotonic()
    if probe().exit_code == 0:
        if _NETWORK.search(start.probe):
            raise CannotCheck(
                f"something already answers {start.probe!r} before the product is "
                "started, so the check would pass whatever the product does",
                "Stop the program that answers it on the verifier's machine; often "
                "it is a server that a builder left running.",
            )
        return result(
            1,
            f"the {PROBE_KEY} {start.probe!r} succeeds before the product is "
            "started, so it does not show that the product answers",
            "",
        )
    # A file and not a pipe: a server that prints more than a pipe holds would
    # stand still, and nobody reads while it runs.
    with tempfile.TemporaryFile() as printed:
        try:
            process = subprocess.Popen(  # nosec B602 - as run_command does
                start.command,
                shell=True,
                cwd=str(cwd),
                stdin=subprocess.DEVNULL,
                stdout=printed,
                stderr=subprocess.STDOUT,
                start_new_session=True,
            )
        except OSError as error:
            raise CannotCheck(*_no_process(start.command, error)) from error
        answered = False
        try:
            while not answered and time.monotonic() - began < READY_SECONDS:
                # One that ended well may have left the server behind it.
                if process.poll() not in (None, 0):
                    break
                last = probe()
                answered = last.exit_code == 0
                if not answered:
                    time.sleep(PROBE_PAUSE)
            code = process.poll()
        finally:
            stop_group(process)
            process.wait()
        printed.seek(0)
        output = printed.read().decode(errors="replace")
    if code not in (None, 0):
        when = "while it was asked" if answered else f"before {start.probe!r} succeeded"
        return result(
            code or 1, f"{start.command!r} stopped (exit {code}) {when}", output
        )
    if answered:
        return result(0, "", output)
    return result(
        1,
        f"{start.probe!r} did not succeed within {READY_SECONDS:g} s of "
        f"{start.command!r}",
        output,
    )


def _no_process(command: str, error: OSError) -> Tuple[str, str]:
    """Say that the machine starts no process, and what to do about it."""
    return (
        f"the machine could not start {command!r}: {error}",
        "Look at the verifier's machine: it may be out of memory, processes or "
        "disk space.",
    )


Starter = Callable[[Start, Path], CheckResult]
