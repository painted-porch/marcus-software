"""
Integration tests: a product is started with real processes, and none is left.

The servers are Python's own ``http.server`` on a free port, asked with a
Python one-liner, so nothing but this interpreter is needed.
"""

import socket
import subprocess  # nosec B404 - a stand-in for a server left running
import sys
import time
from pathlib import Path

import pytest

from marcus_software import product
from marcus_software.commands import CannotCheck
from marcus_software.product import Start, start_product

pytestmark = pytest.mark.integration


@pytest.fixture
def port() -> int:
    """A port nobody listens on."""
    with socket.socket() as probe:
        probe.bind(("127.0.0.1", 0))
        return int(probe.getsockname()[1])


def _ask(port: int) -> str:
    return (
        f'{sys.executable} -c "import urllib.request as u; '
        f"u.urlopen('http://127.0.0.1:{port}/', timeout=2)\""
    )


def _serve(port: int) -> str:
    return f"{sys.executable} -m http.server {port} --bind 127.0.0.1"


def _answers(port: int) -> bool:
    with socket.socket() as probe:
        return probe.connect_ex(("127.0.0.1", port)) == 0


def test_a_server_that_answers_passes_and_is_stopped(tmp_path: Path, port: int) -> None:
    """It is asked until it answers, and its port is free again afterwards."""
    done = start_product(Start(_serve(port), _ask(port)), tmp_path)

    time.sleep(0.2)
    assert (done.exit_code, done.why, _answers(port)) == (0, "", False)


def test_a_server_that_stops_says_so_with_what_it_printed(
    tmp_path: Path, port: int
) -> None:
    """The builder is told the exit status, and the output is in the evidence."""
    command = f"{sys.executable} -c \"print('no config'); raise SystemExit(3)\""

    done = start_product(Start(command, _ask(port)), tmp_path)

    assert (
        done.exit_code,
        "exit 3" in done.reason,
        "no config" in done.output_tail,
    ) == (
        3,
        True,
        True,
    )


def test_a_server_that_crashes_while_it_is_asked_fails(tmp_path: Path) -> None:
    """Codex P2 on #22: it answered, and had stopped with an error by then."""
    start = Start(
        "touch ready; sleep 0.3; exit 3", "sleep 0.15; test -f ready && sleep 0.5"
    )

    done = start_product(start, tmp_path)

    assert (done.exit_code, "exit 3" in done.reason) == (3, True)


def test_a_server_that_never_answers_fails_in_time(
    tmp_path: Path, port: int, monkeypatch: pytest.MonkeyPatch
) -> None:
    """It runs and listens nowhere, printing more than a pipe holds."""
    monkeypatch.setattr(product, "READY_SECONDS", 2.0)
    command = f"{sys.executable} -c \"import time; print('x' * 300000, flush=True); time.sleep(60)\""

    began = time.monotonic()
    done = start_product(Start(command, _ask(port)), tmp_path)

    assert (done.exit_code, "did not succeed" in done.reason) == (1, True)
    assert time.monotonic() - began < 10


def test_another_program_in_its_place_is_the_machines_fault(
    tmp_path: Path, port: int
) -> None:
    """A server that a builder left running would answer for a broken product."""
    left = subprocess.Popen(  # nosec B603 - fixed argv
        [sys.executable, "-m", "http.server", str(port), "--bind", "127.0.0.1"],
        stdout=subprocess.DEVNULL,
        stderr=subprocess.DEVNULL,
    )
    try:
        while not _answers(port):
            time.sleep(0.05)
        with pytest.raises(CannotCheck) as problem:
            start_product(Start("exit 1", _ask(port)), tmp_path)
    finally:
        left.kill()
        left.wait()

    assert "already answers" in problem.value.reason


def test_a_probe_that_always_succeeds_is_the_builders_fault(tmp_path: Path) -> None:
    """``true`` shows nothing, and no person can do anything about it."""
    done = start_product(Start("sleep 60", "true"), tmp_path)

    assert (done.exit_code, "before the product is started" in done.reason) == (1, True)


def test_a_server_without_a_probe_is_told_what_is_missing(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The command never ends; the reason names the field to send."""
    monkeypatch.setattr(product, "END_SECONDS", 0.5)

    done = start_product(Start("sleep 60"), tmp_path)

    assert (done.exit_code, "readiness_probe" in done.reason) == (-1, True)


def test_a_command_that_ends_is_run_in_the_checkout(tmp_path: Path) -> None:
    """A command-line program is started once, where its files are."""
    (tmp_path / "app.py").write_text("print('usage: app')\n")

    done = start_product(Start(f"{sys.executable} app.py --help"), tmp_path)

    assert (done.exit_code, "usage: app" in done.output_tail, done.by_builder) == (
        0,
        True,
        True,
    )
