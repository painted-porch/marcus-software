"""
Integration tests: the door opens against a real Marcus kernel server.

A private server is started from a kernel checkout with its language model
switched off and every provider key removed, on a free port, with its own
board and data folder inside pytest's temporary directory. The tests then
reach it only through ``marcus_software.kernel``. It costs nothing.

Two environment variables say which kernel to start:

``MARCUS_CHECKOUT``
    A ``painted-porch/marcus`` checkout at the release this repository pins
    (see README.md, "Kernel release").
``MARCUS_KERNEL_PYTHON``
    An interpreter with the kernel's dependencies installed. It is a
    different interpreter from the one running these tests, which must not be
    able to import kernel code.

Without them the tests are skipped on a developer's machine and fail in CI,
where a skipped live check would look like a passed one.
"""

import os
from pathlib import Path
from typing import Iterator

import pytest
from marcus_toolkit import server as kernel_server

from marcus_software.kernel import Board, MarcusClientError, open_board

pytestmark = pytest.mark.integration

CHECKOUT_VARIABLE = "MARCUS_CHECKOUT"
PYTHON_VARIABLE = "MARCUS_KERNEL_PYTHON"
#: Seconds to wait for the server to answer; a cold CI machine needs most of it.
STARTUP_SECONDS = 120.0


@pytest.fixture(scope="module")
def running_kernel(
    tmp_path_factory: pytest.TempPathFactory,
) -> Iterator[kernel_server.ServerUnderTest]:
    """Start one private kernel server for the module and stop it afterwards."""
    checkout = os.environ.get(CHECKOUT_VARIABLE, "")
    python = os.environ.get(PYTHON_VARIABLE, "")
    if not checkout or not python:
        reason = (
            f"set {CHECKOUT_VARIABLE} and {PYTHON_VARIABLE} to run the door "
            "against a real kernel"
        )
        if os.environ.get("CI"):
            pytest.fail(f"{reason}; in CI a skipped live check is a failure")
        pytest.skip(reason)
    run_dir = tmp_path_factory.mktemp("door")
    data_dir = run_dir / "data"
    config_path = run_dir / "config_marcus.json"
    port = kernel_server.free_port()
    kernel_server.write_config(
        config_path,
        port=port,
        project_name="door-check",
        sqlite_db_path=data_dir / "kanban.db",
    )
    under_test = kernel_server.ServerUnderTest(
        Path(checkout).resolve(),
        data_dir,
        config_path,
        port,
        run_dir / "server.log",
        python=python,
    )
    try:
        under_test.start(wait_seconds=STARTUP_SECONDS)
        yield under_test
    finally:
        under_test.stop()


@pytest.fixture
def board(running_kernel: kernel_server.ServerUnderTest) -> Board:
    """Open the door to the running kernel."""
    return open_board(running_kernel.url)


@pytest.fixture
def greeting() -> str:
    """A string the kernel's ``ping`` is asked to send back."""
    return "marcus-software"


class TestTheDoorAgainstARealKernel:
    """What the unit tests script, checked once against the real thing."""

    def test_ping_through_the_door_is_answered_by_the_kernel(
        self, board: Board, greeting: str
    ) -> None:
        """A contract tool called through the door returns the kernel's reply."""
        reply = board.call("ping", {"echo": greeting})

        assert (reply["status"], reply["echo"]) == ("online", greeting)

    def test_a_tool_the_kernel_does_not_serve_is_a_client_error(
        self, board: Board
    ) -> None:
        """A refusal from the kernel reaches the caller as the door's one error."""
        with pytest.raises(MarcusClientError):
            board.call("no_such_tool")

    def test_the_kernel_called_no_language_model(
        self, board: Board, running_kernel: kernel_server.ServerUnderTest
    ) -> None:
        """The check is free: the server's log names no model provider."""
        board.call("ping")

        assert kernel_server.model_calls_in_log(running_kernel.log_path) == 0
