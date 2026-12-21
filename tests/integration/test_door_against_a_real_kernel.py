"""
Integration tests: the door opens against a real Marcus kernel server.

A private server is started from a kernel checkout with its language model
switched off and every provider key removed, on a free port, with its own
board and data folder inside pytest's temporary directory. The tests then
reach it only through ``marcus_software.kernel``. It costs nothing.

The server comes from the ``running_kernel`` fixture in ``conftest.py``,
which says which kernel to start and when the tests are skipped.
"""

import pytest
from marcus_toolkit import server as kernel_server

from marcus_software.kernel import Board, MarcusClientError, open_board

pytestmark = pytest.mark.integration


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
