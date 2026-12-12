"""
The extension's one door to Marcus: the toolkit's MCP client.

ADR-0013 (painted-porch/marcus): an extension pulls work through the board,
and the kernel never calls into it. Every extension reaches the kernel the
same way any client does, over MCP, through ``marcus-toolkit``, against a
tagged kernel release. This module is the only place the software-building
extension imports anything from Marcus, so the dependency is auditable:
``tests/unit/test_kernel_surface.py`` fails if any other module imports
``marcus_toolkit``, if anything imports the kernel's ``src`` package, or if
this module takes more than the declared names.

The door is small on purpose. ``open_board`` makes the MCP handshake once and
returns a ``Board``; ``Board.call`` sends one tool call and returns the
kernel's reply. Code that moves here from the kernel reaches the board
through these two and adds what it needs to this module, never beside it.

Two rules hold for every call. A call is sent once: the kernel may already
have acted on a call whose reply was lost, so whether to send it again is the
caller's decision, made where the tool's meaning is known. And every failure
reaches the caller as ``MarcusClientError``, including a reply cut off
mid-transfer, which the toolkit lets through as ``http.client.HTTPException``.
"""

import http.client
from typing import Any, Dict, Optional, Protocol

from marcus_toolkit.client import MarcusClientError, MarcusMCPClient

#: Seconds one request may take before the toolkit gives up on it.
REQUEST_TIMEOUT = 60.0


class ToolClient(Protocol):
    """What ``Board`` needs from the toolkit client."""

    last_error: str

    def connect(self) -> bool:
        """Perform the MCP handshake; False with ``last_error`` set on failure."""

    def call(
        self, name: str, arguments: Optional[Dict[str, Any]] = None
    ) -> Dict[str, Any]:
        """Call a tool and return its reply body, raising when there is none."""


class BoardConnectionError(ConnectionError):
    """The MCP handshake with the Marcus server failed; the message says why."""


class Board:
    """
    A connected Marcus server, as the extension sees it.

    Parameters
    ----------
    client : ToolClient
        A connected ``MarcusMCPClient``, or a stand-in in tests.
    """

    def __init__(self, client: ToolClient) -> None:
        self.client = client

    def call(
        self, name: str, arguments: Optional[Dict[str, Any]] = None
    ) -> Dict[str, Any]:
        """
        Call one tool once and return its reply body.

        Parameters
        ----------
        name : str
            The tool name, for example ``request_next_task``.
        arguments : Optional[Dict[str, Any]]
            The tool arguments; none is sent as an empty set.

        Returns
        -------
        Dict[str, Any]
            The reply body Marcus returned.

        Raises
        ------
        MarcusClientError
            When the call produced no readable reply; the message names the
            tool and the reason.
        """
        try:
            return self.client.call(name, arguments or {})
        except http.client.HTTPException as error:
            raise MarcusClientError(
                f"{name}: reply cut off in transport ({type(error).__name__})"
            ) from error


def open_board(
    url: str,
    client: Optional[ToolClient] = None,
    timeout: float = REQUEST_TIMEOUT,
) -> Board:
    """
    Connect to a Marcus server and return its board.

    Parameters
    ----------
    url : str
        The server's MCP HTTP endpoint, for example
        ``http://127.0.0.1:4777/mcp``.
    client : Optional[ToolClient]
        A client to use instead of a new ``MarcusMCPClient``; for tests.
    timeout : float
        Seconds each request may take.

    Returns
    -------
    Board
        The connected board.

    Raises
    ------
    BoardConnectionError
        When the handshake fails; the message carries the toolkit's reason.
    """
    tool_client: ToolClient = (
        client if client is not None else MarcusMCPClient(url, timeout=timeout)
    )
    if not tool_client.connect():
        raise BoardConnectionError(
            f"could not connect to Marcus at {url}: {tool_client.last_error}"
        )
    return Board(tool_client)


__all__ = [
    "Board",
    "BoardConnectionError",
    "MarcusClientError",
    "REQUEST_TIMEOUT",
    "ToolClient",
    "open_board",
]
