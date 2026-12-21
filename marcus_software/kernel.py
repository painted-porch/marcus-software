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
kernel's reply. ``open_agent`` makes the same handshake and returns the
toolkit's pull-loop agent shell, for code that works cards the way any agent
does: register, pull, report. Code that moves here from the kernel reaches the board
through these two and adds what it needs to this module, never beside it.

Two rules hold for every call. A call is sent once: the kernel may already
have acted on a call whose reply was lost, so whether to send it again is the
caller's decision, made where the tool's meaning is known. And every failure
reaches the caller as ``MarcusClientError``, including a reply cut off
mid-transfer, which the toolkit lets through as ``http.client.HTTPException``.
"""

import http.client
import time
from typing import Any, Callable, Dict, Optional, Protocol, Sequence

from marcus_toolkit.agent import BoardAgent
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


class AgentClient(Protocol):
    """What the toolkit's agent shell needs from a client."""

    last_error: str

    def connect(self) -> bool:
        """Perform the MCP handshake; False with ``last_error`` set on failure."""

    def call_tool(
        self, name: str, arguments: Optional[Dict[str, Any]] = None
    ) -> Optional[Dict[str, Any]]:
        """Call a tool and return its reply body, or None when there is none."""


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


def open_agent(
    url: str,
    agent_id: str,
    project_id: str,
    *,
    role: str,
    skills: Sequence[str],
    client: Optional[AgentClient] = None,
    timeout: float = REQUEST_TIMEOUT,
    sleep: Callable[[float], None] = time.sleep,
) -> BoardAgent:
    """
    Connect to a Marcus server and return an agent that works its cards.

    Parameters
    ----------
    url : str
        The server's MCP HTTP endpoint.
    agent_id : str
        The agent's id on the board.
    project_id : str
        The project it registers to; Marcus offers work only to an agent
        registered with a project.
    role : str
        The role sent on registration. A kernel from contract 2.7.0 offers a
        card type that declares ``offered_to_roles`` only to those roles.
    skills : Sequence[str]
        The skills sent on registration.
    client : Optional[AgentClient]
        A client to use instead of a new ``MarcusMCPClient``; for tests.
    timeout : float
        Seconds each request may take.
    sleep : Callable[[float], None]
        How the agent waits out "ask again" replies; tests pass a stub.

    Returns
    -------
    BoardAgent
        The toolkit's agent shell, connected and not yet registered.

    Raises
    ------
    BoardConnectionError
        When the handshake fails; the message carries the toolkit's reason.
    """
    agent_client: AgentClient = (
        client if client is not None else MarcusMCPClient(url, timeout=timeout)
    )
    if not agent_client.connect():
        raise BoardConnectionError(
            f"could not connect to Marcus at {url}: {agent_client.last_error}"
        )
    return BoardAgent(
        agent_client, agent_id, project_id, role=role, skills=skills, sleep=sleep
    )


__all__ = [
    "AgentClient",
    "Board",
    "BoardAgent",
    "BoardConnectionError",
    "MarcusClientError",
    "REQUEST_TIMEOUT",
    "ToolClient",
    "open_agent",
    "open_board",
]
