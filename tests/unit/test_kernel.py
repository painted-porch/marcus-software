"""
Unit tests for ``marcus_software.kernel``, the extension's one door to Marcus.

The door is ``marcus_toolkit``'s MCP client and nothing else. These tests
drive ``Board`` and ``open_board`` through a scripted stand-in for that
client, so no server and no network are involved.
"""

import http.client
from typing import Any, Dict, List, Optional, Tuple

import pytest
from marcus_toolkit.client import MarcusClientError

from marcus_software import kernel
from marcus_software.kernel import (
    Board,
    BoardConnectionError,
    open_agent,
    open_board,
)

pytestmark = pytest.mark.unit


class ScriptedClient:
    """A stand-in for ``MarcusMCPClient`` that replays scripted replies.

    Parameters
    ----------
    replies : Optional[List[Any]]
        One entry per ``call``: a reply dict, or an exception to raise.
    connects : bool
        What ``connect`` returns.
    refusal : str
        What ``last_error`` says when ``connect`` returns False.
    """

    def __init__(
        self,
        replies: Optional[List[Any]] = None,
        connects: bool = True,
        refusal: str = "",
    ) -> None:
        self.replies = list(replies or [])
        self.connects = connects
        self.calls: List[Tuple[str, Dict[str, Any]]] = []
        self.last_error = "" if connects else refusal

    def connect(self) -> bool:
        """Report the scripted connect result."""
        return self.connects

    def call(
        self, name: str, arguments: Optional[Dict[str, Any]] = None
    ) -> Dict[str, Any]:
        """Record the call and replay the next scripted reply."""
        self.calls.append((name, dict(arguments or {})))
        reply = self.replies.pop(0)
        if isinstance(reply, Exception):
            raise reply
        return dict(reply)


@pytest.fixture
def url() -> str:
    """An MCP endpoint address; nothing listens on it."""
    return "http://127.0.0.1:4777/mcp"


@pytest.fixture
def reply() -> Dict[str, Any]:
    """A reply body in the shape the kernel's ``ping`` returns."""
    return {"success": True, "status": "online", "echo": "hello"}


@pytest.fixture
def refusal() -> str:
    """The reason a toolkit client gives when the handshake fails."""
    return "HTTP 404 from http://127.0.0.1:4777/mcp/: Not Found"


class TestOpenBoard:
    """``open_board`` connects once and hands back a board, or says why not."""

    def test_open_board_returns_a_board_over_the_connected_client(
        self, url: str
    ) -> None:
        """The board wraps the very client that made the handshake."""
        client = ScriptedClient()

        board = open_board(url, client=client)

        assert board.client is client

    def test_open_board_raises_with_the_reason_when_the_handshake_fails(
        self, url: str, refusal: str
    ) -> None:
        """A failed handshake names the address and the toolkit's reason."""
        client = ScriptedClient(connects=False, refusal=refusal)

        with pytest.raises(BoardConnectionError) as raised:
            open_board(url, client=client)

        assert str(raised.value) == f"could not connect to Marcus at {url}: {refusal}"

    def test_open_board_builds_the_toolkit_client_for_the_url_and_timeout(
        self, url: str, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        """With no client given, the toolkit's own is built for this address."""
        built: List[Tuple[str, float]] = []

        def build(marcus_url: str, timeout: float) -> ScriptedClient:
            built.append((marcus_url, timeout))
            return ScriptedClient()

        monkeypatch.setattr(kernel, "MarcusMCPClient", build)

        open_board(url, timeout=7.5)

        assert built == [(url, 7.5)]


class TestBoardCall:
    """``Board.call`` sends one tool call and returns the kernel's reply."""

    def test_call_returns_the_reply_the_kernel_gave(
        self, reply: Dict[str, Any]
    ) -> None:
        """The reply body comes back as the kernel sent it."""
        board = Board(ScriptedClient([reply]))

        answer = board.call("ping", {"echo": "hello"})

        assert answer == reply

    def test_call_sends_the_tool_name_and_the_arguments(
        self, reply: Dict[str, Any]
    ) -> None:
        """Exactly one call reaches the client, as written."""
        client = ScriptedClient([reply])

        Board(client).call("ping", {"echo": "hello"})

        assert client.calls == [("ping", {"echo": "hello"})]

    def test_call_sends_no_arguments_when_none_are_given(
        self, reply: Dict[str, Any]
    ) -> None:
        """A tool that takes no arguments is called with an empty set."""
        client = ScriptedClient([reply])

        Board(client).call("ping")

        assert client.calls == [("ping", {})]

    def test_call_reports_a_reply_cut_off_in_transport_as_a_client_error(
        self,
    ) -> None:
        """The toolkit lets ``http.client`` errors through; the door does not."""
        board = Board(ScriptedClient([http.client.IncompleteRead(b"half a rep")]))

        with pytest.raises(MarcusClientError) as raised:
            board.call("request_next_task", {"agent_id": "worker-1"})

        assert str(raised.value) == (
            "request_next_task: reply cut off in transport (IncompleteRead)"
        )

    def test_call_lets_the_toolkits_own_error_through_unchanged(self) -> None:
        """A tool error from the server reaches the caller as the toolkit worded it."""
        error = MarcusClientError("no_such_tool: no structured result in the reply")
        board = Board(ScriptedClient([error]))

        with pytest.raises(MarcusClientError) as raised:
            board.call("no_such_tool")

        assert raised.value is error

    def test_call_is_sent_once_even_when_it_fails(self) -> None:
        """The door never repeats a call; whether to try again is the caller's."""
        client = ScriptedClient([MarcusClientError("create_project: timed out")])

        with pytest.raises(MarcusClientError):
            Board(client).call("create_project", {"project_name": "demo"})

        assert len(client.calls) == 1


class AgentClient(ScriptedClient):
    """A stand-in that also answers ``call_tool``, as the agent shell calls it."""

    def call_tool(
        self, name: str, arguments: Optional[Dict[str, Any]] = None
    ) -> Optional[Dict[str, Any]]:
        """Record the call and replay the next scripted reply."""
        return self.call(name, arguments)


class TestOpenAgent:
    """``open_agent`` connects once and hands back the toolkit's agent shell."""

    def test_the_agent_registers_with_the_role_and_skills_given(self, url: str) -> None:
        """The shell sends the role and skills on its first pull."""
        client = AgentClient(
            replies=[{"success": True}, {"success": True, "data": []}],
        )
        agent = open_agent(
            url,
            "verifier-1",
            "proj-1",
            role="verifier",
            skills=["verify"],
            client=client,
        )

        agent.register()

        assert (
            client.calls[0][0],
            client.calls[0][1]["role"],
            client.calls[0][1]["skills"],
        ) == (
            "register_agent",
            "verifier",
            ["verify"],
        )

    def test_a_failed_handshake_says_why(self, url: str, refusal: str) -> None:
        """The toolkit's reason reaches the caller, as for ``open_board``."""
        client = AgentClient(connects=False, refusal=refusal)

        with pytest.raises(BoardConnectionError, match="404"):
            open_agent(
                url,
                "verifier-1",
                "proj-1",
                role="verifier",
                skills=["verify"],
                client=client,
            )
