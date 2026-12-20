"""
Unit tests for marcus_software.transcript_reader.

The reader walks a Claude Code session log (one JSON object per line) and
returns one model call for every ``assistant`` record that carries a
``message.usage`` block. It came from the Marcus kernel
(``src/cost_tracking/worker_ingester.py``), where it wrote each call into the
kernel's cost ledger itself. An extension may not import the kernel, so here
it writes nothing: each call comes back as a record in the shape the kernel's
``report_cost`` tool takes, with the card the reader attributes it to.

These tests use synthetic logs written to ``tmp_path``; no Claude Code
session is needed.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Dict, List, Optional

import pytest

from marcus_software.transcript_reader import (
    AgentBinding,
    ReadCall,
    TranscriptReader,
    by_card,
)

pytestmark = pytest.mark.unit

#: Every key a ``report_cost`` record may carry (kernel contract 2.5.0,
#: section 7). The kernel refuses a record with any other key.
ALLOWED_RECORD_KEYS = {
    "seq",
    "at",
    "provider",
    "model",
    "input_tokens",
    "output_tokens",
    "cache_read_tokens",
    "cache_creation_tokens",
    "reasoning_tokens",
    "usd",
    "priced_by",
    "api",
    "basis",
    "reported_by",
}


def _assistant_record(
    *,
    session_id: str = "sess_1",
    uuid: str = "u_1",
    request_id: Optional[str] = "req_1",
    timestamp: str = "2026-05-10T14:00:00.000Z",
    cwd: str = "/Users/me/exp/agent_1",
    model: str = "claude-sonnet-4-6",
    input_tokens: Any = 100,
    cache_creation_input_tokens: Any = 200,
    cache_read_input_tokens: Any = 400,
    output_tokens: Any = 50,
) -> Dict[str, Any]:
    """Build an ``assistant`` record matching the real shape."""
    record: Dict[str, Any] = {
        "type": "assistant",
        "uuid": uuid,
        "sessionId": session_id,
        "timestamp": timestamp,
        "cwd": cwd,
        "message": {
            "model": model,
            "usage": {
                "input_tokens": input_tokens,
                "cache_creation_input_tokens": cache_creation_input_tokens,
                "cache_read_input_tokens": cache_read_input_tokens,
                "output_tokens": output_tokens,
            },
        },
    }
    if request_id is not None:
        record["requestId"] = request_id
    return record


def _assistant_with_tool(
    *,
    session_id: str = "sess_1",
    uuid: str = "u_1",
    request_id: str = "req_1",
    tool_name: str = "Edit",
) -> Dict[str, Any]:
    """Assistant record whose content carries one tool_use block."""
    rec = _assistant_record(session_id=session_id, uuid=uuid, request_id=request_id)
    rec["message"]["content"] = [{"type": "tool_use", "name": tool_name, "input": {}}]
    return rec


def _user_with_task_result(
    *, session_id: str, task_id: str, shape: str = "task"
) -> Dict[str, Any]:
    """User record with one tool_result echoing a task id.

    ``shape='task'`` is the ``request_next_task`` reply (``result.task.id``);
    ``shape='data'`` is the ``log_artifact`` reply (``result.data.task_id``).
    """
    if shape == "task":
        payload = json.dumps({"result": {"success": True, "task": {"id": task_id}}})
    else:
        payload = json.dumps(
            {"result": {"success": True, "data": {"task_id": task_id}}}
        )
    return {
        "type": "user",
        "sessionId": session_id,
        "message": {"content": [{"type": "tool_result", "content": payload}]},
    }


def _write_jsonl(path: Path, records: List[Any]) -> Path:
    """Serialize records as one JSON object per line."""
    path.write_text(
        "\n".join(r if isinstance(r, str) else json.dumps(r) for r in records) + "\n"
    )
    return path


def _reader(binding: Optional[AgentBinding] = None) -> TranscriptReader:
    """Return a reader that binds every record to one agent."""
    bound = binding or AgentBinding(agent_id="agent_unicorn_1")
    return TranscriptReader(resolve_binding=lambda _record: bound)


def _read(tmp_path: Path, records: List[Any]) -> List[ReadCall]:
    """Write the records to one log and read it."""
    return _reader().read_file(_write_jsonl(tmp_path / "sess.jsonl", records))


class TestReadFile:
    """One log, read end to end."""

    def test_each_assistant_record_with_usage_is_one_call(self, tmp_path: Path) -> None:
        """Two assistant turns come back as two calls, in order."""
        calls = _read(
            tmp_path,
            [
                _assistant_record(uuid="u1", request_id="req_1"),
                _assistant_record(uuid="u2", request_id="req_2", input_tokens=200),
            ],
        )

        assert [c.record["seq"] for c in calls] == ["req_1", "req_2"]

    def test_the_record_is_in_the_shape_report_cost_takes(self, tmp_path: Path) -> None:
        """The kernel's names for the counts, and no key the kernel refuses."""
        (call,) = _read(tmp_path, [_assistant_record()])

        assert call.record == {
            "seq": "req_1",
            "at": "2026-05-10T14:00:00.000Z",
            "provider": "anthropic",
            "model": "claude-sonnet-4-6",
            "input_tokens": 100,
            "output_tokens": 50,
            "cache_read_tokens": 400,
            "cache_creation_tokens": 200,
            "api": "claude-code-transcript",
            "basis": "vendor_usage_block",
            "reported_by": "harness",
        }
        assert set(call.record) <= ALLOWED_RECORD_KEYS

    def test_what_the_kernel_stamps_is_beside_the_record_not_in_it(
        self, tmp_path: Path
    ) -> None:
        """The agent, the card and the session travel with the call."""
        binding = AgentBinding(agent_id="worker-7", parent_agent_id="worker-1")
        path = _write_jsonl(tmp_path / "s.jsonl", [_assistant_record()])

        (call,) = _reader(binding).read_file(path)

        assert (call.agent_id, call.parent_agent_id, call.session_id) == (
            "worker-7",
            "worker-1",
            "sess_1",
        )
        assert not {"agent_id", "task_id", "session_id"} & set(call.record)

    def test_records_that_are_not_model_calls_are_skipped(self, tmp_path: Path) -> None:
        """User turns, queue operations and assistant turns with no usage."""
        no_usage = _assistant_record(uuid="u2", request_id="req_2")
        del no_usage["message"]["usage"]

        calls = _read(
            tmp_path,
            [
                {"type": "user", "sessionId": "sess_1", "content": "hi"},
                {"type": "queue-operation", "operation": "enqueue"},
                no_usage,
                _assistant_record(uuid="u3", request_id="req_3"),
            ],
        )

        assert [c.record["seq"] for c in calls] == ["req_3"]

    def test_a_record_the_resolver_declines_is_skipped(self, tmp_path: Path) -> None:
        """Returning no binding drops the call."""
        path = _write_jsonl(tmp_path / "s.jsonl", [_assistant_record()])

        assert TranscriptReader(resolve_binding=lambda _r: None).read_file(path) == []

    def test_malformed_lines_are_skipped(self, tmp_path: Path) -> None:
        """A half-written line does not lose the lines around it."""
        calls = _read(
            tmp_path,
            [
                _assistant_record(uuid="u1", request_id="req_1"),
                "{not json",
                "",
                _assistant_record(uuid="u2", request_id="req_2"),
            ],
        )

        assert len(calls) == 2

    def test_a_call_with_no_request_id_gets_a_seq_from_its_session_and_turn(
        self, tmp_path: Path
    ) -> None:
        """The seq must be the same every time the same log is read."""
        (call,) = _read(tmp_path, [_assistant_record(request_id=None)])

        assert call.record["seq"] == "sess_1:1"

    @pytest.mark.parametrize(
        "bad",
        [
            {"input_tokens": None},
            {"output_tokens": "50"},
            {"input_tokens": -1},
            {"output_tokens": True},
            {"cache_read_input_tokens": "400"},
            {"timestamp": ""},
        ],
    )
    def test_a_call_with_a_missing_or_invalid_count_or_time_is_left_out(
        self, tmp_path: Path, bad: Dict[str, Any]
    ) -> None:
        """A count read as zero would understate the call; the kernel needs a time."""
        calls = _read(
            tmp_path,
            [
                _assistant_record(uuid="u1", request_id="req_1", **bad),
                _assistant_record(uuid="u2", request_id="req_2"),
            ],
        )

        assert [c.record["seq"] for c in calls] == ["req_2"]

    def test_an_absent_cache_count_is_zero(self, tmp_path: Path) -> None:
        """Nothing was cached on that call."""
        record = _assistant_record()
        del record["message"]["usage"]["cache_read_input_tokens"]
        record["message"]["usage"]["cache_creation_input_tokens"] = None

        (call,) = _read(tmp_path, [record])

        assert (
            call.record["cache_read_tokens"],
            call.record["cache_creation_tokens"],
        ) == (0, 0)


class TestTurnIndex:
    """Each session counts its own turns."""

    def test_turns_count_up_within_a_session(self, tmp_path: Path) -> None:
        """1, 2, 3 in the order the log has them."""
        calls = _read(
            tmp_path,
            [
                _assistant_record(uuid=f"u{i}", request_id=f"req_{i}")
                for i in range(1, 4)
            ],
        )

        assert [c.turn_index for c in calls] == [1, 2, 3]

    def test_two_sessions_count_separately(self, tmp_path: Path) -> None:
        """One reader, two logs."""
        reader = _reader()
        a = _write_jsonl(
            tmp_path / "a.jsonl",
            [
                _assistant_record(session_id="A", uuid="a1", request_id="ra1"),
                _assistant_record(session_id="A", uuid="a2", request_id="ra2"),
            ],
        )
        b = _write_jsonl(
            tmp_path / "b.jsonl",
            [_assistant_record(session_id="B", uuid="b1", request_id="rb1")],
        )

        turns = {
            c.record["seq"]: c.turn_index
            for c in reader.read_file(a) + reader.read_file(b)
        }

        assert turns == {"ra1": 1, "ra2": 2, "rb1": 1}

    def test_a_skipped_record_does_not_use_up_a_turn(self, tmp_path: Path) -> None:
        """A call left out for a bad count leaves no gap."""
        calls = _read(
            tmp_path,
            [
                _assistant_record(uuid="u1", request_id="req_1", input_tokens=None),
                _assistant_record(uuid="u2", request_id="req_2"),
            ],
        )

        assert [c.turn_index for c in calls] == [1]


class TestReadingTwice:
    """One reader never returns the same call twice."""

    def test_a_log_read_again_by_the_same_reader_gives_nothing_new(
        self, tmp_path: Path
    ) -> None:
        """Deduplicated on each record's uuid."""
        reader = _reader()
        path = _write_jsonl(tmp_path / "s.jsonl", [_assistant_record()])

        assert len(reader.read_file(path)) == 1
        assert reader.read_file(path) == []

    def test_a_call_with_no_request_id_is_not_returned_twice_either(
        self, tmp_path: Path
    ) -> None:
        """Its record's uuid is what says it was read before."""
        reader = _reader()
        path = _write_jsonl(tmp_path / "s.jsonl", [_assistant_record(request_id=None)])

        assert len(reader.read_file(path)) == 1
        assert reader.read_file(path) == []


class TestOneReplyLoggedAsSeveralRecords:
    """Claude Code logs one model reply as one record per content block."""

    def test_records_sharing_a_request_id_are_one_call_and_the_first_wins(
        self, tmp_path: Path
    ) -> None:
        """The same request id and usage twice is one call, not two."""
        text_block = _assistant_record(uuid="u1", request_id="req_1")
        text_block["message"]["content"] = [{"type": "text", "text": "I will edit."}]
        tool_block = _assistant_with_tool(uuid="u2", request_id="req_1")

        calls = _read(tmp_path, [text_block, tool_block])

        assert [c.record["seq"] for c in calls] == ["req_1"]
        assert calls[0].tool_intent == "worker_text"

    def test_turn_numbers_count_records_as_the_kernels_reader_did(
        self, tmp_path: Path
    ) -> None:
        """A reply logged as two records uses two numbers; the next call is 3."""
        calls = _read(
            tmp_path,
            [
                _assistant_record(uuid="u1", request_id="req_1"),
                _assistant_record(uuid="u2", request_id="req_1"),
                _assistant_record(uuid="u3", request_id="req_2"),
            ],
        )

        assert [(c.record["seq"], c.turn_index) for c in calls] == [
            ("req_1", 1),
            ("req_2", 3),
        ]

    def test_two_calls_with_no_request_id_are_two_calls(self, tmp_path: Path) -> None:
        """Without a request id there is nothing to say they are one reply."""
        calls = _read(
            tmp_path,
            [
                _assistant_record(uuid="u1", request_id=None),
                _assistant_record(uuid="u2", request_id=None),
            ],
        )

        assert [c.record["seq"] for c in calls] == ["sess_1:1", "sess_1:2"]


class TestReadDirectory:
    """Every log under a folder."""

    def test_every_jsonl_file_is_read_and_other_files_are_not(
        self, tmp_path: Path
    ) -> None:
        """Subfolders included."""
        (tmp_path / "nested").mkdir()
        _write_jsonl(
            tmp_path / "a.jsonl",
            [_assistant_record(session_id="A", uuid="a1", request_id="ra")],
        )
        _write_jsonl(
            tmp_path / "nested" / "b.jsonl",
            [_assistant_record(session_id="B", uuid="b1", request_id="rb")],
        )
        (tmp_path / "notes.txt").write_text("not a log")

        calls = _reader().read_directory(tmp_path)

        assert sorted(c.record["seq"] for c in calls) == ["ra", "rb"]


class TestTheCard:
    """The card comes from the task ids Marcus's replies echo into the log."""

    def test_a_request_next_task_reply_names_the_card_of_later_calls(
        self, tmp_path: Path
    ) -> None:
        """The reply's ``task.id`` is the card until another one arrives."""
        (call,) = _read(
            tmp_path,
            [
                _user_with_task_result(session_id="s1", task_id="task_alpha"),
                _assistant_with_tool(session_id="s1", uuid="u1", request_id="r1"),
            ],
        )

        assert call.task_id == "task_alpha"

    def test_a_log_artifact_reply_names_it_too(self, tmp_path: Path) -> None:
        """The other reply shape, ``data.task_id``."""
        (call,) = _read(
            tmp_path,
            [
                _user_with_task_result(session_id="s1", task_id="t_b", shape="data"),
                _assistant_with_tool(session_id="s1", uuid="u1", request_id="r1"),
            ],
        )

        assert call.task_id == "t_b"

    def test_calls_before_any_card_have_none_and_a_new_card_replaces_the_old(
        self, tmp_path: Path
    ) -> None:
        """None, then the first card, then the second."""
        calls = _read(
            tmp_path,
            [
                _assistant_with_tool(session_id="s1", uuid="u0", request_id="r0"),
                _user_with_task_result(session_id="s1", task_id="first"),
                _assistant_with_tool(session_id="s1", uuid="u1", request_id="r1"),
                _user_with_task_result(session_id="s1", task_id="second"),
                _assistant_with_tool(session_id="s1", uuid="u2", request_id="r2"),
            ],
        )

        assert [c.task_id for c in calls] == [None, "first", "second"]

    def test_one_sessions_card_is_not_anothers(self, tmp_path: Path) -> None:
        """The tracker is per session."""
        calls = _read(
            tmp_path,
            [
                _user_with_task_result(session_id="A", task_id="card_a"),
                _assistant_with_tool(session_id="B", uuid="b1", request_id="rb"),
                _assistant_with_tool(session_id="A", uuid="a1", request_id="ra"),
            ],
        )

        assert {c.record["seq"]: c.task_id for c in calls} == {
            "rb": None,
            "ra": "card_a",
        }

    def test_a_card_given_by_the_binding_wins(self, tmp_path: Path) -> None:
        """A caller that knows the card says so."""
        path = _write_jsonl(
            tmp_path / "s.jsonl",
            [
                _user_with_task_result(session_id="s1", task_id="from_the_log"),
                _assistant_with_tool(session_id="s1", uuid="u1", request_id="r1"),
            ],
        )
        binding = AgentBinding(agent_id="agent_unicorn_1", task_id="from_the_caller")

        (call,) = _reader(binding).read_file(path)

        assert call.task_id == "from_the_caller"


class TestToolIntent:
    """What the turn was doing, from the tool it called."""

    @pytest.mark.parametrize(
        ("tool", "intent"),
        [
            ("Edit", "worker_edit"),
            ("mcp__marcus__report_task_progress", "worker_marcus_call"),
        ],
    )
    def test_the_tool_called_classifies_the_turn(
        self, tmp_path: Path, tool: str, intent: str
    ) -> None:
        """The classifier is ``worker_intent.classify_tool_intent``."""
        (call,) = _read(
            tmp_path, [_assistant_with_tool(uuid="u1", request_id="r1", tool_name=tool)]
        )

        assert call.tool_intent == intent


class TestByCard:
    """Grouping calls the way ``report_cost`` is called: one agent, one card."""

    def test_calls_are_grouped_by_agent_and_card_in_order(self, tmp_path: Path) -> None:
        """Each group is one ``report_cost`` call's ``cost`` list."""
        calls = _read(
            tmp_path,
            [
                _assistant_with_tool(session_id="s1", uuid="u0", request_id="r0"),
                _user_with_task_result(session_id="s1", task_id="card_1"),
                _assistant_with_tool(session_id="s1", uuid="u1", request_id="r1"),
                _assistant_with_tool(session_id="s1", uuid="u2", request_id="r2"),
            ],
        )

        groups = by_card(calls)

        assert {
            key: [r["seq"] for r in records] for key, records in groups.items()
        } == {
            ("agent_unicorn_1", None): ["r0"],
            ("agent_unicorn_1", "card_1"): ["r1", "r2"],
        }

    def test_no_calls_is_no_groups(self) -> None:
        """An empty log sends nothing."""
        assert by_card([]) == {}
