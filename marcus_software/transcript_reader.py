"""
Read a Claude Code session log into model calls Marcus can be told about.

Each worker session in a software-building run is one run of the Claude Code
command-line tool, which writes a log to
``~/.claude/projects/<dir>/<session-id>.jsonl``. Every assistant turn in it is
a JSON record carrying a ``message.usage`` block with the turn's token counts.
This module reads those logs.

Where it came from, and what changed
------------------------------------
It is the Marcus kernel's ``src/cost_tracking/worker_ingester.py``
(painted-porch/marcus, kernel issue #958), which wrote every call it read
straight into the kernel's cost ledger. An extension may not import kernel
code, so the reader here **writes nothing and imports nothing from Marcus**.
Each call comes back as a record in the shape the kernel's ``report_cost``
tool takes (kernel contract 2.5.0, section 7), with what the kernel stamps
itself, the agent and the card, carried beside the record and not in it.

Three things differ from the kernel's reader, all on purpose:

- **The labels say who relayed the numbers.** The kernel's reader stamped
  ``basis="attested"`` and ``reported_by="agent"``, which read as a worker's
  own report. These are the vendor's usage block as Claude Code logged it,
  relayed by a program: ``basis="vendor_usage_block"``,
  ``reported_by="harness"``, ``api="claude-code-transcript"``.
- **A missing count is never zero.** A call whose input or output count is
  absent, negative or not a whole number is left out; a count read as zero
  would understate what the call cost. An absent cache count is zero.
- **No backfill of old ledger rows.** That needed the ledger itself.

Nothing calls this reader
-------------------------
Since kernel issue #1120 the launcher reports each session's totals when the
session ends, from the result Claude Code prints, so nothing needs these logs
to be read. The reader is kept for the sessions a launcher cannot report, one
killed before it exits for example. A tool that sends its records through
``report_cost`` is added only when a real run shows such a gap.

Claude Code's documentation says this log format is internal and can change
in any release; that is the reason the launcher no longer depends on it.

Design choices, kept from the kernel
------------------------------------
- **Batch, not tail.** A file is read end to end on each call.
- **Deduplicated on each record's ``uuid``**, per reader, so reading a log
  twice with one reader returns each call once.
- **One call per request id.** Claude Code logs one model reply as one record
  per content block, each with the same request id and usage. The first
  record is the call, which is the row the kernel's ledger kept. Turn numbers
  count records, as they did in the kernel, so such a reply uses two numbers.
- **The caller supplies the binding.** The reader does not know which agent a
  session belongs to; ``resolve_binding`` says, typically from the working
  directory each record names.
"""

from __future__ import annotations

import json
import logging
from collections import defaultdict
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, List, Optional, Set, Tuple

from marcus_software.worker_intent import (
    classify_tool_intent,
    extract_task_id_from_user_message,
)

logger = logging.getLogger(__name__)

#: The label on each record's ``api`` field: one row is one turn of a log.
TRANSCRIPT_API = "claude-code-transcript"
#: The kernel's name for each count, Claude Code's name for it, and whether a
#: call must carry it.
_COUNTS: Tuple[Tuple[str, str, bool], ...] = (
    ("input_tokens", "input_tokens", True),
    ("output_tokens", "output_tokens", True),
    ("cache_read_tokens", "cache_read_input_tokens", False),
    ("cache_creation_tokens", "cache_creation_input_tokens", False),
)


@dataclass(frozen=True)
class AgentBinding:
    """Whose call a record is, as the caller's ``resolve_binding`` says.

    The kernel stamps the project and the run from the agent's registration,
    so a binding names neither.

    Parameters
    ----------
    agent_id : str
        The agent as registered with Marcus, for example ``agent_unicorn_1``.
    parent_agent_id : Optional[str]
        For a subagent started by another worker, that worker's id.
    task_id : Optional[str]
        The card, when the caller knows it. It wins over the card the reader
        works out from the log.
    """

    agent_id: str
    parent_agent_id: Optional[str] = None
    task_id: Optional[str] = None


@dataclass(frozen=True)
class ReadCall:
    """One model call read from a session log.

    Parameters
    ----------
    record : Dict[str, Any]
        The call in the shape ``report_cost`` takes: ``seq``, ``at``,
        ``provider``, ``model``, the four token counts, ``api``, ``basis``
        and ``reported_by``. It carries no key the kernel refuses.
    agent_id : str
        The agent the call belongs to.
    task_id : Optional[str]
        The card the call is attributed to, or ``None``.
    session_id : str
        The Claude Code session the call was made in.
    turn_index : int
        The position of the call's record among the session's records that
        carry usage, from 1.
    tool_intent : str
        What the turn was doing, from the tool it called.
    parent_agent_id : Optional[str]
        The parent worker of a subagent.
    """

    record: Dict[str, Any]
    agent_id: str
    task_id: Optional[str]
    session_id: str
    turn_index: int
    tool_intent: str
    parent_agent_id: Optional[str] = None


# ``resolve_binding`` receives the raw log record and returns a binding (the
# call is read) or ``None`` (the call is dropped).
ResolveBinding = Callable[[Dict[str, Any]], Optional[AgentBinding]]


def _counts(usage: Dict[str, Any]) -> Optional[Dict[str, int]]:
    """Read the four token counts of a usage block, strictly.

    Parameters
    ----------
    usage : Dict[str, Any]
        A record's ``message.usage``.

    Returns
    -------
    Optional[Dict[str, int]]
        The kernel's four count names, or ``None`` when the input or output
        count is absent or any count is not a non-negative whole number. An
        absent or null cache count is zero.
    """
    counts: Dict[str, int] = {}
    for kernel_name, their_name, required in _COUNTS:
        value = usage.get(their_name)
        if value is None:
            if required:
                return None
            counts[kernel_name] = 0
            continue
        if isinstance(value, bool) or not isinstance(value, int) or value < 0:
            return None
        counts[kernel_name] = value
    return counts


class TranscriptReader:
    """Read Claude Code session logs and return the model calls in them.

    Parameters
    ----------
    resolve_binding : Callable[[Dict[str, Any]], Optional[AgentBinding]]
        Says whose call a record is. Returning ``None`` drops the call; use
        it to leave out sessions that are not a worker's.

    Notes
    -----
    Turn counts, seen records and each session's running card are kept on
    the reader, so one reader used for several logs keeps counting and never
    returns a call twice.
    """

    def __init__(self, *, resolve_binding: ResolveBinding) -> None:
        self.resolve_binding = resolve_binding
        self._turn_counter: Dict[str, int] = defaultdict(int)
        self._seen_uuids: Set[str] = set()
        # Claude Code logs one model reply as one record per content block,
        # all with the same request id and the same usage block. The first
        # is the call; the kernel's ledger kept the first too.
        self._seen_requests: Set[str] = set()
        # The card each session is working, from the task ids Marcus's
        # replies echo into the log. Per session, so that concurrent agents
        # do not take each other's card.
        self._session_task: Dict[str, str] = {}

    def read_file(self, path: Path) -> List[ReadCall]:
        """Read every model call in one session log.

        Parameters
        ----------
        path : Path
            A Claude Code session log, one JSON object per line.

        Returns
        -------
        List[ReadCall]
            The calls in the order the log has them. A malformed line is
            skipped.
        """
        calls: List[ReadCall] = []
        with path.open("r", encoding="utf-8") as fh:
            for raw in fh:
                line = raw.strip()
                if not line:
                    continue
                try:
                    record = json.loads(line)
                except json.JSONDecodeError:
                    logger.debug("skipping malformed line in %s", path)
                    continue
                if not isinstance(record, dict):
                    continue
                call = self._read_record(record)
                if call is not None:
                    calls.append(call)
        return calls

    def read_directory(self, dir_path: Path) -> List[ReadCall]:
        """Read every ``*.jsonl`` log under a directory, subfolders included.

        Parameters
        ----------
        dir_path : Path
            The directory to walk.

        Returns
        -------
        List[ReadCall]
            The calls of every log, file by file in name order.
        """
        calls: List[ReadCall] = []
        for jsonl in sorted(dir_path.rglob("*.jsonl")):
            calls.extend(self.read_file(jsonl))
        return calls

    def _read_record(self, record: Dict[str, Any]) -> Optional[ReadCall]:
        """Turn one log record into a call, or ``None``.

        A ``user`` record carries tool results: it is scanned for a task id
        echoed by a Marcus tool, which becomes the session's running card,
        and produces no call. An ``assistant`` record with a usage block is
        a call.

        Parameters
        ----------
        record : Dict[str, Any]
            One parsed line of a session log.

        Returns
        -------
        Optional[ReadCall]
            The call, or ``None`` when the record is not a model call, was
            already read, was declined by the resolver, or has a count or a
            time that cannot be trusted.
        """
        session_id = str(record.get("sessionId") or "unknown")
        record_type = record.get("type")
        message = record.get("message")
        if not isinstance(message, dict):
            message = {}

        if record_type == "user":
            task_id = extract_task_id_from_user_message(message.get("content"))
            if task_id is not None:
                self._session_task[session_id] = task_id
            return None
        if record_type != "assistant":
            return None
        usage = message.get("usage")
        if not isinstance(usage, dict):
            return None
        uuid = record.get("uuid")
        if uuid and uuid in self._seen_uuids:
            return None
        binding = self.resolve_binding(record)
        if binding is None:
            return None
        counts = _counts(usage)
        timestamp = record.get("timestamp")
        if counts is None or not isinstance(timestamp, str) or not timestamp:
            logger.debug("skipping a call with no usable count or time: %s", uuid)
            return None

        self._turn_counter[session_id] += 1
        turn_index = self._turn_counter[session_id]
        if uuid:
            self._seen_uuids.add(str(uuid))
        request_id = record.get("requestId")
        if request_id:
            # A later record of a reply already read: it used a turn number,
            # as it did in the kernel's reader, and is not a second call.
            if str(request_id) in self._seen_requests:
                return None
            self._seen_requests.add(str(request_id))
        return ReadCall(
            record={
                "seq": str(record.get("requestId") or f"{session_id}:{turn_index}"),
                "at": timestamp,
                "provider": "anthropic",
                "model": str(message.get("model", "unknown")),
                **counts,
                "api": TRANSCRIPT_API,
                "basis": "vendor_usage_block",
                "reported_by": "harness",
            },
            agent_id=binding.agent_id,
            # The caller's card wins; the running card covers the usual case,
            # where the resolver knows only the agent.
            task_id=binding.task_id or self._session_task.get(session_id),
            session_id=session_id,
            turn_index=turn_index,
            tool_intent=classify_tool_intent(message.get("content")),
            parent_agent_id=binding.parent_agent_id,
        )


def by_card(
    calls: List[ReadCall],
) -> Dict[Tuple[str, Optional[str]], List[Dict[str, Any]]]:
    """Group calls the way ``report_cost`` is called: one agent, one card.

    Parameters
    ----------
    calls : List[ReadCall]
        Calls from one or more logs.

    Returns
    -------
    Dict[Tuple[str, Optional[str]], List[Dict[str, Any]]]
        ``(agent_id, task_id)`` to that group's records, in the order read.
        Each value is the ``cost`` list of one ``report_cost`` call, with
        ``task_id`` left out of the call when it is ``None``.
    """
    groups: Dict[Tuple[str, Optional[str]], List[Dict[str, Any]]] = {}
    for call in calls:
        groups.setdefault((call.agent_id, call.task_id), []).append(call.record)
    return groups
