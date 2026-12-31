"""
What the planner's calls to a language model cost.

The planner calls a model before there is a project to charge it to. So the
calls are noted here, and sent to Marcus with its ``report_cost`` tool once the
project is made. An entry has the shape that tool takes (kernel contract,
section 7).
"""

import uuid
from contextlib import contextmanager
from contextvars import ContextVar
from datetime import datetime, timezone
from typing import Any, Dict, Iterator, List, Optional

_operation: ContextVar[Optional[str]] = ContextVar("operation", default=None)


class Calls:
    """The calls made so far, oldest first."""

    def __init__(self) -> None:
        self.made: List[Dict[str, Any]] = []

    @contextmanager
    def operation_context(self, operation: str) -> Iterator[None]:
        """
        Say what the calls made inside are for.

        Parameters
        ----------
        operation : str
            For example ``decompose_prd``.
        """
        token = _operation.set(operation or _operation.get())
        try:
            yield
        finally:
            _operation.reset(token)

    def record_planner_call(
        self,
        *,
        operation: str,
        provider: str,
        model: str,
        input_tokens: int = 0,
        cache_creation_tokens: int = 0,
        cache_read_tokens: int = 0,
        output_tokens: int = 0,
        cache_creation_1h_tokens: int = 0,
        **_: Any,
    ) -> None:
        """
        Note one call.

        Parameters
        ----------
        operation : str
            What it was for, unless :meth:`operation_context` says.
        provider, model : str
            Who answered.
        input_tokens, output_tokens : int
            The tokens sent and received.
        cache_creation_tokens, cache_read_tokens, cache_creation_1h_tokens : int
            The tokens written to and read from the provider's cache.
        **_ : Any
            What else a provider knows, such as the time it took, is not kept.
        """
        self.made.append(
            {
                "seq": uuid.uuid4().hex,
                "at": datetime.now(timezone.utc).isoformat(),
                "provider": provider,
                "model": model,
                "api": _operation.get() or operation,
                "input_tokens": input_tokens,
                "output_tokens": output_tokens,
                "cache_read_tokens": cache_read_tokens,
                "cache_creation_tokens": cache_creation_tokens,
                "cache_creation_1h_tokens": cache_creation_1h_tokens,
                "basis": "vendor_usage_block",
                "reported_by": "harness",
            }
        )

    def taken(self) -> List[Dict[str, Any]]:
        """Return the calls made so far, and start again with none."""
        made, self.made = self.made, []
        return made


_calls = Calls()


def get_recorder() -> Calls:
    """Return the one place where every provider notes its calls."""
    return _calls
