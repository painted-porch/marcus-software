"""
Unit tests for dependency inference staying off the event loop and bounded.

In the 2026-11-02 calculator run the first request_next_task after a
restart ran hybrid dependency inference over 834 tasks. The pattern and
ambiguity phases are pure CPU (pairwise regex matching) but ran on the
asyncio loop, so the server sat at 99% CPU for seven minutes, logged
nothing, and accepted no HTTP connections; every agent timed out. These
tests pin three guards: the CPU phases run in a worker thread, a task
count above the cap skips implicit inference, and a wall-clock budget
falls back to explicit dependencies only. Simon thought 25f0bcc3.
"""

import asyncio
import logging
import time
from datetime import datetime, timezone
from typing import List
from unittest.mock import Mock

import pytest

from marcus_software.planner.dependency_inferer_hybrid import HybridDependencyInferer
from marcus_software.planner.hybrid_inference_config import HybridInferenceConfig
from marcus_software.planner.models import Priority, Task, TaskStatus

pytestmark = pytest.mark.unit


def _task(task_id: str, name: str, deps: List[str] | None = None) -> Task:
    now = datetime.now(timezone.utc)
    return Task(
        id=task_id,
        name=name,
        description="",
        status=TaskStatus.TODO,
        priority=Priority.MEDIUM,
        assigned_to=None,
        created_at=now,
        updated_at=now,
        due_date=None,
        estimated_hours=1.0,
        labels=["auth"],
        dependencies=deps or [],
    )


def _tasks(n: int) -> List[Task]:
    return [_task(str(i), f"Implement feature {i}") for i in range(n)]


def _pattern_only(**overrides: object) -> HybridDependencyInferer:
    config = HybridInferenceConfig(**overrides)  # type: ignore[arg-type]
    return HybridDependencyInferer(config)


class TestOffLoop:
    """The CPU phases must not block the event loop."""

    @pytest.mark.asyncio
    async def test_pattern_phase_runs_in_a_worker_thread(self) -> None:
        """A slow synchronous pattern phase does not stall a concurrent coroutine."""
        inferer = _pattern_only()

        def _slow_patterns(tasks: List[Task]) -> dict:
            time.sleep(0.3)
            return {}

        inferer._pattern_dependencies_sync = _slow_patterns  # type: ignore[method-assign]
        ticks = 0
        stop = False

        async def _ticker() -> None:
            nonlocal ticks
            while not stop:
                ticks += 1
                await asyncio.sleep(0.01)

        ticker = asyncio.create_task(_ticker())
        await inferer.infer_dependencies(_tasks(3))
        stop = True
        await ticker

        assert ticks >= 10, f"loop starved: only {ticks} ticks during a 300 ms phase"


class TestBounds:
    """Inference over an oversized or slow graph degrades to explicit dependencies."""

    @pytest.mark.asyncio
    async def test_task_count_above_the_cap_skips_implicit_inference(
        self, caplog: pytest.LogCaptureFixture
    ) -> None:
        """Above the cap nothing pairwise runs; the graph carries no inferred edges."""
        inferer = _pattern_only(max_tasks_for_inference=3)
        inferer._pattern_dependencies_sync = Mock(  # type: ignore[method-assign]
            side_effect=AssertionError("must not run")
        )

        with caplog.at_level(logging.WARNING):
            graph = await inferer.infer_dependencies(_tasks(4))

        assert graph.edges == []
        assert set(graph.nodes) == {"0", "1", "2", "3"}
        assert any("cap" in r.getMessage().lower() for r in caplog.records)

    @pytest.mark.asyncio
    async def test_at_the_cap_inference_still_runs(self) -> None:
        """The cap is inclusive."""
        inferer = _pattern_only(max_tasks_for_inference=3)
        called: list = []
        inferer._pattern_dependencies_sync = lambda tasks: called.append(len(tasks)) or {}  # type: ignore[method-assign]

        await inferer.infer_dependencies(_tasks(3))

        assert called == [3]

    @pytest.mark.asyncio
    async def test_time_budget_exceeded_falls_back_to_explicit_only(
        self, caplog: pytest.LogCaptureFixture
    ) -> None:
        """A phase that outlives the budget is abandoned; the caller gets explicit deps."""
        inferer = _pattern_only(inference_time_budget_seconds=0.05)

        def _slow_patterns(tasks: List[Task]) -> dict:
            time.sleep(0.3)
            return {}

        inferer._pattern_dependencies_sync = _slow_patterns  # type: ignore[method-assign]

        started = time.monotonic()
        with caplog.at_level(logging.WARNING):
            graph = await inferer.infer_dependencies(_tasks(3))
        elapsed = time.monotonic() - started

        assert graph.edges == []
        assert elapsed < 0.25, f"did not give up at the budget: {elapsed:.2f}s"
        assert any("budget" in r.getMessage().lower() for r in caplog.records)

    @pytest.mark.asyncio
    async def test_small_graph_still_infers_patterns(self) -> None:
        """The guards do not change results for an ordinary board."""
        inferer = _pattern_only()
        tasks = [
            _task("1", "Design User Authentication"),
            _task("2", "Implement User Login"),
            _task("3", "Test Authentication Flow"),
        ]

        graph = await inferer.infer_dependencies(tasks)

        assert len(graph.edges) >= 1


class TestConfig:
    """The two new knobs validate and round-trip like the others."""

    def test_defaults(self) -> None:
        """Shipped defaults: 200 tasks, 20 seconds."""
        config = HybridInferenceConfig()
        assert config.max_tasks_for_inference == 200
        assert config.inference_time_budget_seconds == 20.0

    def test_validate_rejects_bad_values(self) -> None:
        """A zero cap or a non-positive budget is a configuration error."""
        with pytest.raises(ValueError):
            HybridInferenceConfig(max_tasks_for_inference=0).validate()
        with pytest.raises(ValueError):
            HybridInferenceConfig(inference_time_budget_seconds=0).validate()


class TestSettingsReachTheInferer:
    """The documented knobs must govern the server's inferer, not just a dataclass."""
