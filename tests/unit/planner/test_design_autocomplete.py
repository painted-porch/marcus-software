"""
Unit tests for design task auto-completion (GH-297).

Tests the two-phase approach:
- Phase A (_generate_design_content): Separate LLM calls per artifact
  document, writes files to disk, sets task status=DONE.
- Phase B (register_design): Registers artifacts + decisions
  via MCP tools after state is available.

See: https://github.com/lwgray/marcus/issues/297
"""

import json
from datetime import datetime, timezone
from unittest.mock import AsyncMock, patch

import pytest

from marcus_software.planner.models import Priority, Task, TaskStatus
from marcus_software.planner.nlp_tools import (
    _generate_design_content,
)

pytestmark = pytest.mark.unit


def _make_task(
    name: str,
    labels: list = None,
    status: TaskStatus = TaskStatus.TODO,
    description: str = "",
    task_id: str = None,
) -> Task:
    """Create a minimal Task for testing."""
    return Task(
        id=task_id or name.lower().replace(" ", "_"),
        name=name,
        description=description or f"Description for {name}",
        status=status,
        priority=Priority.HIGH,
        assigned_to=None,
        created_at=datetime.now(timezone.utc),
        updated_at=datetime.now(timezone.utc),
        due_date=None,
        estimated_hours=0.1,
        labels=labels or [],
        dependencies=[],
    )


DESIGN_DESCRIPTION = """\
Design the architecture for Authentication which encompasses:

1. USER LOGIN
   Allow users to log in with email and password

Your design should define:
- Component boundaries
- Data flows
- Integration points
- Shared data models

Create design artifacts such as:
- Architecture diagrams
- API contracts
- Data models
- Integration specifications"""


# ---- Phase A Tests ----


class TestGenerateDesignContent:
    """Tests for Phase A: separate LLM calls per artifact."""

    def _mock_llm_responses(self, mock_llm):
        """Set up LLM to return different content per call.

        Calls 1-4 are artifact documents (markdown).
        Call 5 is decisions (JSON array).
        """
        mock_llm.analyze.side_effect = [
            # Architecture doc
            "# Authentication Architecture\n\n"
            "## Components\n- AuthService\n- UserStore\n",
            # API contracts doc
            "# Auth API Contracts\n\n" "## POST /login\nRequest: {email, password}\n",
            # Data models doc
            "# Auth Data Models\n\n" "## User\n- id: uuid\n- email: string\n",
            # Interface contracts doc
            "# Auth Interface Contracts\n\n"
            "## Storage Keys\n- Auth token: `auth_token`\n",
            # Decisions (JSON array)
            json.dumps(
                [
                    {
                        "what": "Chose JWT for auth",
                        "why": "Stateless",
                        "impact": "API endpoints",
                    }
                ]
            ),
        ]

    @pytest.mark.asyncio
    @patch("marcus_software.planner.providers.llm_abstraction.LLMAbstraction")
    async def test_sets_design_task_to_done(self, mock_llm_cls, tmp_path):
        """Design task status must be DONE after Phase A."""
        mock_llm = AsyncMock()
        self._mock_llm_responses(mock_llm)
        mock_llm_cls.return_value = mock_llm

        design_task = _make_task(
            "Design Authentication",
            labels=["design", "architecture"],
            description=DESIGN_DESCRIPTION,
        )
        impl_task = _make_task(
            "Implement Auth",
            labels=["backend"],
        )

        await _generate_design_content(
            tasks=[design_task, impl_task],
            project_description="Build auth system",
            project_name="Auth App",
            project_root=str(tmp_path),
        )

        assert design_task.status == TaskStatus.DONE
        assert "auto_completed" not in design_task.labels
        assert impl_task.status == TaskStatus.TODO

    @pytest.mark.asyncio
    @patch("marcus_software.planner.providers.llm_abstraction.LLMAbstraction")
    async def test_writes_separate_artifact_files(self, mock_llm_cls, tmp_path):
        """Each artifact is a separate file on disk."""
        mock_llm = AsyncMock()
        self._mock_llm_responses(mock_llm)
        mock_llm_cls.return_value = mock_llm

        tasks = [
            _make_task(
                "Design Authentication",
                labels=["design", "architecture"],
                description=DESIGN_DESCRIPTION,
            )
        ]

        await _generate_design_content(
            tasks=tasks,
            project_description="Build auth",
            project_name="Auth",
            project_root=str(tmp_path),
        )

        arch = tmp_path / "docs" / "architecture"
        api = tmp_path / "docs" / "api"
        spec = tmp_path / "docs" / "specifications"
        assert (arch / "authentication-architecture.md").exists()
        assert (api / "authentication-api-contracts.md").exists()
        assert (spec / "authentication-data-models.md").exists()
        assert (spec / "authentication-interface-contracts.md").exists()

    @pytest.mark.asyncio
    @patch("marcus_software.planner.providers.llm_abstraction.LLMAbstraction")
    async def test_makes_separate_llm_calls(self, mock_llm_cls, tmp_path):
        """One LLM call per artifact + one for decisions = 5 total."""
        mock_llm = AsyncMock()
        self._mock_llm_responses(mock_llm)
        mock_llm_cls.return_value = mock_llm

        tasks = [
            _make_task(
                "Design Authentication",
                labels=["design", "architecture"],
                description=DESIGN_DESCRIPTION,
            )
        ]

        await _generate_design_content(
            tasks=tasks,
            project_description="Build auth",
            project_name="Auth",
            project_root=str(tmp_path),
        )

        # 4 artifacts + 1 decisions = 5 calls
        assert mock_llm.analyze.call_count == 5

    @pytest.mark.asyncio
    @patch("marcus_software.planner.providers.llm_abstraction.LLMAbstraction")
    async def test_returns_content_for_phase_b(self, mock_llm_cls, tmp_path):
        """Returns artifacts + decisions keyed by task name."""
        mock_llm = AsyncMock()
        self._mock_llm_responses(mock_llm)
        mock_llm_cls.return_value = mock_llm

        tasks = [
            _make_task(
                "Design Authentication",
                labels=["design", "architecture"],
                description=DESIGN_DESCRIPTION,
            )
        ]

        content = await _generate_design_content(
            tasks=tasks,
            project_description="Build auth",
            project_name="Auth",
            project_root=str(tmp_path),
        )

        assert "Design Authentication" in content
        assert len(content["Design Authentication"]["artifacts"]) == 4
        assert len(content["Design Authentication"]["decisions"]) == 1

    @pytest.mark.asyncio
    @patch("marcus_software.planner.retries.asyncio.sleep", new_callable=AsyncMock)
    @patch("marcus_software.planner.providers.llm_abstraction.LLMAbstraction")
    async def test_llm_failure_raises_and_leaves_task_todo(
        self, mock_llm_cls, mock_sleep, tmp_path
    ):
        """If LLM calls fail after retries, the exception propagates.

        **Behavior change in GH-304 (PR #319):** the old semantics were
        warn-and-continue — a failing LLM call would be logged, the
        affected design task would be left in TODO, and other design
        tasks would still be processed. That silently produced projects
        with partial contracts, which is worse than no contracts (it
        corrupts downstream agent work).

        The new semantics are fail-fast: any unrecoverable LLM failure
        (after ``@with_retry`` exhausts its 3 attempts) propagates out
        of ``_generate_design_content`` as an exception. Task state is
        NOT mutated on failure — ``TaskStatus.TODO``, ``assigned_to``
        unchanged, no ``auto_completed`` label. Callers must retry
        project creation.

        ``asyncio.sleep`` inside ``marcus_software.planner.retries`` is patched to
        a no-op so the retry backoff doesn't add ~6 seconds of wait
        time to this test.
        """
        mock_llm = AsyncMock()
        mock_llm.analyze.side_effect = Exception("LLM timeout")
        mock_llm_cls.return_value = mock_llm

        design_task = _make_task(
            "Design Auth",
            labels=["design", "architecture"],
            description=DESIGN_DESCRIPTION,
        )

        with pytest.raises(Exception, match="LLM timeout"):
            await _generate_design_content(
                tasks=[design_task],
                project_description="Test",
                project_name="Test",
                project_root=str(tmp_path),
            )

        # Task state must not be mutated on failure
        assert design_task.status == TaskStatus.TODO
        assert design_task.assigned_to is None
        assert "auto_completed" not in (design_task.labels or [])

    @pytest.mark.asyncio
    async def test_skips_non_design_tasks(self, tmp_path):
        """Only design tasks are processed."""
        impl_task = _make_task("Implement API", labels=["backend"])

        content = await _generate_design_content(
            tasks=[impl_task],
            project_description="Test",
            project_name="Test",
            project_root=str(tmp_path),
        )

        assert content == {}
        assert impl_task.status == TaskStatus.TODO

    @pytest.mark.asyncio
    @patch("marcus_software.planner.providers.llm_abstraction.LLMAbstraction")
    async def test_partial_artifact_failure_still_completes(
        self, mock_llm_cls, tmp_path
    ):
        """If some artifacts succeed, task is still marked DONE."""
        mock_llm = AsyncMock()
        mock_llm.analyze.side_effect = [
            # Architecture doc succeeds
            "# Auth Architecture\n\n## Components\n...",
            # API doc fails (empty)
            "",
            # Data models succeeds
            "# Auth Data Models\n\n## User\n...",
            # Interface contracts fails (empty)
            "",
            # Decisions
            json.dumps([]),
        ]
        mock_llm_cls.return_value = mock_llm

        design_task = _make_task(
            "Design Auth",
            labels=["design", "architecture"],
            description=DESIGN_DESCRIPTION,
        )

        content = await _generate_design_content(
            tasks=[design_task],
            project_description="Test",
            project_name="Test",
            project_root=str(tmp_path),
        )

        # 2 of 3 artifacts succeeded — task should be DONE
        assert design_task.status == TaskStatus.DONE
        assert len(content["Design Auth"]["artifacts"]) == 2


# ---- Phase B Tests ----


# ---- Phase A → Phase B Handoff Tests (GH-320 regression) ----
