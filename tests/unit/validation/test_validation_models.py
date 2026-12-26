"""Unit tests for :mod:`marcus_software.validation.validation_models`."""

from __future__ import annotations

import json
from dataclasses import replace
from datetime import datetime

import pytest

from marcus_software.validation.validation_models import (
    SourceFile,
    ValidationAttemptRecord,
    ValidationIssue,
    ValidationResult,
    ValidationSeverity,
    WorkEvidence,
)

pytestmark = pytest.mark.unit

WHEN = datetime(2026, 12, 26, 12, 0)


@pytest.fixture
def source() -> SourceFile:
    """A file with one line in it."""
    return SourceFile(
        path="/p/todo.py",
        relative_path="todo.py",
        size_bytes=6,
        content="x = 1\n",
        has_placeholders=False,
        extension=".py",
        modified_time=WHEN,
    )


@pytest.fixture
def issue() -> ValidationIssue:
    """One fault."""
    return ValidationIssue(
        severity=ValidationSeverity.MAJOR,
        issue="The date is not renewed",
        evidence="todo.py:7",
        remediation="Renew it",
        criterion="Completing an item renews its date",
    )


class TestSourceFile:
    """A file with nothing in it proves nothing."""

    def test_a_file_with_code_is_not_empty(self, source: SourceFile) -> None:
        """One line is enough."""
        assert source.is_empty() is False

    @pytest.mark.parametrize(("size", "content"), [(0, ""), (3, " \n\t")])
    def test_no_bytes_or_only_spaces_is_empty(
        self, source: SourceFile, size: int, content: str
    ) -> None:
        """Blank lines are not an implementation."""
        assert replace(source, size_bytes=size, content=content).is_empty() is True


class TestWorkEvidence:
    """What the review looks at."""

    def test_it_says_whether_there_is_code(self, source: SourceFile) -> None:
        """Without a source file there is nothing to review."""
        found = [
            WorkEvidence(
                source_files=files,
                design_artifacts=[],
                decisions=[],
                project_root="/p",
            ).has_source_files()
            for files in ([], [source])
        ]

        assert found == [False, True]


class TestIssuesAndResults:
    """What the review finds, and how two findings are compared."""

    def test_an_issue_can_be_sent_as_json(self, issue: ValidationIssue) -> None:
        """The severity becomes a word."""
        assert json.loads(json.dumps(issue.to_dict())) == {
            "severity": "major",
            "issue": "The date is not renewed",
            "evidence": "todo.py:7",
            "remediation": "Renew it",
            "criterion": "Completing an item renews its date",
        }

    def test_the_same_fault_told_otherwise_is_the_same(
        self, issue: ValidationIssue
    ) -> None:
        """A model words its evidence and its advice differently each time."""
        again = replace(issue, evidence="todo.py:9", remediation="Set it")

        assert again.get_fingerprint() == issue.get_fingerprint()

    @pytest.mark.parametrize(
        "change",
        [
            {"severity": ValidationSeverity.MINOR},
            {"issue": "The date is wrong"},
            {"criterion": "Another"},
        ],
    )
    def test_another_fault_is_not_the_same(
        self, issue: ValidationIssue, change: dict[str, object]
    ) -> None:
        """Severity, fault and criterion each count."""
        assert replace(issue, **change).get_fingerprint() != issue.get_fingerprint()  # type: ignore[arg-type]

    def test_a_result_can_be_sent_as_json(self, issue: ValidationIssue) -> None:
        """Its faults and its time go with it."""
        result = ValidationResult(
            passed=False, issues=[issue], ai_reasoning="why", validation_time=WHEN
        )

        assert json.loads(json.dumps(result.to_dict())) == {
            "passed": False,
            "issues": [issue.to_dict()],
            "ai_reasoning": "why",
            "validation_time": "2026-12-26T12:00:00",
        }

    def test_an_attempt_compares_by_its_faults(self, issue: ValidationIssue) -> None:
        """The record of an attempt answers with the faults of its result."""
        result = ValidationResult(
            passed=False, issues=[issue], ai_reasoning="", validation_time=WHEN
        )
        attempt = ValidationAttemptRecord(task_id="t", attempt_number=1, result=result)

        assert attempt.get_issue_fingerprints() == {issue.get_fingerprint()}
