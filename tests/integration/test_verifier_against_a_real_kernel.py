"""
Integration test: the verifier passes good work on a real Marcus kernel server.

The project's folder is a real git repository. A builder claims and closes an
``implement`` card with its commit as evidence; the ``verify`` card that
depends on it carries the verification command written when the board was set
up. The builder is not offered the verify card (ADR-0013 K12); the verifier
is, runs the command at the builder's commit, and closes the card passed. It
costs nothing: the server's model is off and the command is local.
"""

import subprocess  # nosec B404 - the test's own git fixture
from pathlib import Path
from typing import Any, Dict

import pytest
from marcus_toolkit import server as kernel_server

from marcus_software.kernel import open_agent, open_board
from marcus_software.verifier import ROLE, SKILLS, Verifier

pytestmark = pytest.mark.integration

CHECK = "python -c \"import parser; assert parser.parse('a,b') == ['a', 'b']\""


def _git(repo: Path, *args: str) -> str:
    done = subprocess.run(  # nosec B603 B607 - fixed git argv
        ["git", "-C", str(repo), "-c", "user.name=t", "-c", "user.email=t@x", *args],
        capture_output=True,
        text=True,
        check=True,
    )
    return done.stdout.strip()


def _no_wait(seconds: float) -> None:
    """The agents never sleep in this test."""


def test_the_verifier_passes_the_builders_work(
    running_kernel: kernel_server.ServerUnderTest, tmp_path: Path
) -> None:
    """Builder closes X; it is refused Y; the verifier closes Y passed."""
    repo = tmp_path / "project"
    repo.mkdir()
    _git(repo, "init", "-q", "-b", "main")
    # The kernel commits the builder's work onto main when X closes, so the
    # repository needs an identity of its own, as a real project's has.
    _git(repo, "config", "user.name", "builder")
    _git(repo, "config", "user.email", "builder@example.invalid")
    (repo / "README.md").write_text("start\n")
    _git(repo, "add", "README.md")
    _git(repo, "commit", "-q", "-m", "start")
    baseline = _git(repo, "rev-parse", "HEAD")

    board = open_board(running_kernel.url)
    made = board.call(
        "create_project",
        {
            "project_name": f"verifier-{tmp_path.name}",
            "description": "The verifier passes the builder's work (marcus#964).",
            "options": {
                "mode": "new_project",
                "provider": "sqlite",
                "project_root": str(repo),
                "tasks": [
                    {"id": "x", "name": "Build the parser", "task_type": "implement"},
                    {
                        "id": "y",
                        "name": "Check the parser",
                        "task_type": "verify",
                        "depends_on": ["x"],
                        "inputs": {"verification_commands": [CHECK]},
                    },
                ],
                "task_type_registrations": {
                    "implement": {
                        "evidence_schema": {"type": "object", "required": ["commit"]}
                    },
                    "verify": {
                        "verifies_task_type": "implement",
                        "evidence_schema": {
                            "type": "object",
                            "required": ["verdict", "checks"],
                        },
                    },
                },
            },
        },
    )
    project = str(made["project_id"])

    builder = open_agent(
        running_kernel.url,
        "builder",
        project,
        role="worker",
        skills=["worker"],
        sleep=_no_wait,
    )
    claimed = builder.pull()
    _git(repo, "checkout", "-q", "-b", "marcus/builder")
    (repo / "parser.py").write_text("def parse(s):\n    return s.split(',')\n")
    _git(repo, "add", "parser.py")
    _git(repo, "commit", "-q", "-m", "parser")
    head = _git(repo, "rev-parse", "HEAD")
    _git(repo, "checkout", "-q", "main")
    closed = builder.report(
        "completed", "built", evidence={"commit": head, "branch": "marcus/builder"}
    )
    builder_again = builder.pull(max_asks=1)

    verifier_agent = open_agent(
        running_kernel.url,
        "verifier",
        project,
        role=ROLE,
        skills=SKILLS,
        sleep=_no_wait,
    )
    outcome = Verifier(verifier_agent, repo).verify_one(max_asks=1)

    evidence: Dict[str, Any] = outcome.to_json()["detail"] or {}
    assert (
        (claimed.get("task") or {}).get("id"),
        closed.get("success"),
        (builder_again.get("task") or {}).get("id"),
        outcome.status,
        outcome.card_id,
        evidence.get("verdict"),
        evidence.get("commit"),
        evidence.get("baseline") in (None, baseline),
        kernel_server.model_calls_in_log(running_kernel.log_path),
    ) == ("x", True, None, "passed", "y", "passed", head, True, 0)
