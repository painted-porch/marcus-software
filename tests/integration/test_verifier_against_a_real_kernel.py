"""
Integration tests: the verifier on a real Marcus kernel server.

The project's folder is a real git repository. A builder claims and closes an
``implement`` card with its commit as evidence; the ``verify`` card that
depends on it carries the verification command written when the board was set
up. The builder is not offered the verify card (ADR-0013 K12); the verifier
is, runs the command at the builder's commit, and closes the card passed. When
the command fails, it sends the implement card back instead (marcus#965). It
costs nothing: the server's model is off and the command is local.
"""

import subprocess  # nosec B404 - the test's own git fixture
from pathlib import Path
from typing import Any, Dict, Tuple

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


def _make_repo(tmp_path: Path) -> Tuple[Path, str]:
    """A project repository with one commit on main, and that commit."""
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
    return repo, _git(repo, "rev-parse", "HEAD")


def _seed(url: str, name: str, repo: Path, command: str) -> str:
    """Create X (implement), Y (verify X, carrying the command) and Z (after Y).

    Card ids are unique across the server, so each is ``<name>-x`` and so on.
    """
    made = open_board(url).call(
        "create_project",
        {
            "project_name": name,
            "description": f"The verifier on a real kernel ({name}).",
            "options": {
                "mode": "new_project",
                "provider": "sqlite",
                "project_root": str(repo),
                "tasks": [
                    {
                        "id": f"{name}-x",
                        "name": "Build the parser",
                        "task_type": "implement",
                    },
                    {
                        "id": f"{name}-y",
                        "name": "Check the parser",
                        "task_type": "verify",
                        "depends_on": [f"{name}-x"],
                        "inputs": {
                            "verification_commands": [command],
                            "implement_card": f"{name}-x",
                        },
                    },
                    {
                        "id": f"{name}-z",
                        "name": "Ship",
                        "task_type": "ship",
                        "depends_on": [f"{name}-y"],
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
    return str(made["project_id"])


def _agent(url: str, agent_id: str, project: str, role: str = "worker") -> Any:
    skills = list(SKILLS) if role == ROLE else ["worker"]
    return open_agent(url, agent_id, project, role=role, skills=skills, sleep=_no_wait)


def _build(builder: Any, repo: Path) -> Tuple[Dict[str, Any], Dict[str, Any], str]:
    """The builder claims X, commits the parser on its branch and closes X."""
    claimed = builder.pull()
    _git(repo, "checkout", "-q", "-B", "marcus/builder")
    (repo / "parser.py").write_text("def parse(s):\n    return s.split(',')\n")
    _git(repo, "add", "parser.py")
    _git(repo, "commit", "-q", "--allow-empty", "-m", "parser")
    head = _git(repo, "rev-parse", "HEAD")
    _git(repo, "checkout", "-q", "main")
    closed = builder.report(
        "completed", "built", evidence={"commit": head, "branch": "marcus/builder"}
    )
    return claimed, closed, head


def test_the_verifier_passes_the_builders_work(
    running_kernel: kernel_server.ServerUnderTest, tmp_path: Path
) -> None:
    """Builder closes X; it is refused Y; the verifier closes Y passed."""
    repo, baseline = _make_repo(tmp_path)
    project = _seed(running_kernel.url, "pass", repo, CHECK)
    builder = _agent(running_kernel.url, "builder", project)
    claimed, closed, head = _build(builder, repo)
    builder_again = builder.pull(max_asks=1)

    verifier_agent = _agent(running_kernel.url, "verifier", project, role=ROLE)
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
    ) == ("pass-x", True, None, "passed", "pass-y", "passed", head, True, 0)


def test_the_verifier_sends_failing_work_back(
    running_kernel: kernel_server.ServerUnderTest, tmp_path: Path
) -> None:
    """The check fails: X goes back to the board, Y is not closed, Z waits.

    On a kernel from contract 2.9.0 the redo also resets Y and releases the
    verifier's claim on it; an older kernel leaves Y held, and the test takes
    either, since this repository's CI runs a release from before 2.9.0.
    """
    repo, _ = _make_repo(tmp_path)
    project = _seed(
        running_kernel.url,
        "fail",
        repo,
        "python -c 'raise SystemExit(5)'",
    )
    builder = _agent(running_kernel.url, "builder", project)
    _build(builder, repo)
    verifier_agent = _agent(running_kernel.url, "verifier", project, role=ROLE)
    # The verify card names its implement card, as setup writes it, so the
    # redo can name X on a kernel that sends no baseline.
    outcome = Verifier(verifier_agent, repo).verify_one(max_asks=1)
    rebuilt = builder.pull(max_asks=1)
    shipper = _agent(running_kernel.url, "shipper", project)

    assert (
        outcome.status,
        (rebuilt.get("task") or {}).get("id"),
        (shipper.pull(max_asks=1).get("task") or {}).get("id"),
        kernel_server.model_calls_in_log(running_kernel.log_path),
    ) == ("rejected", "fail-x", None, 0)


def _seed_product(url: str, name: str, repo: Path, product: str) -> str:
    """X, its verify card, integration card I after both, and I's product check.

    Declared as the kernel's verification_cards option declares the four
    types. The kernel's handoff is cumulative, so the verify card's
    ``implement_card`` rides down through I onto the product check.
    """
    made = open_board(url).call(
        "create_project",
        {
            "project_name": name,
            "description": f"The verifier on a real kernel ({name}).",
            "options": {
                "mode": "new_project",
                "provider": "sqlite",
                "project_root": str(repo),
                "tasks": [
                    {
                        "id": f"{name}-x",
                        "name": "Build the parser",
                        "task_type": "implement",
                    },
                    {
                        "id": f"{name}-vx",
                        "name": "Verify: Build the parser",
                        "task_type": "verify",
                        "depends_on": [f"{name}-x"],
                        "inputs": {
                            "verification_commands": [CHECK],
                            "implement_card": f"{name}-x",
                        },
                    },
                    {
                        "id": f"{name}-i",
                        "name": "Integrate the parser",
                        "task_type": "integration",
                        "depends_on": [f"{name}-x", f"{name}-vx"],
                    },
                    {
                        "id": f"{name}-vp",
                        "name": "Verify: Integrate the parser",
                        "task_type": "verify-product",
                        "depends_on": [f"{name}-i"],
                        "inputs": {
                            "verification_commands": [product],
                            "integration_card": f"{name}-i",
                        },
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
                    "integration": {
                        "evidence_schema": {"type": "object", "required": ["commit"]}
                    },
                    "verify-product": {
                        "verifies_task_type": "integration",
                        "requires_source_tree": False,
                        "evidence_schema": {
                            "type": "object",
                            "required": ["verdict", "probes"],
                        },
                    },
                },
            },
        },
    )
    return str(made["project_id"])


def _to_the_product_check(url: str, name: str, repo: Path, product: str) -> Any:
    """Build X, verify it, build I; return the verifier and the builder."""
    project = _seed_product(url, name, repo, product)
    # Agent ids are global on one server, and an earlier test's builder may
    # still hold a card, so each test's agents have names of their own.
    builder = _agent(url, f"{name}-builder", project)
    _build(builder, repo)
    verifier = Verifier(_agent(url, f"{name}-verifier", project, role=ROLE), repo)
    assert verifier.verify_one(max_asks=1).status == "passed"
    _build(builder, repo)
    return verifier, builder


def test_the_verifier_passes_an_integration_cards_product_check(
    running_kernel: kernel_server.ServerUnderTest, tmp_path: Path
) -> None:
    """A verify-product card closes passed (marcus#967)."""
    repo, _ = _make_repo(tmp_path)
    verifier, _ = _to_the_product_check(running_kernel.url, "product", repo, CHECK)

    outcome = verifier.verify_one(max_asks=1)

    detail = outcome.to_json()["detail"]
    evidence: Dict[str, Any] = detail if isinstance(detail, dict) else {}
    assert (outcome.status, outcome.card_id, evidence.get("verdict"), detail) == (
        "passed",
        "product-vp",
        "passed",
        evidence,
    )


def test_a_failed_product_check_sends_the_integration_card_back(
    running_kernel: kernel_server.ServerUnderTest, tmp_path: Path
) -> None:
    """The integration card is redone, not the implement card named upstream."""
    repo, _ = _make_repo(tmp_path)
    verifier, builder = _to_the_product_check(
        running_kernel.url, "productfail", repo, "python -c 'raise SystemExit(3)'"
    )

    outcome = verifier.verify_one(max_asks=1)
    rebuilt = builder.pull(max_asks=1)

    assert (outcome.status, (rebuilt.get("task") or {}).get("id")) == (
        "rejected",
        "productfail-i",
    )


def _build_on(builder: Any, repo: Path, branch: str) -> str:
    """The builder claims its card, commits the parser on ``branch`` and closes."""
    builder.pull()
    _git(repo, "checkout", "-q", "-B", branch)
    (repo / "parser.py").write_text("def parse(s):\n    return s.split(',')\n")
    _git(repo, "add", "parser.py")
    _git(repo, "commit", "-q", "-m", "parser")
    head = _git(repo, "rev-parse", "HEAD")
    _git(repo, "checkout", "-q", "main")
    builder.report("completed", "built", evidence={"commit": head, "branch": branch})
    return head


def _parser_on_main(repo: Path) -> bool:
    return "parser.py" in _git(repo, "ls-tree", "--name-only", "main").splitlines()


@pytest.mark.parametrize(
    ("name", "branch", "kernel_merges", "status"),
    [
        # The kernel merges marcus/<agent id> when the builder closes.
        ("lands-a", "marcus/lands-a-builder", True, "already_landed"),
        # It knows no other branch, so this is the board after marcus#969.
        ("lands-b", "work/parser", False, "landed"),
    ],
)
def test_passing_work_is_on_main_when_the_check_closes(
    running_kernel: kernel_server.ServerUnderTest,
    tmp_path: Path,
    name: str,
    branch: str,
    kernel_merges: bool,
    status: str,
) -> None:
    """Whether or not the kernel merged first, main holds the work, once (#968)."""
    repo, _ = _make_repo(tmp_path)
    project = _seed(running_kernel.url, name, repo, CHECK)
    _build_on(_agent(running_kernel.url, f"{name}-builder", project), repo, branch)
    before = _parser_on_main(repo)
    verifier_agent = _agent(running_kernel.url, f"{name}-v", project, role=ROLE)

    outcome = Verifier(verifier_agent, repo).verify_one(max_asks=1)

    landings = _git(repo, "log", "--format=%s", "main", "--", "parser.py").splitlines()
    assert (
        before,
        outcome.status,
        outcome.to_json()["detail"]["landing"]["status"],
        _parser_on_main(repo),
        len(landings),
    ) == (kernel_merges, "passed", status, True, 1)


def test_failed_work_the_kernel_did_not_merge_stays_off_main(
    running_kernel: kernel_server.ServerUnderTest, tmp_path: Path
) -> None:
    """The check fails: main is where it was (#968)."""
    repo, start = _make_repo(tmp_path)
    fails = "python -c 'raise SystemExit(5)'"
    project = _seed(running_kernel.url, "lands-c", repo, fails)
    builder = _agent(running_kernel.url, "lands-c-builder", project)
    _build_on(builder, repo, "work/parser")
    verifier_agent = _agent(running_kernel.url, "lands-c-v", project, role=ROLE)

    outcome = Verifier(verifier_agent, repo).verify_one(max_asks=1)

    assert (outcome.status, _git(repo, "rev-parse", "main")) == ("rejected", start)
