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

import json
import os
import subprocess  # nosec B404 - the test's own git fixture
from functools import partial
from pathlib import Path
from typing import Any, Dict, List, Tuple

import pytest
from marcus_toolkit import server as kernel_server

from marcus_software.kernel import open_agent, open_board
from marcus_software.review import CodeReview
from marcus_software.verifier import ROLE, SKILLS, Verifier, check_work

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


def _seed(url: str, name: str, repo: Path, command: str, **inputs: Any) -> str:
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
                            **inputs,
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
    """An agent with an id of its own in each test.

    The tests share a server and leave projects unfinished, and an id is one
    agent's on the whole server: from contract 5.3.0 the kernel refuses one
    that is at work in another project (painted-porch/marcus#1227).
    """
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
    builder = _agent(running_kernel.url, "pass-builder", project)
    claimed, closed, head = _build(builder, repo)
    builder_again = builder.pull(max_asks=1)

    verifier_agent = _agent(running_kernel.url, "pass-verifier", project, role=ROLE)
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
    builder = _agent(running_kernel.url, "fail-builder", project)
    _build(builder, repo)
    verifier_agent = _agent(running_kernel.url, "fail-verifier", project, role=ROLE)
    # The verify card names its implement card, as setup writes it, so the
    # redo can name X on a kernel that sends no baseline.
    outcome = Verifier(verifier_agent, repo).verify_one(max_asks=1)
    rebuilt = builder.pull(max_asks=1)
    shipper = _agent(running_kernel.url, "fail-shipper", project)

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


def _integrate(builder: Any, repo: Path, **evidence: Any) -> str:
    """The builder closes the integration card, saying how the product starts."""
    builder.pull()
    _git(repo, "checkout", "-q", "marcus/builder")
    _git(repo, "commit", "-q", "--allow-empty", "-m", "integrated")
    head = _git(repo, "rev-parse", "HEAD")
    _git(repo, "checkout", "-q", "main")
    builder.report(
        "completed",
        "integrated",
        evidence={"commit": head, "branch": "marcus/builder", **evidence},
    )
    return head


@pytest.mark.parametrize(
    ("name", "command", "status"),
    [
        ("starts", "python -c 'import parser; parser.parse(\"a\")'", "passed"),
        ("breaks", "python -c 'import parser; parser.serve()'", "rejected"),
    ],
)
def test_the_product_is_started_the_way_its_builder_says(
    running_kernel: kernel_server.ServerUnderTest,
    tmp_path: Path,
    name: str,
    command: str,
    status: str,
) -> None:
    """marcus#980: the tests pass both times; only one product runs.

    The command travels in the integration card's evidence, through the
    kernel's handoff, to the check card.
    """
    repo, _ = _make_repo(tmp_path)
    project = _seed_product(running_kernel.url, name, repo, CHECK)
    builder = _agent(running_kernel.url, f"{name}-builder", project)
    _build(builder, repo)
    verifier = Verifier(
        _agent(running_kernel.url, f"{name}-verifier", project, role=ROLE), repo
    )
    verifier.verify_one(max_asks=1)
    _integrate(builder, repo, start_command=command)

    outcome = verifier.verify_one(max_asks=1)

    evidence: Dict[str, Any] = outcome.to_json()["detail"] or {}
    assert (outcome.status, [c["command"] for c in evidence["checks"]]) == (
        status,
        [CHECK, command],
    )


def test_a_missing_program_is_a_persons_to_install(
    running_kernel: kernel_server.ServerUnderTest, tmp_path: Path
) -> None:
    """marcus#980: the card is kept, a person is told, and the check then passes.

    On a kernel before contract 2.23.0 no card can be kept for a person: the
    run stops, and the card still goes back to nobody.
    """
    repo, _ = _make_repo(tmp_path)
    tool = "marcus-test-tool"
    project = _seed(running_kernel.url, "missing", repo, tool)
    builder = _agent(running_kernel.url, "missing-builder", project)
    _build(builder, repo)
    agent = _agent(running_kernel.url, "missing-verifier", project, role=ROLE)
    waits: List[float] = []

    def person(seconds: float) -> None:
        """Install the program while the verifier waits."""
        waits.append(seconds)
        program = Path(os.environ["PATH"].split(os.pathsep)[0]) / tool
        program.write_text("#!/bin/sh\nexit 0\n")
        program.chmod(0o755)

    outcome = Verifier(agent, repo, sleep=person).verify_one(max_asks=1)

    # The installed toolkit cannot list a server's tools: ask for no card at all.
    asked = {"task_id": "none", "reason": "r", "operator_action": "a"}
    reply = agent.board("request_task_park", {"agent_id": agent.agent_id, **asked})
    can_park = reply.get("error") == "task_not_found"
    offered = (builder.pull(max_asks=1).get("task") or {}).get("id")
    # Z, the card that waits for this check, and never X, the builder's own.
    assert (outcome.status, waits, offered) == (
        ("passed", [300.0], "missing-z") if can_park else ("cannot_check", [], None)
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
    ("name", "branch"),
    [
        # A kernel before contract 2.13.0 (marcus#969) merges this branch when
        # the builder closes; a later one merges nothing.
        ("lands-a", "marcus/lands-a-builder"),
        # No kernel ever merged a branch of another name.
        ("lands-b", "work/parser"),
    ],
)
def test_passing_work_is_on_main_when_the_check_closes(
    running_kernel: kernel_server.ServerUnderTest,
    tmp_path: Path,
    name: str,
    branch: str,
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
        outcome.status,
        outcome.to_json()["detail"]["landing"]["status"],
        _parser_on_main(repo),
        len(landings),
    ) == ("passed", "already_landed" if before else "landed", True, 1)


def test_a_hash_with_a_wrong_end_still_lands_the_builders_work(
    running_kernel: kernel_server.ServerUnderTest, tmp_path: Path
) -> None:
    """The kernel holds a hash that names nothing; the work is found and lands (#19)."""
    repo, _ = _make_repo(tmp_path)
    project = _seed(running_kernel.url, "wrongend", repo, CHECK)
    builder = _agent(running_kernel.url, "wrongend-builder", project)
    builder.pull()
    _git(repo, "checkout", "-q", "-B", "marcus/wrongend")
    (repo / "parser.py").write_text("def parse(s):\n    return s.split(',')\n")
    _git(repo, "add", "parser.py")
    _git(repo, "commit", "-q", "-m", "parser")
    head = _git(repo, "rev-parse", "HEAD")
    _git(repo, "checkout", "-q", "main")
    said = head[:7] + "".join("0" if c != "0" else "1" for c in head[7:])
    builder.report(
        "completed", "built", evidence={"commit": said, "branch": "marcus/wrongend"}
    )

    verifier_agent = _agent(running_kernel.url, "wrongend-v", project, role=ROLE)
    outcome = Verifier(verifier_agent, repo).verify_one(max_asks=1)

    evidence: Dict[str, Any] = outcome.to_json()["detail"] or {}
    assert (
        outcome.status,
        evidence.get("commit"),
        evidence.get("reported"),
        _parser_on_main(repo),
    ) == ("passed", head, said, True)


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


#: What setup writes on a verify card about the card it checks (marcus#975).
ASKED_FOR = {
    "name": "Build the parser",
    "description": "parse(s) splits a string on commas.",
    "labels": ["implement"],
    "completion_criteria": ["'a,b' gives two parts"],
    "acceptance_criteria": ["an empty string gives no parts"],
}
#: A fault in the parser ``_build`` writes: an empty string gives one part.
FAULT = (
    "❌ CRITERION 2: an empty string gives no parts\n   SEVERITY: MAJOR\n"
    "   EVIDENCE: parser.py:2\n   QUOTE: `return s.split(',')`\n"
    "   REMEDIATION: Return [] for an empty string.\n\nVALIDATION RESULT: FAIL"
)


def _reviewing(url: str, name: str, project: str, repo: Path) -> Verifier:
    """A verifier that reviews, as its command line makes it with ``--review``."""
    review = CodeReview()
    return Verifier(
        _agent(url, f"{name}-verifier", project, role=ROLE),
        repo,
        check=partial(check_work, reviewing=review),
        take_costs=review.take_costs,
    )


def test_with_no_test_the_model_decides_once(
    running_kernel: kernel_server.ServerUnderTest,
    tmp_path: Path,
    seen: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Its objection sends the card back; the same one again does not.

    On a kernel before contract 2.9.0 the check stays held after a redo, so
    there the second half cannot be played.
    """
    monkeypatch.setenv("ANSWER", FAULT)
    url, (repo, _) = running_kernel.url, _make_repo(tmp_path)
    project = _seed(url, "mod", repo, CHECK, checked_card=ASKED_FOR)
    builder = _agent(url, "mod-builder", project)
    _build(builder, repo)
    verifier = _reviewing(url, "mod", project, repo)

    first = verifier.verify_one(max_asks=1)

    again, _, _ = _build(builder, repo)
    assert (first.status, (again.get("task") or {}).get("id")) == ("rejected", "mod-x")
    assert "Return [] for an empty string" in str(again)
    if verifier.agent.task is not None:
        return
    second = verifier.verify_one(max_asks=1)
    review = second.to_json()["detail"]["review"]
    assert (second.status, review["result"], len(review["faults"])) == (
        "passed",
        "objected",
        1,
    )
    assert "same faults" in review["why"]
    assert _parser_on_main(repo)


def test_with_a_passing_test_the_objection_is_only_kept(
    running_kernel: kernel_server.ServerUnderTest,
    tmp_path: Path,
    seen: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """The card closes passed, with the fault in its evidence (marcus#975)."""
    monkeypatch.setenv("ANSWER", FAULT)
    url, (repo, _) = running_kernel.url, _make_repo(tmp_path)
    (repo / "test_parser.py").write_text(
        "from parser import parse\n\n\ndef test_two():\n"
        "    assert parse('a,b') == ['a', 'b']\n"
    )
    _git(repo, "add", "-A")
    _git(repo, "commit", "-q", "-m", "a test")
    project = _seed(url, "keep", repo, CHECK, checked_card=ASKED_FOR)
    _build(_agent(url, "keep-builder", project), repo)

    outcome = _reviewing(url, "keep", project, repo).verify_one(max_asks=1)

    review = outcome.to_json()["detail"]["review"]
    assert (outcome.status, review["result"], review["tests"]) == (
        "passed",
        "objected",
        "passed",
    )
    assert review["faults"][0]["remediation"] == "Return [] for an empty string."
    asked = json.loads(seen.read_text())["stdin"]
    assert "2. an empty string gives no parts" in asked


def test_a_failing_test_sends_the_card_back_unread(
    running_kernel: kernel_server.ServerUnderTest,
    tmp_path: Path,
    seen: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """The card's own test decides, though the check command passes."""
    monkeypatch.setenv("ANSWER", "VALIDATION RESULT: PASS")
    url, (repo, _) = running_kernel.url, _make_repo(tmp_path)
    (repo / "test_parser.py").write_text(
        "from parser import parse\n\n\ndef test_none():\n"
        "    assert parse('') == []\n"
    )
    _git(repo, "add", "-A")
    _git(repo, "commit", "-q", "-m", "a test")
    project = _seed(url, "tests", repo, CHECK, checked_card=ASKED_FOR)
    builder = _agent(url, "tests-builder", project)
    _build(builder, repo)

    outcome = _reviewing(url, "tests", project, repo).verify_one(max_asks=1)

    again = builder.pull(max_asks=1)
    assert (outcome.status, (again.get("task") or {}).get("id"), seen.exists()) == (
        "rejected",
        "tests-x",
        False,
    )
    assert "1 failed" in str(again)


def test_when_no_redo_is_left_the_models_word_does_not_end_the_card(
    running_kernel: kernel_server.ServerUnderTest,
    tmp_path: Path,
    seen: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Three failed commands use up the redos; then only the model objects.

    The kernel refuses a fourth redo, and the work lands with the objection
    in its evidence. A kernel before contract 2.9.0 keeps the check held after
    a redo, so there this cannot be played.
    """
    monkeypatch.setenv("ANSWER", FAULT)
    monkeypatch.setenv("COMMAND_EXITS", "1")
    url, (repo, _) = running_kernel.url, _make_repo(tmp_path)
    project = _seed(url, "last", repo, "exit $COMMAND_EXITS", checked_card=ASKED_FOR)
    builder = _agent(url, "last-builder", project)
    verifier = _reviewing(url, "last", project, repo)
    for _ in range(3):
        _build(builder, repo)
        assert verifier.verify_one(max_asks=1).status == "rejected"
        if verifier.agent.task is not None:
            return
    _build(builder, repo)
    monkeypatch.setenv("COMMAND_EXITS", "0")

    outcome = verifier.verify_one(max_asks=1)

    review = outcome.to_json()["detail"]["review"]
    assert (outcome.status, review["result"]) == ("passed", "objected")
    assert "most times allowed" in review["why"]
    assert _parser_on_main(repo)
