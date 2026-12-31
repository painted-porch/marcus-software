"""
Integration tests: the planner writes and commits its first files, and no others.

The folder is the user's, and what is written there comes from a model, which
the project's description can steer. Real git, in a temporary folder; no Marcus
and no model.
"""

import json
import subprocess
from pathlib import Path
from typing import Any, List, Optional
from unittest.mock import AsyncMock

import pytest

from marcus_software.planner import nlp_tools
from marcus_software.planner.models import Priority, Task, TaskStatus
from marcus_software.planner.providers.llm_abstraction import LLMAbstraction

pytestmark = pytest.mark.integration

DESIGN = {
    "Design it": {
        "artifacts": [
            {"filename": "it.md", "content": "How", "artifact_type": "architecture"}
        ]
    }
}


def _git(folder: Path, *arguments: str) -> str:
    done = subprocess.run(
        ["git", "-c", "user.name=t", "-c", "user.email=t@example.com", *arguments],
        cwd=folder,
        capture_output=True,
        text=True,
        check=True,
    )
    return done.stdout.strip()


@pytest.fixture
def repository(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    """A repository with one commit, and a design the planner has just written."""
    for name in ("GIT_AUTHOR", "GIT_COMMITTER"):
        monkeypatch.setenv(f"{name}_NAME", "t")
        monkeypatch.setenv(f"{name}_EMAIL", "t@example.com")
    folder = tmp_path / "work"
    (folder / "docs/architecture").mkdir(parents=True)
    _git(folder, "init", "-q")
    (folder / "mine.txt").write_text("mine")
    _git(folder, "add", "mine.txt")
    _git(folder, "commit", "-q", "-m", "mine")
    (folder / "docs/architecture/it.md").write_text("How")
    return folder


async def _write(
    folder: Path, monkeypatch: pytest.MonkeyPatch, *paths: str, task: str = ""
) -> Any:
    """Have the model answer with files at these paths."""
    files = [
        {"path": path, "content": "# new", **({"task_name": task} if task else {})}
        for path in paths
    ]
    monkeypatch.setattr(
        LLMAbstraction, "analyze", AsyncMock(return_value=json.dumps(files))
    )
    card = Task(
        id="b",
        name="Implement it",
        description="",
        status=TaskStatus.TODO,
        priority=Priority.HIGH,
        assigned_to=None,
        created_at=None,  # type: ignore[arg-type]
        updated_at=None,  # type: ignore[arg-type]
        due_date=None,
        estimated_hours=0.1,
    )
    return await nlp_tools._generate_project_scaffold(
        [card], "d", "p", str(folder), DESIGN
    )


def _committed(folder: Path, commit: Optional[str] = "HEAD") -> List[str]:
    """The files the commit changed."""
    return _git(folder, "show", "--name-only", "--format=", str(commit)).splitlines()


async def test_only_the_planners_files_are_committed(
    repository: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The user's own changes stay as they were, staged or not."""
    (repository / "mine.txt").write_text("changed")
    (repository / "staged.txt").write_text("staged")
    _git(repository, "add", "staged.txt")
    (repository / "secret.txt").write_text("untracked")

    await _write(repository, monkeypatch, "src/it.py")

    assert _committed(repository) == ["docs/architecture/it.md", "src/it.py"]
    assert _git(repository, "status", "--porcelain").splitlines() == [
        "M mine.txt",
        "A  staged.txt",
        "?? secret.txt",
    ]


async def test_a_folder_inside_a_repository_leaves_the_rest_alone(
    repository: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The project can be a part of something bigger."""
    (repository / "mine.txt").write_text("changed")
    part = repository / "part"
    part.mkdir()

    await _write(part, monkeypatch, "it.py")

    assert _committed(repository) == ["part/it.py"]


async def test_the_first_commit_can_be_the_planners(
    tmp_path: Path, repository: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A new repository has none."""
    fresh = tmp_path / "fresh"
    fresh.mkdir()
    _git(fresh, "init", "-q")

    await _write(fresh, monkeypatch, "it.py")

    assert _git(fresh, "ls-files").splitlines() == ["it.py"]


async def test_a_file_git_ignores_does_not_stop_the_commit(
    repository: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The user's ``.gitignore`` can cover one of them."""
    (repository / ".git/info/exclude").write_text("build/\n")

    await _write(repository, monkeypatch, "build/it.py", "src/it.py")

    assert _committed(repository) == ["docs/architecture/it.md", "src/it.py"]


@pytest.mark.parametrize(
    "path",
    ["../outside.py", "/{tmp}/outside.py", "link/outside.py", ".git/hooks/x", ".GIT/x"],
)
async def test_nothing_is_written_outside_the_project(
    repository: Path, tmp_path: Path, monkeypatch: pytest.MonkeyPatch, path: str
) -> None:
    """Nor in git's own folder, where a file can be a program git runs."""
    (repository / "link").symlink_to(tmp_path)
    path = path.replace("/{tmp}", str(tmp_path))

    _, owners = await _write(
        repository, monkeypatch, path, "src/it.py", task="Implement it"
    )

    assert not (tmp_path / "outside.py").exists()
    assert not (repository / ".git/hooks/x").exists()
    assert not (repository / ".git/x").exists()
    assert owners == {"Implement it": "src/it.py"}


async def test_a_file_that_is_there_is_kept(
    repository: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The user's work is not replaced by a line of comment."""
    await _write(repository, monkeypatch, "mine.txt", "src/it.py")

    assert (repository / "mine.txt").read_text() == "mine"
    assert (repository / "src/it.py").read_text() == "# new"


@pytest.mark.parametrize("name", ["Design Pay/Refund", "Design ../../Pay"])
def test_a_parts_name_does_not_move_its_document(name: str) -> None:
    """The name is the model's, and the document is named after it."""
    assert "/" not in nlp_tools._domain_slug(name)
