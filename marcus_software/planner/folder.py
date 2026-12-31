"""
What the planner may do in the project's folder: add files, and commit those.

The folder is the user's. The names of the files come from a language model,
which the project's description can steer, so none is trusted.
"""

import logging
import os
import subprocess
from pathlib import Path
from typing import Iterable, List

logger = logging.getLogger(__name__)


def add_file(root: Path, path: str, content: str) -> bool:
    """
    Write a file that is not there yet.

    Parameters
    ----------
    root : Path
        The project's folder.
    path : str
        Where in it, as the model said.
    content : str
        What to write.

    Returns
    -------
    bool
        False when the path leads out of the folder, by ``..``, a link or an
        absolute path, or into git's own folder, where a file can be a program
        that git runs. Then nothing is written. True otherwise, also when a
        file is there already: it is kept.
    """
    base = root.resolve()
    target = (base / path).resolve()
    inside = target.is_relative_to(base) and target != base
    if not inside or any(
        part.lower() == ".git" for part in target.relative_to(base).parts
    ):
        logger.warning("Not written, as it is not in the project's folder: %r", path)
        return False
    if target.exists():
        logger.info("Kept the file that is there: %s", path)
        return True
    target.parent.mkdir(parents=True, exist_ok=True)
    target.write_text(content, encoding="utf-8")
    return True


def _git(root: Path, *arguments: str) -> "subprocess.CompletedProcess[bytes]":
    """Run git in the folder; its paths are names, never patterns."""
    return subprocess.run(
        ["git", "--literal-pathspecs", *arguments], cwd=root, capture_output=True
    )


def commit(root: Path, paths: Iterable[str], message: str) -> bool:
    """
    Commit these files and nothing else.

    What the user changed or staged stays as it was. Files that git is told to
    ignore are left out.

    Parameters
    ----------
    root : Path
        The project's folder, in a git repository.
    paths : Iterable[str]
        The files, from ``root``.
    message : str
        The commit's message.

    Returns
    -------
    bool
        True when there is a new commit.
    """
    listed = _git(
        root,
        *("ls-files", "-z", "--cached", "--others", "--exclude-standard", "--"),
        *paths,
    )
    known: List[str] = [
        os.fsdecode(name) for name in listed.stdout.split(b"\0") if name
    ]
    if not known:
        logger.warning("Nothing to commit in %s. %s", root, listed.stderr.decode())
        return False
    _git(root, "add", "--", *known)
    done = _git(root, "commit", "-m", message, "--", *known)
    if done.returncode != 0:
        logger.warning("The first files are not committed: %s", done.stderr.decode())
        return False
    return True
