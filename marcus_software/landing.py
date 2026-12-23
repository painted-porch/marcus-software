"""
Landing: put a builder's checked work on ``main``.

A builder works on a branch of its own, and its work has to reach ``main``
for the next card to build on it. The kernel does that today when the
builder closes its card, before anything has checked the work. The kernel
cannot wait for the verdict instead, because it never reads what a verdict
says; so the verifier, which does know, lands the work itself
(painted-porch/marcus#968, ``software-extension-extraction.md`` section 2,
"Who lands the work"). Until marcus#969 removes the kernel's merge both do
it, so a landing first asks whether the work is already on ``main``.

**What lands** keeps the rules the kernel's merge arrived at
(``_merge_card_range`` in ``src/marcus_mcp/tools/task.py``):

- only the files the card's own commits touched, between the commit its claim
  started from and the commit that was checked, so another card's refused
  work on the same branch stays out (marcus#730);
- when the builder had already taken the current ``main``, its version of
  those files, as it stands;
- otherwise a three-way merge of those files, so another session's change
  elsewhere in the same file is kept;
- on a conflict, nothing.

**How it lands** is different, on purpose. The kernel edits the folder
``main`` is checked out in and undoes a failure with ``git reset --hard``,
which is safe only while nobody else writes there, and now two programs do.
Here the new tree is built in an index file of its own, and ``main`` then
moves in one step that git refuses if ``main`` has moved or a file is in the
way. A landing that fails has changed nothing, so there is nothing to undo.
"""

from __future__ import annotations

import hashlib
import os
import re
import shutil
import subprocess  # nosec B404 - fixed git argv, no shell
import tempfile
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Protocol, Sequence, Tuple

#: The branch checked work lands on.
MAIN = "main"
#: Tries before a landing gives up on a busy repository.
ATTEMPTS = 12
#: Tries before files in the way are set aside. Another program's landing is
#: in the way for well under a second; what an install left behind stays.
PATIENCE = 6
#: Seconds between tries.
RETRY_SECONDS = 0.5
#: How the subject of every landing commit starts, the kernel's old ones too.
LANDING_SUBJECT = "Land task "
#: Where a card's rejected attempts are kept, so a later landing finds them.
REJECTED_REFS = "refs/marcus/rejected"
#: The range line a landing commit carries, the kernel's and this module's.
RANGE_LINE = re.compile(r"^Range [0-9a-f]+\.\.([0-9a-f]+)\b", re.MULTILINE)
#: A tree's files: path to (mode, object id).
Tree = Dict[str, Tuple[str, str]]


@dataclass(frozen=True)
class Landing:
    """
    What came of landing one card's work.

    Parameters
    ----------
    status : str
        ``landed``; ``already_landed`` (``main`` had it); ``no_changes`` (the
        card changed no file ``main`` lacks); ``conflict`` (the builder must
        resolve it); or ``failed`` (not the builder's doing).
    main : Optional[str]
        The commit ``main`` is at afterwards.
    paths : int
        How many of the card's files the landing changed on ``main``.
    detail : str
        Why, for a conflict or a failure.
    set_aside : Optional[str]
        The folder holding uncommitted files that were in the way, if any.
    """

    status: str
    main: Optional[str] = None
    paths: int = 0
    detail: str = ""
    set_aside: Optional[str] = None

    @property
    def ok(self) -> bool:
        """Whether the card's work is on ``main``."""
        return self.status in ("landed", "already_landed", "no_changes")

    def to_evidence(self) -> Dict[str, Any]:
        """Return the landing as part of the check card's evidence."""
        evidence: Dict[str, Any] = {
            "status": self.status,
            "main": self.main,
            "paths": self.paths,
        }
        if self.set_aside:
            evidence["set_aside"] = self.set_aside
        return evidence


class Lander(Protocol):
    """How the verifier lands work; ``GitLanding``, or a stand-in for tests."""

    def land(self, card: str, baseline: Optional[str], commit: str) -> Landing:
        """Put the card's work at ``commit`` on ``main``."""

    def remember_rejected(
        self, card: str, baseline: Optional[str], commit: str
    ) -> None:
        """Keep an attempt that did not land, for the attempt that does."""


class LandingError(RuntimeError):
    """Git could not answer something a landing needs."""


class GitLanding:
    """
    Land checked work on ``main`` with the ``git`` command.

    Parameters
    ----------
    repo : Path
        The project's git repository.
    agent_id : str
        The verifier, named in the landing commit.
    sleep : Callable[[float], None]
        How to wait between tries; tests pass a stand-in.
    """

    def __init__(
        self,
        repo: Path,
        agent_id: str,
        sleep: Callable[[float], None] = time.sleep,
    ) -> None:
        self.repo = repo
        self.agent_id = agent_id
        self.sleep = sleep

    # ------------------------------------------------------------- the rules

    def land(self, card: str, baseline: Optional[str], commit: str) -> Landing:
        """
        Put the card's work at ``commit`` on ``main``, once.

        Parameters
        ----------
        card : str
            The builder's card.
        baseline : Optional[str]
            The commit the builder's claim started from. None, from a kernel
            before contract 2.8.0, lands everything on ``commit`` that
            ``main`` does not have, as the kernel's own merge does then.
        commit : str
            The commit that was checked. The branch may have moved on since.

        Returns
        -------
        Landing
            What happened; unless it is ``landed``, ``main`` did not move.
        """
        blocked = "no try was made"
        set_aside: Optional[str] = None
        try:
            for attempt in range(ATTEMPTS):
                main = self._resolve(MAIN)
                if main is None:
                    return Landing("failed", detail=f"the repository has no {MAIN}")
                settled, new, changed = self._build(card, baseline, commit, main)
                if settled is not None:
                    if settled.ok:
                        self._forget_rejected(card)
                    return settled
                refusal = self._advance(main, new)
                if refusal is None:
                    self._forget_rejected(card)
                    return Landing("landed", new, len(changed), set_aside=set_aside)
                blocked = refusal
                if attempt == PATIENCE and set_aside is None:
                    set_aside = self._set_aside(new, changed)
                self.sleep(RETRY_SECONDS)
        except (LandingError, OSError, subprocess.SubprocessError) as error:
            return Landing("failed", detail=str(error), set_aside=set_aside)
        return Landing(
            "failed",
            detail=f"{MAIN} could not be moved in {ATTEMPTS} tries: {blocked}",
            set_aside=set_aside,
        )

    def _build(
        self, card: str, baseline: Optional[str], commit: str, main: str
    ) -> Tuple[Optional[Landing], str, List[str]]:
        """
        Work out the landing commit on top of ``main``, touching no checkout.

        Parameters
        ----------
        card : str
            The builder's card.
        baseline : Optional[str]
            Where its claim started.
        commit : str
            The checked commit.
        main : str
            The commit ``main`` is at.

        Returns
        -------
        Tuple[Optional[Landing], str, List[str]]
            A final result when there is nothing to move, else the new commit
            and the paths it changes.
        """
        if self._is_ancestor(commit, main):
            return Landing("already_landed", main), "", []
        base = self._git("merge-base", main, commit).strip()
        ranges = self._rejected(card, commit, main) + [(baseline or base, commit)]
        paths = self._footprint(ranges, main)
        ours, theirs = self._tree(main), self._tree(commit)
        if not paths:
            return Landing("no_changes", main), "", []
        if all(ours.get(p) == theirs.get(p) for p in paths) or self._recorded(
            card, commit, main
        ):
            return Landing("already_landed", main), "", []
        with tempfile.TemporaryDirectory(prefix="marcus-landing-") as scratch:
            index = {"GIT_INDEX_FILE": str(Path(scratch) / "index")}
            self._git("read-tree", main, env=index)
            if self._is_ancestor(main, commit):
                # The builder had taken all of main, so its files are newer.
                self._stage({p: theirs.get(p) for p in paths}, index)
            else:
                base = self._common(ranges, base)
                conflict = self._merge(base, commit, paths, index)
                if conflict is None:
                    conflict = self._delete(ranges, base, ours, theirs, paths, index)
                if conflict is not None:
                    return Landing("conflict", main, detail=conflict), "", []
            tree = self._git("write-tree", env=index).strip()
        changed = _names(
            self._git("diff", "--name-only", "--no-renames", "-z", main, tree)
        )
        if not changed:
            return Landing("no_changes", main), "", []
        message = (
            f"{LANDING_SUBJECT}{card} (checked by {self.agent_id})\n\n"
            f"Range {ranges[-1][0][:12]}..{commit[:12]}, {len(changed)} file(s).\n"
        )
        new = self._git(
            "commit-tree", tree, "-p", main, "-F", "-", stdin=message, env=self._name()
        )
        return None, new.strip(), changed

    def _common(self, ranges: Sequence[Tuple[str, str]], base: str) -> str:
        """
        Return the commit the card's changes are measured from in a merge.

        That is where the card's first attempt started, so an earlier card's
        change is not merged again as if it were this one's: that card's
        files are on ``main`` as a landing commit the branch knows nothing
        of. When the builder took ``main`` in after it started, the two last
        agreed there instead, at ``base``.

        Parameters
        ----------
        ranges : Sequence[Tuple[str, str]]
            The attempts, as (start, commit).
        base : str
            The last commit ``main`` and the work have in common.

        Returns
        -------
        str
            The commit to merge against.
        """
        first = ranges[0][0]
        for start, _ in ranges[1:]:
            if self._is_ancestor(start, first):
                first = start
        return first if self._is_ancestor(base, first) else base

    def _merge(
        self, base: str, commit: str, paths: Sequence[str], index: Dict[str, str]
    ) -> Optional[str]:
        """
        Merge the card's files into the scratch index, against ``base``.

        Parameters
        ----------
        base : str
            The commit the card's changes are measured from.
        commit : str
            The checked commit.
        paths : Sequence[str]
            The card's files.
        index : Dict[str, str]
            Names the scratch index.

        Returns
        -------
        Optional[str]
            None when it merged, else git's account of the conflict.
        """
        patch = self._run(
            ["diff", "--binary", "--full-index", "--no-renames", base, commit, "--"]
            + list(paths)
        )
        if patch.returncode != 0:
            raise LandingError(f"git diff failed: {_said(patch)}")
        if not patch.stdout.strip():
            return None
        applied = self._run(["apply", "--3way", "--cached"], patch.stdout, index)
        return None if applied.returncode == 0 else _said(applied)

    def _delete(
        self,
        ranges: Sequence[Tuple[str, str]],
        base: str,
        ours: Tree,
        theirs: Tree,
        paths: Sequence[str],
        index: Dict[str, str],
    ) -> Optional[str]:
        """
        Delete files the card removed that the merge had no way to know of.

        ``base`` can predate a file that an earlier card added and this one
        removed, and then no patch mentions it. The card removed a file only
        if its claim started with it. If ``main``'s copy is no longer the one
        the claim started with, someone changed it since, and that is a
        conflict.

        Parameters
        ----------
        ranges : Sequence[Tuple[str, str]]
            The card's attempts, as (start, commit).
        base : str
            The commit the merge was measured from.
        ours : Tree
            ``main``'s files.
        theirs : Tree
            The checked commit's files.
        paths : Sequence[str]
            The card's files.
        index : Dict[str, str]
            Names the scratch index.

        Returns
        -------
        Optional[str]
            None, or which file conflicts.
        """
        gone = [p for p in paths if p not in theirs and p in ours]
        if gone:
            known = self._tree(base)
            gone = [p for p in gone if p not in known]
        if not gone:
            return None
        starts = [self._tree(start) for start, _ in ranges]
        for path in list(gone):
            started = [tree[path] for tree in starts if path in tree]
            if not started:
                gone.remove(path)
            elif ours[path] not in started:
                return f"{path} was deleted by this card and changed on {MAIN} since"
        self._stage({path: None for path in gone}, index)
        return None

    # ----------------------------------------------------- what a card changed

    def _footprint(self, ranges: Sequence[Tuple[str, str]], main: str) -> List[str]:
        """
        List the files the card's own commits touched, over every attempt.

        Commits ``main`` already has are left out: the builder merged them in,
        it did not write them. A merge commit counts only for the files it
        settled differently from both sides.

        Parameters
        ----------
        ranges : Sequence[Tuple[str, str]]
            The attempts, as (start, commit).
        main : str
            The commit ``main`` is at.

        Returns
        -------
        List[str]
            The paths, sorted.
        """
        paths = set()
        for start, commit in ranges:
            log = self._git(
                "log",
                "--name-only",
                "--no-renames",
                "--diff-merges=combined",
                "--format=",
                "-z",
                commit,
                "--not",
                start,
                main,
                "--",
            )
            paths.update(_names(log))
        return sorted(paths)

    def _recorded(self, card: str, commit: str, main: str) -> bool:
        """
        Say whether a landing of this card that holds ``commit`` is on ``main``.

        The files can differ by now, because a later card changed them; the
        landing commit's own range line still says what it held. A redone
        card's first landing does not hold its second attempt.

        Parameters
        ----------
        card : str
            The builder's card.
        commit : str
            The checked commit.
        main : str
            The commit ``main`` is at.

        Returns
        -------
        bool
            True when the work has been landed.
        """
        subject = f"{LANDING_SUBJECT}{card} "
        log = self._git(
            "log", "--fixed-strings", f"--grep={subject}", "--format=%B%x00", main, "--"
        )
        for message in log.split("\0"):
            found = RANGE_LINE.search(message)
            if not message.lstrip("\n").startswith(subject) or found is None:
                continue
            tip = self._resolve(found.group(1))
            if tip is not None and self._is_ancestor(commit, tip):
                return True
        return False

    # ------------------------------------------------------ rejected attempts

    def remember_rejected(
        self, card: str, baseline: Optional[str], commit: str
    ) -> None:
        """
        Keep an attempt that did not land, for the attempt that does.

        A redone card's claim starts from the rejected attempt when the same
        builder takes it, so its own range holds only the fix. The files the
        first attempt wrote and the fix did not touch are found through this
        record. It is a git ref, so it outlives the verifier's process.

        Parameters
        ----------
        card : str
            The builder's card.
        baseline : Optional[str]
            Where the rejected attempt started; without one there is no range
            to keep.
        commit : str
            The rejected commit.
        """
        if baseline is None or self._resolve(commit) is None:
            return
        self._run(["update-ref", f"{self._rejected_ref(card)}/{commit}", baseline])

    def _rejected(self, card: str, commit: str, main: str) -> List[Tuple[str, str]]:
        """
        Return the attempts ``commit`` was built on that never reached ``main``.

        An attempt the kernel merged before its check rejected it is already
        there, and counting it again would make its own fix a conflict
        (Codex P2 on #9).

        Parameters
        ----------
        card : str
            The builder's card.
        commit : str
            The checked commit.
        main : str
            The commit ``main`` is at.

        Returns
        -------
        List[Tuple[str, str]]
            The attempts, as (start, commit).
        """
        listing = self._git(
            "for-each-ref",
            "--format=%(refname) %(objectname)",
            self._rejected_ref(card),
        )
        ranges = []
        for line in listing.splitlines():
            ref, start = line.split(" ")
            rejected = ref.rsplit("/", 1)[1]
            if (
                rejected != commit
                and self._is_ancestor(rejected, commit)
                and not self._recorded(card, rejected, main)
            ):
                ranges.append((start, rejected))
        return ranges

    def _forget_rejected(self, card: str) -> None:
        """Drop a card's rejected attempts: its work is on ``main``."""
        listing = self._run(
            ["for-each-ref", "--format=%(refname)", self._rejected_ref(card)]
        )
        for ref in listing.stdout.decode().split():
            self._run(["update-ref", "-d", ref])

    @staticmethod
    def _rejected_ref(card: str) -> str:
        """Return the ref folder for a card; its id may hold any character."""
        return f"{REJECTED_REFS}/{hashlib.sha256(card.encode()).hexdigest()[:20]}"

    # ------------------------------------------------------------ moving main

    def _advance(self, old: str, new: str) -> Optional[str]:
        """
        Move ``main`` from ``old`` to ``new``, or change nothing.

        Where ``main`` is checked out, a fast-forward moves the branch and the
        folder together, and git refuses it whole if ``main`` is no longer at
        ``old`` or an uncommitted or ignored file would be overwritten.

        Parameters
        ----------
        old : str
            Where ``main`` must be.
        new : str
            Where it goes.

        Returns
        -------
        Optional[str]
            None when it moved, else git's reason.
        """
        folder = self._checkout_of_main()
        if folder is None:
            moved = self._run(["update-ref", f"refs/heads/{MAIN}", new, old])
        else:
            moved = self._run(
                ["merge", "--ff-only", "--no-overwrite-ignore", "-q", new], at=folder
            )
        return None if moved.returncode == 0 else _said(moved)

    def _checkout_of_main(self) -> Optional[Path]:
        """Return the folder ``main`` is checked out in, or None."""
        folder: Optional[str] = None
        for line in self._git("worktree", "list", "--porcelain").splitlines():
            if line.startswith("worktree "):
                folder = line[len("worktree ") :]
            elif line == f"branch refs/heads/{MAIN}" and folder is not None:
                return Path(folder)
        return None

    def _set_aside(self, new: str, changed: Sequence[str]) -> Optional[str]:
        """
        Move uncommitted files at the landing's paths out of the way.

        An install run in the project folder leaves such files (marcus#651).
        The kernel's merge discards them; these are kept, under the
        repository's git folder, and the landing says where: ``folder/`` has
        each file as it stood, ``staged/`` any version staged for a commit.

        Parameters
        ----------
        new : str
            The landing commit, which names the folder they go to.
        changed : Sequence[str]
            The paths the landing changes.

        Returns
        -------
        Optional[str]
            That folder, or None when nothing was in the way.
        """
        checkout = self._checkout_of_main()
        if checkout is None:
            return None
        common = Path(self._git("rev-parse", "--git-common-dir").strip())
        keep = (self.repo / common).resolve() / "marcus-set-aside" / new[:12]
        moved = False
        for path in sorted({p for c in changed for p in _blocking(checkout, c)}):
            status = self._run(
                ["status", "--porcelain", "--ignored", "--", path], at=checkout
            )
            if not status.stdout.strip():
                continue
            # A file can be staged as one thing and edited into another, and
            # the reset below forgets the staged one, so both are kept.
            staged = ["diff", "--cached", "--name-only", "--no-renames", "-z", "HEAD"]
            listed = self._run([*staged, "--", path], at=checkout)
            for name in _names(listed.stdout.decode("utf-8", "surrogateescape")):
                blob = self._run(["cat-file", "blob", f":{name}"], at=checkout)
                if blob.returncode == 0:
                    copy = keep / "staged" / name
                    copy.parent.mkdir(parents=True, exist_ok=True)
                    copy.write_bytes(blob.stdout)
                    moved = True
            here = checkout / path
            if here.is_symlink() or here.exists():
                kept = keep / "folder" / path
                kept.parent.mkdir(parents=True, exist_ok=True)
                shutil.move(str(here), str(kept))
                moved = True
            self._run(["reset", "-q", "HEAD", "--", path], at=checkout)
            self._run(["checkout", "-q", "HEAD", "--", path], at=checkout)
        return str(keep) if moved else None

    # -------------------------------------------------------------------- git

    def _stage(
        self, files: Dict[str, Optional[Tuple[str, str]]], index: Dict[str, str]
    ) -> None:
        """Set each path in the scratch index, or remove it when it is None."""
        lines = [
            (
                f"0 {'0' * 40}\t{path}\0"
                if entry is None
                else f"{entry[0]} {entry[1]}\t{path}\0"
            )
            for path, entry in sorted(
                files.items(), key=lambda item: item[1] is not None
            )
        ]
        self._git(
            "update-index",
            "--replace",
            "-z",
            "--index-info",
            stdin="".join(lines),
            env=index,
        )

    def _tree(self, rev: str) -> Tree:
        """Return every file at ``rev`` with its mode and object id."""
        files: Tree = {}
        for entry in self._git("ls-tree", "-r", "-z", rev).split("\0"):
            if entry:
                about, path = entry.split("\t", 1)
                mode, _, sha = about.split(" ")
                files[path] = (mode, sha)
        return files

    def _resolve(self, ref: str) -> Optional[str]:
        """Return the commit ``ref`` names, or None."""
        done = self._run(["rev-parse", "--verify", "--quiet", f"{ref}^{{commit}}"])
        return done.stdout.decode().strip() or None if done.returncode == 0 else None

    def _is_ancestor(self, older: str, newer: str) -> bool:
        """Say whether ``older`` is an ancestor of ``newer``, or the same."""
        return self._run(["merge-base", "--is-ancestor", older, newer]).returncode == 0

    def _name(self) -> Dict[str, str]:
        """Return the verifier's identity, so no machine setting is needed."""
        who = {"NAME": self.agent_id, "EMAIL": "verifier@marcus.invalid"}
        return {
            f"GIT_{role}_{key}": value
            for role in ("AUTHOR", "COMMITTER")
            for key, value in who.items()
        }

    def _git(
        self, *args: str, stdin: str = "", env: Optional[Dict[str, str]] = None
    ) -> str:
        """Run git and return its output, or raise what it said."""
        done = self._run(list(args), stdin.encode("utf-8", "surrogateescape"), env)
        if done.returncode != 0:
            raise LandingError(f"git {args[0]} failed: {_said(done)}")
        return done.stdout.decode("utf-8", "surrogateescape")

    def _run(
        self,
        args: Sequence[str],
        stdin: bytes = b"",
        env: Optional[Dict[str, str]] = None,
        at: Optional[Path] = None,
    ) -> "subprocess.CompletedProcess[bytes]":
        """Run git once. Paths are names, never patterns: ``[id].tsx`` is a file."""
        return subprocess.run(  # nosec B603 B607 - fixed git argv, no shell
            ["git", "-C", str(at or self.repo), *args],
            input=stdin,
            capture_output=True,
            env={**os.environ, "GIT_LITERAL_PATHSPECS": "1", **(env or {})},
            timeout=120,
            check=False,
        )


def _names(listing: str) -> List[str]:
    """Return the paths in a ``-z`` listing."""
    return [name for name in (n.lstrip("\n") for n in listing.split("\0")) if name]


def _blocking(checkout: Path, path: str) -> List[str]:
    """Return ``path`` and any parent that is a file where a folder must go."""
    names = [path]
    for parent in Path(path).parents:
        here = checkout / parent
        if str(parent) != "." and (here.is_symlink() or here.is_file()):
            names.append(str(parent))
    return names


def _said(done: "subprocess.CompletedProcess[bytes]") -> str:
    """Return what git printed when it failed."""
    return (done.stderr or done.stdout or b"").decode("utf-8", "replace").strip()
