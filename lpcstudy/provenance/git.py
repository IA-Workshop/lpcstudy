"""Read the commit and the state of the working tree."""

from __future__ import annotations

import os
import subprocess
from pathlib import Path

# Longest wait for one git call (s).
GIT_TIMEOUT_SECONDS = 30
# Git variables that can point git at a different repository. They are
# removed from the environment of each git call.
GIT_REDIRECT_VARIABLES = (
    "GIT_DIR",
    "GIT_WORK_TREE",
    "GIT_INDEX_FILE",
    "GIT_OBJECT_DIRECTORY",
    "GIT_ALTERNATE_OBJECT_DIRECTORIES",
    "GIT_COMMON_DIR",
    "GIT_NAMESPACE",
)
# Tags that ``git ls-files -v`` prints for the files with the skip-worktree
# or assume-unchanged bit. ``git status`` does not show these files.
HIDDEN_TAGS = ("S", "s", "h")


def git_state(root: Path) -> tuple[str | None, bool | None, str | None]:
    """Read the git commit, and find if the working tree has changes.

    A *dirty* tree has code that is not exactly the code of the commit. Then
    the commit name alone does not reproduce the run. ``dirty`` is True if
    ``git status`` shows a changed, staged or untracked file, or if a tracked
    file has the skip-worktree or assume-unchanged bit.

    The comment above ``_status_text`` lists the ways to hide a change.

    Returns
    -------
    tuple[str | None, bool | None, str | None]
        ``(commit, dirty, error)``. On a failure, ``(None, None, <error
        text>)``. The caller records the error.
    """
    try:
        commit = _run_git(root, "rev-parse", "HEAD").strip()
        status = _status_text(root)
        listing = _run_git(root, "ls-files", "-v")
    except (OSError, RuntimeError, subprocess.SubprocessError) as exc:
        return None, None, f"{type(exc).__name__}: {exc}"
    hidden = any(line[:1] in HIDDEN_TAGS for line in listing.splitlines())
    return commit, bool(status.strip()) or hidden, None


# These ways to hide a change are closed:
#
# * The settings ``status.showUntrackedFiles`` and the submodule setting. The
#   status call gives both options itself.
# * ``core.excludesFile`` from a config file or from the environment. The
#   status call sets it to ``/dev/null``, and git gets no ``GIT_CONFIG*``
#   variable. This also removes the global ignore file of the user.
# * The skip-worktree and assume-unchanged bits (``git ls-files -v``).
# * The variables in ``GIT_REDIRECT_VARIABLES``.
#
# Two ways stay open, as accepted limits. The pre-run checks of a confirmatory
# run cover them. They are a file in a ``.gitignore`` of the tree (the declared
# ignore list of the project), and a line in ``.git/info/exclude``. A list of
# the untracked files with only the ``.gitignore`` files of the tree can close
# the second way. But a git worktree shares ``info/exclude`` with its main
# checkout. The worktrees of the project have a ``.venv`` symbolic link that
# only ``info/exclude`` hides: the pattern ``.venv/`` does not match a link.
# Thus that list would mark each such worktree dirty. In an ordinary checkout,
# the closed ways do not change the value of ``dirty``.
def _status_text(root: Path) -> str:
    """Return the changed, staged and untracked files that git reports."""
    return _run_git(
        root,
        "-c",
        "core.excludesFile=/dev/null",
        "status",
        "--porcelain",
        "--untracked-files=normal",
        "--ignore-submodules=none",
    )


def _run_git(root: Path, *args: str) -> str:
    """Run one git command in ``root``, and return its output.

    Raises
    ------
    RuntimeError
        If git exits with an error.
    """
    done = subprocess.run(
        ["git", "-C", str(root), *args],
        capture_output=True,
        text=True,
        timeout=GIT_TIMEOUT_SECONDS,
        env=_git_environment(),
    )
    if done.returncode != 0:
        raise RuntimeError(
            f"git {' '.join(args)} exited {done.returncode}: "
            f"{done.stderr.strip()[:200]}"
        )
    return done.stdout


def _git_environment() -> dict[str, str]:
    """Return the environment without the variables that can redirect git."""
    return {
        name: value
        for name, value in os.environ.items()
        if name not in GIT_REDIRECT_VARIABLES
        and not name.startswith("GIT_CONFIG")
    }
