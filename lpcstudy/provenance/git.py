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
    ``git status --porcelain`` gives output (changed, staged or untracked
    files), or if ``git ls-files -v`` shows a tracked file with the
    skip-worktree or assume-unchanged bit (tags ``S``, ``s``, ``h``).

    The function closes these ways to hide a change:

    * the settings ``status.showUntrackedFiles`` and the submodule setting.
      The status call gives ``--untracked-files=normal
      --ignore-submodules=none``.
    * ``core.excludesFile`` from a config file or from the environment. The
      status call sets it to ``/dev/null``, and the environment of git has
      no ``GIT_CONFIG*`` variable. This also removes the global ignore
      file of the user.
    * the skip-worktree and assume-unchanged bits.
    * the variables in ``GIT_REDIRECT_VARIABLES``.

    Two ways stay open, as accepted limits. The pre-run checks of a
    confirmatory run cover them. They are a file in a ``.gitignore`` of
    the tree (the declared ignore list of the project), and a line in
    ``.git/info/exclude``. A list of the untracked files with only the
    ``.gitignore`` files of the tree can close the second way. But a git
    worktree shares ``info/exclude`` with its main checkout. The worktrees
    of the project have a ``.venv`` symbolic link that only
    ``info/exclude`` hides: the pattern ``.venv/`` does not match a link.
    Thus that list would mark each such worktree dirty. In an ordinary
    checkout, the closed ways do not change the value of ``dirty``.

    Parameters
    ----------
    root : Path
        The repository directory.

    Returns
    -------
    tuple[str | None, bool | None, str | None]
        ``(commit, dirty, error)``. On a failure, ``(None, None, <error
        text>)``. The caller records the error.
    """
    environment = {
        name: value
        for name, value in os.environ.items()
        if name not in GIT_REDIRECT_VARIABLES
        and not name.startswith("GIT_CONFIG")
    }

    def run(*args: str) -> str:
        """Run one git command in ``root``, and return its output."""
        done = subprocess.run(
            ["git", "-C", str(root), *args],
            capture_output=True,
            text=True,
            timeout=GIT_TIMEOUT_SECONDS,
            env=environment,
        )
        if done.returncode != 0:
            raise RuntimeError(
                f"git {' '.join(args)} exited {done.returncode}: "
                f"{done.stderr.strip()[:200]}"
            )
        return done.stdout

    try:
        commit = run("rev-parse", "HEAD").strip()
        status = run(
            "-c",
            "core.excludesFile=/dev/null",
            "status",
            "--porcelain",
            "--untracked-files=normal",
            "--ignore-submodules=none",
        )
        listing = run("ls-files", "-v")
    except (OSError, RuntimeError, subprocess.SubprocessError) as exc:
        return None, None, f"{type(exc).__name__}: {exc}"
    hidden = any(line[:1] in HIDDEN_TAGS for line in listing.splitlines())
    return commit, bool(status.strip()) or hidden, None
