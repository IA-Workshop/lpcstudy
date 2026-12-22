"""Give the helpers that several tools in ``tools/`` share.

An import of this module puts the repository root and ``tools/`` on
``sys.path``, so that a tool can then import ``lpcstudy`` and the other
tools. A tool finds this module with one line before the import::

    sys.path.insert(0, str(Path(__file__).resolve().parent))
    from _common import ROOT  # noqa: E402

A tool that runs with ``python3 -I`` (``leafdiff``, ``compare_pilot``,
``compare_runs``, ``gpu_hours``, ``findings_build``, the ``rehearsal_*``
tools) keeps its own path lines, because that mode puts no script folder
on the path. The module uses the standard library only. It imports
matplotlib only in ``save_figure``.
"""

from __future__ import annotations

import hashlib
import subprocess
import sys
from collections.abc import Callable, Sequence
from pathlib import Path

# Repository root.
ROOT = Path(__file__).resolve().parents[1]
# Folder of the tools.
TOOLS = ROOT / "tools"
for _folder in (TOOLS, ROOT):
    if str(_folder) not in sys.path:
        sys.path.insert(0, str(_folder))


def sha256_file(path: Path) -> str:
    """Return the SHA-256 hex digest of the bytes of a file."""
    return hashlib.sha256(path.read_bytes()).hexdigest()


def git(*args: str) -> str:
    """Run a git command in the repository and return its stripped output.

    The exit status is not checked: a failed command gives its stdout, which
    is usually empty.
    """
    return subprocess.run(
        ["git", "-C", str(ROOT), *args], capture_output=True, text=True
    ).stdout.strip()


def names_confirmatory(arg: str) -> bool:
    """Return True if a command-line argument contains "confirmatory".

    The test ignores case. The confirmatory path is owner-only (LPC.PC.7).
    """
    return "confirmatory" in arg.lower()


def refused(
    argv: Sequence[str],
    tool: str,
    *,
    names: Callable[[str], object] = names_confirmatory,
) -> bool:
    """Print the refusal line and return True if an argument is refused.

    Parameters
    ----------
    argv : sequence of str
        The command-line arguments.
    tool : str
        The tool name at the start of the line
        ``<tool>: refused: confirmatory`` on stderr.
    names : callable
        The test of one argument. A true result refuses the arguments.

    Returns
    -------
    bool
        True if the tool must stop. The tool sets its own exit code.
    """
    if not any(names(a) for a in argv):
        return False
    print(f"{tool}: refused: confirmatory", file=sys.stderr)
    return True


def save_figure(fig, path: Path, dpi: int) -> None:
    """Save a PNG with no software tag or timestamp, then close the figure.

    With no metadata, a rerun gives the same bytes.

    Parameters
    ----------
    fig : matplotlib.figure.Figure
        The figure.
    path : Path
        The PNG file.
    dpi : int
        The resolution, in dots per inch.
    """
    import matplotlib.pyplot as plt

    fig.savefig(path, dpi=dpi, metadata={"Software": None})
    plt.close(fig)
