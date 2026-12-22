"""Tests of ``tools/_common.py``, the helpers that several tools share.

References: the SHA-256 test vector of FIPS 180-2 for "abc", the refusal
line and exit code that each tool printed before the helper existed
(``<tool>: refused: confirmatory``), and ``git rev-parse HEAD`` run
directly. Every comparison is exact: the helpers return text and bytes.
"""

from __future__ import annotations

import importlib.util
import re
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
_SPEC = importlib.util.spec_from_file_location(
    "_common", ROOT / "tools" / "_common.py"
)
assert _SPEC is not None and _SPEC.loader is not None
common = importlib.util.module_from_spec(_SPEC)
sys.modules.setdefault("_common", common)
_SPEC.loader.exec_module(common)

# SHA-256 of b"abc", FIPS 180-2 appendix B.1.
ABC_SHA256 = "ba7816bf8f01cfea414140de5dae2223b00361a396177a9cb410ff61f20015ad"


def test_import_puts_root_and_tools_on_the_path() -> None:
    """The import makes ``lpcstudy`` and the other tools importable."""
    assert common.ROOT == ROOT
    assert str(ROOT) in sys.path and str(ROOT / "tools") in sys.path


def test_sha256_file_matches_the_standard_vector(tmp_path: Path) -> None:
    """The digest of a file that holds "abc" is the FIPS 180-2 vector."""
    path = tmp_path / "abc"
    path.write_bytes(b"abc")
    assert common.sha256_file(path) == ABC_SHA256


def test_git_gives_the_stripped_output() -> None:
    """``git("rev-parse", "HEAD")`` equals the direct command, stripped."""
    direct = subprocess.run(
        ["git", "-C", str(ROOT), "rev-parse", "HEAD"],
        capture_output=True,
        text=True,
    ).stdout
    assert common.git("rev-parse", "HEAD") == direct.strip()
    assert re.fullmatch(r"[0-9a-f]{40}", common.git("rev-parse", "HEAD"))


def test_refused_prints_the_tool_line(capsys) -> None:
    """Any case of "confirmatory" in any argument refuses, with one line."""
    assert common.refused(["run", "--out", "x"], "tool") is False
    assert capsys.readouterr().err == ""
    assert common.refused(["a", "runs/CONFIRMATORY/x"], "tool") is True
    assert capsys.readouterr().err == "tool: refused: confirmatory\n"


def test_refused_takes_another_argument_test(capsys) -> None:
    """A tool can give its own test, as ``lpc_replicate`` does for CONF-."""
    pattern = re.compile(r"confirmatory|conf-", re.IGNORECASE)
    assert common.refused(["CONF-5"], "rep", names=pattern.search) is True
    assert capsys.readouterr().err == "rep: refused: confirmatory\n"
    assert common.refused(["CONF-5"], "rep") is False


def test_save_figure_gives_the_same_bytes_and_closes(tmp_path: Path) -> None:
    """Two saves of one drawing give equal bytes, and the figure closes.

    Reference: the call ``savefig(path, dpi, metadata={"Software": None})``
    that the tools made before, run directly.
    """
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    def draw():
        fig, ax = plt.subplots(figsize=(2, 2))
        ax.plot([0, 1], [1, 0])
        return fig

    fig = draw()
    common.save_figure(fig, tmp_path / "a.png", dpi=110)
    assert not plt.fignum_exists(fig.number)
    direct = draw()
    direct.savefig(tmp_path / "b.png", dpi=110, metadata={"Software": None})
    plt.close(direct)
    assert (tmp_path / "a.png").read_bytes() == (tmp_path / "b.png").read_bytes()
