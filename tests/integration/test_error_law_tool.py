"""Test ``tools/error_law.py`` from end to end on a very small run (CPU)."""

from __future__ import annotations

import json
import os
import subprocess
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[2]
SMALL = ["--states", "60", "--draws", "4", "--pairs", "2000"]


def run_tool(tool: str, *options: str) -> subprocess.CompletedProcess:
    """Run a tool in a new process, because it sets XLA flags."""
    environment = {k: v for k, v in os.environ.items() if k != "XLA_FLAGS"}
    return subprocess.run(
        [sys.executable, str(ROOT / "tools" / tool), *options],
        env=environment,
        capture_output=True,
        text=True,
        check=False,
    )


def test_small_run_writes_every_hypothesis(tmp_path) -> None:
    """The report holds G1 to G6 at both horizons and the counts."""
    done = run_tool(
        "error_law.py", *SMALL, "--systems", "rossler", "--out", str(tmp_path)
    )
    assert done.returncode == 0, done.stderr
    report = json.loads((tmp_path / "law.json").read_text())
    (result,) = report["results"]
    assert result["counts"]["fits"] == 240
    assert set(result["horizons"]) == {"30", "60"}
    for cell in result["horizons"].values():
        assert set(cell["hypotheses"]) == {f"G{k}" for k in range(1, 7)}
        assert cell["states"] + cell["dropped"] == 60
    # One seed can never decide a system.
    assert set(report["combined"]["rossler"].values()) == {"inconclusive"}


@pytest.mark.parametrize("tool", ["error_law.py", "screen.py"])
@pytest.mark.parametrize("system", ["lorenz84", "thomas"])
def test_unscreened_systems_are_refused(tmp_path, tool, system) -> None:
    """No tool shows the conditions of a system kept for the sealed run."""
    done = run_tool(tool, "--systems", system, "--out", str(tmp_path))
    assert done.returncode != 0
    assert "must stay unseen" in done.stderr
    assert not list(tmp_path.glob("*.npz"))


def test_held_out_seed_is_refused(tmp_path) -> None:
    """A seed that RQ5 holds out is refused with code 2."""
    done = run_tool("error_law.py", "--seeds", "DEV-10", "--out", str(tmp_path))
    assert done.returncode == 2


def test_repeat_compares_two_runs(tmp_path) -> None:
    """``--repeat`` makes two runs, which agree bit for bit on the CPU."""
    done = run_tool(
        "error_law.py",
        *SMALL,
        "--systems",
        "rossler",
        "--repeat",
        "2",
        "--out",
        str(tmp_path),
    )
    assert done.returncode == 0, done.stderr
    assert "REPEATABLE" in done.stdout
    assert (tmp_path / "run2" / "rossler_DEV-0.npz").exists()
