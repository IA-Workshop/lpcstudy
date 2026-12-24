"""Test ``tools/ngrc.py`` from end to end on a very small run (CPU)."""

from __future__ import annotations

import json
import os
import subprocess
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
TOOL = ROOT / "tools" / "ngrc.py"
SMALL = ["--systems", "lorenz63", "--tuning", "30", "--states", "10"]


def run_tool(*options: str) -> subprocess.CompletedProcess:
    """Run the tool in a new process, because it sets XLA flags."""
    environment = {k: v for k, v in os.environ.items() if k != "XLA_FLAGS"}
    return subprocess.run(
        [sys.executable, str(TOOL), *options],
        env=environment,
        capture_output=True,
        text=True,
        check=False,
    )


def test_check_passes_and_writes_errors(tmp_path) -> None:
    """The check passes, and the stored errors obey the clip at 10."""
    done = run_tool(
        *SMALL, "--check", "--check-origins", "20", "--out", str(tmp_path)
    )
    assert done.returncode == 0, done.stdout + done.stderr
    result = json.loads((tmp_path / "ngrc.json").read_text())["results"][0]
    assert result["check"]["passed"]
    assert result["check"]["origins"] == 20
    with np.load(tmp_path / "lorenz63_DEV-0.npz") as arrays:
        assert arrays["errors"].shape[0] == 10
        assert arrays["errors"].shape[2] == result["test_steps"]
        assert np.abs(arrays["errors"]).max() <= 10.0
        assert arrays["losses"].size == len(result["penalties"])


def test_tool_refuses_held_out_and_sealed_seeds(tmp_path) -> None:
    """The tool never runs a held-out or a sealed seed."""
    for seed in ("DEV-12", "CONF-1"):
        done = run_tool(*SMALL, "--seeds", seed, "--out", str(tmp_path / "x"))
        assert done.returncode == 2
        assert "seed" in done.stderr.lower() or "held out" in done.stderr
    assert not (tmp_path / "x").exists()
