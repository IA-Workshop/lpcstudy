"""Test ``tools/screen.py`` from end to end on a very small screen (CPU)."""

from __future__ import annotations

import json
import os
import runpy
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest

from lpc.alignment.kernels import CPU_FLAG

ROOT = Path(__file__).resolve().parents[2]
TOOL = ROOT / "tools" / "screen.py"
SMALL = ["--systems", "lorenz63", "--states", "60", "--draws", "4"]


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


@pytest.fixture(scope="module")
def screens(tmp_path_factory) -> dict[str, dict]:
    """Run the same small screen in the three arithmetic modes."""
    base = tmp_path_factory.mktemp("screens")
    out = {}
    for mode in ("double", "single", "paired"):
        done = run_tool(*SMALL, "--precision", mode, "--out", str(base / mode))
        assert done.returncode == 0, done.stderr
        with np.load(base / mode / "lorenz63_DEV-0.npz") as arrays:
            out[mode] = dict(arrays)
        out[f"{mode}-report"] = json.loads(
            (base / mode / "screen.json").read_text()
        )
    return out


def test_modes_agree_state_by_state(screens) -> None:
    """The predicted errors of the modes agree far below the 1% noise.

    A float32 rounding error of 6e-8 grows by less than 1e3 in 2 Lyapunov
    times for a typical state, so the median relative error is below 1e-4.
    """
    for mode in ("single", "paired"):
        for name in ("observability", "gain", "physics_directional"):
            ratio = screens[mode][name] / screens["double"][name]
            assert np.median(np.abs(ratio - 1.0)) < 1e-4, (mode, name)


def test_every_fit_moves(screens) -> None:
    """No fit stays at its start; the CPU compiler fault stopped all."""
    for mode in ("double", "single", "paired"):
        scores = screens[f"{mode}-report"]["results"][0]
        assert scores["fits"] == 240
        assert scores["fits_without_step"] == 0


def test_tool_refuses_held_out_and_sealed_seeds(tmp_path) -> None:
    """The tool never runs a held-out or a sealed seed."""
    for seed in ("DEV-12", "CONF-1", "20261005"):
        done = run_tool(*SMALL, "--seeds", seed, "--out", str(tmp_path / "x"))
        assert done.returncode == 2
        assert "seed" in done.stderr.lower() or "held out" in done.stderr
    assert not (tmp_path / "x").exists()


def test_compare_counts_changed_values(tmp_path) -> None:
    """One changed bit in one value counts as one difference."""
    tool = runpy.run_path(str(TOOL))
    values = np.arange(1.0, 11.0)
    changed = values.copy()
    changed[3] = np.nextafter(changed[3], 9.0)
    for name, array in (("a", values), ("b", values), ("c", changed)):
        (tmp_path / name).mkdir()
        np.savez(tmp_path / name / "s.npz", x=array)
    compare = tool["count_differences"]
    assert compare(tmp_path / "a", tmp_path / "b") == (10, 0, 0.0)
    total, differing, largest = compare(tmp_path / "a", tmp_path / "c")
    assert (total, differing) == (10, 1)
    assert 0.0 < largest < 1e-15


def test_flag_copy_matches_library() -> None:
    """The tool sets the flag that ``check_device`` names."""
    assert runpy.run_path(str(TOOL))["CPU_FLAG"] == CPU_FLAG


def test_budget_study_writes_both_parts(tmp_path) -> None:
    """The budget study runs, and its size option reaches the scores."""
    done = run_tool(
        *SMALL, "--study", "budget", "--wrong", "0.01", "--out", str(tmp_path)
    )
    assert done.returncode == 0, done.stderr
    result = json.loads((tmp_path / "screen.json").read_text())["results"][0]
    assert result["wrong_share"] == 0.01
    assert set(result["horizons"]["30"]) == {"exact", "parameters", "term"}
    refused = run_tool(
        *SMALL,
        "--study",
        "budget",
        "--precision",
        "single",
        "--out",
        str(tmp_path / "x"),
    )
    assert refused.returncode == 2
