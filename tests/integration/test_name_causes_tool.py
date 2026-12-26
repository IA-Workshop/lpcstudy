"""Test ``tools/name_causes.py`` from end to end on a very small run (CPU)."""

from __future__ import annotations

import json
import os
import subprocess
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]


def run_tool(*options: str) -> subprocess.CompletedProcess:
    """Run the tool in a new process, because it sets XLA flags."""
    environment = {k: v for k, v in os.environ.items() if k != "XLA_FLAGS"}
    return subprocess.run(
        [sys.executable, str(ROOT / "tools" / "name_causes.py"), *options],
        env=environment,
        capture_output=True,
        text=True,
        check=False,
    )


def test_small_run_writes_names_first(tmp_path) -> None:
    """The run writes the predictions, then the errors and the verdicts."""
    sizes = "--states 60 --draws 4 --pairs 2000 --library 1000".split()
    done = run_tool(*sizes, "--systems", "rossler", "--out", str(tmp_path))
    assert done.returncode == 0, done.stderr
    names = tmp_path / "rossler_DEV-0_names.npz"
    full = tmp_path / "rossler_DEV-0.npz"
    assert names.stat().st_mtime_ns < full.stat().st_mtime_ns
    predictions, arrays = np.load(names), np.load(full)
    assert not [key for key in predictions if "error_" in key]
    for key in predictions:
        np.testing.assert_array_equal(predictions[key], arrays[key])
    (result,) = json.loads((tmp_path / "causes.json").read_text())["results"]
    assert result["counts"]["fits"] == 240
    assert set(result["claims"]) == {
        "physics",
        "physics_direction",
        "data",
        "data_direction",
        "other_record",
    }


def test_wrong_equations_run_judges_both_claims(tmp_path) -> None:
    """The run with wrong equations has one column per level."""
    sizes = "--states 60 --draws 4 --pairs 2000 --library 1000".split()
    wrong = ("--wrong", "0", "0.05", "--noise", "0.02", "--lead", "45")
    wrong += ("--sign-sets", "2", "--terms", "1", "--quieter", "0.7")
    done = run_tool(
        *sizes, *wrong, "--systems", "rossler", "--out", str(tmp_path)
    )
    assert done.returncode == 0, done.stderr
    names = np.load(tmp_path / "rossler_DEV-0_names.npz")
    assert not [key for key in names if key.startswith("error_")]
    assert names["guess_equations"].shape == (60, 4)
    report = json.loads((tmp_path / "causes.json").read_text())
    assert report["wrong"] == [0.0, 0.05]
    assert (report["noise"], report["horizon"]) == (0.02, 45)
    (result,) = report["results"]
    assert set(result["claims"]) == {
        "wrong_equations",
        "false_alarm",
        "two_step_names",
        "two_step_error",
        "never_worse",
    }
    # The two sign sets are different models.
    assert np.any(names["miss"][:, 1] != names["miss"][:, 2])
    assert set(result["baselines"]) == {"size", "blame"}


def test_resume_keeps_finished_systems(tmp_path) -> None:
    """A continued run gives the scores of the first run, bit for bit.

    The first system lacks its score file, as in runs of an earlier version,
    so its scores come from the stored arrays. No array is written again.
    """
    options = "--states 60 --draws 4 --pairs 2000 --library 1000".split()
    options += "--wrong 0 0.05 --systems rossler".split()
    options += ["--out", str(tmp_path)]
    assert run_tool(*options).returncode == 0
    report, stem = tmp_path / "causes.json", tmp_path / "rossler_DEV-0"
    (first,) = json.loads(report.read_text())["results"]
    written = stem.with_suffix(".npz").stat().st_mtime_ns
    stem.with_suffix(".json").unlink()
    for _ in range(2):
        report.unlink()
        done = run_tool(*options, "--resume")
        assert done.returncode == 0, done.stderr
        (again,) = json.loads(report.read_text())["results"]
        for key in ("claims", "baselines"):
            assert again[key] == first[key]
    assert stem.with_suffix(".npz").stat().st_mtime_ns == written
    stem.with_suffix(".json").unlink()
    done = run_tool(*options, "--resume", "--terms", "1")
    assert done.returncode != 0 and "another design" in done.stderr


def test_window_run_writes_choices_first(tmp_path) -> None:
    """The run chooses one of the lengths before it measures an error."""
    sizes = "--states 60 --draws 4 --pairs 2000 --library 1000".split()
    design = "--wrong 0 0.05 --windows 1 2 --systems rossler".split()
    done = run_tool(*sizes, *design, "--out", str(tmp_path))
    assert done.returncode == 0, done.stderr
    choices = np.load(tmp_path / "rossler_DEV-0_names.npz")
    assert "error" not in choices
    assert choices["moment"].shape == (60, 2)
    assert set(np.unique(choices["moment"])) <= {0, 1}
    (result,) = json.loads((tmp_path / "causes.json").read_text())["results"]
    assert set(result["claims"]) == {"moment_length", "past_length"}


def test_kept_system_and_held_out_seed_are_refused(tmp_path) -> None:
    """The tool shows no system and no seed that a later test needs."""
    done = run_tool("--systems", "thomas", "--out", str(tmp_path / "a"))
    assert done.returncode != 0 and "must stay unseen" in done.stderr
    done = run_tool("--seeds", "DEV-10", "--out", str(tmp_path / "b"))
    assert done.returncode == 2
