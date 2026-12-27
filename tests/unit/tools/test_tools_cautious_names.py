"""Test ``tools/cautious_names.py`` on a made-up run."""

from __future__ import annotations

import json

import numpy as np
import pytest

import tools.cautious_names as cautious
from lpc.randomness import make_rng
from lpcstudy.causes.equations import EQUATION_REPAIRS


def write_run(folder, windows=None) -> None:
    """Write a run with a small, a repeated and a large excess."""
    rng = make_rng(44, "cautious-names-test")
    arrays = {"miss": rng.normal(size=(200, 4))}
    for label in ("error", "guess", "noise"):
        for repair in EQUATION_REPAIRS:
            arrays[f"{label}_{repair}"] = np.exp(rng.normal(size=(200, 4)))
    arrays["excess"] = np.tile([0.0, 0.2, 0.2, 3.0], (200, 1))
    for values in arrays.values():
        values[:, 2] = values[:, 1]
    np.savez(folder / "chua_DEV-0.npz", **arrays)
    groups = ["right", "term 0.01", "term 0.01", "term 0.01"]
    result = {"system": "chua", "seed_id": "DEV-0", "groups": groups}
    report = {"windows": windows, "wrong": [0.0, 0.01], "results": [result]}
    (folder / "causes.json").write_text(json.dumps(report))


def test_reads_a_run_and_changes_nothing(tmp_path, capsys, monkeypatch) -> None:
    """One case is left to compare, and the files of the run stay the same."""
    run = tmp_path / "run"
    run.mkdir()
    write_run(run)
    # The tool sets this variable. The fixture restores it afterwards.
    monkeypatch.setenv("JAX_PLATFORMS", "cpu")
    monkeypatch.syspath_prepend(str(cautious.ROOT / "tools"))
    before = sorted((p.name, p.read_bytes()) for p in run.iterdir())
    out = tmp_path / "cautious.json"
    assert cautious.main([str(run), "--out", str(out)]) == 0
    shown = capsys.readouterr().out
    assert "3 distinct cases, 1 without excess, 1 small, 1 large" in shown
    found = json.loads(out.read_text())
    assert [case["case"] for case in found["cases"]] == [1]
    assert found["helps"]["cases"] == 1
    assert sorted((p.name, p.read_bytes()) for p in run.iterdir()) == before


def test_refuses_a_run_of_window_lengths(tmp_path, monkeypatch) -> None:
    """Such a run has no names to compare."""
    monkeypatch.setenv("JAX_PLATFORMS", "cpu")
    write_run(tmp_path, windows=[1, 2])
    with pytest.raises(SystemExit):
        cautious.main([str(tmp_path)])
