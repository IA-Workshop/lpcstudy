"""Test ``tools/naming_worth.py``: the rule of a file, and one full read."""

from __future__ import annotations

import json

import numpy as np
import pytest

import tools.naming_worth as worth
from lpc.randomness import make_rng
from lpcstudy.causes.equations import EQUATION_REPAIRS


def write_run(folder, new_rule: bool, windows=None) -> None:
    """Write a made-up run whose third case repeats the second."""
    rng = make_rng(43, "naming-worth-test")
    arrays = {"miss": rng.normal(size=(200, 3))}
    labels = ("error", "guess", "nearest") if new_rule else ("error", "guess")
    for label in labels:
        for repair in EQUATION_REPAIRS:
            arrays[f"{label}_{repair}"] = np.exp(rng.normal(size=(200, 3)))
    arrays["excess"] = np.tile([0.0, 1.5, 1.5], (200, 1))
    for values in arrays.values():
        values[:, 2] = values[:, 1]
    np.savez(folder / "chua_DEV-0.npz", **arrays)
    result = {
        "system": "chua",
        "seed_id": "DEV-0",
        "groups": ["right", "parameters 0.05", "parameters 0.05"],
    }
    report = {"windows": windows, "wrong": [0.0, 0.05], "results": [result]}
    (folder / "causes.json").write_text(json.dumps(report))


def test_pick_label_knows_the_rule_of_a_file() -> None:
    """Only runs of the new rule store the predictions of stage 3 apart."""
    old, new = {"guess_window": 0}, {"guess_window": 0, "nearest_window": 0}
    assert worth.pick_label(old, False) == ("stage3", "guess")
    assert worth.pick_label(old, True) == ("stage3", "guess")
    assert worth.pick_label(new, False) == ("new", "guess")
    assert worth.pick_label(new, True) == ("stage3", "nearest")


@pytest.mark.parametrize("new_rule", [True, False])
def test_reads_a_run_and_changes_nothing(
    tmp_path, capsys, monkeypatch, new_rule
) -> None:
    """The repeat is left out, and the files of the run stay as they are."""
    run = tmp_path / "run"
    run.mkdir()
    write_run(run, new_rule)
    # The tool sets this variable. The fixture restores it afterwards.
    monkeypatch.setenv("JAX_PLATFORMS", "cpu")
    monkeypatch.syspath_prepend(str(worth.ROOT / "tools"))
    before = sorted((p.name, p.read_bytes()) for p in run.iterdir())
    out = tmp_path / "worth.json"
    assert worth.main([str(run), "--out", str(out)]) == 0
    shown = capsys.readouterr().out
    assert "chua DEV-0: 1 repeats left out" in shown
    assert shown.count("measured") - 1 == 2
    found = json.loads(out.read_text())
    assert found["rule"] == ("new" if new_rule else "stage3")
    assert set(found["runs"]) == {"chua DEV-0"}
    assert sorted((p.name, p.read_bytes()) for p in run.iterdir()) == before
    assert worth.main([str(run), "--fit"]) == 0
    assert "slope" in capsys.readouterr().out


def test_refuses_a_run_of_window_lengths(tmp_path, monkeypatch) -> None:
    """Such a run has no names to compare."""
    monkeypatch.setenv("JAX_PLATFORMS", "cpu")
    write_run(tmp_path, True, windows=[1, 2])
    with pytest.raises(SystemExit):
        worth.main([str(tmp_path)])
