"""Test ``tools/summarize_causes.py``: repeats are found and left out."""

from __future__ import annotations

import json

import numpy as np

import tools.summarize_causes as summary
from lpc.randomness import make_rng
from lpcstudy.causes.equations import EQUATION_REPAIRS


def test_find_repeats_marks_later_copies_only() -> None:
    """Columns 2 and 3 copy column 0. A column of NaN equals another one."""
    first, second = np.arange(4.0), np.ones(4)
    none = np.full(4, np.nan)
    table = np.column_stack([first, second, first, first, none, none])
    got = summary.find_repeats(table)
    assert got.tolist() == [False, False, True, True, False, True]


def test_summary_leaves_out_the_repeat(tmp_path, capsys, monkeypatch) -> None:
    """The third case copies the second, and no file changes."""
    rng = make_rng(43, "summary-test")
    arrays = {"miss": rng.normal(size=(200, 3))}
    for label in ("error", "guess", "tested", "plain", "noise"):
        for repair in EQUATION_REPAIRS:
            arrays[f"{label}_{repair}"] = np.exp(rng.normal(size=(200, 3)))
    arrays["error_base"] = np.exp(rng.normal(size=(200, 3)))
    arrays["excess"] = np.tile([0.0, 1.5, 1.5], (200, 1))
    for values in arrays.values():
        values[:, 2] = values[:, 1]
    np.savez(tmp_path / "chua_DEV-0.npz", **arrays)
    cell = {"verdict": "pass", "estimate": 0.0, "interval": [0.0, 0.0]}
    result = {
        "system": "chua",
        "seed_id": "DEV-0",
        "groups": ["right", "wrong", "wrong"],
        "claims": dict.fromkeys(summary.CLAIMS, cell),
    }
    report = {"windows": None, "wrong": [0.0, 0.05], "results": [result]}
    (tmp_path / "causes.json").write_text(json.dumps(report))
    # The tool sets this variable. The fixture restores it afterwards.
    monkeypatch.setenv("JAX_PLATFORMS", "cpu")
    before = sorted((p.name, p.read_bytes()) for p in tmp_path.iterdir())
    assert summary.main([str(tmp_path)]) == 0
    shown = capsys.readouterr().out
    assert "1 repeats of 3 cases" in shown
    assert shown.count("  repeat\n") == 1
    after = sorted((p.name, p.read_bytes()) for p in tmp_path.iterdir())
    assert after == before
