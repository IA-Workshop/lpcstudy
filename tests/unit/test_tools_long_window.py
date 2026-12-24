"""Test ``tools/long_window.py``: the criteria and the seed check.

The reference is a hand-made set of cells whose outcome follows from the
criteria text in ``docs/agent/notes/2026-12-24-long-window-method.md``.
"""

from __future__ import annotations

import copy

import pytest

from lpcstudy import screening
from tools import long_window


def passing_cell() -> dict:
    """Return a cell that meets each criterion exactly at its limit."""

    def record(verdict: str, **valid_times: float) -> dict:
        """Return one case with the given valid times."""
        arms = {k: {"valid_time": v} for k, v in valid_times.items()}
        return {"verdict": verdict, "arms": arms}

    wrong = record("parameters corrected", study_blend=2.5, long_corrected=3.0)
    wrong["parameter_error"] = {"a": 0.005, "b": -0.001}
    return {
        "system": "chua",
        "seed_id": "DEV-0",
        "cases": {
            "exact": record("adequate", study_physics=3.0, long_fit=3.5),
            "parameters": wrong,
            "extra term": record("cannot tell"),
        },
    }


def test_criteria_accept_their_limits() -> None:
    """A gain of 0.5 LT, a loss of 0.5 LT and an error of 0.5% pass."""
    failures = long_window.check_criteria([passing_cell()])
    assert failures == {"C1": [], "C2": [], "C3": []}


@pytest.mark.parametrize(
    ("case", "keys", "value", "criterion"),
    [
        ("exact", ("arms", "study_physics", "valid_time"), 3.01, "C1"),
        ("exact", ("verdict",), "cannot tell", "C2"),
        ("extra term", ("verdict",), "parameters corrected", "C2"),
        ("parameters", ("parameter_error", "b"), -0.0051, "C3"),
        ("parameters", ("arms", "study_blend", "valid_time"), 2.51, "C3"),
        ("parameters", ("arms", "long_corrected", "valid_time"), 2.99, "C3"),
        ("parameters", ("arms", "long_corrected", "valid_time"), None, "C3"),
    ],
)
def test_criteria_report_a_failure(case, keys, value, criterion) -> None:
    """One value beyond its limit fails its own criterion."""
    cell = copy.deepcopy(passing_cell())
    place = cell["cases"][case]
    for key in keys[:-1]:
        place = place[key]
    if value is None:
        del cell["cases"][case]["arms"]["long_corrected"]
    else:
        place[keys[-1]] = value
    failures = long_window.check_criteria([cell])
    assert failures[criterion]


def test_a_missing_cell_fails_the_report(tmp_path) -> None:
    """A folder without all nine cells cannot pass."""
    assert long_window.write_report(tmp_path) == 1
    assert "missing cells" in (tmp_path / "long_window.md").read_text()


def test_only_development_seeds_run(tmp_path) -> None:
    """A confirmatory ID, a raw number and a held-out seed are refused."""
    for seed in ("CONF-1", "7", "DEV-10"):
        out = str(tmp_path / "run")
        assert long_window.main(["--out", out, "--seeds", seed]) == 2
    assert not (tmp_path / "run").exists()


def test_cpu_flag_is_the_checked_one() -> None:
    """The tool sets the flag that ``screening.check_device`` needs."""
    assert long_window.CPU_FLAG == screening.CPU_FLAG
