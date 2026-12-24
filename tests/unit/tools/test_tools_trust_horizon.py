"""Test ``tools/trust_horizon.py``: the criteria and the seed check.

The reference is a hand-made set of 24 cells whose outcome follows from the
criteria text in ``docs/agent/notes/2026-12-24-trust-horizon.md``.
"""

from __future__ import annotations

import pytest

from tools import trust_horizon as tool


def full_set() -> list[dict]:
    """Return 24 cells that pass each criterion."""
    cells = []
    for case, members in tool.CASES.items():
        for system in members:
            for seed_id in tool.SEEDS:
                for size in tool.LIBRARIES:
                    cell = {
                        "system": system,
                        "seed_id": seed_id,
                        "case": case,
                        "library": size,
                        "verdict": "cannot tell",
                    }
                    if case == "parameters":
                        cell["verdict"] = "parameters corrected"
                        cell["predicted"] = {
                            "trust": 4.0,
                            "equation": 6.0,
                            "start": 4.5,
                            "both": [3.5, 4.2, 4.6],
                        }
                        cell["measured"] = {
                            "equation": 6.0,
                            "start": 4.5,
                            "both": 4.2,
                        }
                    cells.append(cell)
    return cells


def outcome(cells: list[dict]) -> str:
    """Return the names of the criteria that fail."""
    results = tool.check_criteria(cells)
    return " ".join(k for k, v in results.items() if not v["passed"])


def test_a_good_set_passes() -> None:
    """The set has 18 parameter cells and 6 cells with the extra term."""
    cells = full_set()
    assert len(cells) == 24
    assert outcome(cells) == ""


@pytest.mark.parametrize(
    ("count", "key", "value", "failed"),
    [
        (3, "equation", 3.9, ""),
        (4, "equation", 3.9, "E1"),
        (18, "equation", 6.8, ""),
        (18, "equation", 6.9, "E2"),
        (1, "start", 5.1, "E3"),
        (2, "both", 3.1, ""),
        (3, "both", 3.1, "E4"),
        (3, "both", 5.0, "E4"),
    ],
)
def test_limits(count, key, value, failed) -> None:
    """A criterion fails just beyond its limit, and only that one."""
    cells = full_set()
    for cell in cells[:count]:
        cell["measured"][key] = value
    assert outcome(cells) == failed


def test_wrong_verdicts_fail() -> None:
    """One wrong verdict in either case fails E5."""
    cells = full_set()
    cells[-1]["verdict"] = "parameters corrected"
    assert outcome(cells) == "E5"
    cells = full_set()
    cells[1]["verdict"] = "cannot tell"
    del cells[1]["predicted"]
    assert outcome(cells) == "E5"


def test_report_and_seeds_are_strict(tmp_path) -> None:
    """A missing cell fails, and only development seeds run."""
    assert tool.write_report(tmp_path) == 1
    for seed in ("CONF-1", "7", "DEV-10"):
        out = tmp_path / "run"
        assert tool.main(["--out", str(out), "--seeds", seed]) == 2
        assert not out.exists()
