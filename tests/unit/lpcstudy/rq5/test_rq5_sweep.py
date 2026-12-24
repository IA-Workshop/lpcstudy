"""Test ``lpcstudy/rq5/sweep.py``, the robustness sweep of RQ5.

The sweep repeats four tests of RQ5 at changed settings. See test T5f in
docs/agent/notes/rq5/plan-t5cf.md, section 5. Reference: the variation
table and the persistence table of docs/agent/notes/rq5/plan-master.md,
written out by hand below, and the condition grid of plan-t5cf.md (9
oracle conditions for each system). Tolerance: none. Each check is an
equality or an exception.
"""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from lpcstudy.rq5 import sweep
from lpcstudy.rq5.guard import RQ5Refusal
from lpcstudy.rq5.spec import RQ5Spec
from lpcstudy.rq5.sweep import Primary, Variation, persistence_reading

# Tests that each variation axis applies to, from the variation table.
EXPECTED_MATRIX = {
    "noise": {"t5a", "t5b", "t5c", "t5e"},
    "library": {"t5a", "t5b", "t5c", "t5e"},
    "horizon": {"t5a", "t5c"},
    "labeled": {"t5b", "t5c", "t5e"},
    "changed": {"t5b", "t5c", "t5e"},
    "cross_system": {"t5b", "t5c"},
    "higher_dim": {"t5a", "t5c"},
}
# Values of each variation axis, from the variation table. Noise is a
# fraction of sigma_x, library sizes are in points, horizons are in Lyapunov
# times, and labeled values are fractions.
EXPECTED_VALUES = {
    "noise": {0.005, 0.02, 0.05},
    "library": {1000, 3162, 31623, 100000},
    "horizon": {2.0, 4.0},
    "labeled": {0.3, 0.1},
    "changed": {200},
    "cross_system": {"loso", "to_hyper"},
    "higher_dim": {"rossler_hyper", "rossler_hyper_D10"},
}


def test_matrix_exact() -> None:
    """Each axis has exactly the tests and values of the variation table."""
    for axis, tests in EXPECTED_MATRIX.items():
        rows = [v for v in sweep.VARIATIONS if v.axis == axis]
        assert {v.value for v in rows} == EXPECTED_VALUES[axis]
        assert all(set(v.tests) == tests for v in rows)
    assert len({v.name for v in sweep.VARIATIONS}) == len(sweep.VARIATIONS)
    cross = [v for v in sweep.VARIATIONS if v.axis == "cross_system"]
    assert not any(sweep.applicable(v, "t5e") for v in cross)


def test_enhanced_library() -> None:
    """T5b and T5e use the library x10, capped at 1e5.

    At 1e5 the enhancement is n/a. The other tests do not change.
    """
    assert sweep.library_for_test("t5b", 1000) == 10000
    assert sweep.library_for_test("t5e", 31623) == 100000
    assert sweep.library_for_test("t5b", 100000) is None
    assert sweep.library_for_test("t5c", 100000) == 100000


def _primary(lower: float, upper: float, estimate: float, guard: str = "") -> Primary:
    """Return a primary contrast with null 1 and the given interval."""
    return Primary(estimate, lower, upper, 1.0, guard)


@pytest.mark.parametrize(
    ("base", "variation", "label"),
    [
        (_primary(1.1, 1.5, 1.3), _primary(1.05, 1.4, 1.2), "persists"),
        (_primary(1.1, 1.5, 1.3), _primary(0.9, 1.4, 1.1), "attenuated"),
        (_primary(1.1, 1.5, 1.3), _primary(0.5, 0.9, 0.7), "reversed"),
        (_primary(1.1, 1.5, 1.3), _primary(0.6, 1.05, 0.9), "attenuated (sign change)"),
        (_primary(0.9, 1.2, 1.0), _primary(1.1, 1.5, 1.3), "appears"),
        (_primary(0.9, 1.2, 1.0), _primary(0.8, 1.2, 1.0), "none in either"),
        (_primary(1.1, 1.5, 1.3, "B1"), _primary(1.1, 1.5, 1.3), "undetermined"),
        (_primary(0.9, 1.2, 1.0), _primary(1.1, 1.5, 1.3, "n<50"), "undetermined"),
    ],
)
def test_every_reading_row(base: Primary, variation: Primary, label: str) -> None:
    """Check each row of the persistence table, with the paired difference."""
    reading = persistence_reading(base, variation, (-0.1, -0.3, 0.1))
    assert reading.label == label
    assert (reading.difference, reading.lower, reading.upper) == (-0.1, -0.3, 0.1)
    assert sweep.count_readings([reading, reading]) == {label: 2}


def test_subsets_nested_and_ordered() -> None:
    """Labeled subsets are prefixes in time order, and R states are equal."""
    full = sweep.labeled_subset(3000, 1.0)
    mid = sweep.labeled_subset(3000, 0.3)
    small = sweep.labeled_subset(3000, 0.1)
    assert (len(full), len(mid), len(small)) == (3000, 900, 300)
    assert list(small) == list(full)[:300]
    assert list(mid) == list(full)[:900]
    calibration = [30, 10, 20, 40]
    first = sweep.recalibration_states(calibration, 2)
    assert first == (10, 20) == sweep.recalibration_states(calibration, 2)
    assert sweep.recalibration_states(calibration, 0) == ()
    with pytest.raises(ValueError):
        sweep.labeled_subset(10, 0.0)
    with pytest.raises(ValueError):
        sweep.recalibration_states(calibration, -1)


def test_manifest_cells_and_guard() -> None:
    """The manifest holds the shift-test grid of each system, no duplicate."""
    manifest = sweep.build_manifest("DEV-3")
    grid = {
        (0.01, 1000), (0.01, 3162), (0.01, 10000), (0.01, 31623),
        (0.01, 100000), (0.02, 10000), (0.02, 100000), (0.005, 10000),
        (0.05, 10000),
    }
    for system in ("lorenz63", "rossler", "chua", "rossler_hyper"):
        have = {(c.noise, c.size) for c in manifest.cells if c.system == system}
        assert grid <= have
    assert manifest == sweep.build_manifest("DEV-3")
    for refused in ("DEV-5", "DEV-9", "CONF-1"):
        with pytest.raises(RQ5Refusal):
            sweep.build_manifest(refused)


def test_adapter(tmp_path: Path) -> None:
    """The adapter writes overrides, narrows systems and returns the primary."""
    seen: dict[str, object] = {}

    def fake_run(
        spec: RQ5Spec, seed_id: str, stage: str, out: Path
    ) -> dict[str, object]:
        """Record the systems of the spec in place of a real run."""
        seen["systems"] = spec.systems
        return {
            "primary": {
                "estimate": 1.2, "lower": 1.1, "upper": 1.3, "null": 1.0,
                "guard": None,
            }
        }

    spec = RQ5Spec("t5c", ("t5c",), ("lorenz63", "rossler", "chua", "rossler_hyper"))
    variation = Variation("higher_dim", "rossler_hyper", "none", ("t5a", "t5c"))
    primary = sweep.adapt_run(fake_run)(spec, variation, "DEV-3", "t5c", tmp_path)
    assert primary == Primary(1.2, 1.1, 1.3, 1.0, "")
    assert seen["systems"] == ("rossler_hyper",)
    stored = json.loads((tmp_path / variation.name / "overrides.json").read_text())
    assert stored == {"systems": "rossler_hyper"}
    wrong = Variation("horizon", 2.0, 1.0, ("t5a", "t5c"))
    other = RQ5Spec("t5b", ("x",), ())
    with pytest.raises(ValueError, match="does not apply"):
        sweep.adapt_run(fake_run)(other, wrong, "DEV-3", "x", tmp_path)


def test_adapter_refuses_when_no_system_applies(tmp_path: Path) -> None:
    """A variation with only excluded systems raises, with no substitute."""
    spec = RQ5Spec("t5a", ("t5a",), ("lorenz63",))
    variation = Variation("higher_dim", "rossler_hyper", "none", ("t5a", "t5c"))
    with pytest.raises(ValueError, match="no system"):
        sweep.adapt_run(lambda *a: {})(spec, variation, "DEV-3", "t5a", tmp_path)
