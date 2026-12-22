"""Test ``rq5/variation.py`` and ``rq5/persistence.py`` of the robustness sweep.

The robustness sweep repeats four tests of RQ5 at changed settings, and the
persistence reading pairs each variation with the base condition of the
same seed. See test T5f in docs/agent/notes/rq5/plan-t5cf.md, section 5.
The references are independent of the code under test. The test computes
the Q ratio and the paired difference from the stored arrays by plain sums
and differences. The overrides mapping and the pairing rules are written
out by hand from the variation table and the persistence rule of
docs/agent/notes/rq5/plan-master.md. Tolerance: equality to round-off
(1e-12) for sums of at most 1000 terms (n * eps64 * 1e2 is far below it).
Readings are labels, so they are compared exactly.
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pytest

from lpcstudy.rq5 import persistence, shift, store, sweep, t5a, variation
from lpcstudy.rq5.spec import CellSpec, RQ5Spec

SYSTEM = "lorenz63"
SEED = "DEV-2"


def _cell(root: Path, label: str, errors_a: np.ndarray, errors_b: np.ndarray) -> None:
    """Store the rule-A5 errors (a) and the NGRC errors (b) of one cell."""
    directory = store.cell_directory(root, SEED, SYSTEM, label)
    directory.mkdir(parents=True)
    np.savez(directory / "deployable.npz", errors_a5=errors_a)
    np.savez(directory / "ngrc_errors.npz", errors_ngrc=errors_b)


def _write_overrides(directory: Path, overrides: dict) -> None:
    """Write ``overrides.json`` into the directory."""
    directory.mkdir(parents=True, exist_ok=True)
    (directory / "overrides.json").write_text(json.dumps(overrides))


def test_overrides_map_to_condition(tmp_path: Path) -> None:
    """Each override key sets its field, 2 LT is 60 steps, no file is None."""
    assert variation.read_condition(tmp_path) is None
    _write_overrides(tmp_path, {})
    assert variation.read_condition(tmp_path) == variation.Condition()
    _write_overrides(
        tmp_path,
        {"noise": 0.05, "library_size": 3162, "horizons_lt": 2.0,
         "train_fraction": 0.3, "recalibration": 200, "cross_system": "loso",
         "systems": "rossler_hyper"},
    )
    assert variation.read_condition(tmp_path) == variation.Condition(
        0.05, 3162, 60, 0.3, 200, "loso", ("rossler_hyper",)
    )
    assert variation.Condition(noise=0.05).theta == 0.3
    assert variation.Condition(noise=0.02).theta == 0.2
    _write_overrides(tmp_path, {"nosie": 0.05})
    with pytest.raises(ValueError, match="unknown overrides"):
        variation.read_condition(tmp_path)


def test_store_root_needs_sweep_directory(tmp_path: Path) -> None:
    """The root is the parent of ``t5f``; a path without it raises."""
    assert variation.store_root(tmp_path / "t5f" / "t5a" / "DEV-10" / "x") == tmp_path
    with pytest.raises(ValueError, match="t5f"):
        variation.store_root(tmp_path / "t5a")


def test_t5a_variation_matches_direct_ratio_and_pairs(tmp_path: Path) -> None:
    """Q is a ratio of summed squared errors, and equal cells differ by 0.

    Reference: Q = sum(a^2) / sum(b^2) over the first 1000 states at step h,
    averaged over the draw axis first (a mean over E = 2 draws, then a sum).
    The base and the 2 LT row read the same stored errors at steps 30 and 60,
    so the base and a horizon row differ; a library row over an identical
    cell reproduces the base stars exactly (same stream, same resamples).
    """
    rng = np.random.default_rng(7)
    errors_a = rng.normal(size=(1200, 2, 120))
    errors_b = rng.normal(size=(1200, 2, 120)) * 0.8
    for label in ("rho0.01_n10000", "rho0.01_n3162"):
        _cell(tmp_path, label, errors_a, errors_b)
    spec = RQ5Spec("t5a", ("analyze",), (SYSTEM,))
    out = tmp_path / "t5f" / "t5a" / SEED
    _write_overrides(out / "base", {})
    base = persistence.run_row("t5a", SEED, None, tmp_path, spec)[1]
    expected = (
        np.mean(errors_a[:1000, :, 29] ** 2, axis=1).sum()
        / np.mean(errors_b[:1000, :, 29] ** 2, axis=1).sum()
    )
    assert base["primaries"][SYSTEM]["estimate"] == pytest.approx(expected, rel=1e-12)
    row = sweep.Variation("library", 3162, sweep.BASE_SIZE, ("t5a",))
    var_dir, summary = persistence.run_row("t5a", SEED, row, tmp_path, spec)
    stars_base = variation.read_stars(out / "base")
    stars_var = variation.read_stars(var_dir)
    assert np.array_equal(stars_base[SYSTEM], stars_var[SYSTEM])
    reading = persistence.read_pair(out / "base", var_dir, SYSTEM, SYSTEM)
    assert reading.difference == pytest.approx(0.0, abs=1e-12)
    assert (reading.lower, reading.upper) == (0.0, 0.0)
    horizon = sweep.Variation("horizon", 2.0, 1.0, ("t5a", "t5c"))
    _, summary = persistence.run_row("t5a", SEED, horizon, tmp_path, spec)
    expected_two = (
        np.mean(errors_a[:1000, :, 59] ** 2, axis=1).sum()
        / np.mean(errors_b[:1000, :, 59] ** 2, axis=1).sum()
    )
    assert summary["primaries"][SYSTEM]["estimate"] == pytest.approx(expected_two, rel=1e-12)


def test_t5a_missing_ngrc_is_guarded(tmp_path: Path) -> None:
    """A cell without NGRC errors has a named guard and reads "undetermined".

    NGRC is next-generation reservoir computing. Reference: the guard text and
    the rule of the persistence reading that any guard gives "undetermined".
    No tolerance (labels).
    """
    for label in ("rho0.01_n10000", "rho0.02_n10000"):
        directory = store.cell_directory(tmp_path, SEED, SYSTEM, label)
        directory.mkdir(parents=True)
        np.savez(directory / "deployable.npz", errors_a5=np.ones((1000, 1, 30)))
    spec = RQ5Spec("t5a", ("analyze",), (SYSTEM,))
    row = sweep.Variation("noise", 0.02, 0.01, ("t5a",))
    var_dir, summary = persistence.run_row("t5a", SEED, row, tmp_path, spec)
    assert summary["primaries"][SYSTEM]["guard"] == "NGRC errors not fitted for this cell"
    base_dir = var_dir.parent / "base"
    persistence.run_row("t5a", SEED, None, tmp_path, spec)
    assert persistence.read_pair(base_dir, var_dir, SYSTEM, SYSTEM).label == "undetermined"


@pytest.mark.parametrize("test", ["t5b", "t5e"])
def test_no_enhancement_row_is_guarded(tmp_path: Path, test: str) -> None:
    """At library size 1e5, the CP enhancement is n/a: each primary is guarded.

    Reference: ``sweep.ENHANCED_SIZE[100000] is None`` (the variation table).
    The test reads no stored cell, so an empty store is sufficient.
    """
    row = sweep.Variation("library", 100_000, sweep.BASE_SIZE, ("t5b", "t5e"))
    _, summary = persistence.run_row(test, SEED, row, tmp_path)
    guards = {v["guard"] for v in summary["primaries"].values()}
    assert guards == {"no CP enhancement (n/a)"}


def test_pairing_rules() -> None:
    """Check the pairing of keys with the base key and the plan name.

    The pairs follow the persistence rule. The higher-dimensional system
    ("hyper") reads all core bases.
    """
    base_t5c = [f"{s}|{t}" for s in ("a", "b") for t in ("lib", "noise")]
    assert persistence._pairs("a|lib", base_t5c) == [("a|lib", "a|lib")]
    assert persistence._pairs("a|C1", base_t5c) == [("a|C1", "a|lib")]
    assert persistence._pairs("b|C2|R0", base_t5c) == [("b|C2|R0", "b|noise")]
    assert persistence._pairs("h|noise", base_t5c) == [
        ("h|noise", "a|noise"), ("h|noise", "b|noise")
    ]
    base_t5a = ["a", "b"]
    assert persistence._pairs("rossler_hyper", base_t5a) == [
        ("rossler_hyper", "a"), ("rossler_hyper", "b")
    ]
    base_avg = ["a", "average"]
    assert persistence._pairs("average|R0", base_avg) == [("average|R0", "average")]
    assert persistence._pairs("a|R0", base_avg) == [("a|R0", "a")]


def test_transfer_data_rows_and_masks() -> None:
    """Check the order: source non-test rows, early target rows, then tests.

    Reference: counts and orders written out by hand for 6 + 6 states with
    test states 3..5 and time order = index.
    """
    def part(offset: float) -> shift.ShiftData:
        """Return shift data of 6 states with values offset by ``offset``."""
        n = 6
        values = np.arange(n, dtype=float) + offset
        fields = {f: values.copy() for f in shift.ShiftTargets.__dataclass_fields__}
        return shift.ShiftData(
            targets=shift.ShiftTargets(**fields), se=values.copy(), se_half=None,
            is_test=np.arange(n) >= 3, order=np.arange(n),
            inputs={"lpc": values[:, None, None]}, seed_id=SEED,
        )

    source, target = part(100.0), part(200.0)
    joined = shift.transfer_data([source], target, recalibration=2)
    assert joined.se.tolist() == [100.0, 101.0, 102.0, 200.0, 201.0, 203.0, 204.0, 205.0]
    assert joined.is_test.tolist() == [False] * 5 + [True] * 3
    assert joined.order.tolist()[:3] == [0, 1, 2]
    assert joined.order.tolist()[3:5] == [6, 7]
    none = shift.transfer_data([source], target, recalibration=0)
    assert none.se.tolist()[3:] == [203.0, 204.0, 205.0]


def test_train_mask_keeps_earliest_fraction() -> None:
    """A fraction 0.5 of 4 non-test states keeps the 2 earliest in time."""
    n = 6
    fields = {f: np.zeros(n) for f in shift.ShiftTargets.__dataclass_fields__}
    data = shift.ShiftData(
        shift.ShiftTargets(**fields), np.zeros(n), None,
        np.array([False, False, True, False, True, False]),
        np.array([5, 1, 0, 3, 2, 4]), {}, SEED, 0.5,
    )
    assert np.nonzero(shift.train_mask(data))[0].tolist() == [1, 3]


def test_binding_counts() -> None:
    """A budget below the cost of every useful action binds; above it does not.

    Reference: 4 origins with CP gain 1 each and PLP gain 0. CP costs 1, so
    the actions need 4 units. Budget 3 binds, and budget 5 does not.
    """
    from lpcstudy.rq5.policy import _ordered_steps, binding_counts

    cp, plp = np.ones(4), np.zeros(4)
    need = float(_ordered_steps(cp, plp, (1.0, 10.0))[1].sum())
    assert need == 4.0
    rows = {"s": {"cost_weighted": {
        "0.1": {"seeds": 1, "binding_seeds": int(need > 3.0)},
        "0.5": {"seeds": 1, "binding_seeds": int(need > 5.0)},
    }}}
    assert binding_counts(rows) == {"budget_seeds": 2, "binding": 1}


def test_cell_label_matches_variation_cells() -> None:
    """The shift-test pair tables name cells that the manifest lists.

    The pair tables are ``CHANGED_PAIRS``.
    """
    listed = {cell for pair in sweep.CHANGED_PAIRS for cell in pair}
    used = {
        (c.noise, c.size)
        for pair in (*variation.NOISE_PAIRS.values(), *variation.LIBRARY_PAIRS.values(),
                     *variation.TRANSFER_PAIRS.values())
        for c in pair
    }
    assert used <= listed
    assert CellSpec("x", 0.01, 3162).label == "rho0.01_n3162"


def test_train_system_unequal_origins_without_oof() -> None:
    """Training on seeds with different origin counts works and skips the folds.

    Reference: the prediction shape ``(N, 2)`` (CP and PLP gain) and an empty
    ``oof``; a CP gain that is exactly 1 for a positive first feature and 0
    otherwise (a manufactured step) is recovered in sign by the fitted model
    (tolerance: sign only; trees reproduce a noise-free step exactly).
    """
    from lpcstudy.rq5 import policy

    rng = np.random.default_rng(3)

    def origins(count: int) -> policy.SeedOrigins:
        """Return ``count`` origins with a manufactured step as CP gain."""
        x = rng.normal(size=(count, 3))
        features = {"lpc": x, **{f"history_{k}": x for k in t5b_lengths}}
        gain = (x[:, 0] > 0).astype(float)
        return policy.SeedOrigins(
            features, np.ones(count), 1.0 - gain, np.ones(count), 1, (1.0, 10.0)
        )

    t5b_lengths = ("taps", "base", "full")
    parts = [origins(120), origins(80), origins(40)]
    result = policy.train_system(parts, ["a", "b", "c"], 1, with_oof=False)
    assert result["oof"] == {}
    test = origins(60)
    gains = policy.predict_gains(result["models"]["lpc"], test.features["lpc"])
    assert gains.shape == (60, 2)
    step = test.features["lpc"][:, 0] > 0
    assert np.mean((gains[:, 0] > 0.5) == step) > 0.95
