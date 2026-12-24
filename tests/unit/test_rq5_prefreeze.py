"""Test the corrections made to the RQ5 code before the freeze.

The corrections cover the Holm levels, the T5c pairs and their pairing,
and the refits. The held-out tool and its tests are in tag
``rq5-freeze-2``. H5a ("LPC-guided CP-PLP beats a partly observed NGRC forecaster") and H5b (failure
diagnosis) form one Holm family. The tests T5a, T5b and T5c are those of
docs/agent/notes/rq5/plan-t5a.md, plan-t5bde.md and plan-t5cf.md. *CP* is
the analog forecaster (context parroting), *PLP* the physics-based
forecaster (latent-state propagation), and NGRC the next-generation
reservoir computer.

References are written out by hand or built independently of the code
under test: ``np.quantile`` for bounds, the pair matrix of plan-t5cf.md
section 5 for the T5c pairs, the construction of synthetic tables for the
refits. Each test states its tolerance.
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pytest

from lpcstudy.rq5 import (
    diagnosis, explain, family, persistence, policy, store, sweep, t5a, t5b_train,
    variation,
)
from lpcstudy.rq5.spec import RQ5Spec


def test_holm_levels_hand_values() -> None:
    """Make sure that the Holm levels equal the hand values.

    The smaller p is read at 0.975 and the larger at 0.95. A tie gives H5a the
    first step.

    Reference: 1 - alpha / (m - rank + 1) with m = 2, alpha = 0.05, by hand.
    """
    assert family.holm_levels(0.03, 1.0) == (0.975, 0.95)
    assert family.holm_levels(0.04, 0.01) == (0.95, 0.975)
    assert family.holm_levels(0.02, 0.02) == (0.975, 0.95)
    with pytest.raises(ValueError):
        family.holm_levels(0.0, 0.5)


def test_q_bootstrap_stores_both_levels() -> None:
    """Make sure that ``by_level`` holds the quantile of ``Q*`` at both levels.

    The levels are 0.95 and 0.975, each with a reading.

    Reference: ``np.quantile`` of the returned resamples. Tolerance: exact
    (the same float64 quantile of the same array).
    """
    rng = np.random.default_rng(5)
    a = [1.0 + rng.random(60) for _ in range(5)]
    b = [1.0 + rng.random(60) for _ in range(5)]
    record, star = t5a.q_bootstrap(a, b, 1, "lorenz63", "DEV-10", n_resamples=200)
    for level in ("0.95", "0.975"):
        entry = record.by_level[level]
        assert entry["upper_bound"] == np.quantile(star, float(level))
        assert entry["reading"].startswith(f"U{100 * float(level):g}")
    assert record.upper_bound == record.by_level["0.95"]["upper_bound"]
    assert record.u975 == record.by_level["0.975"]["upper_bound"]


def test_h5b_reading_stores_both_levels_and_refit_range() -> None:
    """Make sure that the H5b reading stores both levels and the refit range.

    The lower bounds at 0.95 and 0.975 are the 5 % and 2.5 % quantiles. A
    range that holds 0 sets the qualifier.

    Reference: ``np.quantile`` of the averaged resamples. Labels are exact.
    """
    rng = np.random.default_rng(2)
    deltas = {s: 0.08 + 0.03 * rng.standard_normal(400) for s in ("a", "b")}
    hats = {"a": 0.08, "b": 0.08}
    star = np.mean(list(deltas.values()), axis=0)
    out = diagnosis.h5b_reading(deltas, hats, "DEV-10", refit_range=(-0.01, 0.1))
    assert out.by_level["0.95"]["lower_bound"] == pytest.approx(np.quantile(star, 0.05), abs=1e-15)
    assert out.by_level["0.975"]["lower_bound"] == pytest.approx(np.quantile(star, 0.025), abs=1e-15)
    assert out.not_replicated and "not replicated across training seeds" in out.reading
    assert "not replicated" in out.by_level["0.975"]["reading"]
    quiet = diagnosis.h5b_reading(deltas, hats, "DEV-10", refit_range=(0.02, 0.1))
    assert not quiet.not_replicated


def test_t5c_plan_matches_the_t5cf_matrix() -> None:
    """Make sure that each T5c row reads the pairs of the plan matrix.

    Reference: the matrix of plan-t5cf.md section 5, written out by hand.
    Library: 1e3 reads (1e3, 3162), 3162 reads (3162, 1e4), 31623 reads (1e4,
    31623), 1e5 reads (31623, 1e5). Noise: 0.5 % reads (0.5, 1 %), 2 % reads
    (2, 5 %), and the library pair at 2 %. 5 % is not run.
    """
    def pair(*cells):
        """Return the (noise, size) pairs of the cells."""
        return tuple((c.noise, c.size) for c in cells)

    def plan(**kwargs):
        """Return the pairs of the T5c plan for one condition."""
        got = variation._t5c_plan(variation.Condition(**kwargs), "s")
        return {k: pair(*v[0]) for k, v in got.items()}

    assert plan(size=1_000) == {"s|lib": ((0.01, 1_000), (0.01, 3_162))}
    assert plan(size=3_162) == {"s|lib": ((0.01, 3_162), (0.01, 10_000))}
    assert plan(size=31_623) == {"s|lib": ((0.01, 10_000), (0.01, 31_623))}
    assert plan(size=100_000) == {"s|lib": ((0.01, 31_623), (0.01, 100_000))}
    assert plan(noise=0.005) == {"s|noise": ((0.005, 10_000), (0.01, 10_000))}
    assert plan(noise=0.02) == {
        "s|noise": ((0.02, 10_000), (0.05, 10_000)),
        "s|lib": ((0.02, 10_000), (0.02, 100_000)),
    }
    with pytest.raises(ValueError, match="no T5c pair"):
        variation._t5c_plan(variation.Condition(noise=0.05), "s")
    five = [v for v in sweep.VARIATIONS if v.axis == "noise" and v.value == 0.05][0]
    assert not sweep.applicable(five, "t5c") and sweep.applicable(five, "t5a")
    pairs = [pair(*p[0]) for key in (1_000, 3_162, 31_623, 100_000)
             for p in variation._t5c_plan(variation.Condition(size=key), "s").values()]
    assert len(set(pairs)) == 4


def test_every_changed_pair_is_read_by_a_row() -> None:
    """Make sure that every changed pair is read by some row.

    The pairs are the four library pairs at 1 % and the noise pairs.

    Reference: ``sweep.CHANGED_PAIRS`` against the union of the pairs of every
    T5c row, the base pairs and the transfer pairs.
    """
    read = set()
    for cond in [variation.Condition()] + [
        variation.Condition(size=s) for s in (1_000, 3_162, 31_623, 100_000)
    ] + [variation.Condition(noise=n) for n in (0.005, 0.02)] + [
        variation.Condition(recalibration=200)
    ]:
        for pair, _ in variation._t5c_plan(cond, "s").values():
            read.add(((pair[0].noise, pair[0].size), (pair[1].noise, pair[1].size)))
    assert set(sweep.CHANGED_PAIRS) <= read


def test_manifest_holds_the_d10_cells() -> None:
    """Make sure that the manifest lists the three D10 cells after the base.

    D10 is the variant of rossler_hyper at embedding dimension 10.
    """
    cells = sweep.build_manifest("DEV-1").cells
    d10 = [c for c in cells if c.variant == "D10"]
    assert [(c.system, c.noise, c.size) for c in d10] == [
        ("rossler_hyper", 0.01, 10_000), ("rossler_hyper", 0.01, 100_000),
        ("rossler_hyper", 0.02, 10_000),
    ]
    assert d10[0].label == "rho0.01_n10000_D10"
    names = [v.name for v in sweep.VARIATIONS if v.axis == "higher_dim"]
    assert names == ["higher_dim=rossler_hyper", "higher_dim=rossler_hyper_D10"]


def test_d10_override_sets_the_variant(tmp_path: Path) -> None:
    """The D10 row's override names the system and the variant."""
    (tmp_path / "overrides.json").write_text(json.dumps({"systems": "rossler_hyper_D10"}))
    condition = variation.read_condition(tmp_path)
    assert condition.systems == ("rossler_hyper",) and condition.variant == "D10"


def test_state_resamples_with_skipped_states_align_with_the_full_run() -> None:
    """Make sure that skipped states keep the full-run draws and zero weight.

    Reference: the rows of the full 40-state run that lie on states >= 10,
    mapped to the row numbers of the skipped run (row r of the skipped run is
    row r + 10 * draws of the full run). Exact integer equality.
    """
    draws, states, skip = 2, 40, 10
    full_state = np.repeat(np.arange(states), draws)
    kept = np.arange(skip * draws, states * draws)
    owner_full = np.zeros(len(full_state), dtype=int)
    full = explain.state_resamples(full_state, owner_full, states, 25, 3, "x", ("DEV-10",), policy.STREAM)
    cut = explain.state_resamples(
        full_state[kept] , owner_full[kept], states, 25, 3, "x", ("DEV-10",), policy.STREAM
    )
    for rows_full, rows_cut in zip(full, cut):
        expected = np.sort(rows_full[rows_full >= skip * draws]) - skip * draws
        assert np.array_equal(np.sort(rows_cut), expected)
    assert policy.STREAM != ("t5d", "boot")


def test_evaluate_system_accepts_skipped_states() -> None:
    """Make sure that ``skip_states`` changes no point outcome.

    It changes the resample count of states only.

    Reference: the point reduction at the primary budget is a function of the
    evaluated arrays only, so it is the same with and without ``skip_states``.
    """
    rng = np.random.default_rng(4)
    draws, states = 2, 30
    n = states * draws
    base = 2.0 + rng.random((1, n))
    cp, plp = base - rng.random((1, n)), base - rng.random((1, n))
    pred = rng.random((1, n, 2))
    args = (base, cp, plp, pred, pred, (1.0, 2.0), draws, ("DEV-10",), "x", 1, 20)
    plain = policy.evaluate_system(*args)
    skipped = policy.evaluate_system(*args, skip_states=10)
    key = str(policy.PRIMARY)
    assert plain["budgets"][key]["lpc"]["reduction"] == skipped["budgets"][key]["lpc"]["reduction"]
    assert len(skipped["samples"]["lpc"]) == 20


def test_system_costs_mapping_and_pair() -> None:
    """Make sure that ``costs`` can be one pair or a per-system mapping."""
    assert policy._system_costs(Path("."), "chua", {"chua": (1.0, 2.0)}) == (1.0, 2.0)
    assert policy._system_costs(Path("."), "chua", (3.0, 4.0)) == (3.0, 4.0)
    assert set(policy.COSTS) == {"lorenz63", "rossler", "chua"}


def test_write_once_summary_and_row(tmp_path: Path) -> None:
    """Make sure that a second write into the same directory raises.

    The writes are ``write_summary`` and ``run_row``.
    """
    primary = sweep.Primary(1.0, 0.5, 1.5, 1.0)
    variation.write_summary(tmp_path / "d", "t5a", "DEV-10", {"x": primary}, {})
    with pytest.raises(FileExistsError):
        variation.write_summary(tmp_path / "d", "t5a", "DEV-10", {"x": primary}, {})
    row = sweep.Variation("library", 100_000, sweep.BASE_SIZE, ("t5b", "t5e"))
    persistence.run_row("t5b", "DEV-2", row, tmp_path)
    with pytest.raises(FileExistsError):
        persistence.run_row("t5b", "DEV-2", row, tmp_path)


def _write_cells(root: Path, seed: str, rows: dict[str, float]) -> None:
    """Write synthetic T5a cells with the A5 errors scaled per row."""
    rng = np.random.default_rng(12)
    for label, scale in rows.items():
        directory = store.cell_directory(root, seed, "lorenz63", label)
        directory.mkdir(parents=True)
        shared = 0.5 + rng.random((1000, 1, 240))
        np.savez(directory / "deployable.npz", errors_a5=scale * shared)
        np.savez(directory / "ngrc_errors.npz", errors_ngrc=shared)


def test_persistence_analyze_end_to_end_on_synthetic_cells(tmp_path: Path) -> None:
    """Make sure that ``analyze`` reads every T5a row and lists absent cells.

    No cell is dropped.

    Reference: A and B hold the same errors, so Q = 1 exactly and the
    bootstrap interval is the point 1, which includes the null: "none in
    either" (no sampling error enters, and labels are exact). The 5 % cell has
    A scaled by 3 (the squared-error ratio Q = 9), whose degenerate interval
    excludes 1: "appears". The hyper rows have no cells and must be counted in
    ``missing``.
    """
    rows = {"rho0.01_n10000": 1.0, "rho0.005_n10000": 1.0, "rho0.02_n10000": 1.0,
            "rho0.05_n10000": 3.0, "rho0.01_n1000": 1.0, "rho0.01_n3162": 1.0,
            "rho0.01_n31623": 1.0, "rho0.01_n100000": 1.0}
    _write_cells(tmp_path, "DEV-2", rows)
    spec = RQ5Spec("t5a", ("analyze",), ("lorenz63",))
    record = persistence.analyze(tmp_path, ("DEV-2",), ("t5a",), {"t5a": spec})
    table = record["rows"]["t5a"]
    assert table["noise=0.05"]["lorenz63 vs lorenz63"]["DEV-2"]["reading"] == "appears"
    assert table["noise=0.02"]["lorenz63 vs lorenz63"]["DEV-2"]["reading"] == "none in either"
    horizon = table["horizon=2"]["lorenz63 vs lorenz63"]["DEV-2"]
    assert horizon["reading"] == "none in either"
    assert {m["row"] for m in record["missing"]} == {
        "higher_dim=rossler_hyper", "higher_dim=rossler_hyper_D10"
    }
    assert sum(record["counts"]["t5a"]["noise=0.05"]["lorenz63 vs lorenz63"].values()) == 1


def test_persistence_lets_programming_errors_through(tmp_path: Path) -> None:
    """Make sure that a programming error is not counted as a missing row.

    A horizon beyond the stored steps raises a ValueError, which must stop the
    run.
    """
    _write_cells(tmp_path, "DEV-2", {"rho0.01_n10000": 1.0})
    directory = store.cell_directory(tmp_path, "DEV-2", "lorenz63", "rho0.01_n10000")
    np.savez(directory / "ngrc_errors.npz", errors_ngrc=np.ones((1000, 1, 10)))
    spec = RQ5Spec("t5a", ("analyze",), ("lorenz63",))
    with pytest.raises(ValueError, match="horizon"):
        persistence.analyze(tmp_path, ("DEV-2",), ("t5a",), {"t5a": spec})


def test_predict_heldout_raises_without_models(tmp_path: Path) -> None:
    """Make sure that a missing models or categories file raises.

    It must not read as "not estimable".
    """
    spec = RQ5Spec("t5b", ("heldout",), ("lorenz63",))
    with pytest.raises(FileNotFoundError):
        t5b_train.predict_heldout(spec, tmp_path, tmp_path, ("DEV-10",))
    (tmp_path / t5b_train.MODELS_FILE).write_bytes(b"")
    with pytest.raises(FileNotFoundError, match="categories"):
        t5b_train.predict_heldout(spec, tmp_path, tmp_path, ("DEV-10",))
