"""Tests of ``lpcstudy/rq5/shift.py``, the shift test of research question 5.

The *shift* of a state is ``dw* = w*(modified) - w*(base)`` between two
conditions. A *condition* is a pair (noise level as a fraction of sigma_x,
library size). The *best weight* w* on the analog forecaster is
``clip(u, 0, 1)`` (Theorem P1 in docs/study/proposal_and_methods_v3.md).
The module computes ``dw*``, its jackknife standard error, and matched
predictors of it. See test T5c in docs/agent/notes/rq5/plan-t5cf.md,
section 3.

The references are independent of the code under test:

* targets: the existing ``weight.oracle_weight`` and ``weight.curvature``;
* group combination: a one-pass NumPy mean over the products of the draws;
* jackknife calibration: a bivariate Gaussian with known moments, and the
  empirical SD over replicates;
* synthetic truth: a known generating function;
* metrics and counters: values worked out by hand.

Each test justifies its tolerance.
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pytest

from lpc.blend.weight import curvature, oracle_weight
from lpcstudy.evaluation.clipping import DRAW_COUNTERS, ENTRY_COUNTERS
from lpcstudy.evaluation.moments import EnsembleMoments
from lpc.randomness import make_rng
from lpcstudy.phase_j import learner
from lpcstudy.rq5 import shift, store
from lpcstudy.rq5.spec import CellSpec, RQ5Spec

ONE = learner.Setting("one", 40, 0.1, 8, 10, 1.0)


def _ensemble(sq_cp, sq_plp, cross) -> EnsembleMoments:
    zero = np.zeros_like(sq_cp)
    flat = np.zeros(sq_cp.shape[0])
    return EnsembleMoments(
        horizons=np.array([30]),
        mean_cp=zero,
        mean_plp=zero,
        sq_cp=sq_cp,
        sq_plp=sq_plp,
        cross=cross,
        analog_seed=flat,
        est_seed=flat,
        noise_sens=flat,
    )


def test_a1_targets_match_oracle_arithmetic_bitwise() -> None:
    """u, w* and kappa equal ``oracle_weight`` and ``curvature`` exactly.

    Same operations in the same order, so the tolerance is zero. The hand
    example has two conditions with closed-form weights, checked to 1e-15.
    """
    rng = make_rng(1, "a1")
    sq_cp = rng.random((50, 1)) + 0.5
    sq_plp = rng.random((50, 1)) + 0.5
    cross = (rng.random((50, 1)) - 0.5) * 0.8
    pair = shift.PairMoments(sq_cp[:, 0], sq_plp[:, 0], cross[:, 0])
    ens = _ensemble(sq_cp, sq_plp, cross)
    kappa, u = shift.unclipped_weight(pair)
    assert np.array_equal(kappa, curvature(ens)[:, 0])
    assert np.array_equal(np.clip(u, 0, 1), oracle_weight(ens)[:, 0])
    base = shift.PairMoments(
        np.array([1.0, 1.0, 1.0]), np.array([1.0, 2.0, 0.25]), np.array([0.0, 0.5, 0.5])
    )
    mod = shift.PairMoments(
        np.array([1.0, 1.0, 1.0]), np.array([1.0, 1.0, 0.25]), np.array([0.5, 0.5, 0.5])
    )
    out = shift.shift_targets(base, mod)
    assert np.allclose(out.u_base, [0.5, 0.75, -1.0], atol=1e-15)
    assert np.allclose(out.w_base, [0.5, 0.75, 0.0], atol=1e-15)
    assert np.allclose(out.u_mod, [0.5, 0.5, -1.0], atol=1e-15)
    assert np.allclose(out.delta_w, [0.0, -0.25, 0.0], atol=1e-15)


def test_a2_group_combination_matches_one_pass_mean() -> None:
    """The combination of 8 groups of 100 equals one mean over 800 draws.

    Summation round-off is about log2(800) eps per term, so the stated bounds
    (1e-13 relative, 1e-13 mean|e_C e_P| for the cross moment) leave a 50x
    margin.
    """
    rng = make_rng(2, "a2")
    e_c = rng.standard_normal((30, 800))
    e_p = 0.4 * e_c + rng.standard_normal((30, 800))
    for values in (e_c**2, e_p**2, e_c * e_p):
        grouped = values.reshape(30, 8, 100).mean(axis=2)
        one_pass = values.mean(axis=1)
        scale = np.abs(e_c * e_p).mean() if values is not e_c**2 else 1.0
        assert np.max(np.abs(shift.combine_groups(grouped) - one_pass)) <= 1e-13 * max(scale, np.abs(one_pass).max())


def _gauss(u_target: float, rho: float = 0.5) -> float:
    """Scale of e_P that gives best weight ``u_target`` when sd(e_C) = 1."""
    roots = np.roots([1 - u_target, -rho * (1 - 2 * u_target), -u_target])
    return float(max(r.real for r in roots if abs(r.imag) < 1e-12 and r.real > 0))


@pytest.mark.parametrize("u_base,u_mod", [(0.4, 0.5)])
def test_a3_jackknife_se_calibration(u_base: float, u_mod: float) -> None:
    """The RMS paired jackknife SE matches the SD of the shift over replicates.

    Bivariate Gaussian errors with common random numbers across conditions,
    M = 800 draws in G = 8 groups, over R replicates. The SD has Monte Carlo
    error 1/sqrt(2R) = 1.6 %, and the mean jackknife variance about 1.2 %. So
    10 % is above 5 sigma.
    """
    R, M, G, rho = 2000, 800, 8, 0.5
    z = make_rng(3, "a3").standard_normal((R, M, 2))
    e_c = z[..., 0]
    shared = rho * z[..., 0] + np.sqrt(1 - rho**2) * z[..., 1]

    def groups(scale: float) -> shift.PairMoments:
        e_p = scale * shared
        cut = lambda v: v.reshape(R, G, M // G).mean(axis=2)
        return shift.PairMoments(cut(e_c**2), cut(e_p**2), cut(e_c * e_p))

    base, mod = groups(_gauss(u_base)), groups(_gauss(u_mod))
    estimate = shift.shift_targets(
        shift.combine_moments(base), shift.combine_moments(mod)
    ).delta_w
    ratio = np.sqrt(np.mean(shift.jackknife_se(base, mod) ** 2)) / np.std(estimate)
    assert abs(ratio - 1.0) <= 0.10


def test_a3_clipped_cases_are_reported_without_acceptance() -> None:
    """Clipped cases u = 0 and -0.03 give finite ratios, with no acceptance."""
    R, M, G, rho = 400, 800, 8, 0.5
    z = make_rng(3, "a3-clip").standard_normal((R, M, 2))
    e_c = z[..., 0]
    shared = rho * z[..., 0] + np.sqrt(1 - rho**2) * z[..., 1]
    for u_base in (0.0, -0.03):
        def groups(scale: float) -> shift.PairMoments:
            e_p = scale * shared
            cut = lambda v: v.reshape(R, G, M // G).mean(axis=2)
            return shift.PairMoments(cut(e_c**2), cut(e_p**2), cut(e_c * e_p))

        base, mod = groups(_gauss(u_base)), groups(_gauss(0.3))
        est = shift.shift_targets(shift.combine_moments(base), shift.combine_moments(mod)).delta_w
        ratio = np.sqrt(np.mean(shift.jackknife_se(base, mod) ** 2)) / np.std(est)
        assert np.isfinite(ratio) and ratio > 0


def test_a7_metrics_on_hand_arrays() -> None:
    """MAE, direction, 3-class F1, switch scores and categories match by hand.

    The hand values are typed in the test.
    """
    pred = np.array([[0.2, 0.0], [-0.1, -0.1], [0.0, 0.0]])
    target = np.array([0.1, -0.3, 0.2])
    assert np.allclose(shift.mean_abs_error(pred, target), [0.1, 0.2, 0.2], atol=1e-15)
    assert np.allclose(shift.mean_sq_error(pred, target), [0.01, 0.04, 0.04], atol=1e-15)
    mean_pred = pred.mean(axis=1)
    assert shift.direction_accuracy(mean_pred, target, 0.1) == (pytest.approx(2 / 3), 3)
    assert shift.direction_accuracy(mean_pred, target, 0.5) == (pytest.approx(float("nan"), nan_ok=True), 0)
    true = np.array([1, 1, -1, 0, 0])
    called = np.array([1, 0, -1, 0, 1])
    value, absent = shift.macro_f1(true, called)
    assert absent == 0
    assert value == pytest.approx((0.5 + 1.0 + 0.5) / 3, abs=1e-15)
    assert shift.macro_f1(np.array([0, 0]), np.array([0, 1])) == (pytest.approx(2 / 3), 2)
    w_base = np.array([0.6, 0.4, 0.5, 0.9, 0.3])
    w_mod = np.array([0.4, 0.7, 0.2, 0.85, 0.5])
    flips, ties = shift.switch_flags(w_base, w_mod, 0.1)
    assert flips.tolist() == [True, True, False, False, False]
    assert ties.tolist() == [False, False, True, False, True]
    scores = shift.switch_scores(np.array([1, 1, 0, 0], bool), np.array([1, 0, 1, 0], bool))
    assert scores["f1"] == pytest.approx(0.5, abs=1e-15)
    assert scores["balanced_accuracy"] == pytest.approx(0.5, abs=1e-15)
    u_base = np.array([0.5, -1.0, 2.0, -1.0, 0.3, 3.0])
    u_mod = np.array([0.4, 0.2, 2.0, -0.5, 1.5, -2.0])
    codes = shift.clip_category(u_base, u_mod)
    assert codes.tolist() == [0, 2, 3, 3, 1, 4]
    assert np.bincount(codes, minlength=5).sum() == u_base.size
    assert shift.label_noise_floor(np.array([0.1, 0.3])) == pytest.approx(0.2 * np.sqrt(2 / np.pi))
    assert shift.label_noise_guard(np.full(4, 0.06))["fires"]
    assert not shift.label_noise_guard(np.full(4, 0.04))["fires"]
    flags = shift.degenerate_flags(
        shift.PairMoments(np.array([1.0, 1.0, 1.0]), np.array([1.0, 1.0, 0.0]), np.array([1.0, 0.0, 0.0]))
    )
    assert flags.tolist() == [True, False, False]
    check = shift.se_ratio_check(np.array([1.4, 1.4]), np.array([1.0, 1.0]), np.array([True, True]))
    assert not check["b1_unreliable"]
    assert shift.se_ratio_check(np.array([1.0, 1.0]), np.array([1.0, 1.0]), np.array([True, True]))["b1_unreliable"]


def _data(informative: str, seed: int = 5) -> shift.ShiftData:
    """Return synthetic states with ``dw* = 0.3 tanh(F0)``.

    Only the input set ``informative`` carries F0.
    """
    rng = make_rng(seed, "a6", informative)
    n, n_test, draws = 1200, 400, 4
    factor = rng.standard_normal(n)
    delta_w = 0.3 * np.tanh(factor)
    signal = factor[:, None, None] + 0.05 * rng.standard_normal((n, draws, 4))
    noise = rng.standard_normal((n, draws, 4))
    w_base = rng.random(n)
    zeros = np.zeros(n)
    targets = shift.ShiftTargets(
        np.ones(n), np.ones(n), w_base, w_base + delta_w, w_base,
        w_base + delta_w, delta_w, delta_w, zeros.astype(np.int64), zeros.astype(bool),
    )
    is_test = np.arange(n) >= n - n_test
    inputs = {
        "lpc": signal if informative == "lpc" else noise,
        "empirical": noise if informative == "lpc" else signal,
    }
    inputs["xf"] = np.concatenate([inputs["empirical"], inputs["lpc"]], axis=2)
    inputs["oracle"] = signal[:, :1]
    return shift.ShiftData(targets, np.full(n, 0.01), None, is_test, np.arange(n), inputs, "DEV-1")


@pytest.mark.parametrize("informative", ["lpc", "empirical"])
def test_a6_synthetic_truth_orders_the_ratio(informative: str) -> None:
    """The ratio interval is above 1 if LPC carries F0, and below if swapped.

    The designed MAE ratio is at least 2, far wider than the bootstrap width
    at 400 test states.
    """
    data = _data(informative)
    out = shift.analyze_shift(
        data, learner.Learner(7, (ONE,)), lambda: make_rng(7, "t", "bootstrap", "rq5-t5c"),
        resamples=200,
    )
    row = out["readings"]["mae_empirical_over_lpc"]
    if informative == "lpc":
        assert row["lower"] > 1.0
        assert row["reading"] == "substantial"
    else:
        assert row["upper"] < 1.0
        assert row["reading"] == "lowers"
    assert out["label"].startswith("DEVELOPMENT (DEV-1)")


def test_a5_matched_jobs_share_everything_but_inputs() -> None:
    """LPC and empirical jobs have identical states, order, weights and folds.

    Exact equality. A job with a changed target must be refused.
    """
    data = _data("lpc")
    lpc, emp = shift.shift_jobs(data, "lpc"), shift.shift_jobs(data, "empirical")
    for kind in ("shift", "base"):
        shift.assert_matched(lpc[kind], emp[kind])
    assert np.array_equal(lpc["shift"].order, emp["shift"].order)
    assert np.array_equal(lpc["base"].weight, emp["base"].weight)
    broken = shift.shift_jobs(data, "empirical")["shift"]
    broken.y_train = broken.y_train + 1e-9
    with pytest.raises(ValueError, match="matched"):
        shift.assert_matched(lpc["shift"], broken)


def test_a8_handling_totals_equal_group_sums() -> None:
    """Each counter total is the sum over groups and states.

    The category counts sum to n.
    """
    rng = make_rng(8, "a8")
    n, groups = 12, 8
    handled_base = rng.integers(0, 5, (n, groups, len(DRAW_COUNTERS)))
    handled_mod = rng.integers(0, 5, (n, groups, len(DRAW_COUNTERS)))
    clip_base = rng.integers(0, 9, (groups, len(ENTRY_COUNTERS)))
    clip_mod = rng.integers(0, 9, (groups, len(ENTRY_COUNTERS)))
    u_base = rng.standard_normal(n)
    u_mod = rng.standard_normal(n)
    base = shift.PairMoments(np.ones(n), np.ones(n), np.zeros(n))
    targets = shift.shift_targets(base, base)
    targets = shift.ShiftTargets(**{**targets.__dict__, "category": shift.clip_category(u_base, u_mod)})
    record = shift.handling_record(
        {"handled_base": handled_base, "handled_mod": handled_mod,
         "clip_base": clip_base, "clip_mod": clip_mod},
        targets, 0.1,
    )
    for i, name in enumerate(DRAW_COUNTERS):
        assert record["draw_counters_base"][name] == handled_base[..., i].sum()
        assert record["draw_counters_mod"][name] == handled_mod[..., i].sum()
    for i, name in enumerate(ENTRY_COUNTERS):
        assert record["clip_entries_base"][name] == clip_base[:, i].sum()
    assert sum(record["categories"].values()) == n
    assert record["flagged"] == 0 and record["ties"] == n


def test_run_reads_a_stored_seed_and_writes_readings(tmp_path: Path) -> None:
    """``run`` analyzes a synthetic store of three cells and writes JSON.

    Reference: the test counts of the record at each horizon equal the test
    mask that it writes, and the category counts sum to the state count.
    """
    rng = make_rng(9, "run")
    n, groups, draws = 200, 8, 4
    is_test = np.arange(n) >= 150
    meta = {"commit": "x", "device": "cpu", "timings": {}, "digests": {}}

    def oracle(scale: float) -> dict[str, np.ndarray]:
        sq_cp = 1.0 + 0.1 * rng.random((n, groups, 1))
        return {
            "oracle_sq_cp": sq_cp,
            "oracle_sq_plp": scale * (1.0 + 0.1 * rng.random((n, groups, 1))),
            "oracle_cross": 0.3 * rng.random((n, groups, 1)),
            "oracle_horizons": np.array([30]),
            "oracle_handled": np.zeros((n, groups, len(DRAW_COUNTERS)), np.int64),
            "oracle_clip_entries": np.zeros((groups, len(ENTRY_COUNTERS)), np.int64),
        }

    deployable = {
        "state_index": np.arange(n),
        "is_test": is_test,
        "profile_deployable": rng.standard_normal((n, draws, 4)),
        "delay_eval": rng.standard_normal((n, draws, 7)),
    }
    for index, cell in enumerate((CellSpec("lorenz63", 0.01, 10000), CellSpec("lorenz63", 0.01, 100000), CellSpec("lorenz63", 0.02, 10000))):
        directory = store.cell_directory(tmp_path, "DEV-1", "lorenz63", cell.label)
        extra = {"profile_oracle": rng.standard_normal((n, 1, 4))} if index == 0 else {}
        store.write_cell(directory, deployable if index == 0 else {"x": np.zeros(1)},
                         {**oracle(1.0 + 0.5 * index), **extra}, meta)
    spec = RQ5Spec("t5c", ("analyze",), ("lorenz63",))
    out = shift.run(spec, "DEV-1", "analyze", tmp_path, resamples=20, grid=(ONE,))
    written = json.loads((tmp_path / "DEV-1" / "t5c_analysis.json").read_text())
    assert written == out
    cell = out["systems"]["lorenz63"]["lib"]["30"]
    assert cell["n_test"] == 50
    assert sum(cell["handling"]["categories"].values()) == n
    with pytest.raises(Exception, match="DEV-6"):
        shift.run(spec, "DEV-6", "analyze", tmp_path)
