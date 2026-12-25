"""Test the clip-sensitivity report of ``lpcstudy/sensitivity/error_clip/``.

The study design is docs/study/proposal_and_methods_v3.md (v3). The study
clips each forecast error at L = 10 sigma_x, with sigma_x the standard
deviation of the x-coordinate. The *doubling* P2 moves every clipped PLP
error at the primary horizon H_ref out to 2L = 20 sigma_x. The report
recomputes each verdict statistic under P2. A *part* of the report is
*flagged* if and only if its statistic moves by more than a tenth of its
interval half-width hw, or its verdict changes.

Symbols and names used in this module:

- M and E are the numbers of oracle draws and evaluation draws of a state.
- q is the count of clipped draws of a state, and chi = (1/M) sum sign e_C
  over those draws.
- A0 to A5 are the allocation rules of v3, section 5: A0 is CP alone
  (w = 1), A1 is PLP alone (w = 0), A2 is one global weight, A3 is a
  learned allocator, A4 is the closed form and A5 is the regime lookup.
- H1b to H3c are the hypotheses of v3, section 2.
- *H-CP* is the hypothesis that no CP error clips. A clipped CP error means
  that the clip sentinel failed.
- *H-M1* and *H-M2* are the hypotheses L^2 / M > max(threshold^2, r_lin^2).
  They make the H1c and H2a(i) verdicts invariant under P2.
- Tier A parts recompute a verdict interval, tier B gives a bound (the
  median bound of H2e), tier C gives counts and tier D gives invariance
  statements.

The references are deterministic and independent of the code under test:

- hand arithmetic on dyadic numbers, which float64 stores exactly;
- exact rational arithmetic with ``fractions.Fraction``;
- the production ``clip_errors`` at the doubled level;
- the production verdict functions on a miniature *brute-force world*, with
  errors clipped at 20 sigma_x from the same raw values.

Each test docstring states its tolerance, which was fixed before the first
run. The test names T1 to T15 are those of the acceptance tests in sections
7 and A1.5 of the plan,
docs/archive/records/work/WU-0002.11e-clip-sensitivity.md.
"""

from __future__ import annotations

import dataclasses
import logging
import math
from fractions import Fraction
from types import SimpleNamespace

import numpy as np
import pytest

from lpc.blend.constant import global_weight
from lpc.blend.profile import ProfileProxies, SeedProxy, deployable_profile
from lpc.blend.regimes import calibrate_regimes, fit_regime_tree, regime_weight
from lpc.blend.weight import oracle_weight
from lpcstudy.cells.scoring import rule_weights, score_rules
from lpcstudy.config import SMOKE
from lpcstudy.evaluation.clipping import DRAW_COLUMN, DRAW_COUNTERS, ENTRY_COUNTERS, clip_errors
from lpcstudy.evaluation.draws import DrawBatch, forecast_draws
from lpcstudy.evaluation.moments import EnsembleMoments, draw_correlation, ensemble_moments
from lpcstudy.evaluation.scoring import EvaluationDraws, evaluation_draws
from lpcstudy.acceptance import SECONDARY_LEVEL
from lpcstudy.hypotheses.h1.horizon_law import h1c_horizon_law
from lpcstudy.hypotheses.h1.seed_amplifier import H1B_BAND, h1b_seed_amplifier
from lpcstudy.hypotheses.h2.knob_response import h2b_knob_response
from lpcstudy.hypotheses.h2.learned_comparison import h2d_empirical_comparison
from lpcstudy.hypotheses.h2.noise_matching import h2e_noise_matching
from lpcstudy.hypotheses.h2.separation import h2a_separation
from lpcstudy.hypotheses.h2.state_dependence import h2c_state_dependence
from lpcstudy.hypotheses.h3.regime_cost import h3c_ratio
from lpcstudy.records import FittedRules, SplitData
from lpcstudy.sensitivity.error_clip import block as error_clip_block
from lpcstudy.sensitivity.error_clip import criteria
from lpcstudy.sensitivity.error_clip import entries as error_clip_entries
from lpcstudy.sensitivity.error_clip import flags
from lpcstudy.sensitivity.error_clip import invariance
from lpcstudy.sensitivity.error_clip import perturb
from lpcstudy.sensitivity.error_clip.inputs import ClipInputs

LEVEL = 10.0


def _moments(sq_cp, sq_plp, cross, handled=None, chi=None) -> EnsembleMoments:
    """Build hand-made moments for one horizon.

    The second moments have the shape ``(n, 1)`` for ``n`` states.
    """
    n = len(sq_cp)
    col = lambda x: np.asarray(x, dtype=float).reshape(n, 1)
    return EnsembleMoments(
        horizons=np.array([30]),
        mean_cp=np.zeros((n, 1)),
        mean_plp=np.zeros((n, 1)),
        sq_cp=col(sq_cp),
        sq_plp=col(sq_plp),
        cross=col(cross),
        analog_seed=np.ones(n),
        est_seed=np.ones(n),
        noise_sens=np.zeros(n),
        handled=handled,
        clip_cross_ref=None if chi is None else np.asarray(chi, dtype=float),
    )


def _handled(plp_href, nonfinite_href) -> np.ndarray:
    """Build a ``handled`` array with only the two H_ref clip columns set."""
    out = np.zeros((len(plp_href), len(DRAW_COUNTERS)), dtype=np.int64)
    out[:, DRAW_COLUMN["error_clips_plp_href"]] = plp_href
    out[:, DRAW_COLUMN["error_clips_nonfinite_href"]] = nonfinite_href
    return out


def _planned_batch(cp_err, plp_err, sign, handled) -> DrawBatch:
    """Build a ``DrawBatch`` with planned errors, signs and counts.

    The other fields hold placeholder values.
    """
    n, m = cp_err.shape[:2]
    return DrawBatch(
        cp_err=cp_err,
        plp_err=plp_err,
        analog_seed_sq=np.ones((n, m)),
        est_seed_sq=np.ones((n, m)),
        distance=np.ones((n, m)),
        inputs=np.zeros((n, m, 2)),
        est_states=np.zeros((n, m, 2)),
        est_nu=np.ones((n, m)),
        analog_vecs=np.zeros((n, m, 2)),
        handled=handled,
        clip_entries={name: 0 for name in ENTRY_COUNTERS},
        lm_residual=np.zeros((n, m)),
        lm_accepted=np.zeros((n, m), dtype=np.int32),
        lm_late=np.zeros((n, m), dtype=np.int32),
        clip_sign_ref=sign,
    )


def _planned_lm(n_flat: int):
    from lpc.state.fit_quality import LMDiagnostics

    rows = np.arange(n_flat)
    return LMDiagnostics(
        residual=rows + 0.5,
        accepted=(2 * rows).astype(np.int32),
        nonfinite_cost=np.zeros(n_flat, dtype=bool),
        nonfinite_jacobian=np.zeros(n_flat, dtype=bool),
        late_progress=(rows % 2).astype(np.int32),
    )


def _fake_world(
    plp_diff: np.ndarray, horizons: np.ndarray, n_states: int, n_draws: int
):
    """Build a miniature deterministic world for the real ``forecast_draws``.

    The estimator and the PLP path are stubs. The PLP path is the truth plus
    the planned error ``plp_diff``, flat and state-major, with the shape
    ``(n_states * n_draws, nH)`` for nH horizons. The CP errors are
    differences of unit normals, far below 10.
    """
    from scipy.spatial import cKDTree

    from lpc.signal.delay_vectors import delay_vectors
    from lpc.forecast.analog import AnalogLibrary
    from lpcstudy.evaluation.setup import ScoringSetup

    rng = np.random.default_rng(777)
    horizons = np.asarray(horizons)
    n_time, n_lib = 300, 200
    ctx = SimpleNamespace(
        eval_clean=rng.standard_normal(n_time),
        eval_states=rng.standard_normal((n_time, 2)),
        library_states=rng.standard_normal((n_lib, 2)),
        delay=1,
        embed_dim=3,
        split_indices={"test": np.arange(100, 100 + n_states)},
        whiten_states=lambda x: x,
    )
    series = rng.standard_normal(n_lib)
    indices = np.arange(2, n_lib - 10)
    library = AnalogLibrary(
        indices=indices,
        noisy_series=series,
        tree=cKDTree(delay_vectors(series, indices, 1, 3)),
    )
    truth = ctx.eval_clean[
        ctx.split_indices["test"][:, None] + horizons[None, :]
    ]
    truth_flat = np.repeat(truth, n_draws, axis=0)
    h_last = int(horizons[-1])

    def paths(states):
        out = np.zeros((len(states), h_last))
        out[:, horizons - 1] = truth_flat + plp_diff
        return out

    class Stub:
        def estimate_counted(self, flat):
            n_flat = len(flat)
            return (
                np.full((n_flat, 2), 0.1),
                np.ones(n_flat),
                np.zeros(n_flat, dtype=bool),
                np.zeros(n_flat, dtype=bool),
                _planned_lm(n_flat),
            )

    setup = ScoringSetup(
        ctx=ctx, noise=0.01, estimator=Stub(), model_step=None
    )
    setup._paths[h_last] = paths
    noise = np.random.default_rng(778).standard_normal((n_states, n_draws, 3))
    return setup, library, noise, np.arange(n_states), truth


# The stored arrays: moments, clip signs and clip cross terms.
def test_t1_moments_and_increments_to_the_doubled_clip_by_hand(
    monkeypatch,
) -> None:
    """Check the moments of two states at clip L and their increments to 2L.

    There are two states, M = 4 draws and one horizon. The test checks the
    second moments, the correlation sum chi and the count q of clipped draws,
    against numbers worked out by hand.

    Reference: hand arithmetic, every number dyadic so every sum and the
    divisions by 4 are exact. State 0: e_C = 0.5 four times, raw e_P = [0.25,
    0.25, 0.25, +inf], stored [0.25, 0.25, 0.25, 10]: E e_P^2 = (3 * 0.0625 +
    100) / 4 = 25.046875, E e_C e_P = (3 * 0.125 + 5) / 4 = 1.34375, chi = (+1 *
    0.5) / 4 = 0.125, q = 1 (non-finite). State 1: e_C = 0.25, raw e_P = [-0.5,
    -0.5, -0.5, -64], stored [..., -10]: E e_P^2 = (3 * 0.25 + 100) / 4 =
    25.1875, E e_C e_P = (3 * (-0.125) + (-2.5)) / 4 = -0.71875, chi = (-1 *
    0.25) / 4 = -0.0625, q = 1 (finite clip). At 2L = 20, state 0 has E e_P^2 =
    (0.1875 + 400) / 4 = 100.046875 (= 25.046875 + 3 * 100 / 4) and E e_C e_P =
    (0.375 + 10) / 4 = 2.59375 (= 1.34375 + 10 * 0.125). State 1 has 100.1875
    and -1.34375. The signs and counts are planned inputs of a stub
    ``forecast_draws``. The code under test, ``ensemble_moments``, forms the
    moments and chi. Tolerance: exact (``==``).
    """
    cp_raw = np.array([[[0.5]] * 4, [[0.25]] * 4])
    plp_raw = np.array(
        [[[0.25], [0.25], [0.25], [np.inf]], [[-0.5], [-0.5], [-0.5], [-64.0]]]
    )
    cp_err, plp_err, masks = clip_errors(cp_raw, plp_raw, np.zeros((2, 1, 1)))
    sign = np.array([[0, 0, 0, 1], [0, 0, 0, -1]], dtype=np.int8)
    handled = _handled([0, 1], [1, 0])
    from lpcstudy.evaluation import draws
    from lpcstudy.evaluation import scoring as evaluation
    from lpcstudy.evaluation import moments as forecast_moments

    def planned(
        setup, library, split, rows, noise, horizons, reference_horizon=None
    ):
        return _planned_batch(
            cp_err[rows], plp_err[rows], sign[rows], handled[rows]
        )

    monkeypatch.setattr(forecast_moments, "forecast_draws", planned)
    monkeypatch.setattr(evaluation, "forecast_draws", planned)
    monkeypatch.setattr(draws, "forecast_draws", planned)
    for chunk in (
        4,
        10**6,
    ):  # one state per chunk, and both states in one chunk
        again = ensemble_moments(
            SimpleNamespace(noise=0.01),
            None,
            "test",
            np.zeros((2, 4, 2)),
            np.array([1]),
            chunk_traj=chunk,
            reference_horizon=1,
        )
        assert again.clip_cross_ref.tolist() == [0.125, -0.0625]
    moments = ensemble_moments(
        SimpleNamespace(noise=0.01),
        None,
        "test",
        np.zeros((2, 4, 2)),
        np.array([1]),
        reference_horizon=1,
    )
    assert moments.sq_plp[:, 0].tolist() == [25.046875, 25.1875]
    assert moments.cross[:, 0].tolist() == [1.34375, -0.71875]
    assert moments.clip_cross_ref.tolist() == [0.125, -0.0625]
    assert perturb.clipped_draws(moments.handled).tolist() == [1, 1]
    after = perturb.perturb_moments(moments, 0, 4)
    assert after.sq_plp[:, 0].tolist() == [100.046875, 100.1875]
    assert after.cross[:, 0].tolist() == [2.59375, -1.34375]
    assert after.sq_cp.tolist() == moments.sq_cp.tolist()
    # the same numbers from the raw entries clipped at 20 by the
    # production function (independent path)
    cp2, plp2, _ = clip_errors(cp_raw, plp_raw, np.zeros((2, 1, 1)), clip=20.0)
    assert (plp2**2).mean(axis=1)[:, 0].tolist() == after.sq_plp[:, 0].tolist()
    assert (cp2 * plp2).mean(axis=1)[:, 0].tolist() == after.cross[
        :, 0
    ].tolist()
    # the input moments are not modified
    assert moments.sq_plp[:, 0].tolist() == [25.046875, 25.1875]


def test_t2_increment_path_equals_a_direct_clip_at_twice_the_level() -> None:
    """Check that the increment path equals a direct clip at twice the level.

    Reference: ``clip_errors(..., clip=20)`` of the planned raw errors (the
    production function at the doubled level), then fresh moments, at the
    H_ref column. Data: 100 states x 50 draws x 2 horizons (10^4 entries).
    The PLP error is 2 N(0, 1) with 300 injected entries from {+inf, -inf,
    NaN, 37, -25, 1e9, -1e9, 22, -41}. None is in (10, 20), and the test
    asserts this. The real ``forecast_draws`` runs on a stub estimator and
    path. Tolerance: rtol 1e-13, atol 1e-14. The two paths differ in the
    summation order of at most M = 50 terms (bound M u = 5.5e-15 relative,
    with u the unit round-off). They also differ in the round trip
    ``(truth + diff) - truth`` of the unclipped entries (at most
    2 u |truth| <= 1e-15 absolute for each entry, averaged). The stored CP
    errors are the same in both paths.
    """
    n_states, n_draws, horizons, ref = 100, 50, np.array([1, 2]), 2
    rng = np.random.default_rng(2002)
    diff = 2.0 * rng.standard_normal((n_states * n_draws, 2))
    special = np.array(
        [np.inf, -np.inf, np.nan, 37.0, -25.0, 1e9, -1e9, 22.0, -41.0]
    )
    where = rng.choice(diff.size, size=300, replace=False)
    diff.reshape(-1)[where] = special[np.arange(300) % len(special)]
    finite = diff[np.isfinite(diff)]
    assert not np.any(
        (np.abs(finite) > 10.0) & (np.abs(finite) < 20.0)
    )  # premise: none in (L, 2L)
    setup, library, noise, rows, _ = _fake_world(
        diff, horizons, n_states, n_draws
    )
    batch = forecast_draws(
        setup, library, "test", rows, noise, horizons, reference_horizon=ref
    )
    moments = ensemble_moments(
        setup, library, "test", noise, horizons, reference_horizon=ref
    )
    assert np.abs(batch.cp_err).max() < LEVEL  # H-CP holds in the fixture
    assert (
        moments.clip_cross_ref is not None
        and moments.handled[:, 4:6].sum() > 100
    )
    after = perturb.perturb_moments(moments, 1, n_draws)
    raw = diff.reshape(n_states, n_draws, 2)
    _, plp2, _ = clip_errors(
        batch.cp_err, raw, np.zeros((n_states, 1, 2)), clip=20.0
    )
    ref_sq = (plp2[:, :, 1] ** 2).mean(axis=1)
    ref_cross = (batch.cp_err[:, :, 1] * plp2[:, :, 1]).mean(axis=1)
    np.testing.assert_allclose(
        after.sq_plp[:, 1], ref_sq, rtol=1e-13, atol=1e-14
    )
    np.testing.assert_allclose(
        after.cross[:, 1], ref_cross, rtol=1e-13, atol=1e-14
    )
    assert (
        after.sq_plp[:, 0].tobytes() == moments.sq_plp[:, 0].tobytes()
    )  # the other horizon: bitwise
    assert after.cross[:, 0].tobytes() == moments.cross[:, 0].tobytes()


def test_t11_forecast_draws_signs_and_chi_are_consistent_with_the_counts() -> (
    None
):
    """Check that the clip signs and cross terms agree with the clip counts.

    The check uses ``clip_sign_ref`` and ``clip_cross_ref`` on the planned
    ``forecast_draws`` fixture.

    Reference: the plan of that fixture, read off by hand. 4 states x 3 draws,
    horizons (1, 2, 3), H_ref = 2. PLP error plan (flat row = 3 state + draw):
    row 0 col 1 = +inf (state 0, draw 0, sign +1), row 1 col 1 = -25 (state 0,
    draw 1, sign -1), row 1 col 0 = NaN (not at H_ref), row 5 col 2 = 12 (not at
    H_ref), row 9 col 1 = -10.0 exactly (not a clip), row 10 col 1 = 11 (state
    3, draw 1, sign +1). So ``clip_sign_ref`` = [[1, -1, 0], [0, 0, 0], [0, 0,
    0], [0, 1, 0]] (int8) and sum |sign| per state = the two ``handled`` H_ref
    columns = [2, 0, 0, 1]. chi_i = (1/3) sum sign e_C over the clipped draws,
    with e_C the returned CP errors at H_ref. Tolerance: exact (``==``),
    because at most two nonzero terms are added in the same order as the loop.
    """
    n_states, n_draws, horizons = 4, 3, np.array([1, 2, 3])
    diff = np.zeros((12, 3))
    diff[0, 1], diff[1, 1], diff[1, 0], diff[5, 2], diff[9, 1], diff[10, 1] = (
        np.inf,
        -25.0,
        np.nan,
        12.0,
        -10.0,
        11.0,
    )
    setup, library, noise, rows, _ = _fake_world(
        diff, horizons, n_states, n_draws
    )
    batch = forecast_draws(
        setup, library, "test", rows, noise, horizons, reference_horizon=2
    )
    expected = np.array(
        [[1, -1, 0], [0, 0, 0], [0, 0, 0], [0, 1, 0]], dtype=np.int8
    )
    assert (
        batch.clip_sign_ref.dtype == np.int8
        and batch.clip_sign_ref.shape == (4, 3)
    )
    np.testing.assert_array_equal(batch.clip_sign_ref, expected)
    np.testing.assert_array_equal(
        np.abs(batch.clip_sign_ref).sum(axis=1),
        perturb.clipped_draws(batch.handled),
    )
    assert perturb.clipped_draws(batch.handled).tolist() == [2, 0, 0, 1]
    e_c = batch.cp_err[:, :, 1]
    chi = [
        (1.0 * e_c[0, 0] + -1.0 * e_c[0, 1]) / 3,
        0.0,
        0.0,
        1.0 * e_c[3, 1] / 3,
    ]
    moments = ensemble_moments(
        setup, library, "test", noise, horizons, reference_horizon=2
    )
    assert moments.clip_cross_ref.tolist() == chi
    np.testing.assert_array_equal(moments.handled, batch.handled)
    part = moments.subset(np.array([3, 0]))
    assert part.clip_cross_ref.tolist() == [chi[3], chi[0]]
    plain = forecast_draws(
        setup, library, "test", rows, noise, horizons
    )  # no reference horizon
    assert plain.clip_sign_ref is None
    assert (
        ensemble_moments(setup, library, "test", noise, horizons).clip_cross_ref
        is None
    )


def test_t11_evaluation_draws_carry_and_subset_the_sign_array(
    monkeypatch,
) -> None:
    """Check the sign array of the evaluation draws.

    ``clip_sign_ref`` is stacked for any chunking, sliced by ``subset``, and
    None when the batches carry none.

    Reference: planned signs (random ints from ``np.random.default_rng(91)``
    mapped to -1, 0, 1) that a stub ``forecast_draws`` returns. The expected
    array is the plan itself. Tolerance: exact.
    """
    from lpcstudy.evaluation import draws
    from lpcstudy.evaluation import scoring as evaluation
    from lpcstudy.evaluation import moments as forecast_moments

    n_states, n_draws, dim, n_hor = 6, 4, 2, 3
    rng = np.random.default_rng(91)
    sign = (rng.integers(0, 3, size=(n_states, n_draws)) - 1).astype(np.int8)
    cp = rng.standard_normal((n_states, n_draws, n_hor))
    plp = rng.standard_normal((n_states, n_draws, n_hor))
    handled = np.zeros((n_states, len(DRAW_COUNTERS)), dtype=np.int64)
    handled[:, 4] = (sign > 0).sum(axis=1)
    handled[:, 5] = (sign < 0).sum(axis=1)
    state = {"with_sign": True}

    def fake(
        setup,
        library,
        split,
        rows,
        unit_noise,
        horizons,
        reference_horizon=None,
    ):
        batch = _planned_batch(
            cp[rows],
            plp[rows],
            sign[rows] if state["with_sign"] else None,
            handled[rows].copy(),
        )
        batch.est_states = np.stack(
            [
                np.arange(len(rows) * n_draws, dtype=float).reshape(
                    len(rows), n_draws
                ),
                np.zeros((len(rows), n_draws)),
            ],
            axis=-1,
        )
        batch.inputs = unit_noise
        batch.analog_vecs = np.zeros((len(rows), n_draws, dim))
        return batch

    monkeypatch.setattr(forecast_moments, "forecast_draws", fake)
    monkeypatch.setattr(evaluation, "forecast_draws", fake)
    monkeypatch.setattr(draws, "forecast_draws", fake)
    gains = np.ones((n_states * n_draws, 5))
    setup = SimpleNamespace(
        noise=0.01,
        n_analogs=1,
        amplification=lambda steps: (lambda states: gains[: len(states)]),
    )
    library = SimpleNamespace(
        query=lambda v, k: (
            np.zeros((len(v), k), dtype=np.int64),
            np.zeros((len(v), k)),
        ),
        analog_vectors=lambda idx: np.zeros((len(idx), dim)),
    )
    args = (
        setup,
        library,
        "test",
        np.zeros((n_states, n_draws, dim)),
        np.zeros((n_states, n_draws, 5)),
        np.array([1, 3, 5]),
        4,
        np.zeros((n_states, n_draws, 3, dim)),
    )
    for chunk in (4, 10**6):
        out = evaluation_draws(*args, chunk_traj=chunk, reference_horizon=3)
        np.testing.assert_array_equal(out.clip_sign_ref, sign)
    np.testing.assert_array_equal(
        out.subset(np.array([4, 0])).clip_sign_ref, sign[[4, 0]]
    )
    state["with_sign"] = False
    assert evaluation_draws(*args, reference_horizon=3).clip_sign_ref is None


# The increment formulas.
def test_t3_hybrid_squared_error_is_not_bounded_by_three_h_squared() -> None:
    """Check that one hybrid draw gains 50, more than a bound of 3 h^2 allows.

    For w = 1/2, e_C = -5 and raw e_P = +inf, the squared hybrid error h^2
    goes from 6.25 to 56.25, a change of 50.

    Reference: hand arithmetic and the closed form of the plan,
    3 (1 - w)^2 L^2 + 2 w (1 - w) sigma L e_C = 3 (0.25) 100 + 2 (0.25) 10 (-5)
    = 75 - 25 = 50. This is 8 h^2, so ``3 s`` is not a bound for a hybrid.
    Tolerance: exact, because all values are dyadic.
    """
    cp, plp = np.array([[-5.0]]), np.array(
        [[LEVEL]]
    )  # the stored error of a +inf PLP forecast
    sign = np.array([[1]], dtype=np.int8)
    weight = np.array([[0.5]])
    before = perturb.rule_state_mse(weight, cp, plp)[0]
    after = perturb.rule_state_mse(
        weight, cp, perturb.perturb_errors(plp, sign)
    )[0]
    assert (before, after) == (6.25, 56.25)
    assert (
        after - before
        == 50.0
        == 3 * 0.25 * 100.0 + 2 * 0.5 * 0.5 * 10.0 * -5.0
        == 8 * before
    )


def test_t4_global_and_regime_weights_equal_exact_rationals() -> None:
    """Check that the A2 and A5 weights under P2 equal exact rationals.

    A prime (A2', A5') marks a weight under P2. The check runs on the two
    states of the moment test (test_t1) plus a third state.

    Reference: the raw entries clipped at 2L by hand, every moment as an exact
    rational (``Fraction`` of dyadic floats), then ``clip(sum b / sum c, 0, 1)``
    with ``b = E e_P^2 - E e_C e_P`` and
    ``c = E e_C^2 + E e_P^2 - 2 E e_C e_P``. This is the definition of the
    pooled weight, Theorem P3(a), proposal_and_methods_v3.md. States 0 and 1
    are those of test_t1 (E e_C^2 = 0.25, 0.0625). State 2 has e_C = 8 and
    e_P = 0.5 four times (E e_C^2 = 64, E e_P^2 = 0.25, E e_C e_P = 4, no
    clip). Tolerance: 2 ulp. Every moment is dyadic, so the sums are exact in
    float64 and only the one division rounds (0.5 ulp).
    """
    e_c = [[0.5] * 4, [0.25] * 4, [8.0] * 4]
    e_p = [[0.25, 0.25, 0.25, LEVEL], [-0.5, -0.5, -0.5, -LEVEL], [0.5] * 4]
    e_p2 = [[0.25, 0.25, 0.25, 20.0], [-0.5, -0.5, -0.5, -20.0], [0.5] * 4]

    def moment(rows):
        return [sum(Fraction(x) for x in r) / 4 for r in rows]

    def exact(members):
        sq_c = moment([[Fraction(x) ** 2 for x in r] for r in e_c])
        sq_p = moment([[Fraction(x) ** 2 for x in r] for r in e_p2])
        cross = moment(
            [
                [Fraction(a) * Fraction(b) for a, b in zip(rc, rp)]
                for rc, rp in zip(e_c, e_p2)
            ]
        )
        num = sum(sq_p[i] - cross[i] for i in members)
        den = sum(sq_c[i] + sq_p[i] - 2 * cross[i] for i in members)
        return float(min(max(num / den, Fraction(0)), Fraction(1)))

    sq_cp = [0.25, 0.0625, 64.0]
    sq_plp = [25.046875, 25.1875, 0.25]  # at L, by hand (test_t1)
    cross = [1.34375, -0.71875, 4.0]
    moments = _moments(
        sq_cp,
        sq_plp,
        cross,
        _handled([0, 1, 0], [1, 0, 0]),
        [0.125, -0.0625, 0.0],
    )
    after = perturb.perturb_moments(moments, 0, 4)
    pool = [
        (global_weight(after)[0], exact([0, 1, 2])),
        (
            regime_weight(after, np.array([0, 2, 2]))[0],
            exact([0, 2, 2]),
        ),  # a state with two draws
        (regime_weight(after, np.array([0, 1]))[0], exact([0, 1])),
    ]
    for code, reference in pool:
        assert abs(code - reference) <= 2 * np.spacing(reference), (
            code,
            reference,
        )
    assert (
        0.0 < pool[0][1] < 1.0 and 0.0 < pool[1][1] < 1.0
    )  # interior cases, not both at a clip
    assert (
        pool[2][1] == 1.0
    )  # test_t1 states alone: sum b / sum c = 198.984375 / 198.046875 > 1


def test_t5_h1b_increment_for_one_clipped_draw_at_m_200_is_one_and_a_half() -> (
    None
):
    """Check that one clipped draw at M = 200 adds exactly 1.5 to E e_P^2.

    This is the H1b path, "PLP error = seed x amplifier" (v3, section 2). The
    increment is 3 L^2 q / M with q = 1.

    Reference: 3 * 100 * 1 / 200 = 1.5 by hand. E e_P^2 goes from 4.0 to 5.5,
    exact in binary. A state with q = 0 gets + 0.0 (bitwise unchanged). The
    first moment and the other column do not change.
    """
    moments = _moments(
        [1.0, 1.0], [4.0, 4.0], [0.0, 0.0], _handled([0, 1], [0, 0]), [0.0, 0.0]
    )
    after = perturb.perturb_moments(moments, 0, 200)
    assert after.sq_plp[:, 0].tolist() == [4.0, 5.5]
    assert after.sq_plp[0, 0].tobytes() == moments.sq_plp[0, 0].tobytes()
    assert after.cross[:, 0].tolist() == [0.0, 0.0]


def test_perturb_moments_refuses_moments_without_the_arrays() -> None:
    """Make sure that moments without the clip arrays raise an error.

    Such moments must not pass as "no clip". The arrays are ``handled`` and
    ``clip_cross_ref``. The moments are built by hand.
    """
    with pytest.raises(ValueError, match="clip_cross_ref"):
        perturb.perturb_moments(
            _moments([1.0], [1.0], [0.0], _handled([0], [0]), None), 0, 4
        )
    with pytest.raises(ValueError, match="handled"):
        perturb.perturb_moments(
            _moments([1.0], [1.0], [0.0], None, [0.0]), 0, 4
        )


# The flag rule and the median bound.
def test_t7_flag_edge_is_exact_and_degenerate_intervals_are_handled() -> None:
    """Check the flag rule at its edge and for degenerate intervals.

    The cases are a changed verdict, hw = 0 and an infinite bound.

    Reference: hand arithmetic.

    - (delta, lo, hi) = (0.0625, -0.625, 0.625): hw = 0.625 and
      10 * 0.0625 = 0.625 exactly, so the strict inequality is False.
    - With ``nextafter(0.0625, 1)``, it is True. -delta behaves as +delta.
    - hw = 0 and delta != 0 gives True (10 |delta| > 0). delta = 0 gives False.
    - hi = +inf leaves only the verdict clause and no ratio.
    - A changed verdict flags with delta = 0.

    The ratio is |delta| / hw, None when hw is 0 or not finite. Tolerance:
    exact.
    """
    edge = (-0.625, 0.625)
    assert error_clip_entries.flag_rule(0.0625, *edge, "pass", "pass") == (
        False,
        0.1,
    )
    above = math.nextafter(0.0625, 1.0)
    assert error_clip_entries.flag_rule(above, *edge, "pass", "pass")[0] is True
    assert (
        error_clip_entries.flag_rule(-0.0625, *edge, "pass", "pass")[0] is False
    )
    assert (
        error_clip_entries.flag_rule(-above, *edge, "pass", "pass")[0] is True
    )
    assert error_clip_entries.flag_rule(1e-300, 1.0, 1.0, "pass", "pass") == (
        True,
        None,
    )  # hw = 0, delta != 0
    assert error_clip_entries.flag_rule(0.0, 1.0, 1.0, "pass", "pass") == (
        False,
        None,
    )
    assert error_clip_entries.flag_rule(0.0, *edge, "pass", "inconclusive") == (
        True,
        0.0,
    )
    assert error_clip_entries.flag_rule(
        5.0, -math.inf, math.inf, "pass", "pass"
    ) == (
        False,
        None,
    )  # only clause 2
    assert error_clip_entries.flag_rule(5.0, 0.0, math.inf, "pass", "fail") == (
        True,
        None,
    )


def test_part_entry_reports_what_cannot_be_computed() -> None:
    """Check that ``part_entry`` reports a part that it cannot compute.

    It never gives a False flag for such a part. T and T2 are the statistic
    at L and under P2. If one of them is absent or not finite, the entry is
    ``not_computed`` with a reason and no flag.

    Reference: section 4 of the plan ("T or T2 not finite, or the part is not
    computable: status = not_computed, flag absent: visible, not False").
    Tolerance: exact.
    """
    good = error_clip_entries.part_entry(
        1.0, [0.5, 1.5], "pass", 1.25, [0.6, 1.6], "pass", 3
    )
    assert good == {
        "status": "computed",
        "reason": None,
        "delta": 0.25,
        "ratio": 0.5,
        "flag": True,
        "verdict_2L": "pass",
        "n_clipped_inputs": 3,
    }
    for args in (
        (None, None, "inconclusive", 1.0, [0, 1], "pass"),
        (math.nan, [0, 1], "inconclusive", 1.0, [0, 1], "pass"),
        (1.0, [0, 1], "pass", math.inf, [0, 1], "pass"),
        (1.0, [0, 1], "pass", None, None, "pass"),
    ):
        entry = error_clip_entries.part_entry(*args, 0)
        assert (
            entry["status"] == "not_computed"
            and entry["reason"]
            and entry["flag"] is None
        )
        assert entry["delta"] is None and entry["verdict_2L"] is None
    assert (
        error_clip_entries.aggregate_flag({"a": good, "b": entry}) is True
    )  # a fired part decides
    unfired = error_clip_entries.part_entry(
        1.0, [0.0, 2.0], "pass", 1.0, [0.0, 2.0], "pass", 0
    )
    assert (
        unfired["flag"] is False
        and error_clip_entries.part_state(unfired) == "none"
    )
    assert (
        error_clip_entries.aggregate_flag({"a": unfired, "b": entry}) is None
    )  # not computed is not False
    assert error_clip_entries.aggregate_flag({"a": unfired}) is False


def test_t12_median_bound_by_hand_and_by_brute_force() -> None:
    """Check the bound on the median by hand and by enumeration.

    The bound is for the case where ``a`` of the ``n`` values ``d`` change.

    Reference:

    - (a) d = [-1, 0, 1, 2, 3], a = 1: median d(3) = 1, limits d(2) = 0 and
      d(4) = 2, so the bound is 1.
    - (b) even n = 6: d = [0, 1, 2, 4, 7, 11], a = 1: median (2 + 4) / 2 = 3,
      limits (1 + 2) / 2 = 1.5 and (4 + 7) / 2 = 5.5, so the bound is
      max(1.5, 2.5) = 2.5.
    - (c) a > m with the range limits +-2: d = [-1.5, -1, -0.5], a = 2:
      median -1. The lower index 0 is the limit -2 and the upper index 4 is
      the limit +2, so the bound is 2 - (-1) = 3. a = 0 gives 0.
    - (d) enumeration: for random d in [-2, 2] with n <= 7 and a <= 3, the
      bound equals the largest |median change| over every choice of at most
      a positions replaced by -2 or +2. The extremes are sufficient, because
      the median is monotone in each value.

    Tolerance: exact. The arithmetic is on short dyadic or random floats with
    the same order statistics, so there is no rounding difference.
    """
    assert (
        error_clip_entries.median_bound(np.array([-1.0, 0.0, 1.0, 2.0, 3.0]), 1)
        == 1.0
    )
    assert (
        error_clip_entries.median_bound(
            np.array([11.0, 0.0, 7.0, 1.0, 4.0, 2.0]), 1
        )
        == 2.5
    )
    assert (
        error_clip_entries.median_bound(np.array([-1.5, -1.0, -0.5]), 2) == 3.0
    )
    assert (
        error_clip_entries.median_bound(np.array([-1.5, -1.0, -0.5]), 0) == 0.0
    )
    import itertools

    rng = np.random.default_rng(1212)
    for _ in range(40):
        n = int(rng.integers(1, 8))
        a = int(rng.integers(0, 4))
        d = rng.uniform(-2.0, 2.0, n)
        best = 0.0
        for k in range(min(a, n) + 1):
            for positions in itertools.combinations(range(n), k):
                for values in itertools.product((-2.0, 2.0), repeat=k):
                    changed = d.copy()
                    changed[list(positions)] = values
                    best = max(
                        best,
                        abs(float(np.median(changed)) - float(np.median(d))),
                    )
        assert error_clip_entries.median_bound(d, a) == pytest.approx(
            best, rel=0, abs=1e-15
        ), (
            d,
            a,
        )
    with pytest.raises(ValueError):
        error_clip_entries.median_bound(np.array([0.0, math.nan]), 1)
    with pytest.raises(ValueError):
        error_clip_entries.median_bound(np.array([]), 1)


def test_bound_entry_flags_ten_times_the_bound_and_refuses_infinite() -> None:
    """Check that ``bound_entry`` flags if and only if 10 * bound > hw.

    The rule has no verdict clause. The inequality is strict and multiplied
    out.

    Reference: hw = 0.625 from the interval [-0.625, 0.625]. The bound 0.0625
    gives False (10 * 0.0625 == 0.625), and the next float gives True. An
    infinite half-width gives ``not_computed``, never False, because a bound
    has no verdict to compare. Tolerance: exact.
    """
    assert (
        error_clip_entries.bound_entry([-0.625, 0.625], 0.0625, 2)["flag"]
        is False
    )
    assert (
        error_clip_entries.bound_entry(
            [-0.625, 0.625], math.nextafter(0.0625, 1.0), 2
        )["flag"]
        is True
    )
    entry = error_clip_entries.bound_entry([-math.inf, 1.0], 0.0625, 2)
    assert entry["status"] == "not_computed" and entry["flag"] is None
    assert entry["delta_bound"] is None and "verdict_2L" not in entry
    assert (
        error_clip_entries.bound_entry(None, 0.1, 0)["status"] == "not_computed"
    )


# Recomputed verdicts.
def _config(**changes):
    """Return the smoke configuration with a short bootstrap.

    The verdict rules are those of every preset.
    """
    return dataclasses.replace(
        SMOKE, bootstrap_resamples=40, bootstrap_block=5, **changes
    )


def test_t8_h3c_flips_when_one_clipped_draw_doubles() -> None:
    """Check that H3c changes from pass to fail when one clipped draw doubles.

    H3c is "a few regimes cost almost nothing against the closed form" (v3,
    section 2). There are 60 identical states and E = 2 draws. The ratio
    41 / 42.25 (pass) becomes 116 / 61 (fail).

    Reference: hand arithmetic. Draw 0: e_C = 0, e_P = +10 (clipped, sign +1);
    draw 1: e_C = 8, e_P = 0. A5 has w = 1/2: draw 0 h = 5 -> 25, draw 1 h = 4
    -> 16, mean 20.5; A4 has w = 3/4: draw 0 h = 2.5 -> 6.25, draw 1 h = 6 ->
    36, mean 21.125; ratio 20.5 / 21.125 = 41 / 42.25 = 0.9704 (<= 1.05, pass).
    At 20: A5 h = 10 -> 100, mean 58; A4 h = 5 -> 25, mean 30.5; ratio 58 / 30.5
    = 116 / 61 = 1.9016 (fail). The 60 states are identical, so every resample
    equals the estimate and the intervals are degenerate (hw = 0). The first
    clause then reads delta != 0. Tolerance: 2 ulp, for one division of exact
    dyadic sums.
    """
    n = 60
    cp = np.tile([0.0, 8.0], (n, 1))
    plp = np.tile([LEVEL, 0.0], (n, 1))
    sign = np.tile(np.array([1, 0], dtype=np.int8), (n, 1))
    config = _config()
    w5, w4 = np.full((n, 2), 0.5), np.full((n, 2), 0.75)
    a5, a4 = perturb.rule_state_mse(w5, cp, plp), perturb.rule_state_mse(
        w4, cp, plp
    )
    original = h3c_ratio(a5, a4, config, "mini")
    assert abs(original["A5_over_A4_mse"] - 41 / 42.25) <= 2 * np.spacing(
        41 / 42.25
    )
    assert (
        original["verdict"] == "pass" and original["ci"][0] == original["ci"][1]
    )
    plp2 = perturb.perturb_errors(plp, sign)
    entry = criteria.h3c_part(
        original,
        perturb.rule_state_mse(w5, cp, plp2),
        perturb.rule_state_mse(w4, cp, plp2),
        config,
        "mini",
        n,
    )
    assert entry["status"] == "computed" and entry["flag"] is True
    assert entry["verdict_2L"] == "fail" and entry["ratio"] is None  # hw = 0
    assert abs(entry["delta"] - (116 / 61 - 41 / 42.25)) <= 4 * np.spacing(2.0)
    # the same arrays with no clipped entry: delta is 0.0 exactly, the
    # verdict is the same, no flag
    null = criteria.h3c_part(original, a5, a4, config, "mini", 0)
    assert (
        null["delta"] == 0.0
        and null["verdict_2L"] == "pass"
        and null["flag"] is False
    )


def _h2c_fixture(n: int, cal_cp: np.ndarray, cal_plp: np.ndarray, config):
    """Build scores for H2c: 60 states, given calibration H_ref errors."""
    rng = np.random.default_rng(909)
    base = 1.0 + 0.1 * rng.standard_normal(n)
    mse = {
        "A4": base,
        "A2": base + 0.2,
        "A0": base + 0.3,
        "A1": base + 0.4,
        "A4o": base + 0.1,
    }
    scores = {k: SimpleNamespace(state_mse_ref=v) for k, v in mse.items()}
    calibration = SimpleNamespace(
        evals=SimpleNamespace(
            horizons=np.array([config.reference_horizon]),
            cp_err=cal_cp[:, :, None],
            plp_err=cal_plp[:, :, None],
        )
    )
    return mse, scores, calibration


def test_t9_h2c_best_single_changes_at_twice_the_level() -> None:
    """Check the H2c part when the better single forecaster changes at 2L.

    H2c is "the closed-form allocator beats a global weight and the better
    single forecaster" (v3, section 2). The better single forecaster is
    chosen on the calibration split. When it changes, the part says so and
    does not compare different rules.

    Reference: hand arithmetic. Calibration split, 60 states x 2 draws at H_ref:
    e_C = 1.7 everywhere, so A0 has MSE 1.7^2 = 2.89; e_P = 0.9 except one
    clipped draw (stored 10, sign +1), so A1 has MSE (119 * 0.81 + 100) / 120 =
    1.6366 < 2.89 and the better single forecaster is A1. At 20 the clipped draw
    adds 3 * 100 / 120 = 2.5 to A1: 4.1366 > 2.89, so the better single
    forecaster becomes A0 (the two MSEs are closer than the increment). Part 2
    then has delta None, flag True and reason "best single changes at 2L". The
    first part is computed as usual, with delta 0.0 because its test errors
    are the same. ``best_single_2L`` is "A0" and the flag of the criterion is
    True. With no clipped calibration draw, the better single forecaster does
    not change, and the second part is an ordinary entry with delta 0.0.
    Tolerance: exact (strings, booleans, 0.0).
    """
    n, config = 60, _config()
    cal_cp = np.full((n, 2), 1.7)
    cal_plp = np.full((n, 2), 0.9)
    cal_plp[0, 0] = LEVEL
    sign = np.zeros((n, 2), dtype=np.int8)
    sign[0, 0] = 1
    mse, scores, calibration = _h2c_fixture(n, cal_cp, cal_plp, config)
    original = h2c_state_dependence(scores, calibration, config, "mini")
    assert original["best_single"] == "A1"
    shifted = SimpleNamespace(
        evals=SimpleNamespace(
            horizons=calibration.evals.horizons,
            cp_err=calibration.evals.cp_err,
            plp_err=(cal_plp + LEVEL * sign)[:, :, None],
        )
    )
    counts = {"A4_minus_A2": 5, "A4_minus_A1": 3}
    out = criteria.h2c_parts(original, mse, shifted, config, "mini", counts)
    assert out["best_single_2L"] == "A0" and out["flag"] is True
    part = out["parts"]["A4_minus_A1"]
    assert (
        part["delta"] is None
        and part["flag"] is True
        and part["status"] == "computed"
    )
    assert (
        part["reason"] == "best single changes at 2L"
        and part["verdict_2L"] is None
    )
    assert part["n_clipped_inputs"] == 3
    assert out["parts"]["A4_minus_A2"]["status"] == "computed"
    assert (
        out["parts"]["A4_minus_A2"]["delta"] == 0.0
    )  # the test errors are unchanged here
    null = criteria.h2c_parts(
        original, mse, calibration, config, "mini", counts
    )
    assert null["best_single_2L"] == "A1" and null["flag"] is False
    assert null["parts"]["A4_minus_A1"]["delta"] == 0.0
    assert (
        null["parts"]["A4_minus_A1"]["verdict_2L"]
        == original["A4_minus_A1"]["verdict"]
    )


# The brute-force world.
# Horizons 1..16, H_ref = 4 steps (steps_per_lyapunov 4), oracle draws M,
# evaluation draws E, states.
H, REF_STEP, M, E, N, LT = 16, 4, 20, 2, 60, 4
# Raw PLP errors that the clip stores as +-10: non-finite or beyond 2L = 20
# (never in (10, 20)).
SPECIALS = np.array(
    [np.inf, -np.inf, np.nan, 37.0, -25.0, 1e9, -1e9, 22.0, -41.0]
)
# The sweep cells other than the core cell ``(0.01, 10000)`` (library sweep)
# ...
SWEEP_KEYS = [
    (0.02, 1000),
    (0.02, 100000),
    (0.01, 1000),
    (0.01, 100000),
    (0.02, 10000),
]
# ... and the noise cells other than the core (0.01), which is the core cell's
# own test moments.
NOISE_KEYS = {0.02: (0.02, 10000), 0.05: (0.05, 10000)}


def _world_config():
    return dataclasses.replace(
        SMOKE,
        steps_per_lyapunov=LT,
        n_oracle_draws=M,
        n_eval_draws=E,
        bootstrap_resamples=60,
        bootstrap_block=5,
    )


def _raw(rng, n_draws: int, inject: int, extra: int = 0, cp_inject: int = 0):
    """Build raw CP and PLP errors, below 10, plus injected values.

    The shape is ``(N, n_draws, H)``.

    A third of the states have a PLP error much smaller than the CP error (w* =
    0), a tenth have a PLP error 1.6 times the CP error (w* = 1), and the rest
    have an interior optimum. ``inject`` states get 1 or 2 special PLP entries
    at H_ref. ``extra`` states get one special entry at horizon 10 (clipped,
    away from H_ref). ``cp_inject`` states get a CP error of 12, which trips
    the CP clip sentinel.
    """
    scale = 0.3 + 0.05 * np.arange(H)
    cp = 0.7 * scale * rng.standard_normal((N, n_draws, H))
    kind = rng.choice(3, size=N, p=[0.3, 0.1, 0.6])[:, None, None]
    slope = np.where(kind == 0, 0.3, np.where(kind == 1, 1.6, 0.5))
    own = np.where(kind == 0, 0.1, np.where(kind == 1, 0.05, 0.6))
    plp = slope * cp + own * scale * rng.standard_normal((N, n_draws, H))
    assert np.abs(cp).max() < LEVEL and np.abs(plp).max() < LEVEL
    states = rng.choice(N, size=inject + extra + cp_inject, replace=False)
    for k, i in enumerate(states[:inject]):
        for j in range(1 + k % 2):
            plp[i, (3 * k + j) % n_draws, REF_STEP - 1] = SPECIALS[
                (k + j) % len(SPECIALS)
            ]
    for k, i in enumerate(states[inject : inject + extra]):
        plp[i, k % n_draws, 9] = SPECIALS[k % len(SPECIALS)]
    for i in states[inject + extra :]:
        cp[i, 0, 5] = 12.0
    return cp, plp


def _clip_arrays(masks, plp_err, ref: int = REF_STEP - 1):
    """Build the clip arrays of a world at L.

    The arrays are ``handled`` (the two H_ref columns), the signs and the entry
    totals.

    This is the fixture builder. The tests test_t1 and test_t11 test the
    production derivation.
    """
    n = len(plp_err)
    handled = np.zeros((n, len(DRAW_COUNTERS)), dtype=np.int64)
    handled[:, DRAW_COLUMN["error_clips_plp_href"]] = masks.plp[:, :, ref].sum(
        axis=1
    )
    handled[:, DRAW_COLUMN["error_clips_nonfinite_href"]] = masks.nonfinite[
        :, :, ref
    ].sum(axis=1)
    clipped = masks.plp[:, :, ref] | masks.nonfinite[:, :, ref]
    sign = np.where(clipped, np.sign(plp_err[:, :, ref]), 0.0).astype(np.int8)
    counts = masks.counts()
    return handled, sign, {k: counts[k] for k in ENTRY_COUNTERS}


def _moments_from(cp_err, plp_err, masks, seeds, ref: int = REF_STEP - 1):
    """Form moments of errors ``(n, M, nH)`` as ``ensemble_moments`` does.

    The clip arrays are included if ``masks`` is given.
    """
    corr, cp_const, plp_const = draw_correlation(cp_err, plp_err)
    handled = np.zeros((len(cp_err), len(DRAW_COUNTERS)), dtype=np.int64)
    chi = entries = None
    if masks is not None:
        handled, sign, entries = _clip_arrays(masks, plp_err, ref)
        chi = (sign * cp_err[:, :, ref]).mean(axis=1)
    return EnsembleMoments(
        horizons=np.arange(1, cp_err.shape[2] + 1),
        mean_cp=cp_err.mean(axis=1),
        mean_plp=plp_err.mean(axis=1),
        sq_cp=(cp_err**2).mean(axis=1),
        sq_plp=(plp_err**2).mean(axis=1),
        cross=(cp_err * plp_err).mean(axis=1),
        analog_seed=seeds[0],
        est_seed=seeds[1],
        noise_sens=seeds[2],
        err_corr=corr,
        cp_constant=cp_const,
        plp_constant=plp_const,
        handled=handled,
        clip_entries=entries,
        clip_cross_ref=chi,
    )


def _evals_from(feats, cp_err, plp_err, masks, ref: int = REF_STEP - 1):
    """Build evaluation draws ``(n, E, nH)`` with the profile features.

    The features are those that ``deployable_profile`` reads.
    """
    distance, est_nu, growth, noise_sens, verify = feats
    n, n_draws, n_hor = cp_err.shape
    handled = np.zeros((n, len(DRAW_COUNTERS)), dtype=np.int64)
    sign = entries = None
    if masks is not None:
        handled, sign, entries = _clip_arrays(masks, plp_err, ref)
    return EvaluationDraws(
        horizons=np.arange(1, n_hor + 1),
        cp_err=cp_err,
        plp_err=plp_err,
        verify_noise=verify,
        distance=distance,
        est_nu=est_nu,
        growth_proxy=growth,
        gain_proxy=np.ones((n, n_draws, n_hor)),
        inputs=np.zeros((n, n_draws, 2)),
        noise_sens=noise_sens,
        handled=handled,
        clip_entries=entries,
        clip_sign_ref=sign,
    )


def _world(
    seed: int,
    inject: bool = True,
    cp_inject: int = 0,
    with_reference: bool = True,
    oracle_only: bool = False,
):
    """Build a miniature core cell and the 20 sigma_x reference world.

    The cell uses the production fitting steps. It has three splits of 60
    states (oracle draws M = 20, evaluation draws E = 2, horizons 1 to 16,
    H_ref = 4 steps). A regime tree is fitted once on the construction states
    of the world at L. The cell has an A3 allocator with fixed random weights,
    and the production ``global_weight``, ``calibrate_regimes``,
    ``rule_weights`` and ``score_rules`` at L. It also has the production
    analysis function of every criterion, and six sweep cells for H2b and
    H2e. With ``with_reference``, the function builds the same cell on errors
    clipped at 20 from the raw values. The tree, proxies, A3 weights, seeds
    and bootstrap seeds stay fixed. This is the brute-force world.
    """
    rng = np.random.default_rng(seed)
    config = _world_config()
    n_inject = 6 if inject else 0
    splits = ("construction", "calibration", "test")
    # oracle_only: clips in the construction and calibration oracles and
    # nowhere else (see test_t15)
    raw = {
        s: _raw(
            rng,
            M,
            0 if oracle_only and s == "test" else n_inject,
            0 if oracle_only else (3 if inject else 0),
            cp_inject if s == "test" else 0,
        )
        for s in splits
    }
    eval_raw = {
        s: _raw(rng, E, 0 if oracle_only else (5 if inject else 0))
        for s in splits
    }
    seeds = {
        s: (0.2 + rng.random(N), 0.1 + rng.random(N), rng.random(N))
        for s in splits
    }
    feats = {
        s: (
            0.5 + rng.random((N, E)),
            0.5 + rng.random((N, E)),
            rng.random((N, E)),
            rng.random((N, E)),
            0.05 * rng.standard_normal((N, E, H)),
        )
        for s in splits
    }
    sweep_raw = {
        key: _raw(rng, M, 0 if oracle_only else (4 if inject else 0))
        for key in [*SWEEP_KEYS, NOISE_KEYS[0.05]]
    }
    gains = np.exp(0.3 * rng.standard_normal((N, H)))
    growth = 0.5 * rng.standard_normal(N)
    a3_fixed = rng.uniform(0.1, 0.9, (N, E, H))
    t_target = rng.standard_normal(N)
    truth = np.zeros((N, 1, H))
    proxies = ProfileProxies(
        SeedProxy(0.5, 0.5), SeedProxy(0.5, 0.5), nu_cap=5.0
    )
    predictor = SimpleNamespace(weights=lambda inputs, horizons: a3_fixed)
    horizons = np.arange(1, H + 1)
    col = REF_STEP - 1

    def at_level(level: float, masked: bool):
        moments, evals = {}, {}
        for s in splits:
            cp_err, plp_err, masks = clip_errors(*raw[s], truth, clip=level)
            moments[s] = _moments_from(
                cp_err, plp_err, masks if masked else None, seeds[s]
            )
            e_cp, e_plp, e_masks = clip_errors(*eval_raw[s], truth, clip=level)
            evals[s] = _evals_from(
                feats[s], e_cp, e_plp, e_masks if masked else None
            )
        sweep = {}
        for key, (cp, plp) in sweep_raw.items():
            cp_err, plp_err, masks = clip_errors(cp, plp, truth, clip=level)
            sweep[key] = _moments_from(
                cp_err, plp_err, masks if masked else None, seeds["test"]
            )
        sweep[(0.01, 10000)] = moments[
            "test"
        ]  # the core cell's own test moments
        return moments, evals, sweep

    moments_l, evals_l, sweep_l = at_level(LEVEL, True)
    profile = {
        s: deployable_profile(evals_l[s], proxies, 0.01, LT) for s in splits
    }
    tree = fit_regime_tree(
        profile["construction"],
        oracle_weight(moments_l["construction"])[:, col],
        t_target,
        3,
        config.seed,
    )

    def build(moments, evals, sweep):
        a2 = global_weight(moments["construction"])
        rmap = calibrate_regimes(
            tree,
            profile["calibration"],
            moments["calibration"],
            evals["calibration"],
            config.primary_threshold,
            a2,
        )
        rules = FittedRules(
            proxies=proxies,
            global_weights=a2,
            predictor=predictor,
            regimes={3: rmap},
            chosen_regimes=3,
        )
        test = SplitData(moments["test"], evals["test"])
        weights = rule_weights(rules, test, 0.01, config, horizons)
        scores = score_rules(
            weights, test, horizons, config, config.primary_threshold
        )
        cell_of = lambda key: SimpleNamespace(
            system="mini", splits={"test": SplitData(sweep[key], None)}
        )
        core_sub = cell_of(
            (0.01, 10000)
        )  # one object in both sweeps, as in run_system
        noise_cells = {
            0.01: core_sub,
            0.02: cell_of(NOISE_KEYS[0.02]),
            0.05: cell_of(NOISE_KEYS[0.05]),
        }
        library_cells = {
            (0.01, 10000): core_sub,
            **{key: cell_of(key) for key in SWEEP_KEYS},
        }
        cell = SimpleNamespace(
            system="mini",
            noise=0.01,
            library_size=10000,
            label="base",
            setup=SimpleNamespace(n_analogs=1),
            ctx=SimpleNamespace(spec=SimpleNamespace(dim=3)),
            splits={s: SplitData(moments[s], evals[s]) for s in splits},
            oracles={"test": SimpleNamespace(gains=gains, growth=growth)},
            horizons=horizons,
        )
        results = {
            "H1b": h1b_seed_amplifier(cell, config),
            "H1c": h1c_horizon_law(cell, config),
            "H2a": h2a_separation(cell, config),
            "H2b": h2b_knob_response(noise_cells, library_cells, config),
            "H2c": h2c_state_dependence(
                scores, cell.splits["calibration"], config, "mini"
            ),
            "H2d": h2d_empirical_comparison(scores, config, "mini"),
            "H2e": h2e_noise_matching(library_cells, config),
            "H3c": h3c_ratio(
                scores["A5"].state_mse_ref,
                scores["A4"].state_mse_ref,
                config,
                "mini",
            ),
        }
        return SimpleNamespace(
            config=config,
            cell=cell,
            rules=rules,
            weights=weights,
            scores=scores,
            noise_cells=noise_cells,
            library_cells=library_cells,
            results=results,
        )

    world = build(moments_l, evals_l, sweep_l)
    if with_reference:
        world.reference = build(*at_level(2 * LEVEL, False))
    return world


def _run(world):
    return error_clip_block.clip_sensitivity_block(
        ClipInputs(
            world.cell,
            world.rules,
            world.weights,
            world.scores,
            world.noise_cells,
            world.library_cells,
            world.results,
            world.config,
        )
    )


def _expected_part(
    old_estimate, old_ci, old_verdict, new_estimate, new_verdict
):
    """Return the entry that a part must have under the flag rule.

    The rule is written again here, so the code under test is not called.
    """
    delta = new_estimate - old_estimate
    half = (old_ci[1] - old_ci[0]) / 2.0
    return delta, (10.0 * abs(delta) > half) or new_verdict != old_verdict


def test_world_flags_equal_production_functions_at_twenty() -> None:
    """Check the parts against the brute-force world, clipped at 20.

    The test covers every tier-A part, the A2 and A5 shifts and the H2e bound.

    Reference (an independent algorithm): the production functions
    ``global_weight``, ``calibrate_regimes``, ``rule_weights``, ``score_rules``,
    ``h1b_seed_amplifier``, ``h2a_separation``, ``h2b_knob_response``,
    ``h2c_state_dependence``, ``h2d_empirical_comparison``, ``h3c_ratio`` run on
    a world whose errors were clipped at 20 sigma_x from the same raw values.
    No raw error lies in (10, 20), so the doubling P2 and a clip at 20 agree.
    The tree, proxies, A3 weights, seeds and bootstrap indices stay fixed. The
    flag is written again here as ``10 |delta| > hw`` or a changed verdict.

    Mini-world: 3 splits x 60 states, M = 20, E = 2, H_ref = 4. Each oracle
    split has 6 states with 1 to 2 clipped H_ref draws, each evaluation split
    has 5, and 3 states have a clip at a later horizon. Five sweep cells have
    4 clipped states each.

    Tolerance on delta: rtol 1e-9, atol 1e-12. The increment path and the
    direct path differ in summation order, about M u = 2e-15 relative for
    each moment. The condition number of the weight ratio multiplies this.
    It is at most 1e2, because the curvature of a state with a clipped draw
    is >= L^2 / M = 5. A mean over states and a bootstrap quantile follow,
    so the error is well below 1e-11, and 1e-9 leaves two orders of margin.
    Verdict strings and flags: exact. At least four parts must fire and at
    least one verdict must change. The test asserts these premises.
    """
    world = _world(1101)
    block = _run(world)
    ref, results = world.reference.results, world.results
    assert block["status"] == "computed" and block["reason"] is None
    hyp = block["by_hypothesis"]

    def check(
        entry, old_estimate, old_ci, old_verdict, new_estimate, new_verdict
    ):
        delta, flag = _expected_part(
            old_estimate, old_ci, old_verdict, new_estimate, new_verdict
        )
        assert entry["status"] == "computed", entry
        assert entry["delta"] == pytest.approx(
            delta, rel=1e-9, abs=1e-12
        ), entry
        assert entry["flag"] is flag, (entry, delta)
        assert entry["verdict_2L"] == new_verdict, entry
        return entry["flag"]

    fired = []
    h3c, h3c_ref = results["H3c"], ref["H3c"]
    fired.append(
        check(
            hyp["H3c"]["parts"]["A5_over_A4"],
            h3c["A5_over_A4_mse"],
            h3c["ci"],
            h3c["verdict"],
            h3c_ref["A5_over_A4_mse"],
            h3c_ref["verdict"],
        )
    )
    h2d, h2d_ref = results["H2d"], ref["H2d"]
    fired.append(
        check(
            hyp["H2d"]["parts"]["A4_over_A3"],
            h2d["in_distribution_excess"],
            h2d["ci"],
            h2d["verdict"],
            h2d_ref["in_distribution_excess"],
            h2d_ref["verdict"],
        )
    )
    h2c, h2c_ref = results["H2c"], ref["H2c"]
    assert (
        h2c_ref["best_single"] == h2c["best_single"]
    ), "premise: the best single does not change"
    assert hyp["H2c"]["best_single_2L"] == h2c_ref["best_single"]
    for name in ("A4_minus_A2", f"A4_minus_{h2c['best_single']}"):
        fired.append(
            check(
                hyp["H2c"]["parts"][name],
                h2c[name]["mean"],
                h2c[name]["ci"],
                h2c[name]["verdict"],
                h2c_ref[name]["mean"],
                h2c_ref[name]["verdict"],
            )
        )
    h1b, h1b_ref = results["H1b"], ref["H1b"]
    fired.append(
        check(
            hyp["H1b"]["parts"]["PLP"],
            h1b["PLP"]["slope"],
            h1b["PLP"]["ci"],
            h1b["verdict"],
            h1b_ref["PLP"]["slope"],
            h1b_ref["verdict"],
        )
    )
    h2a, h2a_ref = results["H2a"], ref["H2a"]
    assert set(h2a_ref["part_ii"]) == set(
        h2a["part_ii"]
    ), "premise: the parts of (ii) do not change"
    for name, part in h2a["part_ii"].items():
        fired.append(
            check(
                hyp["H2a"]["parts"][name],
                part["partial_corr"],
                part["ci"],
                part["verdict"],
                h2a_ref["part_ii"][name]["partial_corr"],
                h2a_ref["part_ii"][name]["verdict"],
            )
        )
    h2b, h2b_ref = results["H2b"], ref["H2b"]
    fired.append(
        check(
            hyp["H2b"]["parts"]["noise"],
            h2b["noise"]["mean_state_spearman"],
            h2b["noise"]["ci"],
            h2b["noise"]["verdict"],
            h2b_ref["noise"]["mean_state_spearman"],
            h2b_ref["noise"]["verdict"],
        )
    )
    fired.append(
        check(
            hyp["H2b"]["parts"]["library_change"],
            h2b["library_change"]["mean_change"],
            h2b["library_change"]["ci"],
            h2b["library_change"]["verdict"],
            h2b_ref["library_change"]["mean_change"],
            h2b_ref["library_change"]["verdict"],
        )
    )
    assert sum(fired) >= 4, f"premise: at least four parts fire, got {fired}"
    # the A2 and A5 shifts of the weight_shift leaf equal the reference
    # world's weights at H_ref
    col = REF_STEP - 1
    ref_rules = world.reference.rules
    assert block["weight_shift"]["A2"] == pytest.approx(
        ref_rules.global_weights[col] - world.rules.global_weights[col],
        rel=1e-9,
        abs=1e-12,
    )
    assert block["weight_shift"]["A5_max"] == pytest.approx(
        np.max(
            np.abs(
                ref_rules.regimes[3].weights[:, col]
                - world.rules.regimes[3].weights[:, col]
            )
        ),
        rel=1e-9,
        abs=1e-12,
    )
    assert (
        block["weight_shift"]["A5_max"] > 0.0
        and block["weight_shift"]["A2"] != 0.0
    )
    # H2e: the bound holds for the actual change of the median in the
    # reference world
    for rho, part in hyp["H2e"]["parts"].items():
        actual = abs(
            ref["H2e"]["by_noise"][rho]["median_change"]
            - results["H2e"]["by_noise"][rho]["median_change"]
        )
        assert (
            part["status"] == "computed"
            and part["delta_bound"] >= actual - 1e-12
        ), (rho, part)
        assert part["n_clipped_inputs"] > 0


def test_world_counts_shares_and_invariance_from_stored_arrays() -> None:
    """Check that the count leaves equal counts read off the stored arrays.

    The leaves are ``href_clipped_draws``, ``held_fixed_entries`` and
    ``share_test``, and the tier-C and tier-D statements.

    Reference: Python loops over the stored arrays, independent of the
    vectorized code.

    - The clipped evaluation draws are the nonzero entries of
      ``clip_sign_ref`` whose stored error is +-10. The test asserts that
      both conditions agree.
    - The oracle counts are the sums of the two ``handled`` H_ref columns.
    - ``held_fixed_entries`` is the entry totals of the construction and
      calibration oracles and of the calibration evaluation draws.
    - The A1 share (w = 0) is the clipped part of the pooled E e_P^2, an
      exact identity with ``3 s M`` of the plan.
    - The A0 share (w = 1) is the clipped part of the pooled CP error. It
      describes where the CP error lies. It is not a change of A0.
    - L^2 / M = 5 > 0.25, so the tier-D statements are "exact" for H1c and
      H2a(i). The test evaluation draws hold clipped entries, so H3a is "not
      guaranteed".

    Tolerance: counts exact, share rtol 1e-12 (the same terms summed in two
    orders).
    """
    world = _world(1101, with_reference=False)
    block = _run(world)
    cell = world.cell
    ref = REF_STEP - 1
    for key, split in (
        ("calibration_eval", "calibration"),
        ("test_eval", "test"),
    ):
        ev = cell.splits[split].evals
        loop = 0
        for i in range(N):
            for r in range(E):
                signed = ev.clip_sign_ref[i, r] != 0
                assert signed == (abs(ev.plp_err[i, r, ref]) == LEVEL)
                loop += int(signed)
        assert block["href_clipped_draws"][key] == loop > 0, key
    for key, split in (
        ("construction_oracle", "construction"),
        ("calibration_oracle", "calibration"),
        ("test_oracle", "test"),
    ):
        handled = cell.splits[split].moments.handled
        loop = sum(int(row[4]) + int(row[5]) for row in handled)
        assert block["href_clipped_draws"][key] == loop > 0, key
    entries = (
        lambda o: o.clip_entries["error_clips_plp"]
        + o.clip_entries["error_clips_nonfinite"]
    )
    assert block["held_fixed_entries"] == entries(
        cell.splits["construction"].moments
    ) + entries(cell.splits["calibration"].moments) + entries(
        cell.splits["calibration"].evals
    )
    assert (
        block["test_eval_clipped_entries"]
        == entries(cell.splits["test"].evals)
        > 0
    )
    q = (
        lambda s: cell.splits[s].moments.handled[:, 4]
        + cell.splits[s].moments.handled[:, 5]
    )
    assert block["affected_states"] == {
        "Q-N": int(
            sum(
                (q(s) > 0).sum()
                for s in ("construction", "calibration", "test")
            )
        ),
        "H3b": int((q("construction") > 0).sum()),
    }
    ev = cell.splits["test"].evals
    squares = (
        ev.plp_err[:, :, ref] ** 2
    )  # A1 has weight 0: its error is the PLP error
    clipped = sum(
        squares[i, r]
        for i in range(N)
        for r in range(E)
        if ev.clip_sign_ref[i, r] != 0
    )
    assert block["share_test"]["A1"] == pytest.approx(
        clipped / squares.sum(), rel=1e-12
    )
    cp_squares = (
        ev.cp_err[:, :, ref] ** 2
    )  # A0 has weight 1: its error is the CP error
    cp_clipped = sum(
        cp_squares[i, r]
        for i in range(N)
        for r in range(E)
        if ev.clip_sign_ref[i, r] != 0
    )
    assert block["share_test"]["A0"] == pytest.approx(
        cp_clipped / cp_squares.sum(), rel=1e-12
    )
    # H3a, "regimes separate forecast horizons": the cause names every source
    # that holds a clipped entry. The order is test evaluation, calibration
    # evaluation, calibration oracle (with the A5_max shift), then the
    # construction oracle only if some test draw lies in a regime with no
    # calibration member. See section A1.1 (H3a rule) of the plan.
    totals = {
        k: (
            c.clip_entries["error_clips_plp"]
            + c.clip_entries["error_clips_nonfinite"]
        )
        for k, c in (
            ("test", cell.splits["test"].evals),
            ("cal_eval", cell.splits["calibration"].evals),
            ("cal_oracle", cell.splits["calibration"].moments),
            ("con_oracle", cell.splits["construction"].moments),
        )
    }
    h = block["href_clipped_draws"]
    expected = (
        f"not guaranteed: test evaluation: {totals['test']} clipped entries "
        f"({h['test_eval']} at H_ref); calibration evaluation: "
        f"{totals['cal_eval']} clipped entries ({h['calibration_eval']} at "
        "H_ref; Kaplan-Meier regime order); calibration oracle: "
        f"{totals['cal_oracle']} clipped entries ({h['calibration_oracle']} at "
        "H_ref; A5 weights, A5_max shift "
        f"{block['weight_shift']['A5_max']:.3g})"
    )
    construction = (
        f"; construction oracle: {totals['con_oracle']} clipped entries "
        f"({h['construction_oracle']} at H_ref; A2 fallback of an empty regime)"
    )
    assert block["invariance"]["H1c"] == block["invariance"]["H2a_i"] == "exact"
    assert block["invariance"]["H3a"] in (expected, expected + construction)


def test_world_without_a_clipped_entry_is_bitwise_unchanged() -> None:
    """Check that nothing changes, bit for bit, with no clipped entry.

    Every delta is 0.0 exactly, every ``verdict_2L`` equals the verdict, every
    flag is False, ``best_single_2L`` equals ``best_single``, and H3a is
    "exact".

    Reference: the definition, with the same operations on the same arrays.
    The increments are + 0.0, the perturbed errors are the stored ones, and
    the verdict code builds each bootstrap again from the same generator and
    labels (the system included). Tolerance: bitwise (``==`` on floats,
    strings and booleans). The test skips nothing: the mini-world has all
    seven criteria and the two sweep verdicts.
    """
    world = _world(1102, inject=False, with_reference=False)
    block = _run(world)
    assert block["status"] == "computed"
    assert block["href_clipped_draws"] == dict.fromkeys(
        block["href_clipped_draws"], 0
    )
    assert (
        block["held_fixed_entries"] == 0
        and block["test_eval_clipped_entries"] == 0
    )
    assert block["weight_shift"] == {"A2": 0.0, "A5_max": 0.0}
    assert block["invariance"]["H3a"] == "exact"
    assert block["affected_states"] == {"Q-N": 0, "H3b": 0}
    n_parts = 0
    for hypothesis, entry in block["by_hypothesis"].items():
        for name, part in entry["parts"].items():
            assert part["status"] == "computed", (hypothesis, name, part)
            n_parts += 1
            assert part["n_clipped_inputs"] == 0 and part["flag"] is False, (
                hypothesis,
                name,
            )
            if hypothesis == "H2e":
                assert part["delta_bound"] == 0.0
            else:
                assert part["delta"] == 0.0, (hypothesis, name, part)
        assert entry["flag"] is False
    assert (
        n_parts == 1 + 1 + 1 + 2 + len(world.results["H2a"]["part_ii"]) + 2 + 2
    )
    results = world.results
    assert (
        block["by_hypothesis"]["H2c"]["best_single_2L"]
        == results["H2c"]["best_single"]
    )
    for hypothesis, key in (("H3c", "A5_over_A4"), ("H2d", "A4_over_A3")):
        assert (
            block["by_hypothesis"][hypothesis]["parts"][key]["verdict_2L"]
            == results[hypothesis]["verdict"]
        )
    assert (
        block["by_hypothesis"]["H1b"]["parts"]["PLP"]["verdict_2L"]
        == results["H1b"]["verdict"]
    )
    assert all(
        p["verdict_2L"] == results["H2a"]["part_ii"][n]["verdict"]
        for n, p in block["by_hypothesis"]["H2a"]["parts"].items()
    )
    assert (
        flags.log_flags("mini", block) == 0
    )  # nothing fired, nothing held fixed: no WARNING


def test_world_with_a_clipped_cp_error_is_not_computed_and_says_why(
    caplog,
) -> None:
    """Check that a clipped CP error makes every part not computed.

    A nonzero ``error_clips_cp`` means that H-CP fails. The block gives the
    reason, and no part is ever reported False.

    Reference: section 1 of the plan ('If H-CP fails, the clip sensitivity is
    not computed: status = "not_computed", with reason = "CP clip sentinel
    nonzero"'). The world has one CP error of 12 in a test-split oracle state.
    Tolerance: exact strings. The flag of every part is None, the
    ``affected_states`` of the block are None, and one WARNING line says so.
    """
    world = _world(1103, cp_inject=1, with_reference=False)
    assert world.cell.splits["test"].moments.clip_entries["error_clips_cp"] == 1
    block = _run(world)
    assert block["status"] == "not_computed" and block["reason"].startswith(
        "CP clip sentinel nonzero"
    )
    for hypothesis, entry in block["by_hypothesis"].items():
        assert entry["flag"] is None
        for part in entry["parts"].values():
            assert part["status"] == "not_computed" and part["flag"] is None
            assert part["reason"] == block["reason"]
    assert block["affected_states"] == {"Q-N": None, "H3b": None}
    with caplog.at_level(logging.WARNING, logger="lpcstudy"):
        assert flags.log_flags("mini", block) == 1
    assert "NOT COMPUTED" in caplog.text and "CP clip sentinel" in caplog.text


def test_missing_arrays_and_unreproduced_baseline_are_reported() -> None:
    """Check the report of missing clip arrays or a baseline not reproduced.

    The block is ``not_computed`` with the reason, never a number. This covers
    moments without the clip arrays, and stored MSEs that the recomputation
    does not reproduce.

    Reference: construction. (a) ``clip_cross_ref = None`` on the test
    moments. (b) A stored A4 MSE of one state, changed by one ulp. Tolerance:
    exact strings.
    """
    world = _world(1104, with_reference=False)
    world.cell.splits["test"].moments.clip_cross_ref = None
    assert _run(world)["reason"].startswith("clip arrays absent in core test")
    world = _world(1104, with_reference=False)
    world.scores["A4"].state_mse_ref[3] = math.nextafter(
        world.scores["A4"].state_mse_ref[3], 9.0
    )
    block = _run(world)
    assert (
        block["status"] == "not_computed"
        and "not reproduced" in block["reason"]
    )
    assert all(
        p["status"] == "not_computed"
        for e in block["by_hypothesis"].values()
        for p in e["parts"].values()
    )


def test_world_log_flags_writes_one_warning_per_fired_flag(caplog) -> None:
    """Check that ``log_flags`` writes one WARNING for each fired flag.

    It also writes two block-level lines: one for the held-fixed entries and
    one for H3a.

    Reference: the plan. Section 4 says 'One logging WARNING line is written
    per fired flag' and gives the held_fixed_entries note. Section 5 gives
    H3a 'not guaranteed'. A loop over the parts of the block counts the
    lines, independent of ``log_flags``. Tolerance: exact.
    """
    world = _world(1101, with_reference=False)
    block = _run(world)
    fired = sum(
        1
        for e in block["by_hypothesis"].values()
        for p in e["parts"].values()
        if p["status"] == "computed" and p["flag"]
    )
    extra = sum(
        1
        for e in block["by_hypothesis"].values()
        if e["flag"] and not any(p["flag"] for p in e["parts"].values())
    )
    expected = (
        fired + extra + 1 + (block["held_fixed_entries"] > 0)
    )  # + H3a not guaranteed
    with caplog.at_level(logging.WARNING, logger="lpcstudy"):
        assert flags.log_flags("mini", block) == expected
    assert caplog.text.count("CLIP-SENSITIVE") >= fired > 0
    assert "H3a: invariance not guaranteed: test evaluation: " in caplog.text
    assert "not recomputed" in caplog.text


def test_invariance_outside_the_hypothesis_when_l_squared_over_m_is_small() -> (
    None
):
    """Check the run-time test of H-M1 and H-M2 for H1c and H2a(i).

    The test uses L^2 / M, the least mean square of a draw that was clipped.

    Reference: section 5 of the plan, ``L**2 / M > max(max(thresholds)**2,
    linear_regime_rms**2)``, with thresholds (0.1, 0.2, 0.3, 0.5) and
    r_lin = 0.5, so the bound is 0.25. M = 399 gives 100 / 399 = 0.2506
    (holds). M = 400 gives exactly 0.25 (does not hold, because the
    inequality is strict and 100 / 400 is exact). H3a is "exact" with no
    clipped entry, else "not guaranteed: " plus the cause. A
    construction-oracle entry counts only if a test draw lies in an empty
    regime (section A1.1 (H3a rule) of the plan). Tolerance: exact.
    """
    zero = {
        k: (0, 0)
        for k in (
            "test_eval",
            "calibration_eval",
            "calibration_oracle",
            "construction_oracle",
        )
    }
    assert invariance.invariance(
        dataclasses.replace(SMOKE, n_oracle_draws=399), zero
    ) == {"H1c": "exact", "H2a_i": "exact", "H3a": "exact"}
    held = {**zero, "test_eval": (3, 2)}
    out = invariance.invariance(
        dataclasses.replace(SMOKE, n_oracle_draws=400), held
    )
    assert out == {
        "H1c": "outside the invariance hypothesis",
        "H2a_i": "outside the invariance hypothesis",
        "H3a": "not guaranteed: test evaluation: 3 clipped entries (2 at "
        "H_ref)",
    }


# The amended H3a and H3c rules, and the failure of the block (section A1
# of the plan).
def _tiny_world(config, raws, growth, level, masked, tree=None):
    """Build a hand-sized core cell with the production fitting steps.

    The cell has horizons 1 to 3 and H_ref = 2.

    ``raws[split] = (cp_oracle, plp_oracle_raw, cp_eval, plp_eval_raw)`` with
    oracle arrays ``(n, M, 3)`` and evaluation arrays ``(n, E, 3)``.
    ``growth[split]`` is the ``(n, E)`` growth proxy (the only profile
    coordinate that varies, so a two-leaf tree splits on it). The errors are
    clipped at ``level`` by ``clip_errors``. ``tree`` is fitted on the
    construction states of the first world and passed to the reference world
    (held fixed). The A3 weights are fixed at 1/2.
    """
    from sklearn.tree import DecisionTreeRegressor

    splits = ("construction", "calibration", "test")
    ref = 1
    moments, evals = {}, {}
    for s in splits:
        cp_o, plp_o, cp_e, plp_e = raws[s]
        cp_err, plp_err, masks = clip_errors(
            cp_o, plp_o, np.zeros((len(cp_o), 1, 3)), clip=level
        )
        ones = np.ones(len(cp_o))
        moments[s] = _moments_from(
            cp_err,
            plp_err,
            masks if masked else None,
            (ones, ones, np.zeros(len(cp_o))),
            ref,
        )
        e_cp, e_plp, e_masks = clip_errors(
            cp_e, plp_e, np.zeros((len(cp_e), 1, 3)), clip=level
        )
        shape = growth[s].shape
        feats = (
            np.ones(shape),
            np.ones(shape),
            growth[s],
            np.zeros(shape),
            np.zeros(cp_e.shape),
        )
        evals[s] = _evals_from(
            feats, e_cp, e_plp, e_masks if masked else None, ref
        )
    proxies = ProfileProxies(
        SeedProxy(0.5, 0.5), SeedProxy(0.5, 0.5), nu_cap=5.0
    )
    lt = config.steps_per_lyapunov
    profile = {
        s: deployable_profile(evals[s], proxies, 0.01, lt) for s in splits
    }
    if tree is None:
        tree = DecisionTreeRegressor(max_leaf_nodes=2, random_state=0).fit(
            profile["construction"].reshape(-1, 4),
            growth["construction"].reshape(-1),
        )
    a2 = global_weight(moments["construction"])
    rmap = calibrate_regimes(
        tree,
        profile["calibration"],
        moments["calibration"],
        evals["calibration"],
        config.primary_threshold,
        a2,
    )
    k = rmap.n_regimes
    n_test = len(raws["test"][0])
    rules = FittedRules(
        proxies=proxies,
        global_weights=a2,
        predictor=SimpleNamespace(
            weights=lambda inputs, horizons: np.full(
                (n_test, raws["test"][2].shape[1], 3), 0.5
            )
        ),
        regimes={k: rmap},
        chosen_regimes=k,
    )
    test = SplitData(moments["test"], evals["test"])
    horizons = np.arange(1, 4)
    weights = rule_weights(rules, test, 0.01, config, horizons)
    scores = score_rules(
        weights, test, horizons, config, config.primary_threshold
    )
    cell = SimpleNamespace(
        system="mini",
        noise=0.01,
        splits={s: SplitData(moments[s], evals[s]) for s in splits},
    )
    return SimpleNamespace(
        cell=cell,
        rules=rules,
        weights=weights,
        scores=scores,
        tree=tree,
        config=config,
    )


def _tiny_config():
    return dataclasses.replace(
        SMOKE,
        steps_per_lyapunov=2,
        horizon_max_lyapunov=1.5,
        primary_threshold=0.5,
        n_oracle_draws=4,
        n_eval_draws=1,
        bootstrap_resamples=40,
        bootstrap_block=5,
    )


def _tiny_block(world, results=None):
    return error_clip_block.clip_sensitivity_block(
        ClipInputs(
            world.cell,
            world.rules,
            world.weights,
            world.scores,
            {},
            {},
            results or {},
            world.config,
        )
    )


def _t13_raws(fourth_error: float):
    """Return the calibration oracle of test T13 of the plan.

    State A has e_C = 0 and raw e_P = (0, 0, 0, x) at H_ref. State B has e_C = 4
    and e_P = 0. M = 4. One test state has e_C = (0, 1, 0) and e_P = (0, -1, 0).
    """
    zeros = lambda n, m: np.zeros((n, m, 3))
    cal_cp, cal_plp = zeros(2, 4), zeros(2, 4)
    cal_cp[1] = 4.0
    cal_plp[0, 3, 1] = fourth_error
    con_cp, con_plp = np.ones((1, 4, 3)), np.full((1, 4, 3), 0.5)
    test_cp, test_plp = np.full((1, 4, 3), 0.1), np.full((1, 4, 3), 0.05)
    test_e_cp, test_e_plp = np.array([[[0.0, 1.0, 0.0]]]), np.array(
        [[[0.0, -1.0, 0.0]]]
    )
    return {
        "construction": (
            con_cp,
            con_plp,
            np.ones((1, 1, 3)),
            np.full((1, 1, 3), 0.5),
        ),
        "calibration": (cal_cp, cal_plp, zeros(2, 1), zeros(2, 1)),
        "test": (test_cp, test_plp, test_e_cp, test_e_plp),
    }


T13_GROWTH = {
    "construction": np.zeros((1, 1)),
    "calibration": np.zeros((2, 1)),
    "test": np.zeros((1, 1)),
}


def test_t13_a_calibration_oracle_clip_moves_a5_and_h3a_is_not_guaranteed() -> (
    None
):
    """Check that a calibration-oracle clip moves A5 and a first passage.

    H3a then has the label "not guaranteed".

    Reference: the hand world of section A1.5 of the plan, M = 4,
    horizons 1..3, H_ref = 2, theta = 0.5, one regime. Calibration state A has
    e_C = 0 and raw e_P = (0, 0, 0, +inf) at H_ref, state B e_C = 4, e_P = 0:
    b_A = c_A = 25, b_B = 0, c_B = 16, so w5 = 25/41; at 20, b_A = c_A = 100, so
    w5' = 25/29 and the A5_max shift is 300/1189 = 0.252313. The test state has
    e_C = (0, 1, 0) and e_P = (0, -1, 0), no clipped entry in any evaluation
    draw: the hybrid at H_ref is 2 w5 - 1 = 9/41 = 0.2195 <= theta at L and
    21/29 = 0.7241 > theta at 20, so (duration, event) (3, False) -> (2, True).
    The label is 'not guaranteed' with the cause string of section A1.1. The
    independent reference is the 20 sigma_x world: ``clip_errors(clip=20)``,
    then the production ``calibrate_regimes``, ``rule_weights`` and
    ``score_rules`` again, with the tree fixed. Tolerances: weights against
    ``Fraction`` <= 2 ulp (exact dyadic sums, one rounded division). The
    shift and the squared hybrid errors <= 4 ulp of 25/29 (differences of
    rounded values). Durations, events, labels, counts and the cause string
    exact. The margins |h| - theta = -0.28 and +0.22 exceed rounding by
    about 1e15.
    """
    config, raws = _tiny_config(), _t13_raws(np.inf)
    world = _tiny_world(config, raws, T13_GROWTH, LEVEL, True)
    reference = _tiny_world(
        config, raws, T13_GROWTH, 2 * LEVEL, False, tree=world.tree
    )
    ulp = lambda x, k: k * np.spacing(x)
    w_0 = world.rules.regimes[1].weights[0, 1]
    w_2 = reference.rules.regimes[1].weights[0, 1]
    assert abs(w_0 - float(Fraction(25, 41))) <= ulp(w_0, 2)
    assert abs(w_2 - float(Fraction(25, 29))) <= ulp(w_2, 2)
    assert (
        int(world.scores["A5"].durations[0, 0]),
        bool(world.scores["A5"].events[0, 0]),
    ) == (3, False)
    assert (
        int(reference.scores["A5"].durations[0, 0]),
        bool(reference.scores["A5"].events[0, 0]),
    ) == (2, True)
    for rules_scores, hybrid in (
        (world.scores, Fraction(9, 41)),
        (reference.scores, Fraction(21, 29)),
    ):
        value = rules_scores["A5"].state_mse_ref[0]
        assert abs(value - float(hybrid**2)) <= ulp(25 / 29, 4)
    block = _tiny_block(world)
    assert block["status"] == "computed"
    assert abs(block["weight_shift"]["A5_max"] - 300 / 1189) <= ulp(25 / 29, 4)
    assert block["invariance"]["H3a"] == (
        "not guaranteed: calibration oracle: 1 clipped entries (1 at H_ref; A5 "
        "weights, A5_max shift 0.252)"
    )
    assert block["invariance"]["H1c"] == block["invariance"]["H2a_i"] == "exact"


def test_t13b_control_without_a_clip_h3a_is_exact() -> None:
    """Check the control world: no clip, so H3a is exact and durations stay.

    It is the same world, with the fourth raw e_P of state A set to 0. No
    entry is clipped.

    Reference: section A1.5 of the plan. The A5 weights at H_ref are bitwise
    unchanged under P2, the 20 sigma_x world gives the same durations and
    events, and the label is 'exact'. Tolerance: bitwise and exact.
    """
    config, raws = _tiny_config(), _t13_raws(0.0)
    world = _tiny_world(config, raws, T13_GROWTH, LEVEL, True)
    reference = _tiny_world(
        config, raws, T13_GROWTH, 2 * LEVEL, False, tree=world.tree
    )
    assert (
        world.scores["A5"].durations.tolist()
        == reference.scores["A5"].durations.tolist()
    )
    assert (
        world.scores["A5"].events.tolist()
        == reference.scores["A5"].events.tolist()
    )
    assert (
        world.rules.regimes[1].weights.tobytes()
        == reference.rules.regimes[1].weights.tobytes()
    )
    block = _tiny_block(world)
    assert (
        block["status"] == "computed" and block["weight_shift"]["A5_max"] == 0.0
    )
    assert block["invariance"]["H3a"] == "exact"


def _t14_world(test_growth: float):
    """Build the world of test T14: regime 1 has no calibration member.

    There are two regimes, and regime 1 has high growth.

    One clipped H_ref draw sits in the construction oracle only. The test state
    has growth ``test_growth`` (0 puts it in regime 0, 1 in regime 1).
    """
    config = _tiny_config()
    zeros = lambda n, m: np.zeros((n, m, 3))
    con_plp = np.full((2, 4, 3), 0.5)
    con_plp[1, 0, 1] = np.inf  # the clipped draw, in the state with growth 1
    plain = lambda n, m, value: np.full((n, m, 3), value)
    con_cp = plain(2, 4, 1.0)
    # A large CP error keeps the pooled A2 inside (0, 1): 0.24 at L, 0.62 at 20.
    con_cp[0] = 8.0
    raws = {
        "construction": (con_cp, con_plp, plain(2, 1, 1.0), plain(2, 1, 0.5)),
        "calibration": (
            plain(2, 4, 1.0),
            plain(2, 4, 0.5),
            plain(2, 1, 1.0),
            plain(2, 1, 0.5),
        ),
        "test": (
            plain(1, 4, 1.0),
            plain(1, 4, 0.5),
            plain(1, 1, 1.0),
            plain(1, 1, 0.5),
        ),
    }
    growth = {
        "construction": np.array([[0.0], [1.0]]),
        "calibration": np.zeros((2, 1)),
        "test": np.full((1, 1), test_growth),
    }
    world = _tiny_world(config, raws, growth, LEVEL, True)
    reference = _tiny_world(
        config, raws, growth, 2 * LEVEL, False, tree=world.tree
    )
    results = {
        "H3c": h3c_ratio(
            world.scores["A5"].state_mse_ref,
            world.scores["A4"].state_mse_ref,
            config,
            "mini",
        )
    }
    return world, reference, results


def test_t14_h3c_counts_construction_oracle_for_empty_regime() -> None:
    """Check that an empty regime falls back to A2 from the construction oracle.

    H3c counts the construction oracle only when a test draw is in an empty
    regime.

    Reference: sections A1.3 and A1.5 of the plan. There are two regimes, and
    regime 1 has no calibration member (``rmap.empty`` agrees). The
    construction oracle holds one clipped H_ref draw. The calibration oracle
    and every evaluation split hold none.

    - (i) A test draw in regime 1: ``n_clipped_inputs`` of H3c is 1 (= 0 test
      evaluation + 0 calibration oracle + 1 construction oracle). A5' of that
      draw is A2': the regime-1 weight of the 20 sigma_x world equals its A2,
      and A5_max of the block equals the A2 shift. Condition (d) of H3a fails
      with the cause 'construction oracle: 1 clipped entries (1 at H_ref; A2
      fallback of an empty regime)'.
    - (ii) A test draw in regime 0: ``n_clipped_inputs`` is 0, (d) does not
      apply and H3a is 'exact'. The A5 row of the empty regime differs, but
      nothing reads it.

    Tolerance: integers and strings exact, the shift against the reference
    world rtol 1e-12.
    """
    world, reference, results = _t14_world(1.0)
    rmap = world.rules.regimes[2]
    assert rmap.empty.tolist() == [False, True]
    block = _tiny_block(world, results)
    part = block["by_hypothesis"]["H3c"]["parts"]["A5_over_A4"]
    assert part["n_clipped_inputs"] == 1
    ref_map = reference.rules.regimes[2]
    assert (
        ref_map.weights[1].tobytes() == reference.rules.global_weights.tobytes()
    )
    assert block["weight_shift"]["A5_max"] == pytest.approx(
        abs(reference.rules.global_weights[1] - world.rules.global_weights[1]),
        rel=1e-12,
    )
    assert block["weight_shift"]["A5_max"] > 0.0
    assert block["invariance"]["H3a"] == (
        "not guaranteed: construction oracle: 1 clipped entries (1 at H_ref; "
        "A2 fallback of an empty regime)"
    )
    world, _, results = _t14_world(0.0)
    block = _tiny_block(world, results)
    assert block["status"] == "computed"
    assert (
        block["by_hypothesis"]["H3c"]["parts"]["A5_over_A4"]["n_clipped_inputs"]
        == 0
    )
    assert block["invariance"]["H3a"] == "exact"


def test_every_tier_a_recomputation_draws_the_resamples_of_its_verdict(
    monkeypatch,
) -> None:
    """Check that each interval equals the verdict interval on unchanged inputs.

    Each recomputed bootstrap interval must equal the interval of the verdict
    that it reads again.

    Reference: the verdicts of the mini-world, computed by the production
    functions (``h3c_ratio``, ``h2d_empirical_comparison``,
    ``h2c_state_dependence``, ``h1b_seed_amplifier``, ``h2a_separation``,
    ``h2b_knob_response``), against the interval that each clip recomputation
    gives to ``part_entry`` for the perturbed arrays. With no clipped entry,
    the perturbed arrays are the stored ones. So the intervals are bitwise
    equal if and only if the recomputation uses the same generator, labels,
    indices and level as the verdict. The check ``delta == 0.0`` of the
    no-clip test cannot see this, because the point estimate does not depend
    on the resamples. The test checks all eight tier-A parts (H3c, H2d, the
    two H2c parts, H1b PLP, the H2a(ii) parts, H2b(i), H2b(ii)). To show that
    the test can fail, the same H3c recomputation under a different system
    label gives a different interval. Tolerance: none (``==`` on the floats).
    """
    seen: list[tuple] = []
    real = error_clip_entries.part_entry

    def spy(
        estimate,
        interval,
        verdict,
        estimate_2l,
        interval_2l,
        verdict_2l,
        n_clipped,
    ):
        seen.append((estimate, interval, estimate_2l, interval_2l))
        return real(
            estimate,
            interval,
            verdict,
            estimate_2l,
            interval_2l,
            verdict_2l,
            n_clipped,
        )

    monkeypatch.setattr(criteria, "part_entry", spy)
    world = _world(1102, inject=False, with_reference=False)
    block = _run(world)
    n_expected = 1 + 1 + 2 + 1 + len(world.results["H2a"]["part_ii"]) + 2
    assert len(seen) == n_expected, (len(seen), n_expected)
    for estimate, interval, estimate_2l, interval_2l in seen:
        assert interval is not None and interval_2l is not None
        assert estimate_2l == estimate
        assert [float(v) for v in interval_2l] == [
            float(v) for v in interval
        ], (interval, interval_2l)
    other = h3c_ratio(
        world.scores["A5"].state_mse_ref,
        world.scores["A4"].state_mse_ref,
        world.config,
        "another-system",
    )
    assert other["ci"] != world.results["H3c"]["ci"]
    assert block["by_hypothesis"]["H3c"]["parts"]["A5_over_A4"]["delta"] == 0.0


def test_t15_h1c_and_h2a_part_i_are_bitwise_unchanged_at_twenty_sigma() -> None:
    """Check that H1c and H2a(i) are bitwise unchanged at 20 sigma_x.

    H1c is the "horizon law" and H2a is "separation" (v3, section 2). They do
    not read a fitted weight, so they are invariant.

    Reference: the 20 sigma_x mini-world (the production ``h1c_horizon_law``
    and ``h2a_separation`` on errors clipped at 20). The test compares it
    with the original results bitwise, as JSON text so that NaN equals NaN,
    for H1c (whole result) and the part (i) keys of H2a. There are two
    worlds. The first has clips only in the construction and calibration
    oracles (test T15 of the plan). Its labels are 'exact', and the
    calibration oracle makes H3a 'not guaranteed'. The second has clips
    everywhere, also in the test oracle at H_ref and at a later horizon.
    There H-M1 and H-M2 hold: L^2 / M = 5 > 0.25.
    """
    import json

    part_i = (
        "median_range",
        "range_ci",
        "part_i_verdict",
        "part_i_reason",
        "n_eligible_states",
        "n_excluded_states",
        "n_noncontiguous_states",
        "range_by_span",
        "complete_case",
        "range_n_failed_resamples",
    )
    dump = lambda d: json.dumps(d, sort_keys=True)
    for kwargs in ({"oracle_only": True}, {}):
        world = _world(1101, **kwargs)
        block = _run(world)
        assert block["status"] == "computed"
        assert dump(world.results["H1c"]) == dump(
            world.reference.results["H1c"]
        )
        assert dump({k: world.results["H2a"][k] for k in part_i}) == dump(
            {k: world.reference.results["H2a"][k] for k in part_i}
        )
        assert (
            block["invariance"]["H1c"]
            == block["invariance"]["H2a_i"]
            == "exact"
        )
        assert block["invariance"]["H3a"].startswith("not guaranteed: ")
        if kwargs:
            assert block["href_clipped_draws"]["test_oracle"] == 0
            assert block["href_clipped_draws"]["test_eval"] == 0
            assert "test evaluation" not in block["invariance"]["H3a"]
            assert "calibration oracle" in block["invariance"]["H3a"]


def test_an_exception_inside_the_block_is_recorded_not_raised(
    monkeypatch, caplog
) -> None:
    """Check that an exception in the block is recorded, never raised.

    The block only reports and never changes a verdict. Any exception gives
    ``not_computed`` with the error.

    Reference: the owner decision that the flag only reports (OD6 in section
    9 of the plan), and ``run_robustness``, where a failed variant is
    reported and is not fatal. There are three injections:

    - ``_compute`` raises ``RuntimeError``;
    - a cell without splits (a ``KeyError`` before ``_compute``);
    - malformed results (``_part_names`` raises in the fallback itself).

    Each gives a block with status 'not_computed', the reason
    'error: <repr>', no flag, the invariance 'not_computed', and one ERROR
    traceback in the log. ``log_flags`` writes one WARNING. Tolerance: exact
    strings.
    """
    world = _world(1101, with_reference=False)

    def boom(*args, **kwargs):
        raise RuntimeError("injected")

    monkeypatch.setattr(error_clip_block, "_compute", boom)
    with caplog.at_level(logging.WARNING, logger="lpcstudy"):
        block = _run(world)
        assert flags.log_flags("mini", block) == 1
    assert (
        block["status"] == "not_computed"
        and block["reason"] == "error: RuntimeError('injected')"
    )
    assert set(block["by_hypothesis"]) == {
        "H1b",
        "H2a",
        "H2b",
        "H2c",
        "H2d",
        "H2e",
        "H3c",
    }
    for entry in block["by_hypothesis"].values():
        assert entry["flag"] is None
        assert all(
            p["status"] == "not_computed" and p["flag"] is None
            for p in entry["parts"].values()
        )
    assert block["invariance"] == dict.fromkeys(
        ("H1c", "H2a_i", "H3a"), "not_computed"
    )
    assert "Traceback" in caplog.text and "injected" in caplog.text
    assert "NOT COMPUTED: error: RuntimeError('injected')" in caplog.text
    monkeypatch.undo()
    broken = error_clip_block.clip_sensitivity_block(
        ClipInputs(
            SimpleNamespace(splits={}),
            world.rules,
            world.weights,
            world.scores,
            {},
            {},
            world.results,
            world.config,
        )
    )
    assert broken["status"] == "not_computed" and broken["reason"].startswith(
        "error: KeyError"
    )
    worse = error_clip_block.clip_sensitivity_block(
        ClipInputs(
            SimpleNamespace(splits={}),
            None,
            None,
            None,
            {},
            {},
            {"H2c": {}},
            world.config,
        )
    )
    assert worse["status"] == "not_computed" and worse["by_hypothesis"] == {}


# Counts of silent handling in this module: the H1b floor of 1e-12 on the
# squared PLP error, and the exceptions that a broad except clause catches.
# New result keys of these counts:
_NEW_PART_KEYS = {"n_floored", "n_floored_2L"}
_NEW_COMPUTED_KEYS = _NEW_PART_KEYS | {
    "n_failed_resamples"
}  # the bootstrap ran only when computed


def _h1b_hand_inputs():
    """Return twelve regression states for ``h1b_part``.

    The values are the squared errors and the clipped-draw counts q (M = 20).

    ``sq`` has two states at 0.0 and two at 5e-13 (the floor binds), one at
    exactly 1e-12 (it does not: the test is ``<``), one NaN (out of the
    regression, so not counted), and the rest ordinary. States 5 and 6 are
    floored in the original and carry one clipped draw. P2 lifts them by
    3 L^2 q / M = 15.
    """
    sq = np.array(
        [0.0, 5e-13, 1e-12, 2.0, np.nan, 0.0, 5e-13, 3.0, 1.5, 0.7, 2.5, 1.1]
    )
    q = np.array([0, 0, 0, 1, 0, 1, 1, 0, 0, 0, 0, 0])
    sq_2 = (
        sq + 3.0 * 10.0**2 * q / 20.0
    )  # the increment of the module docstring, written out
    seed_err = 0.5 + 0.1 * np.arange(len(sq))
    return sq, q, sq_2, np.ones(len(sq)), seed_err


def _h1b_original() -> dict:
    return {"PLP": {"slope": 1.0, "ci": [0.8, 1.2]}, "verdict": "pass"}


def _floor_counts_by_loop(sq, sq_2, gain, seed_err, dim) -> tuple[int, int]:
    """Count the floored regression states with an explicit loop.

    The loop is the independent reference. It counts the regression states
    where ``sq < 1e-12`` and where ``sq_2 < 1e-12``. A state is in the
    regression if its x and its floored y are finite, so a NaN squared error
    is out. The loop uses no array expression of the code under test.
    """
    n_orig = n_p2 = 0
    for s, s2, g, e in zip(sq, sq_2, gain, seed_err):
        x = math.log(g * e / math.sqrt(dim))
        if math.isnan(s) or math.isinf(s) or not math.isfinite(x):
            continue
        n_orig += s < 1e-12
        n_p2 += s2 < 1e-12
    return int(n_orig), int(n_p2)


def test_h1b_part_counts_the_floor_exactly_a1() -> None:
    """Check that the two floor counts equal the number of floored states.

    ``n_floored`` and ``n_floored_2L`` count the states where the 1e-12 floor
    binds.

    Reference: an explicit loop (``_floor_counts_by_loop``) and the hand
    count. States 0, 1, 5, 6 are floored in the original (0.0, 5e-13, 0.0,
    5e-13). 1e-12 itself is not floored (strict ``<``). The NaN is out of the
    regression. P2 lifts states 5 and 6 by 15 (q = 1, M = 20), and states 0
    and 1 stay, so the counts are 4 and 2. Tolerance: exact integers. The
    test also checks ``n_floored_2L <= n_floored``.
    """
    sq, q, sq_2, gain, seed_err = _h1b_hand_inputs()
    part = criteria.h1b_part(
        _h1b_original(),
        sq,
        sq_2,
        gain,
        seed_err,
        3,
        _config(),
        "mini",
        int(q.sum()),
    )
    assert part["status"] == "computed"
    assert (part["n_floored"], part["n_floored_2L"]) == (4, 2)
    assert _floor_counts_by_loop(sq, sq_2, gain, seed_err, 3) == (4, 2)
    assert type(part["n_floored"]) is int and type(part["n_floored_2L"]) is int
    assert part["n_floored_2L"] <= part["n_floored"]
    # the strict edge: a lone state at exactly 1e-12 is not floored
    edge = np.array([1e-12, 2.0, 3.0, 4.0, 5.0, 6.0])
    got = criteria.h1b_part(
        _h1b_original(),
        edge,
        edge,
        np.ones(6),
        0.5 + 0.1 * np.arange(6),
        3,
        _config(),
        "mini",
        0,
    )
    assert (got["n_floored"], got["n_floored_2L"]) == (0, 0)


def _h1b_before(
    original, sq_plp, sq_plp_2, gain, seed_err, dim, config, system, n_clipped
):
    """Return ``h1b_part`` as it was before the floor counters.

    It is a copy from commit c89ebe5, and it is the regression reference.
    """
    from lpc.randomness import make_rng
    from lpcstudy.statistics.bootstrap import block_bootstrap_counted
    from lpcstudy.statistics.correlation import ols_slope
    from lpcstudy.statistics.verdicts import criterion_verdict

    x_all = np.log(gain * seed_err / np.sqrt(dim))
    keep = np.isfinite(x_all) & np.isfinite(
        0.5 * np.log(np.maximum(sq_plp, 1e-12))
    )
    y_2 = 0.5 * np.log(np.maximum(sq_plp_2, 1e-12))
    if not np.array_equal(keep, np.isfinite(x_all) & np.isfinite(y_2)):
        return error_clip_entries.not_computed(
            "regression states change at 20 sigma_x", n_clipped
        )
    x, y = x_all[keep], y_2[keep]
    if len(x) == 0:
        return error_clip_entries.not_computed("no regression state", n_clipped)
    boot = block_bootstrap_counted(
        lambda idx: ols_slope(x[idx], y[idx]),
        len(x),
        config.bootstrap_resamples,
        config.bootstrap_block,
        make_rng(config.seed, system, "bootstrap", "H1b"),
        SECONDARY_LEVEL,
    )
    verdict_2, _ = criterion_verdict(
        boot.estimate, boot.lower, boot.upper, H1B_BAND, n_states=len(x)
    )
    plp = original["PLP"]
    return error_clip_entries.part_entry(
        plp["slope"],
        plp["ci"],
        original["verdict"],
        boot.estimate,
        [boot.lower, boot.upper],
        verdict_2,
        n_clipped,
    )


def test_regression_h1b_part_values_are_unchanged_by_the_counters_a3() -> None:
    """Check that the floor counters do not change the ``h1b_part`` values.

    Every key that the function returned before the counters is bitwise the
    same. This is a regression guard, not value evidence. Its reference is
    the copy of the earlier function above. The value evidence is a smoke
    comparison on the DEV-0 seed. There are three paths:

    - computed;
    - not computed, because the regression set changes under P2 (a finite
      squared error becomes NaN);
    - not computed, because no state is in the regression (an infinite seed
      error).

    The test compares the JSON text of the entries (``repr`` of a float
    round-trips exactly), restricted to the old keys. The new keys are
    exactly ``n_floored`` and ``n_floored_2L``, plus ``n_failed_resamples``
    when the bootstrap ran.
    """
    import json

    sq, q, sq_2, gain, seed_err = _h1b_hand_inputs()
    changing = sq_2.copy()
    changing[2] = np.nan  # finite in the original, not finite under P2
    cases = {
        "computed": (sq, sq_2, gain, seed_err),
        "set changes": (sq, changing, gain, seed_err),
        "no state": (sq, sq_2, np.full(len(sq), np.inf), seed_err),
    }
    statuses = {}
    for name, (a, b, g, e) in cases.items():
        args = (_h1b_original(), a, b, g, e, 3, _config(), "mini", 7)
        old, new = _h1b_before(*args), criteria.h1b_part(*args)
        assert set(new) - set(old) == (
            _NEW_COMPUTED_KEYS
            if new["status"] == "computed"
            else _NEW_PART_KEYS
        ), name
        assert json.dumps(
            {k: new[k] for k in old}, sort_keys=True
        ) == json.dumps(old, sort_keys=True)
        statuses[name] = new["status"]
    assert statuses == {
        "computed": "computed",
        "set changes": "not_computed",
        "no state": "not_computed",
    }


def test_h1b_part_counts_survive_a_part_that_is_not_computed_a4() -> None:
    """Check that a ``not_computed`` H1b part still carries the two counts.

    Reference: hand counts of the inputs of the floor-count test above. P2
    can change the regression set, here because the squared error of state 2
    becomes NaN. Then the original count is still 4 (the original regression
    states), and the P2 count is over those same states. It is 2 here: the
    lifted states 5 and 6 are not floored, and state 2 is not below 1e-12 as
    NaN. With no regression state, both counts are 0.
    """
    sq, q, sq_2, gain, seed_err = _h1b_hand_inputs()
    changing = sq_2.copy()
    changing[2] = np.nan
    part = criteria.h1b_part(
        _h1b_original(), sq, changing, gain, seed_err, 3, _config(), "mini", 7
    )
    assert part["status"] == "not_computed" and part["n_clipped_inputs"] == 7
    assert (part["n_floored"], part["n_floored_2L"]) == (4, 2)
    empty = criteria.h1b_part(
        _h1b_original(),
        sq,
        sq_2,
        np.full(len(sq), np.inf),
        seed_err,
        3,
        _config(),
        "mini",
        0,
    )
    assert (
        empty["status"] == "not_computed"
        and empty["reason"] == "no regression state"
    )
    assert (empty["n_floored"], empty["n_floored_2L"]) == (0, 0)


def _world_with_floored_h1b(seed: int, floored: bool):
    """Build a miniature world whose test oracle has floored PLP errors.

    The world has no reference world. The floored values are squared PLP
    errors at H_ref. The function returns ``(world, cell, moments, column,
    indices)``. With ``floored``, the first state with a clipped H_ref draw
    gets ``sq_plp = 0``, and two states with no clipped draw get 5e-13 and
    0.0. The moments object is replaced in a copy of the cell. Nothing else
    in the world changes.
    """
    world = _world(seed, with_reference=False)
    split = world.cell.splits["test"]
    moments = split.moments
    col = moments.at(world.config.reference_horizon)
    q = perturb.clipped_draws(moments.handled)
    picks = [
        int(np.nonzero(q > 0)[0][0]),
        *(int(i) for i in np.nonzero(q == 0)[0][:2]),
    ]
    if floored:
        sq = moments.sq_plp.copy()
        sq[picks, col] = [0.0, 5e-13, 0.0]
        moments = dataclasses.replace(moments, sq_plp=sq)
    cell = SimpleNamespace(
        **{
            **vars(world.cell),
            "splits": {
                **world.cell.splits,
                "test": SplitData(moments, split.evals),
            },
        }
    )
    return world, cell, moments, col, picks


def test_n_floored_equals_the_h1b_verdict_count_a2() -> None:
    """Check that ``n_floored`` equals the floor count of the H1b verdict.

    The verdict count is ``results["H1b"]["PLP"]["n_floored"]``. The test
    also checks the case where both are 0.

    Reference: the production ``seed_amplifier.h1b_seed_amplifier`` run on the
    same moments (its count is ``((sq - 0) < 1e-12)[keep].sum()``, a different
    code path), on a world with three floored states (one with a clipped draw)
    and on the world as built (no floored state). With the floored states, the
    counts are 3 and 2: P2 lifts the state with the clipped draw by 15, and it
    leaves the count. Tolerance: exact integers.
    """
    for floored, expected in ((True, (3, 2)), (False, (0, 0))):
        world, cell, moments, col, _ = _world_with_floored_h1b(2024, floored)
        original = h1b_seed_amplifier(cell, world.config)
        perturbed = perturb.perturb_moments(
            moments, col, world.config.n_oracle_draws
        )
        part = criteria.h1b_part(
            original,
            moments.sq_plp[:, col],
            perturbed.sq_plp[:, col],
            cell.oracles["test"].gains[:, world.config.reference_horizon - 1],
            moments.est_seed,
            cell.ctx.spec.dim,
            world.config,
            "mini",
            0,
        )
        assert original["PLP"]["n_floored"] == part["n_floored"] == expected[0]
        assert part["n_floored_2L"] == expected[1]


def test_block_counts_caught_exceptions_a5(monkeypatch, caplog) -> None:
    """Check that ``n_caught_exceptions`` counts the caught exceptions.

    It counts the exceptions that the three broad ``except`` clauses of the
    module catch.

    Reference: hand counts of injected failures. Each injection raises
    exactly where stated.
    * no injection: 0, and the H1b part carries ints equal to the production
      count;
    * ``_compute`` raising: the block-level clause, 1;
    * a cell without splits and malformed results (``_part_names`` raises in
      ``_failed``): the block-level clause and the clause of the listing, 2.
      The listing failure writes a traceback;
    * ``h2d_part`` raising: one criterion clause, 1. The block is still
      computed, and its parts read ``not_computed`` with the error. With
      ``h3c_part`` as well, 2;
    * criteria raising, then a forced failure of the baseline check (a
      ``_BaselineMismatch``, which carries its reason and is not counted):
      the block is not computed and the count stays. The count is 2, not the
      1 of the plan, because ``h2d_part`` and ``h3c_part`` are both still
      patched to raise at that point. The patches of the previous bullet are
      in the same ``with`` block.
    """
    world = _world(1101, with_reference=False)
    block = _run(world)
    assert block["status"] == "computed" and block["n_caught_exceptions"] == 0
    part = block["by_hypothesis"]["H1b"]["parts"]["PLP"]
    assert (
        type(part["n_floored"]) is int
        and part["n_floored"] == world.results["H1b"]["PLP"]["n_floored"]
    )

    def boom(*args, **kwargs):
        raise RuntimeError("injected")

    with monkeypatch.context() as patch:
        patch.setattr(error_clip_block, "_compute", boom)
        assert _run(world)["n_caught_exceptions"] == 1
    worse = error_clip_block.clip_sensitivity_block(
        ClipInputs(
            SimpleNamespace(splits={}),
            None,
            None,
            None,
            {},
            {},
            {"H2c": {}},
            world.config,
        )
    )
    assert worse["n_caught_exceptions"] == 2
    caplog.clear()
    with caplog.at_level(logging.ERROR, logger="lpcstudy"):
        error_clip_block.clip_sensitivity_block(
            ClipInputs(
                SimpleNamespace(splits={}),
                None,
                None,
                None,
                {},
                {},
                {"H2c": {}},
                world.config,
            )
        )
    logged = [(r.levelno, r.getMessage()) for r in caplog.records]
    assert [m.split(":")[0] for _, m in logged] == [
        "clip sensitivity",
        "clip sensitivity",
    ] and len(
        logged
    ) == 2  # one record per clause
    assert (
        "block not computed" in logged[0][1]
        and "could not be listed" in logged[1][1]
    )
    assert all(
        r.exc_info is not None for r in caplog.records
    )  # LOG.exception: with a traceback
    with monkeypatch.context() as patch:
        patch.setattr(error_clip_block, "h2d_part", boom)
        one = _run(world)
        patch.setattr(error_clip_block, "h3c_part", boom)
        two = _run(world)
        patch.setattr(
            error_clip_block,
            "invariance",
            lambda *a, **k: dict.fromkeys(("H1c", "H2a_i", "H3a"), "exact"),
        )
        forced = _run(world)
    assert one["status"] == "computed" and one["n_caught_exceptions"] == 1
    assert all(
        p["status"] == "not_computed"
        and p["reason"] == "error: RuntimeError('injected')"
        for p in one["by_hypothesis"]["H2d"]["parts"].values()
    )
    assert two["n_caught_exceptions"] == 2 and two["status"] == "computed"
    assert forced["status"] == "not_computed" and forced["reason"].startswith(
        "P-c failed"
    )
    assert forced["n_caught_exceptions"] == 2


def test_failed_blocks_without_an_exception_count_zero() -> None:
    """Check that a refusal with its own reason is not a caught exception.

    Reference: hand count. A world whose test moments have no ``handled``
    gives ``status = "not_computed"`` with the reason. The count is present
    and 0.
    """
    world = _world(1103, with_reference=False)
    test = world.cell.splits["test"]
    bare = dataclasses.replace(test.moments, handled=None)
    cell = SimpleNamespace(
        **{
            **vars(world.cell),
            "splits": {
                **world.cell.splits,
                "test": SplitData(bare, test.evals),
            },
        }
    )
    block = error_clip_block.clip_sensitivity_block(
        ClipInputs(
            cell,
            world.rules,
            world.weights,
            world.scores,
            world.noise_cells,
            world.library_cells,
            world.results,
            world.config,
        )
    )
    assert (
        block["status"] == "not_computed"
        and "clip arrays absent" in block["reason"]
    )
    assert block["n_caught_exceptions"] == 0


def test_p2_parts_report_the_counts_they_recompute_o1() -> None:
    """Check that the P2 part entries carry ``n_failed_resamples``.

    Entries of the H2b noise part also carry ``n_constant_states``.

    Reference: hand counts. For H1b, a well-posed regression has 0 failed
    resamples. A regression with a constant ``x`` (zero variance, so the
    slope is 0/0) fails on every resample, so the count equals
    ``bootstrap_resamples``. In the mini-world block, every computed tier-A
    part has an int ``n_failed_resamples``, and the H2b noise part has an int
    ``n_constant_states``. H3c, a ratio of means of positive MSEs, is finite
    on every resample, so its count is 0. Tolerance: exact integers.
    """
    config = _config()
    sq, q, sq_2, gain, _ = _h1b_hand_inputs()
    good = criteria.h1b_part(
        _h1b_original(),
        sq,
        sq_2,
        gain,
        0.5 + 0.1 * np.arange(len(sq)),
        3,
        config,
        "mini",
        0,
    )
    assert good["status"] == "computed" and good["n_failed_resamples"] == 0
    with pytest.warns(
        RuntimeWarning, match="invalid value"
    ):  # the 0/0 slope is the point
        flat = criteria.h1b_part(
            _h1b_original(),
            sq,
            sq_2,
            gain,
            np.full(len(sq), 2.0),
            3,
            config,
            "mini",
            0,
        )
    assert (
        flat["n_failed_resamples"] == config.bootstrap_resamples
    )  # x constant: every slope is 0/0
    world = _world(1101, with_reference=False)
    block = _run(world)
    for hypothesis in ("H1b", "H2a", "H2b", "H2c", "H2d", "H3c"):
        for name, part in block["by_hypothesis"][hypothesis]["parts"].items():
            if (
                part["status"] == "computed"
                and "delta" in part
                and part["delta"] is not None
            ):
                assert type(part["n_failed_resamples"]) is int, (
                    hypothesis,
                    name,
                )
    noise = block["by_hypothesis"]["H2b"]["parts"]["noise"]
    assert type(noise["n_constant_states"]) is int
    # a ratio of means of positive per-state MSEs is finite on every
    # resample: hand expectation 0
    assert (
        block["by_hypothesis"]["H3c"]["parts"]["A5_over_A4"][
            "n_failed_resamples"
        ]
        == 0
    )
