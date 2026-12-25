"""Test the hypothesis statistics of ``lpcstudy.analysis``.

The module ``lpcstudy.analysis`` turns forecast errors into a point
estimate, a block-bootstrap interval and a *verdict* for each hypothesis of
docs/study/proposal_and_methods_v3.md (v3), section 2. A verdict is "pass",
"fail" or "inconclusive", from an interval and a target band. The tests
cover the per-state Spearman trend, H2a with quadratic seed controls, the
Q-N regressions, H1a to H1d, H2a to H2e, H3a to H3c, the gain bound, the
validation check V7, the counters of cases that the code once handled
without a report, and the dump hooks. Q-N is the estimate "how much does N
add to the other three" (v3 section 2).

*CP* is the analog forecaster (context parroting). It copies the future of
the nearest past delay vector. *PLP* is the physics-based forecaster
(latent-state propagation). It estimates the hidden state, then integrates
the known equations. The allocation rules of v3, section 5 are A0 (CP
alone), A1 (PLP alone), A2 (one global weight), A3 (the learned allocator),
A4 (the closed form), A5 (the regime lookup) and A4o (A4 with exact seeds).

Three verdict rules recur in the tests:

- The *boundary convention*: pass if and only if the interval lies inside
  the band, fail if and only if it misses the band entirely, else
  inconclusive. See DEC-0008 A1 (boundary convention) in
  docs/agent/records/decisions.md.
- The *verdict guards*: a statistic that cannot be computed, or a
  statistic on fewer than 50 states, is inconclusive with a reason. The
  failure rule applies to the resamples. See DEC-0008 A3 (verdict guards)
  in docs/agent/records/decisions.md.
- The *failure rule*: a resample *fails* if its value is not finite. Each
  failure goes to the unfavorable tail: ``-inf`` for the lower bound,
  ``+inf`` for the upper bound.

The *two-part treatment* of H2a(ii) and Q-N reads the indicator of
``w* = 0`` over all states and the logit of ``w*`` over the states with
``0 < w* < 1``. See DEC-0008 A4 (definitions) in
docs/agent/records/decisions.md.

Each test names an independent reference (a hand calculation, a closed
form, scipy or scikit-learn, or a plain Python loop) and explains its
tolerance. A test named ``test_regression_*`` only guards against a change
in behavior. It is not evidence of correctness. Some measured margins come
from simulation studies: docs/archive/records/work/WU-0002.4-5-h1.md, Job 1
(H1a and H1d, "the H1 simulation study") and
docs/archive/notes/2026-10-11-math-wu0002-6.md (H2a, "the mathematics note").
Cells and scores are small stubs, so the file runs in seconds on the CPU.
"""

from __future__ import annotations

import dataclasses
import itertools
import json
import math
import warnings
from types import SimpleNamespace

import numpy as np
import pytest
from scipy import stats as sps
from scipy.optimize import OptimizeWarning
from scipy.stats import norm, rankdata, spearmanr
from sklearn.ensemble import HistGradientBoostingRegressor
from sklearn.metrics import r2_score
from sklearn.tree import DecisionTreeRegressor

from lpc.blend.regimes import RegimeMap, state_horizon_target
from lpc.conditions.local_dimension import inverse_dimension
from lpc.randomness import make_rng, sklearn_seed
from lpcstudy.config import SMOKE, StudyConfig
from lpcstudy.dump.state_dump import StateDump
from lpcstudy.evaluation.moments import EnsembleMoments
from lpcstudy.evaluation.scoring import EvaluationDraws
from lpcstudy.hypotheses import gain_bound
from lpcstudy.acceptance import PRIMARY_LEVEL
from lpcstudy.hypotheses.criteria import PROFILE_NAMES, bootstrap_statistic as _boot
from lpcstudy.hypotheses.gain_bound import gain_horizon_bound, p1d_prime_check
from lpcstudy.hypotheses.h1.estimated_conditions import h1d_correlations, h1d_proxies
from lpcstudy.hypotheses.h1.horizon_law import h1c_horizon_law, h1c_ratio_block
from lpcstudy.hypotheses.h1.library_scaling import _fit_seed_law, _median_fit_stats, h1a_library_scaling
from lpcstudy.hypotheses.h1.seed_amplifier import h1b_seed_amplifier
from lpcstudy.hypotheses.h2.knob_response import h2b_knob_response
from lpcstudy.hypotheses.h2.learned_comparison import h2d_empirical_comparison
from lpcstudy.hypotheses.h2.noise_matching import h2e_noise_matching
from lpcstudy.hypotheses.h2.paired_changes import per_state_spearman_counted as _per_state_spearman_counted
from lpcstudy.hypotheses.h2.separation import h2a_initial_segments, h2a_part_ii, quadratic_controls
from lpcstudy.hypotheses.h2.state_dependence import h2c_state_dependence
from lpcstudy.hypotheses.h3.importances import _h3b_trees, _state_rows, h3b_importances
from lpcstudy.hypotheses.h3.regime_cost import h3c_ratio
from lpcstudy.hypotheses.h3.regime_horizons import h3a_logrank
from lpcstudy.hypotheses.identifiers import HYPOTHESIS_TABLE
from lpcstudy.hypotheses.noise_redundancy import delta_r2, qn_profile_block, qn_reading, qn_regressor
from lpcstudy.records import Cell, FittedRules, RuleScores, SplitData
from lpcstudy.seeds import REGISTRY_PATH
from lpcstudy.statistics.bootstrap import block_bootstrap, block_bootstrap_counted, block_bootstrap_dropped, block_resample_indices, bootstrap_values
from lpcstudy.statistics.correlation import ols_slope, partial_correlation, spearman
from lpcstudy.statistics.intervals import endpoint_mc_error, percentile_interval
from lpcstudy.statistics.multiple_tests import holm_adjust
from unit_helpers import realizable_triples

LEVEL = (
    1.0 - 0.05 / 3.0
)  # the primary level of v3 section 7, written out again here
CONFIG = dataclasses.replace(
    SMOKE, bootstrap_resamples=200
)  # 200 resamples, block 5
# The system label of the bootstrap generators (the stub cells carry it too).
SYSTEM = "lorenz63"


def _stub_cell(
    weights: np.ndarray,
    err_corr: np.ndarray | None = None,
    cp_constant: np.ndarray | None = None,
    plp_constant: np.ndarray | None = None,
) -> Cell:
    """Build a cell whose test moments have ``w*(H_ref) = weights`` exactly.

    There is one horizon (``H_ref = 30``). With ``E_P = w``, ``E_C = 1 - w``
    and cross moment ``C = 0``, the curvature is 1 and ``w* = E_P / 1 = w``
    (exact for dyadic ``w``, meaning multiples of a power of two). ``err_corr``
    and the constant-error masks, when given, are columns of shape ``(n,)``.
    """
    n = len(weights)
    zeros = np.zeros((n, 1))
    col = lambda a: None if a is None else np.asarray(a)[:, None]
    moments = EnsembleMoments(
        horizons=np.array([30]),
        mean_cp=zeros,
        mean_plp=zeros,
        sq_cp=(1.0 - weights)[:, None],
        sq_plp=weights[:, None],
        cross=zeros,
        analog_seed=np.ones(n),
        est_seed=np.ones(n),
        noise_sens=np.zeros(n),
        err_corr=col(err_corr),
        cp_constant=col(cp_constant),
        plp_constant=col(plp_constant),
    )
    return Cell(
        system="lorenz63",
        noise=0.01,
        library_size=0,
        label="stub",
        setup=None,
        splits={"test": SplitData(moments, None)},
        oracles={},
        horizons=np.array([30]),
    )


def _has_nan(obj: object) -> bool:
    """Return True if a NaN float occurs anywhere in a nested dict or list."""
    if isinstance(obj, float):
        return math.isnan(obj)
    if isinstance(obj, dict):
        return any(_has_nan(v) for v in obj.values())
    if isinstance(obj, (list, tuple)):
        return any(_has_nan(v) for v in obj)
    return False


# Six states by the five library sizes (1000, 3162, 10000, 31623, 100000).
# Every entry is a multiple of 1/8, so w* is exact in the stub cells and the
# means below are exact in binary.
LIB_SIZES = (1_000, 3_162, 10_000, 31_623, 100_000)
TABLE = np.array(
    [
        [0.0, 0.125, 0.25, 0.375, 0.5],
        [0.25, 0.25, 0.5, 0.5, 0.75],
        [0.0, 0.0, 0.0, 0.125, 0.125],
        [0.5, 0.625, 0.625, 0.75, 1.0],
        [0.125, 0.25, 0.375, 0.375, 0.5],
        [0.75, 0.75, 1.0, 1.0, 1.0],
    ]
)


def _library_cells(
    table: np.ndarray, rhos: tuple[float, ...] = (0.01,)
) -> dict:
    """Library-sweep stub: the same weight table at every ``rho``, one column
    per size.
    """
    return {
        (rho, n): _stub_cell(table[:, j])
        for rho in rhos
        for j, n in enumerate(LIB_SIZES)
    }


def test_per_state_spearman_handles_ties() -> None:
    """A state whose weight is the same at every level has no trend (rho = 0).

    The helper under test is ``_per_state_spearman_counted``, the Spearman
    correlation of each row of weights with the noise levels.

    Reference: hand-derived values. A strictly increasing (decreasing) row has
    rank correlation +1 (-1) with the increasing levels. The all-tied row has
    an undefined correlation (zero rank variance); 0 is the documented
    convention of the code, not a mathematical value.

    Tolerance: ``np.allclose`` defaults (rtol 1e-5, atol 1e-8). The expected
    values are exact and the computation is a few float64 operations on small
    numbers (round-off below 1e-15), so the defaults are far above round-off.
    """

    values = np.array(
        [[0.0, 0.0, 0.0, 0.0], [0.1, 0.2, 0.3, 0.4], [0.4, 0.3, 0.2, 0.1]]
    )
    rho, _ = _per_state_spearman_counted(np.array([1.0, 2.0, 3.0, 4.0]), values)
    assert np.allclose(rho, [0.0, 1.0, -1.0])


def test_per_state_spearman_partial_ties_and_non_monotone() -> None:
    """Average ranks for partial ties, and a non-monotone row.

    Reference: Spearman's rho as the Pearson correlation of the ranks, worked
    by hand. Levels 1..4 have ranks 1..4, centered (-1.5, -0.5, 0.5, 1.5), with
    sum of squares 5. Row [0, 0, 0.1, 0.2] has average ranks (1.5, 1.5, 3, 4),
    centered (-1, -1, 0.5, 1.5), sum of squares 4.5 and cross sum 1.5 + 0.5 +
    0.25 + 2.25 = 4.5, so rho = 4.5 / sqrt(4.5 * 5) = 3 / sqrt(10). Row [1, 3,
    2, 4] has ranks (1, 3, 2, 4), centered (-1.5, 0.5, -0.5, 1.5), cross sum
    2.25 - 0.25 - 0.25 + 2.25 = 4 and sum of squares 5, so rho = 4/5.

    Tolerance: ``atol=1e-12``. A handful of float64 operations on numbers of
    order 1 gives an error below 1e-15, so 1e-12 leaves three orders of margin.
    """

    values = np.array([[0.0, 0.0, 0.1, 0.2], [1.0, 3.0, 2.0, 4.0]])
    rho, _ = _per_state_spearman_counted(np.array([1.0, 2.0, 3.0, 4.0]), values)
    assert np.allclose(rho, [3.0 / np.sqrt(10.0), 0.8], rtol=0.0, atol=1e-12)


def test_h2d_is_the_in_distribution_part_only() -> None:
    """Make sure that H2d has only its in-distribution part, with six keys.

    H2d has no shift part and no point-estimate flag.

    Reference: hand calculation. With A4's per-state squared error exactly 1.05
    (1.2) times A3's, the excess ``mean(A4)/mean(A3) - 1`` is 0.05 (0.2), so
    the 10% criterion passes (fails). The whole 95% interval is that single
    value to a few ulp (units in the last place). The key set is the six
    below. The result has no part (ii), no ``shift_*`` keys and no
    ``in_distribution_pass``. It has ``n_failed_resamples``, ``verdict`` and
    ``reason``.

    Tolerance: ``abs=1e-12`` on the excess (two means and a quotient of numbers
    of order 1, about 6 operations at a few 1e-16 each, so three orders of
    margin). The booleans, the verdict and the key set are compared exactly.
    """

    base = np.random.default_rng(7).uniform(1.0, 2.0, 60)

    def scores(factor: float) -> dict[str, RuleScores]:
        """Return A3 and A4 scores whose per-state ratio is ``factor``."""
        make = lambda e: RuleScores(
            mse=np.zeros(1),
            state_mse_ref=e,
            regret=np.zeros(1),
            agreement=0.0,
            km_median=0.0,
            rmst=0.0,
        )
        return {"A3": make(base), "A4": make(factor * base)}

    for factor, excess, ok in ((1.05, 0.05, True), (1.2, 0.2, False)):
        out = h2d_empirical_comparison(scores(factor), SMOKE, SYSTEM)
        assert set(out) == {
            "in_distribution_excess",
            "ci",
            "n_failed_resamples",
            "verdict",
            "reason",
            "pass",
        }
        assert out["in_distribution_excess"] == pytest.approx(excess, abs=1e-12)
        assert out["pass"] is ok and out["verdict"] == (
            "pass" if ok else "fail"
        )
        assert out["reason"] is None and out["n_failed_resamples"] == 0


# H2a, "once the seeds are fixed, w* does not depend on horizon or
# instability" (v3 section 2). Part (i) uses initial segments of the
# horizons. Part (ii) uses quadratic seed controls and the two-part
# treatment. The recovery tests use n = 2000 and the exact population values
# of the mathematics note.

PRIMARY = 1.0 - 0.05 / 3.0


def _hand_controls(x: np.ndarray) -> np.ndarray:
    """Return the controls ``Q = [x1, x2, x1^2, x2^2, x1 x2]`` of ``x``.

    The input ``x`` is a centered ``(n, 2)`` array. The columns are written out
    by hand, so the test does not reuse the code under test.
    """
    c = x - x.mean(axis=0)
    return np.column_stack(
        [
            c[:, 0],
            c[:, 1],
            c[:, 0] * c[:, 0],
            c[:, 1] * c[:, 1],
            c[:, 0] * c[:, 1],
        ]
    )


def _qr_partial_corr(
    target: np.ndarray, variable: np.ndarray, controls: np.ndarray
) -> float:
    """Partial correlation by QR residuals and a hand-written Pearson formula.

    An independent reference: it avoids both ``lstsq`` and ``np.corrcoef``.
    """
    design = np.column_stack([np.ones(len(target)), controls])
    q_mat, _ = np.linalg.qr(design)
    res_t = target - q_mat @ (q_mat.T @ target)
    res_v = variable - q_mat @ (q_mat.T @ variable)
    res_t, res_v = res_t - res_t.mean(), res_v - res_v.mean()
    return float(
        np.sum(res_t * res_v) / np.sqrt(np.sum(res_t**2) * np.sum(res_v**2))
    )


def test_quadratic_controls_columns_and_contract() -> None:
    """``quadratic_controls`` returns the five columns of the centered seeds.

    Reference: the five columns written out by hand from the centered input.
    Tolerance: exact (``==``), since both sides do the same float operations.
    Input of the wrong shape or with non-finite entries raises.
    """

    x = np.random.default_rng(3).normal(size=(40, 2)) + 5.0
    assert np.array_equal(quadratic_controls(x), _hand_controls(x))
    with pytest.raises(ValueError):
        quadratic_controls(x[:, :1])
    with pytest.raises(ValueError):
        quadratic_controls(
            np.where(np.arange(80).reshape(40, 2) == 7, np.nan, x)
        )


def test_partial_correlation_with_quadratic_controls_constructed_case() -> None:
    """Make sure that a constructed case gives exactly ``1/sqrt(2)``.

    Reference: closed form. The vectors ``q`` and ``p`` lie in the span of
    ``[1, Q]``, while ``u`` and ``v`` are orthonormal and orthogonal to every
    column of ``[1, Q]`` (taken from the QR factorization of ``[1, Q, a, b]``
    at n = 200). The target is ``q + u`` and the variable ``p + u + v``. After
    the controls are removed, the correlation of ``u`` and ``u + v`` is ``u.(u
    + v) / (|u| |u + v|) = 1 / sqrt(2)``.

    Tolerance: 1e-12. The condition number of ``[1, Q]`` is about 10 after
    centering, so round-off is about cond * eps = 1e-14, two orders below.
    """

    rng = np.random.default_rng(11)
    x = rng.multivariate_normal([0.0, 0.0], [[1.0, 0.5], [0.5, 1.0]], size=200)
    controls = _hand_controls(x)
    design = np.column_stack([np.ones(200), controls])
    q_mat, _ = np.linalg.qr(
        np.column_stack([design, rng.normal(size=200), rng.normal(size=200)])
    )
    u, v = q_mat[:, 6], q_mat[:, 7]
    target = design @ np.array([0.3, 1.0, -2.0, 0.5, 0.2, 0.7]) + u
    variable = design @ np.array([-1.0, 0.4, 0.1, 0.9, -0.5, 0.3]) + u + v
    assert (
        abs(partial_correlation(target, variable, controls) - 1 / np.sqrt(2))
        < 1e-12
    )


def test_partial_correlation_with_quadratic_controls_matches_qr_reference() -> (
    None
):
    """Make sure that random data give the value of QR residuals and Pearson.

    Reference: ``np.linalg.qr`` projection and a hand-written Pearson formula
    (independent of ``lstsq`` and ``np.corrcoef``), on n = 200 random states.
    The same agreement holds for the centering chosen on a resample:
    re-centered controls give the same value, because the span of ``[1, Q]``
    does not change under translation.

    Tolerance: 1e-12 (round-off about cond * eps = 1e-14).
    """

    rng = np.random.default_rng(12)
    x = rng.normal(size=(200, 2)) @ np.array([[1.0, 0.4], [0.0, 0.9]]) + 3.0
    target, variable = (
        rng.normal(size=200),
        rng.normal(size=200) + 0.3 * x[:, 0] ** 2,
    )
    controls = quadratic_controls(x)
    ours = partial_correlation(target, variable, controls)
    assert (
        abs(ours - _qr_partial_corr(target, variable, _hand_controls(x)))
        < 1e-12
    )
    idx = rng.integers(0, 200, 200)  # a resample with repeats
    resampled = partial_correlation(target[idx], variable[idx], controls[idx])
    recentered = partial_correlation(
        target[idx], variable[idx], _hand_controls(x[idx])
    )
    assert abs(resampled - recentered) < 1e-12


def _synthetic(
    model: str, n: int, rng: np.random.Generator, tail: float = 0.02
) -> dict:
    """Build the synthetic H2a models S0, S1, S2 and S0n, and return the arrays.

    The seeds ``x`` are normal with covariance ``[[1, .5], [.5, 1]]``. The
    variables ``z, e, eta, g`` are independent standard normals. With ``bump =
    a (x1^2 - 1)``: ``Lam = .5 x1 - .3 x2 + z + bump``, ``L = 2 (x2 - x1) + bI
    z + 1.2 e + bump`` and ``h = .8 x1 - .4 x2 + bZ z + eta + bump``. The
    weight is ``w* = 0`` if and only if ``h > c0 = Phi^-1(.7) sqrt(Var h)``,
    with the population variance ``Var h = .48 + bZ^2 + 1 + 2 a^2``. Else
    ``w* = 1`` if and only if ``g > Phi^-1(1 - tail)``, else ``w* =
    sigmoid(L)``. The models are S0 (bI = bZ = a = 0), S1 (bI = .447), S2 (bZ
    = .5) and S0n (a = .6). See question Q-A8 of the mathematics note.
    """

    b_i, b_z, a = {
        "S0": (0.0, 0.0, 0.0),
        "S1": (0.447, 0.0, 0.0),
        "S2": (0.0, 0.5, 0.0),
        "S0n": (0.0, 0.0, 0.6),
    }[model]
    x = rng.multivariate_normal([0.0, 0.0], [[1.0, 0.5], [0.5, 1.0]], size=n)
    z, e, eta, g = (rng.normal(size=n) for _ in range(4))
    bump = a * (x[:, 0] ** 2 - 1.0)
    lam = 0.5 * x[:, 0] - 0.3 * x[:, 1] + z + bump
    logit_w = 2.0 * (x[:, 1] - x[:, 0]) + b_i * z + 1.2 * e + bump
    hurdle = 0.8 * x[:, 0] - 0.4 * x[:, 1] + b_z * z + eta + bump
    c_zero = norm.ppf(0.7) * np.sqrt(0.48 + b_z**2 + 1.0 + 2.0 * a**2)
    weight = 1.0 / (1.0 + np.exp(-logit_w))
    weight = np.where(g > norm.ppf(1.0 - tail), 1.0, weight)
    weight = np.where(hurdle > c_zero, 0.0, weight)
    return {"x": x, "lam": lam, "w": weight}


def _run_part_ii(data: dict, seed: int = 2) -> dict:
    """Run ``h2a_part_ii`` on a synthetic data set with 2000 resamples."""
    return h2a_part_ii(
        data["w"],
        data["lam"],
        data["x"],
        n_resamples=2000,
        block=5,
        seed=seed,
        level=PRIMARY,
    )


def _assert_recovery(result: dict, targets: dict[str, float]) -> None:
    """Make sure that each point estimate is near its true value.

    The bound is ``4/sqrt(n_part)``, with ``n_part`` the states of the part.
    """
    for name, truth in targets.items():
        part = result["part_ii"][name]
        assert abs(part["partial_corr"] - truth) < 4.0 / np.sqrt(
            part["n_states"]
        ), name


def test_recovery_under_the_null_models_no_part_fails() -> None:
    """Make sure that no part fails under the null models S0 and S0n.

    Every population value is exactly 0.

    Reference: exact population values (question Q-A8 of the mathematics
    note). With quadratic controls the residual of Lambda_tilde is ``z`` (for
    S0n too, since the bump lies in the span of ``[1, Q]``). That residual is
    independent of every target and filter, so each part has population value
    0.

    Tolerance: 4/sqrt(n_part) on the point estimate. The standard deviation of
    the estimate is at most 1.02/sqrt(n_part), so 4 SD gives a false-failure
    probability of about 1e-4 per check. For the verdict, a separate
    measurement of the no-fail margins of (ii-b) at n = 2000, R = 2000 (40
    replicates, S0) gave 5.3 SD on the upper bound and 5.8 SD on the lower
    bound. Seeds are fixed in the test.
    """
    for model, seed in (("S0", 101), ("S0n", 102)):
        data = _synthetic(model, 2000, np.random.default_rng(seed))
        result = _run_part_ii(data)
        _assert_recovery(result, {"zero": 0.0, "interior": 0.0})
        assert all(
            p["verdict"] != "fail" for p in result["part_ii"].values()
        ), model
        assert result["part_ii_verdict"] != "fail"
        assert (
            "one" not in result["part_ii"]
        )  # 1.4% of states: below the 5% trigger


def test_recovery_with_three_parts_under_the_null() -> None:
    """Make sure that the third part appears under S0 and that no part fails.

    About 8% of the states have ``w* = 1``, so part (ii-c) is added.

    Reference: the exact value 0 for each part (the indicator ``1{w* = 1}``
    depends on ``g`` only, which is independent of Lambda_tilde given the
    seeds). Tolerance as in the other null checks.
    """

    # P(g > t) among the 70% non-zero states: about 8% of all states at w* = 1.
    tail = 0.115
    data = _synthetic("S0", 2000, np.random.default_rng(103), tail=tail)
    assert 0.05 < np.mean(data["w"] == 1.0) < 0.11 and norm.ppf(1.0 - tail) > 0
    result = _run_part_ii(data)
    assert set(result["part_ii"]) == {"zero", "interior", "one"}
    _assert_recovery(result, {"zero": 0.0, "interior": 0.0, "one": 0.0})
    assert result["part_ii_verdict"] != "fail"
    assert result["n_w_one"] == int(np.sum(data["w"] == 1.0))


def test_recovery_s1_interior_part_fails_and_zero_part_does_not() -> None:
    """Make sure that part (ii-b) fails under S1, at value 0.3490686853.

    Reference: closed form. The residual of the logit given the controls is
    ``bI z + 1.2 e``, so ``r = bI / sqrt(bI^2 + 1.44)``. Part (ii-a) is 0
    because the hurdle does not depend on ``z``.

    Tolerance: 4/sqrt(n_part). A separate measurement at n = 2000, R = 2000,
    blocks of 5 (40 replicates) gave a fail margin of 6.9 SD of the lower
    bound: (E[lo] - 0.1)/SD(lo) with E[lo] = 0.291 and SD(lo) = 0.0275. The
    no-fail margin on (ii-a) is 7.0 SD in the mathematics note (15 bootstraps,
    not measured again).
    """
    result = _run_part_ii(_synthetic("S1", 2000, np.random.default_rng(104)))
    _assert_recovery(result, {"zero": 0.0, "interior": 0.3490686853})
    assert result["part_ii"]["interior"]["verdict"] == "fail"
    assert result["part_ii"]["zero"]["verdict"] != "fail"
    assert result["part_ii_verdict"] == "fail"


def test_recovery_s2_zero_part_fails_and_interior_part_does_not() -> None:
    """Make sure that part (ii-a) fails under S2, at value 0.3157925466.

    Reference: part (ii-a) by 2-D Gauss-Hermite quadrature of ``Cov(1{h > c0},
    z)`` (stable to 10 digits from 40 to 160 nodes, question Q-A8 of the
    mathematics note). Part (ii-b) is 0 because the logit residual ``1.2 e`` is
    independent of the selection. Part (ii-c) is not triggered at 1.4% of
    states and is not asserted.

    Tolerance: 4/sqrt(n_part). The fail margin is at least 9.1 SD and the
    no-fail margin on (ii-b) at least 5.75 SD.
    """
    result = _run_part_ii(_synthetic("S2", 2000, np.random.default_rng(105)))
    _assert_recovery(result, {"zero": 0.3157925466, "interior": 0.0})
    assert result["part_ii"]["zero"]["verdict"] == "fail"
    assert result["part_ii"]["interior"]["verdict"] != "fail"
    assert result["part_ii_verdict"] == "fail"


def test_quadratic_controls_remove_the_nonlinear_confound_that_linear_ones_miss() -> (
    None
):
    """Make sure that quadratic controls remove a confound that linear miss.

    The model is S0n. With linear controls part (ii-a) is about 0.306 (at
    least 0.05). With quadratic controls it is at most 0.0065.

    Reference: an independent QR partial correlation (not the code under test)
    on n = 4e5 states. The population values are 0.306 (Monte Carlo SE 0.002)
    with linear controls and 0 with quadratic ones.

    Tolerance: the quadratic value must be below 0.0065, which is 4 SE of
    ``sqrt(1/n) = 0.0016``. The linear value must be at least 0.05, about 150
    SE below its true value.
    """
    data = _synthetic("S0n", 400_000, np.random.default_rng(106))
    zero = (data["w"] == 0.0).astype(float)
    linear = abs(_qr_partial_corr(zero, data["lam"], data["x"]))
    quadratic = abs(
        _qr_partial_corr(zero, data["lam"], _hand_controls(data["x"]))
    )
    assert linear >= 0.05
    assert quadratic <= 0.0065


def test_parts_share_the_resamples_and_refit_inside_each_one() -> None:
    """The parts use the same index sets, filter inside each resample and
    refit.

    Reference: an independent loop over ``block_resample_indices`` (same
    integer seed) that filters the interior states inside each resample and
    calls ``_qr_partial_corr`` (QR, not lstsq) with controls centered on the
    full sample. The intervals of the code must equal ``percentile_interval``
    of the reference values.

    Tolerance: 1e-10. The reference differs from the code only by round-off (QR
    against lstsq, about 1e-14 per value; quantiles interpolate two values).
    """

    data = _synthetic("S1", 300, np.random.default_rng(107))
    controls = _hand_controls(data["x"])
    zero = (data["w"] == 0.0).astype(float)
    interior = (data["w"] > 0.0) & (data["w"] < 1.0)
    inner = np.where(
        interior, data["w"], 0.5
    )  # placeholder outside the interior, never read
    logit = np.log(inner / (1.0 - inner))
    ref = {"zero": [], "interior": []}
    for idx in block_resample_indices(300, 100, 5, 9):
        ref["zero"].append(
            _qr_partial_corr(zero[idx], data["lam"][idx], controls[idx])
        )
        sel = idx[interior[idx]]
        ref["interior"].append(
            _qr_partial_corr(logit[sel], data["lam"][sel], controls[sel])
        )
    result = h2a_part_ii(
        data["w"],
        data["lam"],
        data["x"],
        n_resamples=100,
        block=5,
        seed=9,
        level=PRIMARY,
    )
    for name in ("zero", "interior"):
        lo, hi, n_failed = percentile_interval(np.array(ref[name]), PRIMARY)
        assert result["part_ii"][name]["n_failed_resamples"] == n_failed == 0
        assert np.allclose(
            result["part_ii"][name]["ci"], [lo, hi], atol=1e-10, rtol=0
        )
    assert result["part_ii"]["interior"]["n_states"] == int(interior.sum())
    assert result["part_ii"]["zero"]["n_states"] == 300


def test_constant_indicator_resamples_are_counted_as_failed() -> None:
    """Make sure that a resample with a constant indicator counts as failed.

    The verdict guards count it. They do not drop it.

    Reference: the number of resamples (from ``block_resample_indices``, same
    integer seed) in which the ``1{w* = 0}`` indicator is constant, counted
    here by hand. With 3 zeros among 100 states, many resamples hold none.

    Tolerance: exact integer. The failures reach the threshold ``floor((B - 1)
    a) + 1``, so both bounds are infinite and the part is inconclusive with the
    reason from ``criterion_verdict`` (never a pass or fail from the finite
    part).
    """

    rng = np.random.default_rng(108)
    n = 100
    weight = rng.uniform(0.1, 0.9, n)
    weight[[10, 11, 60]] = 0.0
    seeds, lam = rng.normal(size=(n, 2)), rng.normal(size=n)
    expected = sum(
        1
        for idx in block_resample_indices(n, 200, 5, 4)
        if np.ptp((weight[idx] == 0.0).astype(float)) == 0.0
    )
    assert 20 < expected < 200
    part = h2a_part_ii(
        weight, lam, seeds, n_resamples=200, block=5, seed=4, level=PRIMARY
    )["part_ii"]["zero"]
    assert part["n_failed_resamples"] == expected
    assert part["ci"] == [-np.inf, np.inf]
    assert (
        part["verdict"] == "inconclusive"
        and part["reason"] == "failed resamples >= threshold"
    )


def test_third_part_triggers_at_six_of_one_hundred_and_not_at_five() -> None:
    """Make sure that the third part needs over 5% of states at ``w* = 1``.

    Reference: hand counts on constructed weights (n = 100). With 6 states at
    ``w* = 1``, ``20 * 6 > 100`` so the third part exists; with 5, ``20 * 5 =
    100`` is not strictly more, so it does not. The zero indicator is ``w ==
    0.0`` and the interior is ``0 < w < 1``; ``np.clip`` returns exact 0.0 and
    1.0, so the equality tests are exact. Tolerance: exact.
    """

    rng = np.random.default_rng(109)
    seeds, lam = rng.normal(size=(100, 2)), rng.normal(size=100)
    for n_one, expected in ((6, True), (5, False)):
        weight = rng.uniform(0.2, 0.8, 100)
        weight[:20] = 0.0
        weight[20 : 20 + n_one] = 1.0
        result = h2a_part_ii(
            weight, lam, seeds, n_resamples=20, block=5, seed=1, level=PRIMARY
        )
        assert ("one" in result["part_ii"]) is expected
        assert result["n_w_zero"] == 20 and result["n_w_one"] == n_one
        assert result["part_ii"]["interior"]["n_states"] == 80 - n_one
        assert result["part_ii"]["zero"]["n_states"] == 100


def test_part_ii_verdicts_use_the_open_band_and_the_multi_part_rule(
    monkeypatch,
) -> None:
    """Make sure that part (ii) uses the open band and the multi-part rule.

    The band (-0.1, 0.1) is open. Part (ii) fails if and only if a part fails.
    The guard needs 50 states: 49 is inconclusive.

    Reference: hand-enumerated cases on crafted bootstrap values. The patched
    ``bootstrap_values`` returns columns that are half ``lo`` and half ``hi``,
    so the percentile interval is exactly ``(lo, hi)`` (quantiles at 0.0083 and
    0.9917 of a two-valued column). Cases: (-0.0999, 0.0999) passes. (-0.1,
    0.05) is inconclusive (open edge). (0.1, 0.3) fails. (-0.3, -0.1) fails.
    The combination is enumerated over all 3^2 and 3^3 triples of verdicts.
    Tolerance: exact.
    """

    from lpcstudy.hypotheses.h2 import knob_response
    from lpcstudy.hypotheses.h2 import paired_changes
    from lpcstudy.hypotheses.h2 import separation
    from lpcstudy.statistics import verdicts

    cases = {
        "pass": (-0.0999, 0.0999),
        "inconclusive": (-0.1, 0.05),
        "fail": (0.1, 0.3),
    }
    assert verdicts.combine_verdicts(["fail", "pass"]) == "fail"
    rng = np.random.default_rng(110)

    def run(bounds: list[tuple[float, float]], n: int, n_one: int) -> dict:
        """Run part (ii) with patched bootstrap bounds on ``n`` states."""
        weight = rng.uniform(0.2, 0.8, n)
        weight[: n // 3] = 0.0
        weight[n // 3 : n // 3 + n_one] = 1.0
        seeds, lam = rng.normal(size=(n, 2)), rng.normal(size=n)
        values = np.column_stack(
            [np.repeat([lo, hi], 100) for lo, hi in bounds]
        )
        monkeypatch.setattr(
            separation,
            "bootstrap_values",
            lambda *a, **k: (np.full(len(bounds), 0.0), values),
        )
        monkeypatch.setattr(
            paired_changes,
            "bootstrap_values",
            lambda *a, **k: (np.full(len(bounds), 0.0), values),
        )
        monkeypatch.setattr(
            knob_response,
            "bootstrap_values",
            lambda *a, **k: (np.full(len(bounds), 0.0), values),
        )
        return separation.h2a_part_ii(
            weight, lam, seeds, n_resamples=200, block=5, seed=0, level=PRIMARY
        )

    for triple in itertools.product(cases, repeat=2):
        out = run([cases[t] for t in triple], 100, 0)
        assert [
            out["part_ii"][k]["verdict"] for k in ("zero", "interior")
        ] == list(triple)
        want = (
            "fail"
            if "fail" in triple
            else "pass" if set(triple) == {"pass"} else "inconclusive"
        )
        assert out["part_ii_verdict"] == want
    for triple in itertools.product(cases, repeat=3):
        out = run([cases[t] for t in triple], 100, 10)
        assert [
            out["part_ii"][k]["verdict"] for k in ("zero", "interior", "one")
        ] == list(triple)
        want = (
            "fail"
            if "fail" in triple
            else "pass" if set(triple) == {"pass"} else "inconclusive"
        )
        assert out["part_ii_verdict"] == want
    # (-0.3, -0.1) fails at the other edge. By the verdict guards, n = 49 is
    # inconclusive and n = 50 is computed.
    assert (
        run([(-0.3, -0.1), (0.0, 0.05)], 100, 0)["part_ii"]["zero"]["verdict"]
        == "fail"
    )
    small = run([(-0.05, 0.05), (-0.05, 0.05)], 49, 0)["part_ii"]["zero"]
    assert (
        small["verdict"] == "inconclusive"
        and small["reason"] == "n_states < 50"
    )
    assert (
        run([(-0.05, 0.05), (-0.05, 0.05)], 50, 0)["part_ii"]["zero"]["verdict"]
        == "pass"
    )


def test_part_ii_rejects_bad_input() -> None:
    """Make sure that bad input raises.

    The cases are a length mismatch, weights outside [0, 1] and non-finite
    weights. Reference: the documented contract of ``h2a_part_ii``. Tolerance:
    none.
    """

    rng = np.random.default_rng(111)
    w, lam, x = (
        rng.uniform(0.2, 0.8, 60),
        rng.normal(size=60),
        rng.normal(size=(60, 2)),
    )
    kwargs = {"n_resamples": 5, "block": 5, "seed": 0}
    with pytest.raises(ValueError):
        h2a_part_ii(w, lam[:-1], x, **kwargs)
    with pytest.raises(ValueError):
        h2a_part_ii(w + 0.5, lam, x, **kwargs)
    with pytest.raises(ValueError):
        h2a_part_ii(np.where(np.arange(60) == 3, np.nan, w), lam, x, **kwargs)


# H2a(i) on a hand-built table: horizons 1, 2 and 4 Lyapunov times (LT).
T8_SMALL = np.array(
    [[1, 1, 1], [1, 1, 0], [1, 0, 0], [1, 0, 1], [0, 1, 1], [0, 0, 0]], bool
)
T8_WEIGHT = np.array(
    [
        [0.10, 0.50, 0.30],
        [0.20, 0.60, 0.90],
        [0.40, 0.70, 0.80],
        [0.05, 0.45, 0.95],
        [0.30, 0.10, 0.90],
        [0.50, 0.50, 0.50],
    ]
)
# Ranges by hand: state 0 over horizons 1, 2, 4: 0.50 - 0.10; state 1 over
# horizons 1, 2: 0.60 - 0.20.
T8_RANGE_0, T8_RANGE_1 = 0.50 - 0.10, 0.60 - 0.20


def _t8(**kw):
    """Run ``h2a_initial_segments`` on the hand-built table."""
    return h2a_initial_segments(
        T8_WEIGHT,
        T8_SMALL,
        ["1", "2", "4"],
        n_resamples=10,
        block=2,
        seed=3,
        level=PRIMARY,
        **kw,
    )


def test_initial_segments_on_a_hand_built_table() -> None:
    """Make sure that H2a(i) gives the hand values on a hand-built table.

    The table has L = 3, 2, 1, 1, 0, 0, non-contiguous states and a complete
    case.

    Reference: hand enumeration. The small sets {1,2,4}, {1,2}, {1}, {1,4},
    {2,4}, {} give L = 3, 2, 1, 1, 0, 0, so states 0 and 1 are eligible. Their
    ranges are 0.50 - 0.10 over three horizons and 0.60 - 0.20 over the first
    two (state 1's third horizon is ignored although ``w* = 0.90`` would widen
    the range). The v1 rule (at least two small horizons) admitted states 0, 1,
    3 and 4. Of these, 3 ({1,4}) and 4 ({2,4}) are not initial segments, so 2
    are non-contiguous. The complete-case median equals the median of the
    {1,2,4} span.

    Tolerance: exact (``==``). The reference uses the same float subtraction.
    """
    out = _t8()
    assert out["n_eligible_states"] == 2 and out["n_excluded_states"] == 4
    assert out["n_noncontiguous_states"] == 2
    assert out["median_range"] == np.median([T8_RANGE_0, T8_RANGE_1])
    assert out["range_by_span"]["1-2"] == {"median": T8_RANGE_1, "n_states": 1}
    assert out["range_by_span"]["1-2-4"] == {
        "median": T8_RANGE_0,
        "n_states": 1,
    }
    assert (
        out["complete_case"]["median_range"]
        == out["range_by_span"]["1-2-4"]["median"]
    )
    assert out["complete_case"]["n_states"] == 1
    assert (
        out["part_i_verdict"] == "inconclusive"
        and out["part_i_reason"] == "n_states < 50"
    )


def test_initial_segments_resampled_statistic_on_an_index_array_with_repeats(
    monkeypatch,
) -> None:
    """Make sure that an index array with repeats gives the hand median.

    Reference: hand medians. The index array [0, 0, 1, 2, 5, 1] holds eligible
    states 0, 0, 1, 1 (median of [r0, r0, r1, r1] = (r0 + r1) / 2) and complete
    cases 0, 0 (median r0). With [2, 3, 4, 5] (no eligible state) the statistic
    is NaN, which the bootstrap counts as failed. The statistic is captured by
    patching ``bootstrap_values`` in the module under test. Tolerance: exact.
    """
    from lpcstudy.hypotheses.h2 import knob_response
    from lpcstudy.hypotheses.h2 import paired_changes
    from lpcstudy.hypotheses.h2 import separation
    from lpcstudy.statistics import bootstrap

    captured = {}
    real = bootstrap.bootstrap_values

    def spy(statistic, *args, **kwargs):
        """Record the statistic, then call the real function."""
        captured["stat"] = statistic
        return real(statistic, *args, **kwargs)

    monkeypatch.setattr(separation, "bootstrap_values", spy)
    monkeypatch.setattr(paired_changes, "bootstrap_values", spy)
    monkeypatch.setattr(knob_response, "bootstrap_values", spy)
    _t8()
    stat = captured["stat"]
    assert np.array_equal(
        stat(np.array([0, 0, 1, 2, 5, 1])),
        [
            np.median([T8_RANGE_0, T8_RANGE_0, T8_RANGE_1, T8_RANGE_1]),
            T8_RANGE_0,
        ],
    )
    assert np.all(np.isnan(stat(np.array([2, 3, 4, 5]))))


def test_initial_segments_pass_when_every_range_is_small() -> None:
    """Sixty identical eligible states with range 0.02 give a degenerate
    interval and a pass.

    Reference: hand values. Each state has small set {1,2} and weights (0.30,
    0.32, 0.9). Its range is taken over the first two horizons only (0.32 -
    0.30), not over the third (0.9 would give 0.6). The interval is degenerate
    because every resample holds the same value; the upper bound is below 0.1,
    so ``criterion_verdict`` gives "pass". The {1,2,4} span is empty (median
    NaN, count 0). Tolerance: exact (the same float subtraction).
    """

    weight = np.tile([0.30, 0.32, 0.9], (60, 1))
    small = np.tile([True, True, False], (60, 1))
    out = h2a_initial_segments(
        weight,
        small,
        ["1", "2", "4"],
        n_resamples=50,
        block=5,
        seed=1,
        level=PRIMARY,
    )
    assert (
        out["median_range"] == 0.32 - 0.30
        and out["range_ci"] == [out["median_range"]] * 2
    )
    assert out["n_eligible_states"] == 60 and out["part_i_verdict"] == "pass"
    assert out["range_by_span"]["1-2"]["n_states"] == 60
    assert out["range_by_span"]["1-2-4"]["n_states"] == 0
    assert np.isnan(out["range_by_span"]["1-2-4"]["median"])


def test_initial_segments_band_is_open_at_the_upper_edge() -> None:
    """Make sure that the H2a(i) band is open at its upper edge 0.1.

    H2a(i) passes if and only if the upper bound is below 0.1. It fails if and
    only if the lower bound is at least 0.1.

    Reference: hand cases on 60 states. All weights equal give range 0 (upper
    bound 0 < 0.1: pass). Weights (0.125, 0.25, 0.125) give range 0.25 - 0.125
    = 0.125 exactly (lower bound 0.125 >= 0.1: fail). The edge itself (a lower
    bound of exactly 0.1 fails, an upper bound of exactly 0.1 does not pass)
    belongs to ``criterion_verdict`` and is tested with it in
    ``test_statistics``. Tolerance: exact.
    """

    small = np.ones((60, 3), bool)
    flat = np.zeros((60, 3))
    wide = np.tile([0.125, 0.25, 0.125], (60, 1))
    kw = {"n_resamples": 30, "block": 5, "seed": 2, "level": PRIMARY}
    assert (
        h2a_initial_segments(flat, small, ["1", "2", "4"], **kw)[
            "part_i_verdict"
        ]
        == "pass"
    )
    assert (
        h2a_initial_segments(wide, small, ["1", "2", "4"], **kw)[
            "part_i_verdict"
        ]
        == "fail"
    )


# Q-N: the reading table of v3 section 7, the regressor parameters and the
# two-part treatment.


def test_qn_reading_returns_each_reading_at_the_table_boundaries() -> None:
    """Make sure that ``qn_reading`` follows the v3 section 7 table exactly.

    The bounds are not rounded.

    Reference: the table, enumerated by hand. Upper < 0.05 and lower <= 0:
    "reduces". Lower > 0 and upper < 0.05: "distinct but small". Lower > 0 and
    upper >= 0.05: "substantial". Otherwise: "undetermined". Cases: (0, 0.04)
    reduces; (0, 0.05) is undetermined (an upper bound of exactly 0.05 is not
    below 0.05 and a lower bound of exactly 0 is not above 0); (nextafter(0,
    1), nextafter(0.05, 0)) is distinct but small; (0.01, 0.05) is substantial;
    (-0.01, 0.06) is undetermined; a NaN bound is undetermined. Tolerance:
    exact strings.
    """

    assert qn_reading(0.0, 0.04) == "reduces"
    assert qn_reading(-0.2, 0.0499) == "reduces"
    assert qn_reading(0.0, 0.05) == "undetermined"
    assert (
        qn_reading(np.nextafter(0.0, 1.0), np.nextafter(0.05, 0.0))
        == "distinct but small"
    )
    assert qn_reading(0.01, 0.05) == "substantial"
    assert qn_reading(0.2, 0.9) == "substantial"
    assert qn_reading(-0.01, 0.06) == "undetermined"
    assert qn_reading(float("nan"), 0.01) == "undetermined"
    assert qn_reading(0.01, float("nan")) == "undetermined"
    assert qn_reading(-np.inf, np.inf) == "undetermined"


def test_qn_regressor_parameters_and_seed() -> None:
    """Make sure that the Q-N regressor has the stated parameters and seed.

    Reference: the literal parameter values of Methods v2 section M10 E3
    (max_iter 300, learning_rate 0.05, max_leaf_nodes 15, min_samples_leaf 20)
    and of DEC-0008 A4 (definitions) in docs/agent/records/decisions.md
    (l2_regularization 1.0), with early_stopping False. The seed is
    ``sklearn_seed(seed, "qn-regressor")``: the raw seed for DEV-0 and a 32-bit
    value for a 62-bit seed. A raw seed of 2^32 or more makes scikit-learn
    raise, so the fit must not get it. The DEV-1 value is read from the seed
    registry with ``json.load``. Tolerance: exact.
    """

    params = qn_regressor(20261005).get_params()
    expected = {
        "max_iter": 300,
        "learning_rate": 0.05,
        "max_leaf_nodes": 15,
        "min_samples_leaf": 20,
        "l2_regularization": 1.0,
        "early_stopping": False,
        "random_state": 20261005,
    }
    assert {k: params[k] for k in expected} == expected
    with REGISTRY_PATH.open() as handle:
        dev1 = next(
            e["value"] for e in json.load(handle)["seeds"] if e["id"] == "DEV-1"
        )
    model = qn_regressor(dev1)
    assert (
        model.get_params()["random_state"]
        == sklearn_seed(dev1, "qn-regressor")
        < 2**32
    )
    rng = np.random.default_rng(21)
    model.fit(
        rng.normal(size=(60, 3)), rng.normal(size=60)
    )  # would raise for a raw 62-bit seed


def test_delta_r2_equals_sklearn_r2_score_difference() -> None:
    """Make sure that ``delta_r2`` is a difference of ``r2_score`` values.

    The difference is ``r2_score(y, p4) - r2_score(y, p3)``, also on
    resamples.

    Reference: ``sklearn.metrics.r2_score`` on a fixed synthetic case (n = 200,
    ``make_rng``), for a continuous target and a 0/1 target, on all rows and on
    a resample with repeats (``r2_score(y[idx], p[idx])``).

    Tolerance: 1e-12. Both compute ``1 - SS_res/SS_tot`` in float64 with
    different summation orders; the error is about n eps = 5e-14. A constant
    target or an empty row set gives NaN (a failed resample).
    """

    rng = make_rng(7, "delta-r2")
    for y in (
        rng.normal(size=200),
        (rng.uniform(size=200) < 0.3).astype(float),
    ):
        p3 = y + rng.normal(scale=0.8, size=200)
        p4 = y + rng.normal(scale=0.5, size=200)
        full = np.arange(200)
        assert (
            abs(delta_r2(y, p3, p4, full) - (r2_score(y, p4) - r2_score(y, p3)))
            < 1e-12
        )
        idx = rng.integers(0, 200, 200)
        ref = r2_score(y[idx], p4[idx]) - r2_score(y[idx], p3[idx])
        assert abs(delta_r2(y, p3, p4, idx) - ref) < 1e-12
    constant = np.zeros(200)
    assert np.isnan(delta_r2(constant, p3, p4, np.arange(200)))
    assert np.isnan(delta_r2(y, p3, p4, np.array([], dtype=int)))


def _qn_synthetic(n_train: int, n_test: int, seed: int) -> dict:
    """Build profiles with a known dependence of ``w*``.

    The weight ``w*`` depends on the first coordinates and a little on N.
    """
    rng = np.random.default_rng(seed)

    def draw(n: int) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """Draw ``n`` profiles, weights and log horizons."""
        x = rng.normal(size=(n, 4))
        score = (
            1.2 * x[:, 0]
            - 0.8 * x[:, 1]
            + 0.6 * x[:, 3]
            + 0.5 * rng.normal(size=n)
        )
        weight = 1.0 / (1.0 + np.exp(-score))
        weight = np.where(score < -1.5, 0.0, np.where(score > 2.2, 1.0, weight))
        return x, weight, x[:, 0] + 0.3 * x[:, 3] + 0.3 * rng.normal(size=n)

    x_tr, w_tr, t_tr = draw(n_train)
    x_te, w_te, t_te = draw(n_test)
    return {
        "x_train": x_tr,
        "w_train": w_tr,
        "log_t_train": t_tr,
        "x_test": x_te,
        "w_test": w_te,
        "log_t_test": t_te,
    }


def _reference_fit_predict(
    data: dict,
    cols: list[int],
    rows: np.ndarray,
    y: np.ndarray,
    x_test: np.ndarray,
) -> np.ndarray:
    """Fit a gradient-boosted regressor with literal parameters, then predict.

    The prediction is on ``x_test``. The parameter values are written out here
    on purpose, so the tests do not reuse ``qn_regressor``, the function under
    test.
    """
    model = HistGradientBoostingRegressor(
        max_iter=300,
        learning_rate=0.05,
        max_leaf_nodes=15,
        min_samples_leaf=20,
        l2_regularization=1.0,
        early_stopping=False,
        random_state=5,
    )
    return model.fit(data["x_train"][rows][:, cols], y[rows]).predict(
        x_test[:, cols]
    )


def test_qn_profile_block_matches_an_independent_fit_and_scores() -> None:
    """Make sure that the Q-N block matches an independent fit and scores.

    The block holds targets, training sets, point values, counts and readings.

    Reference: built independently in the test from the two-part treatment.
    The logit is fitted on the interior (0 < w* < 1) training states only and
    scored on the interior test states. The indicator ``1{w* = 0}`` is fitted
    on all states, and so is the log horizon. All use
    ``HistGradientBoostingRegressor`` built from the literal parameters of the
    regressor test (not ``qn_regressor``) and ``sklearn.metrics.r2_score``. The
    out-of-[0, 1] predictions of the indicator are counted, not clipped. The
    test also checks ``reading == qn_reading(*ci)`` for the interior and
    indicator targets, and that the log horizon has no reading.

    Tolerance: 1e-12 on R^2 and Delta R^2 (same data, same deterministic fits.
    Only the summation order of the R^2 differs, about n eps). Counts are
    exact.
    """

    d = _qn_synthetic(500, 200, 31)

    int_tr = (d["w_train"] > 0) & (d["w_train"] < 1)
    int_te = (d["w_test"] > 0) & (d["w_test"] < 1)
    logit_tr = np.log(
        np.where(int_tr, d["w_train"], 0.5)
        / (1 - np.where(int_tr, d["w_train"], 0.5))
    )
    logit_te = np.log(
        np.where(int_te, d["w_test"], 0.5)
        / (1 - np.where(int_te, d["w_test"], 0.5))
    )
    everyone = np.ones(500, bool)
    ref = {}
    for name, rows, y_tr, y_te, keep in (
        ("logit_w_interior", int_tr, logit_tr, logit_te, int_te),
        (
            "w_zero_indicator",
            everyone,
            (d["w_train"] == 0).astype(float),
            (d["w_test"] == 0).astype(float),
            np.ones(200, bool),
        ),
        (
            "log_horizon",
            everyone,
            d["log_t_train"],
            d["log_t_test"],
            np.ones(200, bool),
        ),
    ):
        p3 = _reference_fit_predict(d, [0, 1, 2], rows, y_tr, d["x_test"])
        p4 = _reference_fit_predict(d, [0, 1, 2, 3], rows, y_tr, d["x_test"])
        ref[name] = (
            r2_score(y_te[keep], p3[keep]),
            r2_score(y_te[keep], p4[keep]),
            int(rows.sum()),
            int(keep.sum()),
            p3,
            p4,
        )
    out = qn_profile_block(
        d["x_train"],
        d["x_test"],
        d["w_train"],
        d["w_test"],
        d["log_t_train"],
        d["log_t_test"],
        seed=5,
        n_resamples=100,
        block=5,
        boot_seed=11,
    )
    for name, (r2_3, r2_4, n_train, n_test, p3, p4) in ref.items():
        got = out[name]
        assert (
            abs(got["r2_three"] - r2_3) < 1e-12
            and abs(got["r2_four"] - r2_4) < 1e-12
        )
        assert abs(got["delta_r2"] - (r2_4 - r2_3)) < 1e-12
        assert got["n_train"] == n_train and got["n_test"] == n_test
        assert got["ci"][0] <= got["delta_r2"] or got["n_failed_resamples"] > 0
        assert ("reading" in got) == (name != "log_horizon")
        if "reading" in got:
            assert (
                got["reading"] == qn_reading(*got["ci"])
                and got["reason"] is None
            )
    outside = out["w_zero_indicator"]["n_pred_outside_unit"]
    p3z, p4z = ref["w_zero_indicator"][4], ref["w_zero_indicator"][5]
    assert outside["three"] == int(np.sum((p3z < 0) | (p3z > 1)))
    assert outside["four"] == int(np.sum((p4z < 0) | (p4z > 1)))
    n_pred = _reference_fit_predict(
        d, [0, 1, 2], np.ones(500, bool), d["x_train"][:, 3], d["x_test"]
    )
    assert (
        abs(
            out["noise_sens_r2_from_three"]
            - r2_score(d["x_test"][:, 3], n_pred)
        )
        < 1e-12
    )


def test_qn_block_intervals_share_resamples_across_targets_and_profiles() -> (
    None
):
    """Make sure that the intervals of one block use one set of resamples.

    Reference: an independent loop over ``block_resample_indices`` (same
    integer seed) that evaluates ``sklearn.metrics.r2_score`` differences on
    the resampled rows, with the interior filter applied inside each resample,
    on predictions refitted in the test. The intervals must equal
    ``percentile_interval`` of those values.

    Tolerance: 1e-10 (r2_score against the code's sums. The quantile
    interpolates two values, each about 1e-14 apart).
    """

    d = _qn_synthetic(400, 150, 32)

    def predict(cols, rows, y):
        """Fit the reference regressor on ``cols`` and predict ``x_test``."""
        return _reference_fit_predict(d, cols, rows, y, d["x_test"])

    int_tr = (d["w_train"] > 0) & (d["w_train"] < 1)
    int_te = (d["w_test"] > 0) & (d["w_test"] < 1)
    safe = lambda w, m: np.log(
        np.where(m, w, 0.5) / (1 - np.where(m, w, 0.5))
    )  # noqa: E731
    y_logit_te = safe(d["w_test"], int_te)
    p3 = predict([0, 1, 2], int_tr, safe(d["w_train"], int_tr))
    p4 = predict([0, 1, 2, 3], int_tr, safe(d["w_train"], int_tr))
    p3h = predict([0, 1, 2], np.ones(400, bool), d["log_t_train"])
    p4h = predict([0, 1, 2, 3], np.ones(400, bool), d["log_t_train"])
    ref_logit, ref_hor = [], []
    for idx in block_resample_indices(150, 80, 5, 11):
        sel = idx[int_te[idx]]
        ref_logit.append(
            r2_score(y_logit_te[sel], p4[sel])
            - r2_score(y_logit_te[sel], p3[sel])
        )
        ref_hor.append(
            r2_score(d["log_t_test"][idx], p4h[idx])
            - r2_score(d["log_t_test"][idx], p3h[idx])
        )
    out = qn_profile_block(
        d["x_train"],
        d["x_test"],
        d["w_train"],
        d["w_test"],
        d["log_t_train"],
        d["log_t_test"],
        seed=5,
        n_resamples=80,
        block=5,
        boot_seed=11,
    )
    for name, values in (
        ("logit_w_interior", ref_logit),
        ("log_horizon", ref_hor),
    ):
        lo, hi, n_failed = percentile_interval(np.array(values), 0.95)
        assert out[name]["n_failed_resamples"] == n_failed == 0
        assert np.allclose(out[name]["ci"], [lo, hi], atol=1e-10, rtol=0)


def test_qn_block_reading_needs_fifty_test_states_and_rejects_bad_input() -> (
    None
):
    """Make sure that under 50 test states give "undetermined" with a reason.

    Reference: the verdict guards (a subset statistic needs at least 50
    states) applied to the Q-N reading, and the documented contract of the
    function. Tolerance: exact strings. Bad input (wrong column count, weights
    outside [0, 1], length mismatch) raises.
    """

    d = _qn_synthetic(300, 40, 33)
    out = qn_profile_block(
        d["x_train"],
        d["x_test"],
        d["w_train"],
        d["w_test"],
        d["log_t_train"],
        d["log_t_test"],
        seed=5,
        n_resamples=20,
        block=5,
        boot_seed=1,
    )
    for name in ("logit_w_interior", "w_zero_indicator"):
        assert (
            out[name]["reading"] == "undetermined"
            and out[name]["reason"] == "n_states < 50"
        )
    kw = {"seed": 5, "n_resamples": 5, "block": 5, "boot_seed": 1}
    with pytest.raises(ValueError):
        qn_profile_block(
            d["x_train"][:, :3],
            d["x_test"],
            d["w_train"],
            d["w_test"],
            d["log_t_train"],
            d["log_t_test"],
            **kw,
        )
    with pytest.raises(ValueError):
        qn_profile_block(
            d["x_train"],
            d["x_test"],
            d["w_train"] + 0.5,
            d["w_test"],
            d["log_t_train"],
            d["log_t_test"],
            **kw,
        )
    with pytest.raises(ValueError):
        qn_profile_block(
            d["x_train"],
            d["x_test"],
            d["w_train"][:-1],
            d["w_test"],
            d["log_t_train"],
            d["log_t_test"],
            **kw,
        )


# ------------------------------------------------------------------------ H1a
SIZES = np.array(StudyConfig().library_sizes, dtype=float)
D_TRUE = 2.2


def _seed_sq(
    rng: np.random.Generator,
    n_states: int,
    floor_index: int,
    sigma: float = 0.05,
) -> np.ndarray:
    """Return squared analog seed errors with a heavy tail.

    The law is ``(b^2 n^(-2/d) + f^2) LN(0, sigma)``, with ``b^2 = 1``, ``d =
    2.2`` and ``f^2 = SIZES[floor_index]^(-2/d)`` (the floor equals the power
    term at that library size). The log-normal noise and the inflation by 100
    of 5% of the entries are drawn independently per (state, n_lib), so the
    inflation does not cancel as a common factor of a state.
    """
    mean = SIZES ** (-2.0 / D_TRUE) + SIZES[floor_index] ** (-2.0 / D_TRUE)
    noise = rng.lognormal(0.0, sigma, size=(n_states, len(SIZES)))
    inflate = np.where(rng.random((n_states, len(SIZES))) < 0.05, 100.0, 1.0)
    return mean * noise * inflate


def _gamma_local_dim(
    rng: np.random.Generator, n_states: int, dim: float
) -> np.ndarray:
    """Return Levina-Bickel local dimensions under the exact Gamma law.

    The estimate is ``(k - 2) / S`` with k = 20 and ``S dim ~ Gamma(k - 1,
    1)`` (the H1 simulation study, item 2). So ``S / (k - 1)`` has mean ``1 /
    dim`` exactly and relative standard deviation ``1 / sqrt(19) = 0.229``.
    """
    return 18.0 * dim / rng.gamma(19.0, size=n_states)


def _fake_cells(
    sq_by_rho: dict[float, np.ndarray],
    local_dim: np.ndarray,
    system: str = "lorenz63",
) -> dict:
    """Build library cells keyed ``(rho, n_lib)``.

    The cells hold only what ``h1a_library_scaling`` reads.
    """
    cells = {}
    for rho, sq in sq_by_rho.items():
        for j, size in enumerate(SIZES):
            cells[(rho, int(size))] = SimpleNamespace(
                system=system,
                noise=rho,
                library_size=int(size),
                splits={
                    "test": SimpleNamespace(
                        moments=SimpleNamespace(analog_seed=np.sqrt(sq[:, j]))
                    )
                },
                oracles={"test": SimpleNamespace(local_dim=local_dim)},
            )
    return cells


def _config(resamples: int = 200) -> StudyConfig:
    """Return full-study settings (block 5, seed) with fewer resamples.

    Fewer resamples make the tests fast.
    """
    return dataclasses.replace(StudyConfig(), bootstrap_resamples=resamples)


def _h1a_ratio(
    seed_sq: np.ndarray,
    inverse_dim: np.ndarray,
    sizes: np.ndarray,
    rows: np.ndarray,
) -> float:
    """Return the H1a ratio on ``rows``: entry 0 of ``_median_fit_stats``."""
    return float(_median_fit_stats(seed_sq, inverse_dim, sizes, rows)[0])


def _hand_ratio(
    seed_sq: np.ndarray, inverse_dim: np.ndarray, rows: np.ndarray
) -> float:
    """Return the median fit over the mean reference on ``rows``.

    The medians are formed by hand.
    """

    medians = []
    for j in range(seed_sq.shape[1]):
        v = np.sort(seed_sq[rows, j])
        m = len(v)
        medians.append(
            v[m // 2] if m % 2 else 0.5 * (v[m // 2 - 1] + v[m // 2])
        )
    return (
        0.5
        * _fit_seed_law(SIZES, np.array(medians))[0]
        / (inverse_dim[rows].sum() / len(rows))
    )


def test_h1a_median_fit_recovers_inverse_dimension_with_heavy_tail() -> None:
    """Make sure that the median fit recovers ``1/d = 1/2.2`` within 5%.

    The data have a heavy tail.

    Reference: the known ``d`` of the synthetic law. There are 300 states at
    the five ``library_sizes`` of ``StudyConfig``, with ``eps^2 = (b^2
    n^(-2/d) + f^2) LN(0, 0.05)``, ``b^2 = 1``, ``d = 2.2`` and ``f^2 =
    3162^(-2/2.2)`` (the floor equals the power term at the second size). 5% of
    the entries are inflated by 100, with noise and inflation independent per
    (state, n_lib). The generator is ``default_rng(11002)``, chosen before any
    output was seen.

    Tolerance: ``abs(fitted * d - 1) <= 0.05`` (the ROADMAP). Over 2000 seeds
    of this design, the median fit has relative error with bias +0.0001 and SD
    0.0088 (the H1 simulation study, item 3). So 5% is 5.7 SD, and no seed in
    2000 left the bound. The free floor triples the standard error of the plain
    median-of-log estimate, so sigma is 0.05, not 0.5. A mean fit would miss
    +-5% with probability 0.92 on this design (a mutation probe, not asserted:
    one seed would be flaky at power 0.92). The fitted value also equals ``0.5
    * _fit_seed_law(sizes, np.median(sq, 0))[0]`` bitwise, which pins the
    statistic as the fit of the column medians.
    """

    rng = np.random.default_rng(11002)
    sq = _seed_sq(rng, 300, floor_index=1)
    cells = _fake_cells({0.01: sq}, _gamma_local_dim(rng, 300, D_TRUE))
    out = h1a_library_scaling(cells, _config())
    fitted = out["by_noise"]["0.01"]["fitted_inverse_dim"]
    sq_cells = np.column_stack(
        [
            cells[(0.01, int(n))].splits["test"].moments.analog_seed**2
            for n in SIZES
        ]
    )
    assert fitted == 0.5 * _fit_seed_law(SIZES, np.median(sq_cells, axis=0))[0]
    assert abs(fitted * D_TRUE - 1.0) <= 0.05


def test_h1a_ratio_is_the_hand_value_and_the_interval_is_the_joint_bootstrap() -> (
    None
):
    """The ratio is the median fit over the mean reference; its interval is one
    joint draw.

    The ratio is computed by ``_median_fit_stats`` (entry 0), here through the
    helper ``_h1a_ratio``.

    Reference: hand computation. (i) On 80 arbitrary rows with repeats of 60
    states, the ratio equals ``0.5 * fit(medians) / mean(inverse_dim)`` with
    the medians formed by sorting and the mean by a sum, to relative 1e-12 (a
    median is an order statistic or the mean of two, so exact; the fit is the
    same deterministic function; one division and one sum, a few ulp). (ii) End
    to end, ``ratio_ci`` equals bitwise the percentile interval that
    ``block_bootstrap_counted`` gives for the closure ``idx -> _h1a_ratio(sq,
    inv, sizes, idx)`` seeded with ``make_rng(config.seed, system, "bootstrap",
    "H1a", "0.01")``. One index draw feeds the numerator and the denominator (a
    mutant with separate draws, or another label, changes the interval).
    ``ci_inverse_dim`` equals the interval of the half fit alone with the same
    seed (same indices). ``n_failed_resamples`` equals the counted failures.
    All exact.
    """

    rng = np.random.default_rng(11003)
    small = _seed_sq(rng, 60, floor_index=1, sigma=0.3)
    inv_small = 1.0 / _gamma_local_dim(rng, 60, D_TRUE) * 18.0 / 19.0
    rows = rng.integers(0, 60, size=80)
    assert len(np.unique(rows)) < 80
    assert _h1a_ratio(small, inv_small, SIZES, rows) == pytest.approx(
        _hand_ratio(small, inv_small, rows), rel=1e-12, abs=0.0
    )

    sq = _seed_sq(rng, 300, floor_index=1)
    local_dim = _gamma_local_dim(rng, 300, D_TRUE)
    config = _config()
    out = h1a_library_scaling(_fake_cells({0.01: sq}, local_dim), config)[
        "by_noise"
    ]["0.01"]
    sq_cells = np.column_stack(
        [np.sqrt(sq[:, j]) ** 2 for j in range(len(SIZES))]
    )  # what the cells hold, squared again
    inverse = inverse_dimension(local_dim)
    label = (config.seed, "lorenz63", "bootstrap", "H1a", "0.01")
    joint = block_bootstrap_counted(
        lambda idx: _h1a_ratio(sq_cells, inverse, SIZES, idx),
        300,
        config.bootstrap_resamples,
        config.bootstrap_block,
        make_rng(*label),
        0.95,
    )
    assert out["ratio_ci"] == [joint.lower, joint.upper]
    assert (
        out["n_failed_resamples"] == joint.n_failed
        and out["ratio"] == joint.estimate
    )
    marginal = block_bootstrap_counted(
        lambda idx: 0.5
        * _fit_seed_law(SIZES, np.median(sq_cells[idx], axis=0))[0],
        300,
        config.bootstrap_resamples,
        config.bootstrap_block,
        make_rng(*label),
        0.95,
    )
    assert out["ci_inverse_dim"] == [marginal.lower, marginal.upper]


def test_h1a_ratio_is_nan_when_a_median_is_not_positive_or_the_fit_raises(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Make sure that a resample that cannot be fitted gives NaN.

    NaN is a counted failure by the verdict guards, never an exception.

    Reference: the contract from the H1 simulation study, item 5 (iv). A column
    median that is zero, negative or non-finite gives NaN before the fit is
    tried (the fit is replaced by one that fails the test if it is called). A
    fit that raises ``ValueError`` (``curve_fit`` does for non-finite
    residuals, and ``_fit_seed_law`` catches only ``RuntimeError``) also gives
    NaN, and so does a fit that returns NaN. A reference of 0 gives no ratio.
    All exact.
    """
    from lpcstudy.hypotheses.h1 import library_scaling

    rng = np.random.default_rng(11004)
    sq = _seed_sq(rng, 40, floor_index=1)
    inv = np.full(40, 0.5)
    rows = np.arange(40)

    def must_not_run(
        sizes: np.ndarray, medians: np.ndarray
    ) -> tuple[float, float]:
        """Fail the test if the fit is called."""
        raise AssertionError(
            "the fit must not be tried on a non-positive median"
        )

    monkeypatch.setattr(library_scaling, "_fit_seed_law", must_not_run)
    for bad in (0.0, -1.0, np.nan, np.inf):
        broken = sq.copy()
        broken[:, 2] = bad
        assert np.isnan(_h1a_ratio(broken, inv, SIZES, rows))

    def raises(sizes: np.ndarray, medians: np.ndarray) -> tuple[float, float]:
        """Raise as ``curve_fit`` does for non-finite residuals."""
        raise ValueError("Residuals are not finite in the initial point.")

    monkeypatch.setattr(library_scaling, "_fit_seed_law", raises)
    assert np.isnan(_h1a_ratio(sq, inv, SIZES, rows))
    monkeypatch.setattr(
        library_scaling, "_fit_seed_law", lambda sizes, medians: (np.nan, np.nan)
    )
    assert np.isnan(_h1a_ratio(sq, inv, SIZES, rows))
    monkeypatch.undo()
    assert np.isfinite(_h1a_ratio(sq, inv, SIZES, rows))
    assert np.isnan(
        _h1a_ratio(sq, np.zeros(40), SIZES, rows)
    )  # reference 0: no ratio


def test_h1a_verdicts_on_known_truth_at_both_noise_levels() -> None:
    """Make sure that H1a passes at a true ratio 1 and fails at a wrong one.

    Both noise levels rho are checked.

    Reference: known truth. Fake cells follow the design of the heavy-tail
    recovery test (d = 2.2, 300 states) at rho = 0.01 and 0.02. The reference
    ``S / (k - 1)`` is drawn from the exact Gamma law with dimension 2.2 (true
    ratio 1) or 1.2 (true ratio 0.545). The generator is ``default_rng(11005)``.

    * Ratio 1: both rho pass and so does the whole. In the H1 simulation study
      (B = 500, 40 replications), the interval is 0.971 +- 0.016 to 1.031 +-
      0.018, so 12 SD inside [0.75, 1.25] on both sides. B = 200 here widens
      the endpoint noise slightly, not the margin.
    * Reference at d = 1.2: the upper bound is 0.562 +- 0.010, 19 SD below
      0.75, so both fail and the whole fails.
    * Floors that *decrease* with rho (power term at the third size for rho =
      0.02, at the second for 0.01), ratio 1: still pass. v3 removed the v1
      criterion "floor increasing in rho". The floors are reported only.

    Verdicts are compared exactly, with band [0.75, 1.25] and level 0.95.
    """

    rng = np.random.default_rng(11005)
    config = _config()
    same = {0.01: _seed_sq(rng, 300, 1), 0.02: _seed_sq(rng, 300, 1)}
    good = h1a_library_scaling(
        _fake_cells(same, _gamma_local_dim(rng, 300, D_TRUE)), config
    )
    assert [good["by_noise"][k]["verdict"] for k in ("0.01", "0.02")] == [
        "pass",
        "pass",
    ]
    assert (
        good["verdict"] == "pass"
        and good["pass"] is True
        and good["reason"] is None
    )
    assert good["band"] == [0.75, 1.25] and good["level"] == 0.95

    bad = h1a_library_scaling(
        _fake_cells(same, _gamma_local_dim(rng, 300, 1.2)), config
    )
    assert [bad["by_noise"][k]["verdict"] for k in ("0.01", "0.02")] == [
        "fail",
        "fail",
    ]
    assert bad["verdict"] == "fail" and bad["pass"] is False

    decreasing = {0.01: _seed_sq(rng, 300, 1), 0.02: _seed_sq(rng, 300, 2)}
    out = h1a_library_scaling(
        _fake_cells(decreasing, _gamma_local_dim(rng, 300, D_TRUE)), config
    )
    assert (
        out["by_noise"]["0.02"]["floor_rms"]
        < out["by_noise"]["0.01"]["floor_rms"]
    )
    assert out["verdict"] == "pass" and out["pass"] is True
    assert not {
        "floor_increases",
        "threshold",
        "local_dimension_median",
        "relative_error_vs_local_dim",
    } & set(out)


def test_h1a_minimum_states_and_uncomputable_fit_are_inconclusive_with_reasons(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Make sure that few states or a failed fit give an inconclusive H1a.

    Reference: the verdict guards and the guard order of
    ``criterion_verdict``. (i) With 49 states, both rho and the whole are
    inconclusive with the exact reason "n_states < 50". With 50 states the
    reason is not that (the verdict itself is not asserted: 50 states give a
    wide interval). (ii) With ``_fit_seed_law`` replaced by a function that
    returns NaN, the point estimate is not computable. Every one of the B
    resamples fails and is counted in ``n_failed_resamples``, and the reason is
    "not computable" (the guard that comes before the interval). All exact.
    """
    from lpcstudy.hypotheses.h1 import library_scaling

    rng = np.random.default_rng(11006)
    config = _config(100)
    for n_states, short in ((49, True), (50, False)):
        cells = _fake_cells(
            {
                0.01: _seed_sq(rng, n_states, 1),
                0.02: _seed_sq(rng, n_states, 1),
            },
            _gamma_local_dim(rng, n_states, D_TRUE),
        )
        out = library_scaling.h1a_library_scaling(cells, config)
        assert out["n_states"] == n_states and out["n_excluded_nonfinite"] == 0
        reasons = [out["by_noise"][k]["reason"] for k in ("0.01", "0.02")]
        if short:
            assert (
                reasons == ["n_states < 50"] * 2
                and out["verdict"] == "inconclusive"
            )
            assert (
                out["reason"]
                == "rho=0.01: n_states < 50; rho=0.02: n_states < 50"
            )
            assert out["pass"] is False
        else:
            assert "n_states < 50" not in reasons

    cells = _fake_cells(
        {0.01: _seed_sq(rng, 300, 1)}, _gamma_local_dim(rng, 300, D_TRUE)
    )
    monkeypatch.setattr(
        library_scaling, "_fit_seed_law", lambda sizes, medians: (np.nan, np.nan)
    )
    out = library_scaling.h1a_library_scaling(cells, config)
    part = out["by_noise"]["0.01"]
    assert (
        part["verdict"] == "inconclusive" and part["reason"] == "not computable"
    )
    assert part["n_failed_resamples"] == config.bootstrap_resamples
    assert np.isnan(part["fitted_inverse_dim"]) and np.isnan(part["ratio"])
    assert out["verdict"] == "inconclusive" and out["pass"] is False


def test_h1a_excludes_and_counts_states_with_nonfinite_inputs_once_for_both_rho() -> (
    None
):
    """Make sure that a state with a non-finite input is excluded and counted.

    The exclusion applies at every rho.

    Reference: the conditions of the H1 simulation study, item 5 (i). State 7
    has a NaN seed error at rho = 0.02 only. State 11 has a NaN local dimension
    in every cell. Both are removed from the numerator and the denominator at
    both rho (one state set), in time order, so ``n_states`` is 298 and
    ``n_excluded_nonfinite`` is 2. The ``ratio_ci`` at rho = 0.01 (where state
    7 is finite) equals bitwise the interval of the ratio closure over the
    arrays with those two rows deleted. It fails if state 7 is kept at rho =
    0.01. The ``inverse_dim_reference`` equals the mean of the kept ``S / (k -
    1)``. All exact.
    """

    rng = np.random.default_rng(11007)
    sq = {0.01: _seed_sq(rng, 300, 1), 0.02: _seed_sq(rng, 300, 1)}
    local_dim = _gamma_local_dim(rng, 300, D_TRUE)
    local_dim[11] = np.nan
    sq[0.02][7, 3] = np.nan
    config = _config()
    out = h1a_library_scaling(_fake_cells(sq, local_dim), config)
    assert out["n_states"] == 298 and out["n_excluded_nonfinite"] == 2
    keep = np.delete(np.arange(300), [7, 11])
    inverse = inverse_dimension(local_dim)[keep]
    assert out["inverse_dim_reference"] == inverse.mean()
    kept_sq = np.column_stack(
        [np.sqrt(sq[0.01][keep, j]) ** 2 for j in range(len(SIZES))]
    )
    joint = block_bootstrap_counted(
        lambda idx: _h1a_ratio(kept_sq, inverse, SIZES, idx),
        298,
        config.bootstrap_resamples,
        config.bootstrap_block,
        make_rng(config.seed, "lorenz63", "bootstrap", "H1a", "0.01"),
        0.95,
    )
    assert out["by_noise"]["0.01"]["ratio_ci"] == [joint.lower, joint.upper]


def test_h1a_rejects_cells_that_do_not_share_the_states_and_has_the_documented_keys() -> (
    None
):
    """Make sure that misaligned ``local_dim`` raises, and check the keys.

    Reference: the result-key list of the H1a plan. One cell with a different
    local dimension (a different state set) raises ``ValueError``. It must not
    pair the numerator and the denominator of the ratio across states. The key
    sets of the whole result and of one rho are compared exactly with the
    plan's. ``reference_estimator`` is text, and ``pass`` equals ``verdict ==
    "pass"``.
    """

    rng = np.random.default_rng(11008)
    local_dim = _gamma_local_dim(rng, 80, D_TRUE)
    cells = _fake_cells({0.01: _seed_sq(rng, 80, 1)}, local_dim)
    out = h1a_library_scaling(cells, _config(50))
    assert set(out) == {
        "inverse_dim_reference",
        "reference_estimator",
        "n_states",
        "n_excluded_nonfinite",
        "band",
        "level",
        "verdict",
        "reason",
        "pass",
        "by_noise",
    }
    assert set(out["by_noise"]["0.01"]) == {
        "fitted_inverse_dim",
        "ci_inverse_dim",
        "ratio",
        "ratio_ci",
        "n_failed_resamples",
        "verdict",
        "reason",
        "floor_rms",
        "median_seed_by_n_lib",
        "n_exponent_at_bound",
        "n_covariance_warnings",
    }  # the last two: counters of the fit at a bound and of warnings
    assert isinstance(out["reference_estimator"], str) and out["pass"] == (
        out["verdict"] == "pass"
    )
    assert list(out["by_noise"]["0.01"]["median_seed_by_n_lib"]) == [
        str(int(n)) for n in SIZES
    ]
    cells[(0.01, 3162)].oracles["test"].local_dim = local_dim[::-1].copy()
    with pytest.raises(ValueError, match="local_dim"):
        h1a_library_scaling(cells, _config(50))


# ------------------------------------------------------------------------ H1b
def _fake_h1b_cell(
    rng: np.random.Generator,
    n_states: int,
    slope_cp: float,
    slope_plp: float,
    log_noise: float = 0.0,
) -> SimpleNamespace:
    """Build a core cell whose H1b regressions have the stated slopes.

    The CP regression is ``0.5 ln(sq_cp - noise^2/n_analogs)`` on ``ln(g
    seed_cp / sqrt(m))``. The PLP one is ``0.5 ln(sq_plp)`` on ``ln(g seed_plp
    / sqrt(m))``, exactly the construction of ``h1b_seed_amplifier``. The
    squared errors follow power laws with the stated slope and intercept 0.3,
    with additive Gaussian noise ``log_noise`` on the log scale. A zero noise
    gives exact power laws, so exact slopes.
    """
    dim, noise, n_analogs, horizon = 3, 0.01, 20, 30
    gain = np.exp(rng.normal(0.0, 0.5, n_states))
    seed_cp = np.exp(rng.normal(-2.0, 0.4, n_states))
    seed_plp = np.exp(rng.normal(-2.0, 0.4, n_states))
    copied = noise**2 / n_analogs

    def squared(slope: float, seed: np.ndarray) -> np.ndarray:
        """Return squared errors with the given slope on the log scale."""
        x = np.log(gain * seed / np.sqrt(dim))
        return np.exp(
            2.0 * (slope * x + 0.3 + rng.normal(0.0, log_noise, n_states))
        )

    gains = np.tile(gain[:, None], (1, horizon))
    moments = SimpleNamespace(
        analog_seed=seed_cp,
        est_seed=seed_plp,
        at=lambda h: 0,
        sq_cp=(copied + squared(slope_cp, seed_cp))[:, None],
        sq_plp=squared(slope_plp, seed_plp)[:, None],
    )
    return SimpleNamespace(
        system=SYSTEM,
        noise=noise,
        setup=SimpleNamespace(n_analogs=n_analogs),
        ctx=SimpleNamespace(spec=SimpleNamespace(dim=dim)),
        splits={"test": SimpleNamespace(moments=moments)},
        oracles={"test": SimpleNamespace(gains=gains)},
    )


def test_h1b_verdict_uses_the_plp_slope_only() -> None:
    """Make sure that the H1b verdict uses the PLP slope only.

    CP slope 1.6 with PLP slope 1.0 passes, the swap fails, and CP has no
    verdict.

    Reference: the ROADMAP row of H1b and the boundary convention. The cells
    are noise-free power laws, so every resample of the regression has the
    exact slope (the 100 distinct x values never make a block resample
    constant). The interval is a point, and the PLP interval lies inside [0.8,
    1.2] (pass) or entirely above it (fail).

    Tolerance: the CP and PLP slopes agree with 1.6 and 1.0 to 1e-12. Least
    squares on 100 values of order 10 after a ``log(sq - floor)`` round trip
    has a relative error of a few 1e-16 times the condition number of the
    design, below 1e-14, so 1e-12 leaves two orders. The CP entry has only
    ``slope``, ``ci`` and the counters. The PLP entry adds
    ``n_failed_resamples``. The top-level keys are the plan's plus the
    exclusion count. Verdicts are compared exactly.
    """

    config = _config(100)
    ok = h1b_seed_amplifier(
        _fake_h1b_cell(np.random.default_rng(21001), 100, 1.6, 1.0), config
    )
    assert ok["CP"]["slope"] == pytest.approx(1.6, abs=1e-12, rel=0)
    assert ok["PLP"]["slope"] == pytest.approx(1.0, abs=1e-12, rel=0)
    assert (
        ok["verdict"] == "pass" and ok["pass"] is True and ok["reason"] is None
    )
    # n_floored and CP.n_dropped_resamples count cases that the code once
    # handled without a report.
    assert set(ok["CP"]) == {
        "slope",
        "ci",
        "n_excluded_nonfinite",
        "n_floored",
        "n_dropped_resamples",
    }
    assert (
        set(ok["PLP"])
        == {
            "slope",
            "ci",
            "n_failed_resamples",
            "n_excluded_nonfinite",
            "n_floored",
        }
        and ok["PLP"]["n_failed_resamples"] == 0
    )
    assert set(ok) == {
        "CP",
        "PLP",
        "threshold",
        "n_states",
        "n_excluded_nonfinite",
        "verdict",
        "reason",
        "pass",
    }
    assert ok["n_excluded_nonfinite"] == 0
    assert ok["threshold"] == [0.8, 1.2] and ok["n_states"] == 100

    swapped = h1b_seed_amplifier(
        _fake_h1b_cell(np.random.default_rng(21002), 100, 1.0, 1.6), config
    )
    assert swapped["PLP"]["slope"] == pytest.approx(1.6, abs=1e-12, rel=0)
    assert swapped["verdict"] == "fail" and swapped["pass"] is False


def test_regression_h1b_intervals_equal_the_old_block_bootstrap_and_edge_cases() -> (
    None
):
    """Make sure that the H1b slopes and intervals match ``block_bootstrap``.

    This is a regression guard. It compares with the old function at
    ``make_rng(config.seed, system, "bootstrap", "H1b")``, the label that CP
    and PLP share. It guards against a move of the bootstrap. It is not
    evidence of correctness (the test of the verdict above is). On noisy data
    (log-scale noise 0.1), the CP interval and the PLP interval equal
    ``block_bootstrap``, because no resample fails and
    ``block_bootstrap_counted`` is then bitwise equal.

    Edge cases (all exact): a NaN gain state is excluded and counted, and the
    PLP slope and interval equal ``block_bootstrap`` on the arrays with that
    state deleted. Fifty remaining states are enough and 49 give "n_states <
    50". A constant regressor gives a 0/0 slope, "not computable", and every
    resample counted failed. Forty states give "n_states < 50".
    """

    config = _config(100)
    cell = _fake_h1b_cell(
        np.random.default_rng(21003), 100, 1.1, 0.9, log_noise=0.1
    )
    out = h1b_seed_amplifier(cell, config)
    m, gain = cell.splits["test"].moments, cell.oracles["test"].gains[:, 29]
    copied = cell.noise**2 / cell.setup.n_analogs
    for name, seed, sq, floor in (
        ("CP", m.analog_seed, m.sq_cp[:, 0], copied),
        ("PLP", m.est_seed, m.sq_plp[:, 0], 0.0),
    ):
        x = np.log(gain * seed / np.sqrt(cell.ctx.spec.dim))
        y = 0.5 * np.log(np.maximum(sq - floor, 1e-12))
        old = block_bootstrap(
            lambda idx: ols_slope(x[idx], y[idx]),
            100,
            config.bootstrap_resamples,
            config.bootstrap_block,
            make_rng(config.seed, SYSTEM, "bootstrap", "H1b"),
        )
        assert (out[name]["slope"], *out[name]["ci"]) == old
    assert out["PLP"]["n_failed_resamples"] == 0

    # A non-finite gain removes that state from both regressions and counts
    # it.
    broken = _fake_h1b_cell(
        np.random.default_rng(21004), 100, 1.0, 1.0, log_noise=0.1
    )
    clean = _fake_h1b_cell(
        np.random.default_rng(21004), 100, 1.0, 1.0, log_noise=0.1
    )
    broken.oracles["test"].gains[3, :] = np.nan
    nan_out = h1b_seed_amplifier(broken, config)
    assert nan_out["n_excluded_nonfinite"] == 1 and nan_out["n_states"] == 99
    assert nan_out["CP"]["n_excluded_nonfinite"] == 1
    mp, gain_p = (
        clean.splits["test"].moments,
        clean.oracles["test"].gains[:, 29],
    )
    keep = np.delete(np.arange(100), 3)
    xp = np.log(gain_p * mp.est_seed / np.sqrt(3))[keep]
    yp = 0.5 * np.log(mp.sq_plp[:, 0])[keep]
    kept = block_bootstrap(
        lambda idx: ols_slope(xp[idx], yp[idx]),
        99,
        config.bootstrap_resamples,
        config.bootstrap_block,
        make_rng(config.seed, SYSTEM, "bootstrap", "H1b"),
    )
    assert (nan_out["PLP"]["slope"], *nan_out["PLP"]["ci"]) == kept
    assert (
        nan_out["PLP"]["n_failed_resamples"] == 0
        and nan_out["reason"] != "not computable"
    )

    # Fifty remaining states are enough, 49 are not (MIN_STATES applies after
    # exclusion).
    for n_bad, reason in ((50, None), (51, "n_states < 50")):
        few = _fake_h1b_cell(np.random.default_rng(21006), 100, 1.0, 1.0)
        few.oracles["test"].gains[:n_bad, :] = np.nan
        out = h1b_seed_amplifier(few, config)
        assert (
            out["n_states"] == 100 - n_bad
            and out["n_excluded_nonfinite"] == n_bad
        )
        assert (out["reason"] == "n_states < 50") == (reason is not None)

    # Constant regressor (x = 0 exactly): the slope is 0/0, not computable;
    # every resample fails and is counted.
    flat = _fake_h1b_cell(np.random.default_rng(21007), 100, 1.0, 1.0)
    flat.splits["test"].moments.est_seed = np.full(
        100, np.sqrt(3.0)
    )  # x = ln(1) = 0 exactly
    flat.oracles["test"].gains[:, :] = 1.0
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        flat_out = h1b_seed_amplifier(flat, config)
    assert (
        flat_out["verdict"] == "inconclusive"
        and flat_out["reason"] == "not computable"
    )
    assert flat_out["PLP"]["n_failed_resamples"] == config.bootstrap_resamples
    assert flat_out["pass"] is False

    short = h1b_seed_amplifier(
        _fake_h1b_cell(np.random.default_rng(21005), 40, 1.0, 1.0), config
    )
    assert (
        short["verdict"] == "inconclusive"
        and short["reason"] == "n_states < 50"
    )


# ------------------------------------------------------------------------ H1d
TESTED_ROWS = ("analog_seed", "estimation_seed", "growth")


def _pair(
    rng: np.random.Generator, n: int, spearman_target: float
) -> tuple[np.ndarray, np.ndarray]:
    """Return a bivariate normal pair with Spearman correlation near a target.

    The target is ``spearman_target``. For a bivariate normal with Pearson
    correlation ``r``, ``rho_s = (6 / pi) arcsin(r / 2)``, so ``r = 2 sin(pi
    rho_s / 6)`` (0.9545 for 0.95, 0.2091 for 0.2, and 0.8 for ``rho_s =
    0.7861``).
    """
    r = 2.0 * np.sin(np.pi * spearman_target / 6.0)
    z = rng.standard_normal((n, 2))
    return z[:, 0], r * z[:, 0] + np.sqrt(1.0 - r**2) * z[:, 1]


def _pairs(
    rng: np.random.Generator, n: int, targets: tuple[float, float, float, float]
) -> dict:
    """Return the four H1d pairs with the given Spearman targets.

    The pairs are the three tested rows and ``nhat``.
    """
    return {
        name: _pair(rng, n, t)
        for name, t in zip((*TESTED_ROWS, "nhat"), targets)
    }


def test_h1d_spearman_equals_scipy_and_the_closed_form_on_500_points() -> None:
    """Make sure that each H1d Spearman matches scipy and the closed form.

    The closed form is ``1 - 6 sum d^2 / (n (n^2 - 1))``, with ``d`` the rank
    differences.

    Reference: scipy for the point estimate (ROADMAP: 10^-12 on 500
    bivariate-normal points, rho = 0.8, fixed seed), and the closed form on
    the integer ranks of tie-free data. The code's ``spearman`` *is* scipy's,
    so the closed form is the independent check (the H1 simulation study,
    item 6). There are 500 draws from ``default_rng(21011)``, four independent
    pairs.

    Tolerance: absolute 1e-12. The closed form is an exact integer sum (sum of
    d^2 below 5e7, exact in float64) and three operations. Scipy's value is the
    Pearson correlation of the ranks, a few hundred operations on numbers of
    order 10^2 to 10^5 with relative error a few 1e-16 times 500. So 1e-12
    leaves about three orders.
    """

    pairs = _pairs(np.random.default_rng(21011), 500, (0.7861,) * 4)
    out = h1d_correlations(pairs, "lorenz63", _config(50))
    for name, (a, b) in pairs.items():
        got = out["rows"][name]["spearman"]
        d = rankdata(a) - rankdata(b)
        closed_form = 1.0 - 6.0 * np.sum(d**2) / (500 * (500**2 - 1))
        assert got == pytest.approx(spearmanr(a, b).statistic, abs=1e-12, rel=0)
        assert got == pytest.approx(closed_form, abs=1e-12, rel=0)


def test_h1d_interval_is_the_seeded_block_bootstrap_at_the_study_settings() -> (
    None
):
    """Make sure that the H1d interval is the seeded block bootstrap.

    The interval contains the point and equals ``block_bootstrap_counted``.

    Reference: ``StudyConfig()`` has 2000 resamples and blocks of 5 (v3 section
    7). The interval of each row equals bitwise the percentile interval of
    ``block_bootstrap_counted(idx -> spearman(a[idx], b[idx]))`` with
    ``make_rng(config.seed, system, "bootstrap", "H1d", name)`` at level 0.95.
    That pins the seed label, the resample count and the block; a different
    label or count changes the interval. There are 100 states (the cost is 2 x
    4 x 2000 rank correlations), from ``default_rng(21012)``. The interval
    contains the point estimate (the percentile interval of a smooth statistic
    does, with the observed margin far from the edge). All exact.
    """

    config = StudyConfig()
    assert config.bootstrap_resamples == 2000 and config.bootstrap_block == 5
    pairs = _pairs(np.random.default_rng(21012), 100, (0.8, 0.8, 0.8, 0.5))
    out = h1d_correlations(pairs, "rossler", config)
    assert out["level"] == 0.95 and out["threshold"] == 0.7
    for name, (a, b) in pairs.items():
        ref = block_bootstrap_counted(
            lambda idx: spearman(a[idx], b[idx]),
            100,
            2000,
            5,
            make_rng(config.seed, "rossler", "bootstrap", "H1d", name),
            0.95,
        )
        row = out["rows"][name]
        assert (
            row["interval"] == [ref.lower, ref.upper]
            and row["spearman"] == ref.estimate
        )
        assert row["n_failed_resamples"] == ref.n_failed == 0
        assert row["interval"][0] <= row["spearman"] <= row["interval"][1]


def test_h1d_nhat_has_no_verdict_and_does_not_move_the_overall_verdict() -> (
    None
):
    """Make sure that ``nhat`` has no verdict and does not move the verdict.

    The three tested rows decide.

    Reference: v3 sections 2 and 8, and the H1e entry of Methods v2 section
    M2: N-hat is reported, not tested. The synthetic pairs have n = 500 and
    Spearman targets 0.95 (three tested rows) or 0.2. On the Fisher-z scale
    (SE = sqrt((1 + rho^2/2) / (n - 3))), the lower bound for 0.95 is 16 SD
    above 0.7 and the upper bound for 0.2 is 15 SD below it. So the verdicts
    are pass and fail with a margin that no bootstrap noise at 200 resamples
    can cross.

    A change of the N-hat pair's correlation from +0.9 to -0.9 leaves the
    verdict, ``pass`` and the three tested rows unchanged (identical dicts).
    ``nhat`` has ``spearman`` and ``interval`` and neither ``pass`` nor
    ``verdict``. One tested row at 0.2 gives fail overall.
    """

    config = _config(200)
    rng = np.random.default_rng(21013)
    pairs = _pairs(rng, 500, (0.95, 0.95, 0.95, 0.9))
    flipped = dict(pairs, nhat=(pairs["nhat"][0], -pairs["nhat"][1]))
    out, out_flipped = (
        h1d_correlations(p, "chua", config) for p in (pairs, flipped)
    )
    assert out["verdict"] == out_flipped["verdict"] == "pass"
    assert out["pass"] is out_flipped["pass"] is True and out["reason"] is None
    assert [out["rows"][name]["verdict"] for name in TESTED_ROWS] == [
        "pass"
    ] * 3
    assert {name: out["rows"][name] for name in TESTED_ROWS} == {
        name: out_flipped["rows"][name] for name in TESTED_ROWS
    }
    nhat, nhat_flipped = out["rows"]["nhat"], out_flipped["rows"]["nhat"]
    assert {"spearman", "interval"} <= set(nhat) and not {
        "pass",
        "verdict",
    } & set(nhat)
    assert nhat["spearman"] > 0.8 and nhat_flipped["spearman"] < -0.8

    low = h1d_correlations(
        _pairs(rng, 500, (0.95, 0.95, 0.2, 0.95)), "chua", config
    )
    assert low["rows"]["growth"]["verdict"] == "fail"
    assert low["rows"]["analog_seed"]["verdict"] == "pass"
    assert low["verdict"] == "fail" and low["pass"] is False


def test_h1d_exclusions_minimum_states_and_uncomputable_rows() -> None:
    """Make sure that H1d excludes non-finite pairs and flags short rows.

    Non-finite pairs are excluded per row and counted. Short or constant rows
    are inconclusive.

    Reference: the verdict guards and condition (ii) of the H1 simulation
    study, item 5. Exclusion is per row, so a reported-only ``nhat`` with NaNs
    does not shrink the tested rows. Exact counts and reasons:

    * (i) two NaN in ``nhat`` only: the tested rows keep all 120 states,
      ``nhat`` has 118 and 2 excluded, top-level ``n_states`` is 120 and
      ``n_excluded_nonfinite`` is 0.
    * (ii) one non-finite value in a tested row: that row has 119 states, and
      the top level reports the smallest (119) and the largest exclusion (1).
    * (iii) 49 states give "n_states < 50" for every tested row and the whole.
    * (iv) a constant proxy makes the correlation undefined: the row is
      "inconclusive" with reason "not computable" and every resample is counted
      failed. The scipy constant-input warning is expected.
    """

    config = _config(100)
    rng = np.random.default_rng(21014)
    pairs = _pairs(rng, 120, (0.9, 0.9, 0.9, 0.9))
    pairs["nhat"][0][[3, 4]] = np.nan
    out = h1d_correlations(pairs, "lorenz63", config)
    assert out["rows"]["nhat"]["n_states"] == 118
    assert out["rows"]["nhat"]["n_excluded_nonfinite"] == 2
    assert out["rows"]["analog_seed"]["n_states"] == 120
    assert out["n_states"] == 120 and out["n_excluded_nonfinite"] == 0

    pairs["growth"][1][9] = np.inf
    out = h1d_correlations(pairs, "lorenz63", config)
    assert out["rows"]["growth"]["n_states"] == 119 and out["n_states"] == 119
    assert (
        out["n_excluded_nonfinite"] == 1
        and out["rows"]["growth"]["n_excluded_nonfinite"] == 1
    )

    short = h1d_correlations(_pairs(rng, 49, (0.95,) * 4), "lorenz63", config)
    assert [short["rows"][n]["reason"] for n in TESTED_ROWS] == [
        "n_states < 50"
    ] * 3
    assert short["verdict"] == "inconclusive" and short["pass"] is False
    assert short["reason"] == (
        "analog_seed: n_states < 50; estimation_seed: n_states < 50; "
        "growth: n_states < 50"
    )

    flat = _pairs(rng, 120, (0.9,) * 4)
    flat["estimation_seed"] = (np.ones(120), flat["estimation_seed"][1])
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        out = h1d_correlations(flat, "lorenz63", config)
    row = out["rows"]["estimation_seed"]
    assert (
        row["verdict"] == "inconclusive" and row["reason"] == "not computable"
    )
    assert row["n_failed_resamples"] == config.bootstrap_resamples
    assert (
        out["verdict"] == "inconclusive"
        and out["reason"] == "estimation_seed: not computable"
    )


def test_h1d_proxies_pairs_each_proxy_with_its_oracle_on_the_first_draw() -> (
    None
):
    """Make sure that ``h1d_proxies`` pairs each proxy with its exact value.

    It also keeps the Cramer-Rao comparison.

    Reference: the definitions of v3 H1d (and the earlier code): (eps-hat,
    eps_s), (delta-hat, delta), (Lambda-hat, Lambda-bar) and (N-hat, N), all on
    the first evaluation draw (column 0. Column 1 is different noise on
    purpose). The result also has the Spearman correlation of the estimation
    seed with ``rho nu``. Each value is compared with ``scipy.stats.spearmanr``
    of the pair built in the test, at 1e-12 absolute (ranks of 80 distinct
    values, round-off below 1e-14). Different Spearman targets per pair (0.9,
    0.7, 0.5, 0.3, 0.1) make a swapped pair visible. The result has
    ``estimation_seed_vs_cramer_rao`` with no interval.
    """

    rng = np.random.default_rng(21015)
    n, noise = 80, 0.02
    eps_hat, analog = _pair(rng, n, 0.9)
    delta_hat, est = _pair(rng, n, 0.7)
    growth_hat, growth = _pair(rng, n, 0.5)
    nhat, noise_sens = _pair(rng, n, 0.3)
    _, nu_scaled = _pair(rng, n, 0.1)
    nu = np.exp(nu_scaled) / noise
    other = rng.standard_normal((n, 1))  # draw 1: must not be used
    ev = SimpleNamespace(
        growth_proxy=np.column_stack([growth_hat, other]),
        noise_sens=np.column_stack([nhat, other]),
    )
    rules = SimpleNamespace(
        proxies=SimpleNamespace(
            seeds=lambda e, rho: (
                np.column_stack([eps_hat, other]),
                np.column_stack([delta_hat, other]),
            )
        )
    )
    cell = SimpleNamespace(
        system="lorenz63",
        noise=noise,
        splits={
            "test": SimpleNamespace(
                evals=ev,
                moments=SimpleNamespace(
                    analog_seed=analog, est_seed=est, noise_sens=noise_sens
                ),
            )
        },
        oracles={"test": SimpleNamespace(growth=growth, nu=nu)},
    )
    out = h1d_proxies(cell, rules, _config(50))
    expected = {
        "analog_seed": (eps_hat, analog),
        "estimation_seed": (delta_hat, est),
        "growth": (growth_hat, growth),
        "nhat": (nhat, noise_sens),
    }
    for name, (a, b) in expected.items():
        assert out["rows"][name]["spearman"] == pytest.approx(
            spearmanr(a, b).statistic, abs=1e-12, rel=0
        )
    assert out["estimation_seed_vs_cramer_rao"] == pytest.approx(
        spearmanr(est, noise * nu).statistic, abs=1e-12, rel=0
    )
    assert set(out) == {
        "rows",
        "estimation_seed_vs_cramer_rao",
        "threshold",
        "level",
        "n_states",
        "n_excluded_nonfinite",
        "verdict",
        "reason",
        "pass",
    }
    assert set(out["rows"]["growth"]) == {
        "spearman",
        "interval",
        "n_failed_resamples",
        "n_states",
        "n_excluded_nonfinite",
        "verdict",
        "reason",
    }


# H2b, "w* rises with noise level, and with library size below saturation",
# and H2e, "CP and PLP errors become correlated as the library grows" (v3
# section 2).
def test_h2b_library_change_is_the_paired_mean_with_the_primary_interval() -> (
    None
):
    """Make sure that H2b(ii) is the paired mean change at the primary level.

    The change is ``w*(10^4) - w*(10^3)`` at rho = 1%, at level 1 - 0.05/3.

    Reference: the six-state table ``TABLE`` (values in [0, 1], multiples of
    1/8). Hand differences (column 10^4 minus column 10^3) are 0.25, 0.25, 0,
    0.125, 0.25, 0.25, with sum 1.125 and mean 0.1875. The interval is compared
    with ``bootstrap.block_bootstrap`` (the earlier, separately tested
    function) at the same generator ``make_rng(seed, system,
    "h2b-library-change", "0.01")``, 200 resamples, block 5, level 1 - 0.05/3,
    by exact equality (the counted helper is bitwise equal without failed
    resamples). Six states are below the 50-state minimum of the verdict
    guards, so the verdict is inconclusive with that reason (pass False).

    Tolerance: mean ``abs=1e-12`` (the stub weights are exact, and the mean is
    one division).
    """

    noise_cells = {
        0.01: _stub_cell(TABLE[:, 2]),
        0.02: _stub_cell(np.minimum(TABLE[:, 2] + 0.125, 1.0)),
    }
    out = h2b_knob_response(noise_cells, _library_cells(TABLE), CONFIG)
    change = out["library_change"]
    assert change["mean_change"] == pytest.approx(0.1875, abs=1e-12)
    assert (
        change["level"] == LEVEL
        and change["n_states"] == 6
        and change["rho"] == 0.01
    )
    diff = TABLE[:, 2] - TABLE[:, 0]
    reference = block_bootstrap(
        lambda idx: float(np.mean(diff[idx])),
        6,
        200,
        5,
        make_rng(CONFIG.seed, SYSTEM, "h2b-library-change", "0.01"),
        LEVEL,
    )
    assert change["ci"] == [reference[1], reference[2]]
    assert change["pass"] is False and change["reason"] == "n_states < 50"
    assert change["verdict"] == "inconclusive"
    assert (
        change["n_failed_resamples"] == 0 and change["n_zero_difference"] == 1
    )
    assert "fail" not in change and "fail" not in out
    # Both parts rest on 6 states: the combined verdict is inconclusive and
    # names both parts.
    assert out["verdict"] == "inconclusive" and out["pass"] is False
    assert (
        out["reason"] == "noise: n_states < 50; library_change: n_states < 50"
    )


def test_regression_h2b_noise_part_uses_its_own_generator() -> None:
    """Make sure that H2b(i) uses its own generator, at level 1 - 0.05/3.

    This is a regression guard. The generator is ``make_rng(seed, system,
    "bootstrap", "H2b-noise")``.

    Reference: ``bootstrap.block_bootstrap`` of the mean of the per-state
    Spearman correlation at that generator (hand values: states whose weight
    rises with rho have +1, a flat state 0). This guards the earlier statistic
    and is not new correctness evidence. Tolerance: exact equality (same
    function, same generator).
    """

    low = np.array([0.0, 0.125, 0.25, 0.5, 0.5, 0.75])
    high = np.array([0.125, 0.25, 0.5, 0.625, 0.5, 0.875])
    out = h2b_knob_response(
        {0.01: _stub_cell(low), 0.02: _stub_cell(high)},
        _library_cells(TABLE),
        CONFIG,
    )["noise"]
    per_state = np.array(
        [1.0, 1.0, 1.0, 1.0, 0.0, 1.0]
    )  # Spearman with two levels: sign of the change
    reference = block_bootstrap(
        lambda idx: float(np.mean(per_state[idx])),
        6,
        200,
        5,
        make_rng(CONFIG.seed, SYSTEM, "bootstrap", "H2b-noise"),
        LEVEL,
    )
    assert out["mean_state_spearman"] == pytest.approx(5.0 / 6.0, abs=1e-12)
    assert out["ci"] == [reference[1], reference[2]]


def test_h2b_library_change_passes_on_a_clear_rise_and_not_on_zero_or_missing() -> (
    None
):
    """Make sure that only a clear rise passes H2b(ii).

    With 60 states the strict lower bound > 0 decides. A zero change and
    missing cells do not pass.

    Reference: hand-built outcomes.

    * (a) The six-state table tiled ten times (60 states): every difference is
      >= 0, and any 5 consecutive differences of the period-6 pattern sum to at
      least 1.125 - 0.25 = 0.875 (the total less the largest). Every block mean
      and so every resample mean is at least 0.175, and the lower bound is
      above 0: pass True, reason None.
    * (b) Identical columns for 10^3 and 10^4: every resample mean is exactly
      0.0, and the interval is [0, 0]. It is not above 0 (strict, by the
      boundary convention) and lies entirely below the open band. So pass is
      False and, because this is a fail and not an inconclusive result,
      ``reason`` is None.
    * (c) The 10^3 cell missing at rho = 1%: ``mean_change`` is None, ``ci`` is
      None, pass is False, the reason names the cell, and the result has no
      NaN.

    Tolerance: booleans, None and strings are compared exactly.
    """

    noise_cells = {
        0.01: _stub_cell(np.tile(TABLE[:, 2], 10)),
        0.02: _stub_cell(np.tile(np.minimum(TABLE[:, 2] + 0.125, 1.0), 10)),
    }
    tiled = np.tile(TABLE, (10, 1))
    out = h2b_knob_response(noise_cells, _library_cells(tiled), CONFIG)[
        "library_change"
    ]
    assert out["pass"] is True and out["reason"] is None and out["ci"][0] > 0.0
    assert out["verdict"] == "pass"
    assert out["mean_change"] == pytest.approx(0.1875, abs=1e-12)

    flat = tiled.copy()
    flat[:, 2] = flat[:, 0]
    out = h2b_knob_response(noise_cells, _library_cells(flat), CONFIG)[
        "library_change"
    ]
    assert out["mean_change"] == 0.0 and out["ci"] == [0.0, 0.0]
    assert out["pass"] is False and out["reason"] is None

    cells = _library_cells(tiled)
    del cells[(0.01, 1_000)]
    result = h2b_knob_response(noise_cells, cells, CONFIG)
    out = result["library_change"]
    assert (
        out["mean_change"] is None
        and out["ci"] is None
        and out["pass"] is False
    )
    assert "rho=0.01 n_lib=1000" in out["reason"]
    assert result["pass"] is False and not _has_nan(result)
    json.dumps(result, allow_nan=False)


def test_h2b_curves_and_the_reported_change_at_two_percent() -> None:
    """Make sure that the H2b curves and the 2% change have the hand values.

    The curves of Methods v2 section M2 hold the mean and median of ``w*`` per
    library size. The change at rho = 2% is reported.

    Reference: ``np.mean`` and ``np.median`` of each table column (independent
    of the code, which takes them inside the bootstrap statistic),
    ``abs=1e-12`` (one reduction of exact binary fractions). Every size has a
    2-element interval at level 0.95 with ``lo <= hi``. The change at rho = 2%
    (same table) is the hand mean 0.1875 at level 0.95, role "reported", and
    equals ``block_bootstrap`` at ``make_rng(seed, system,
    "h2b-library-change", "0.02")`` exactly. The library Spearman keys of v1
    and the saturation rule are gone.
    """

    noise_cells = {
        0.01: _stub_cell(TABLE[:, 2]),
        0.02: _stub_cell(np.minimum(TABLE[:, 2] + 0.125, 1.0)),
    }
    out = h2b_knob_response(
        noise_cells, _library_cells(TABLE, (0.01, 0.02)), CONFIG
    )
    assert set(out["library_curves"]) == {"0.01", "0.02"}
    for rho in ("0.01", "0.02"):
        curve = out["library_curves"][rho]
        assert list(curve) == [str(n) for n in LIB_SIZES]
        for j, n in enumerate(LIB_SIZES):
            entry = curve[str(n)]
            assert entry["mean"] == pytest.approx(
                np.mean(TABLE[:, j]), abs=1e-12
            )
            assert entry["median"] == pytest.approx(
                np.median(TABLE[:, j]), abs=1e-12
            )
            assert len(entry["mean_ci"]) == len(entry["median_ci"]) == 2
            assert (
                entry["mean_ci"][0] <= entry["mean_ci"][1]
                and entry["level"] == 0.95
            )
    reported = out["library_change_reported"]
    assert set(reported) == {"0.02"} and reported["0.02"]["role"] == "reported"
    assert reported["0.02"]["mean_change"] == pytest.approx(0.1875, abs=1e-12)
    diff = TABLE[:, 2] - TABLE[:, 0]
    reference = block_bootstrap(
        lambda idx: float(np.mean(diff[idx])),
        6,
        200,
        5,
        make_rng(CONFIG.seed, SYSTEM, "h2b-library-change", "0.02"),
        0.95,
    )
    assert (
        reported["0.02"]["ci"] == [reference[1], reference[2]]
        and reported["0.02"]["level"] == 0.95
    )
    assert "pass" not in reported["0.02"]
    assert "library" not in out and "median_at_largest_n_lib" not in json.dumps(
        out
    )


def test_h2b_reports_the_change_between_the_two_largest_libraries() -> None:
    """``library_change_largest`` is the paired change of the last two sizes.

    Reference: ``block_bootstrap`` on the table's own column difference (last
    minus second to last), with ``np.mean`` and ``np.median`` and a fresh
    ``make_rng(seed, system, "h2b-library-largest", "0.01")`` for each. The
    production statistic is the same reduction of the same array, so the
    comparison is exact. A sweep with one size at the noise level has no
    change: both entries are None and the reason names the level.
    """
    noise_cells = {
        0.01: _stub_cell(TABLE[:, 2]),
        0.02: _stub_cell(np.minimum(TABLE[:, 2] + 0.125, 1.0)),
    }
    cells = _library_cells(TABLE, (0.01,))
    entry = h2b_knob_response(noise_cells, cells, CONFIG)[
        "library_change_largest"
    ]
    assert set(entry) == {"0.01"}
    entry = entry["0.01"]
    assert entry["n_lib"] == list(LIB_SIZES[-2:])
    assert entry["role"] == "reported" and entry["unavailable_reason"] is None
    diff = TABLE[:, -1] - TABLE[:, -2]
    for name, center in (("mean", np.mean), ("median", np.median)):
        reference = block_bootstrap(
            lambda idx, center=center: float(center(diff[idx])),
            6,
            200,
            5,
            make_rng(CONFIG.seed, SYSTEM, "h2b-library-largest", "0.01"),
            0.95,
        )
        assert entry[name]["change"] == reference[0] == float(center(diff))
        assert entry[name]["ci"] == [reference[1], reference[2]]
        assert entry[name]["level"] == 0.95 and "pass" not in entry[name]

    single = {(0.01, LIB_SIZES[0]): cells[(0.01, LIB_SIZES[0])]}
    entry = h2b_knob_response(noise_cells, single, CONFIG)[
        "library_change_largest"
    ]["0.01"]
    assert entry["mean"] is None and entry["median"] is None
    assert "rho=0.01" in entry["unavailable_reason"]


def _h2e_cells(
    low: np.ndarray, high: np.ndarray, rhos=(0.01, 0.02), cp_low=None
) -> dict:
    """Build library cells for H2e with set error correlations.

    The correlation is ``low`` at 10^3, 0.5 at 10^4 and ``high`` at 10^5.
    """
    n = len(low)
    none = np.zeros(n, dtype=bool)
    cells = {}
    for rho in rhos:
        for size, corr, cp in (
            (1_000, low, cp_low if cp_low is not None else none),
            (10_000, np.full(n, 0.5), none),
            (100_000, high, none),
        ):
            cells[(rho, size)] = _stub_cell(np.full(n, 0.5), corr, cp, none)
    return cells


def test_h2e_median_change_with_a_cp_constant_state_and_the_counts() -> None:
    """H2e: the median change of per-state correlation, with the zero-variance
    counts.

    Reference: a hand-built table of 50 states. The correlation at 10^3 is
    ``i/100`` for state ``i`` (0.00 to 0.49), except state 7, which is
    CP-constant and has correlation 0.0 exactly (as ``draw_correlation`` sets
    it). The change is ``d_i = 0.25 + 0.01 (i mod 5)`` for every state, so
    ``high = low + d``. Ten states each have 0.25, 0.26, 0.27, 0.28 and 0.29,
    and the median of the 50 values is the mean of the 25th and 26th sorted
    values, both 0.27. The CP-constant state keeps its change (its correlation
    at 10^5 is 0 + d_7).

    Expected: median change 0.27 (``abs=1e-12``: one subtraction of numbers of
    order 1 per state); pass True at both rho (every resample median is at
    least 0.25 > 0); ``zero_variance_corr`` shows exactly one CP-constant state
    at 10^3 (rho = 1% and 2%) and none at 10^5; and the interval equals
    ``block_bootstrap`` of the median at ``make_rng(seed, system, "h2e",
    "0.01")``, level 0.95, exactly.
    """

    n = 50
    idx = np.arange(n)
    low = idx / 100.0
    low[7] = 0.0
    delta = 0.25 + 0.01 * (idx % 5)
    cp_low = np.zeros(n, dtype=bool)
    cp_low[7] = True
    out = h2e_noise_matching(
        _h2e_cells(low, low + delta, cp_low=cp_low), CONFIG
    )
    for rho in ("0.01", "0.02"):
        entry = out["by_noise"][rho]
        assert entry["median_change"] == pytest.approx(0.27, abs=1e-12)
        assert entry["pass"] is True and entry["reason"] is None
        assert entry["level"] == 0.95 and entry["n_states"] == 50
        assert out["zero_variance_corr"][rho]["1000"] == {
            "cp_constant": 1,
            "plp_constant": 0,
            "both_constant": 0,
            "n_nonfinite": 0,
            "n_states": 50,
        }
        assert out["zero_variance_corr"][rho]["100000"]["cp_constant"] == 0
        assert out["corr_curve"][rho]["1000"] == pytest.approx(
            np.median(low), abs=1e-12
        )
        assert out["corr_curve"][rho]["10000"] == 0.5
    diff = (low + delta) - low
    reference = block_bootstrap(
        lambda i: float(np.median(diff[i])),
        50,
        200,
        5,
        make_rng(CONFIG.seed, SYSTEM, "h2e", "0.01"),
        0.95,
    )
    assert out["by_noise"]["0.01"]["ci"] == [reference[1], reference[2]]
    assert out["pass"] is True and out["reason"] is None and not _has_nan(out)


def test_h2e_no_change_is_not_a_pass_and_missing_cells_are_named() -> None:
    """A median change of exactly 0 is not a pass (strict); missing cells are
    named.

    Reference: hand-built outcomes.

    * (a) ``high == low`` at both rho: every resample median is 0, the interval
      is [0, 0], not above 0 and entirely below the open band. So pass is False
      and the reason is None (a fail, not an inconclusive result), with
      ``n_zero_difference`` = 50.
    * (b) The ``SMOKE`` library sweep (no 10^5, no rho = 2%): both rho are
      missing, ``median_change`` and ``ci`` are None, pass is False, the reason
      names n_lib=100000 at rho=0.01 and rho=0.02, and the dict has no NaN.
    * (c) Moments without ``err_corr`` raise ``ValueError``.

    Tolerance: all exact.
    """

    low = np.linspace(0.0, 0.4, 50)
    out = h2e_noise_matching(_h2e_cells(low, low.copy()), CONFIG)
    assert out["pass"] is False and out["reason"] is None
    assert out["by_noise"]["0.01"]["ci"] == [0.0, 0.0]
    assert out["by_noise"]["0.01"]["n_zero_difference"] == 50

    smoke = {
        (0.01, 1_000): _stub_cell(
            np.full(50, 0.5),
            low,
            np.zeros(50, dtype=bool),
            np.zeros(50, dtype=bool),
        ),
        (0.01, 10_000): _stub_cell(
            np.full(50, 0.5),
            low,
            np.zeros(50, dtype=bool),
            np.zeros(50, dtype=bool),
        ),
    }
    out = h2e_noise_matching(smoke, SMOKE)
    for rho in ("0.01", "0.02"):
        assert (
            out["by_noise"][rho]["median_change"] is None
            and out["by_noise"][rho]["ci"] is None
        )
        assert out["by_noise"][rho]["pass"] is False
    assert "rho=0.01 n_lib=100000" in out["by_noise"]["0.01"]["reason"]
    assert "rho=0.02 n_lib=1000" in out["by_noise"]["0.02"]["reason"]
    assert (
        out["pass"] is False
        and "rho=0.02" in out["reason"]
        and not _has_nan(out)
    )
    json.dumps(out, allow_nan=False)

    with pytest.raises(ValueError, match="err_corr"):
        h2e_noise_matching({(0.01, 1_000): _stub_cell(np.full(50, 0.5))}, SMOKE)


# H3a: the log-rank tests between regimes (v3 section 2).
def _regime_data(
    hazards: tuple[float, ...], n_each: int, seed: int
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Return first-draw regime labels, durations and a linear target.

    The durations are geometric and all are events.
    """
    rng = np.random.default_rng(seed)
    regime = np.repeat(np.arange(len(hazards)), n_each)
    durations = np.concatenate([rng.geometric(h, n_each) for h in hazards])
    target = np.concatenate(
        [np.arange(n_each) * (k + 1.0) for k in range(len(hazards))]
    )
    return regime, durations, target


def test_h3a_holm_and_raw_p_match_independent_references() -> None:
    """Make sure that the H3a raw and Holm p-values match references.

    The case has three separated regimes. The test also checks the pass, the
    stable order and the interquartile range (IQR).

    Reference: three regimes of 60 states with geometric hazards 0.05, 0.45 and
    0.15 (labels 0, 1, 2, no censoring), from ``np.random.default_rng(3)``. The
    Kaplan-Meier medians given to the function are 14, 2 and 5 steps, so the
    test order is regime 1, 2, 0 and the pairs are (1, 2) and (2, 0).

    * Raw p: ``scipy.stats.logrank`` on each pair, ``rel=1e-10`` (the tolerance
      of ``test_logrank_matches_scipy``: the two codes sum per-time terms in a
      different order. p is about 1e-4 to 1e-15 here).
    * Holm for two p-values by hand: adjusted ``min(1, 2 p_small)`` and
      ``max(that, p_large)``, ``atol=1e-15`` (one multiplication and a
      comparison), and equal to ``holm_adjust`` exactly.
    * ``pass`` is True because both adjusted p are below 0.01 (asserted from
      the scipy p as a premise).
    * The horizon target of regime ``k`` is ``arange(60) (k+1)`` steps. Its IQR
      is 29.5 (k+1) steps (linear interpolation: 44.25 - 14.75), so ``iqr_lt``
      is 29.5 (k+1)/30 (``abs=1e-12``, a few operations on numbers of order 1)
      and ``iqr_lt_mean`` is their size-weighted mean (equal sizes: the plain
      mean).

    No key contains "regret" or "fail", and there is no ``iqr_pass``.
    """

    regime, durations, target = _regime_data((0.05, 0.45, 0.15), 60, 3)
    events = np.ones(len(durations), dtype=bool)
    out = h3a_logrank(
        regime, durations, events, np.array([14.0, 2.0, 5.0]), target, 30, 3
    )
    assert out["pairs"] == [[1, 2], [2, 0]] and out["chosen_K"] == 3
    raw = [
        sps.logrank(durations[regime == a], durations[regime == b]).pvalue
        for a, b in ((1, 2), (2, 0))
    ]
    assert all(p < 0.005 for p in raw)  # premise: both pairs clearly separated
    assert out["logrank_p_raw"] == pytest.approx(raw, rel=1e-10)
    small, large = sorted(out["logrank_p_raw"])
    first = min(1.0, 2 * small)
    hand = {small: first, large: max(first, large)}
    assert out["logrank_p_holm"] == pytest.approx(
        [hand[p] for p in out["logrank_p_raw"]], rel=0, abs=1e-15
    )
    assert out["logrank_p_holm"] == holm_adjust(out["logrank_p_raw"])
    assert (
        out["pass"] is True
        and out["reason"] is None
        and out["verdict"] == "pass"
    )
    assert out["n_per_regime"] == [60, 60, 60]
    assert out["iqr_lt"] == pytest.approx(
        [29.5 * (k + 1) / 30 for k in range(3)], abs=1e-12
    )
    assert out["iqr_lt_mean"] == pytest.approx(29.5 * 2 / 30, abs=1e-12)
    assert not any(
        "regret" in key or "fail" in key or key == "iqr_pass" for key in out
    )


def test_h3a_inconclusive_paths_and_small_regimes() -> None:
    """Make sure that H3a is inconclusive, never a fail, for weak pairs.

    A pair is weak when it is not separated, empty or degenerate.

    Reference: hand-built situations. All comparisons are exact.

    * (a) Two regimes with the same hazard (0.1, 60 states each, seed 5): the
      raw p is the scipy p (large, premise p > 0.01), the Holm p equals it, and
      the result is pass False with a reason that names the largest Holm p.
    * (b) Regime 1 has no state (labels 0 and 2 only, K = 3): the pair with it
      has raw p None, enters Holm at 1, and gives pass False with reason "empty
      regime".
    * (c) Two regimes with no event (all censored): the log-rank variance is 0,
      the raw p is None (not 1.0), and the reason is "zero log-rank variance".
    * (d) The 50-state minimum does not apply to each regime. See DEC-0011 O1
      (no minimum per H3a regime) in docs/agent/records/decisions.md. Three
      regimes of 20 states each (60 in all), with hazards 0.5, 0.15 and 0.04,
      pass when scipy's p of both pairs is below 0.005 (premise). The minimum
      still applies to the full sample: 20 + 20 states with p < 0.01 are
      inconclusive with reason "n_states < 50".
    * (e) One regime (60 states): no pair, inconclusive.

    All results have ``verdict`` (only pass or inconclusive: no equivalence
    margin is set), ``reason`` and ``pass``, and no ``fail`` key.
    """

    regime, durations, target = _regime_data((0.1, 0.1), 60, 5)
    ones = np.ones(len(durations), dtype=bool)
    p_same = sps.logrank(durations[regime == 0], durations[regime == 1]).pvalue
    assert p_same > 0.01  # premise
    out = h3a_logrank(
        regime, durations, ones, np.array([7.0, 8.0]), target, 30, 2
    )
    assert out["pass"] is False and "largest Holm-adjusted p" in out["reason"]
    assert out["logrank_p_holm"] == pytest.approx([p_same], rel=1e-10)

    regime3 = np.where(regime == 1, 2, 0)
    out = h3a_logrank(
        regime3, durations, ones, np.array([5.0, 6.0, 7.0]), target, 30, 3
    )
    assert out["pairs"] == [[0, 1], [1, 2]] and out["logrank_p_raw"] == [
        None,
        None,
    ]
    assert out["logrank_p_holm"] == [1.0, 1.0] and out["pass"] is False
    assert "empty regime" in out["reason"]
    assert out["n_per_regime"] == [60, 0, 60] and out["iqr_lt"][1] is None

    out = h3a_logrank(
        regime,
        durations,
        np.zeros(len(durations), dtype=bool),
        np.array([7.0, 8.0]),
        target,
        30,
        2,
    )
    assert out["logrank_p_raw"] == [None] and out["logrank_p_holm"] == [1.0]
    assert out["pass"] is False and "zero log-rank variance" in out["reason"]

    small_regime, small_dur, small_target = _regime_data(
        (0.5, 0.15, 0.04), 20, 8
    )
    small = h3a_logrank(
        small_regime,
        small_dur,
        np.ones(60, dtype=bool),
        np.array([2.0, 5.0, 14.0]),
        small_target,
        30,
        3,
    )
    assert (
        max(
            sps.logrank(small_dur[:20], small_dur[20:40]).pvalue,
            sps.logrank(small_dur[20:40], small_dur[40:]).pvalue,
        )
        < 0.005
    )  # premise
    assert small["pass"] is True and small["verdict"] == "pass"
    assert small["n_per_regime"] == [20, 20, 20]

    one = h3a_logrank(
        np.zeros(60, dtype=int),
        durations[:60],
        ones[:60],
        np.array([5.0]),
        target[:60],
        30,
        1,
    )
    assert one["pass"] is False and "fewer than two regimes" in one["reason"]
    assert one["pairs"] == [] and one["logrank_p_holm"] == []
    for result in (out, small, one):
        assert "fail" not in result and {"verdict", "reason", "pass"} <= set(
            result
        )
        assert result["verdict"] in (
            "pass",
            "inconclusive",
        )  # H3a has no fail side

    # The 50-state minimum of the full sample applies even when the p-values
    # are tiny: 20 + 20 states, hazards 0.5 and 0.05, p < 0.01 (premise).
    forty_regime, forty_dur, forty_target = _regime_data((0.5, 0.05), 20, 8)
    assert sps.logrank(forty_dur[:20], forty_dur[20:]).pvalue < 0.01
    forty = h3a_logrank(
        forty_regime,
        forty_dur,
        np.ones(40, dtype=bool),
        np.array([2.0, 14.0]),
        forty_target,
        30,
        2,
    )
    assert forty["pass"] is False and forty["verdict"] == "inconclusive"
    assert (
        forty["reason"] == "n_states < 50" and forty["logrank_p_holm"][0] < 0.01
    )


def test_h3a_orders_tied_and_missing_horizons_by_regime_index() -> None:
    """Make sure that tied or missing medians are ordered by regime index.

    The medians are Kaplan-Meier medians.

    Reference: the documented rule (``np.argsort(kind="stable")`` with NaN
    mapped to infinity, ties by index), written out by hand. The medians [7, 7,
    3, 7, nan, 7, nan] give the order 2, 0, 1, 3, 5, 4, 6, and so the
    consecutive pairs below. The default NumPy sort is not stable on tied
    arrays on some CPUs, which made the order depend on the CPU. So the
    expected pairs are fixed by hand, not computed. The data are 7 regimes of 5
    states with identical durations (the p-values are irrelevant, and only the
    pairs are checked). Tolerance: exact.
    """

    regime = np.repeat(np.arange(7), 5)
    out = h3a_logrank(
        regime,
        np.arange(1, 36),
        np.ones(35, dtype=bool),
        np.array([7.0, 7.0, 3.0, 7.0, np.nan, 7.0, np.nan]),
        np.ones(35),
        30,
        7,
    )
    assert out["pairs"] == [[2, 0], [0, 1], [1, 3], [3, 5], [5, 4], [4, 6]]
    assert (
        out["n_km_not_reached"] == 2
    )  # the two NaN medians are counted, not hidden


PRE_EXISTING_H3A_KEYS = {
    "chosen_K",
    "pairs",
    "logrank_p_raw",
    "logrank_p_holm",
    "n_per_regime",
    "n_km_not_reached",
    "n_empty_regimes",
    "n_degenerate_pairs",
    "iqr_lt",
    "iqr_lt_mean",
    "threshold",
    "verdict",
    "reason",
    "pass",
}
"""The 14 keys of the H3a result without the event counts.

Typed from the docstring of ``h3a_logrank`` at develop ``dfd656f``. The
event and censored counts were added later. They changed none of these
keys.
"""


def test_h3a_one_event_among_a_hundred_states_is_visible_in_the_counts() -> (
    None
):
    """Make sure that one event among 100 states shows in the counts.

    A regime of 100 states with one event shows 1 event and 99 censored. The
    H3a log-rank can give an extreme p-value for such a regime, so the counts
    tell the reader what the p-value rests on.

    Reference: a hand-built case. Regime 0 has 100 states with durations
    1..100, all censored except the state of duration 37 (one event). Regime 1
    has 100 states with durations 1..100, all events. By hand,
    ``n_per_regime`` is [100, 100], the events are [1, 100] and the censored
    counts [99, 0]. The counts are integers, so the comparison is exact.

    The raw p of the only pair is checked against ``scipy.stats.logrank`` on
    the same arrays (an independent code, ``rel=1e-10``, the tolerance of
    ``test_h3a_holm_and_raw_p_match_independent_references``). It is below
    1e-10 (a premise). The keys other than the two new ones are exactly the 14
    of the previous output.
    """

    regime = np.repeat([0, 1], 100)
    durations = np.concatenate([np.arange(1, 101), np.arange(1, 101)])
    events = np.concatenate([np.arange(1, 101) == 37, np.ones(100, dtype=bool)])
    out = h3a_logrank(
        regime, durations, events, np.array([30.0, 10.0]), np.ones(200), 30, 2
    )
    assert out["n_per_regime"] == [100, 100]
    assert out["n_events_per_regime"] == [1, 100]
    assert out["n_censored_per_regime"] == [99, 0]
    assert out["pairs"] == [[1, 0]]  # medians 30, 10: regime 1 first
    ref = sps.logrank(
        sps.CensoredData(uncensored=durations[regime == 1]),
        sps.CensoredData(
            uncensored=durations[regime == 0][events[regime == 0]],
            right=durations[regime == 0][~events[regime == 0]],
        ),
    ).pvalue
    assert out["logrank_p_raw"] == pytest.approx([ref], rel=1e-10)
    assert (
        out["logrank_p_raw"][0] < 1e-10
    )  # premise: an extreme p from one event
    assert set(out) == PRE_EXISTING_H3A_KEYS | {
        "n_events_per_regime",
        "n_censored_per_regime",
    }
    assert (
        type(out["n_events_per_regime"][0]) is int
        and type(out["n_censored_per_regime"][0]) is int
    )


def test_h3a_event_counts_match_a_python_loop_and_add_up() -> None:
    """The event and censored counts equal a plain loop over the states, in
    every case.

    Reference: a pure-Python count (``sum(1 for l, e in zip(labels, flags) if l
    == k and e)``), independent of the NumPy masking in the code under test.
    Cases: (a) 5 regimes, 400 random states with random labels and event flags
    (``np.random.default_rng(7)``), regime 3 forced empty; (b) all states
    censored; (c) all events; (d) a single regime. In each case events plus
    censored equal ``n_per_regime`` for every regime, and an empty regime is 0,
    0, 0. Integers: exact.
    """

    rng = np.random.default_rng(7)
    labels = rng.choice([0, 1, 2, 4], size=400)  # regime 3 never occurs
    flags = rng.random(400) < 0.6
    durations = rng.integers(1, 80, 400)
    cases = [
        (5, labels, flags),
        (5, labels, np.zeros(400, dtype=bool)),
        (5, labels, np.ones(400, dtype=bool)),
        (1, np.zeros(400, dtype=int), flags),
    ]
    for k_real, lab, flg in cases:
        out = h3a_logrank(
            lab,
            durations,
            flg,
            np.linspace(5.0, 25.0, k_real),
            np.ones(400),
            30,
            k_real,
        )
        ev = [
            sum(1 for lbl, e in zip(lab, flg) if lbl == k and e)
            for k in range(k_real)
        ]
        n = [sum(1 for lbl in lab if lbl == k) for k in range(k_real)]
        assert out["n_events_per_regime"] == ev and out["n_per_regime"] == n
        assert out["n_censored_per_regime"] == [a - b for a, b in zip(n, ev)]
        assert all(
            e + c == m
            for e, c, m in zip(
                out["n_events_per_regime"],
                out["n_censored_per_regime"],
                out["n_per_regime"],
            )
        )
    first = h3a_logrank(
        labels, durations, flags, np.linspace(5.0, 25.0, 5), np.ones(400), 30, 5
    )
    assert (
        first["n_per_regime"][3]
        == first["n_events_per_regime"][3]
        == first["n_censored_per_regime"][3]
        == 0
    )


def test_regression_h3a_new_keys_change_no_pre_existing_number() -> None:
    """Make sure that the new H3a keys change no earlier number.

    This is a regression guard, not correctness evidence. The input is that of
    ``test_h3a_holm_and_raw_p_match_independent_references``. The test pins
    the structure: the earlier keys are exactly the 14 of the previous output,
    and the verdict values are the ones that the earlier test asserts (pass,
    the pairs, ``n_per_regime``). The numerical independence of the p-values
    is in the scipy comparisons of the tests above and below. The DEV-0 smoke
    comparison showed that the whole results.json stayed bitwise the same.
    Tolerance: exact.
    """

    regime, durations, target = _regime_data((0.05, 0.45, 0.15), 60, 3)
    out = h3a_logrank(
        regime,
        durations,
        np.ones(len(durations), dtype=bool),
        np.array([14.0, 2.0, 5.0]),
        target,
        30,
        3,
    )
    assert (
        set(out) - {"n_events_per_regime", "n_censored_per_regime"}
        == PRE_EXISTING_H3A_KEYS
    )
    assert (
        out["pairs"] == [[1, 2], [2, 0]]
        and out["pass"] is True
        and out["verdict"] == "pass"
    )
    assert out["n_per_regime"] == [60, 60, 60]
    assert out["n_events_per_regime"] == [60, 60, 60] and out[
        "n_censored_per_regime"
    ] == [0, 0, 0]


# H3b: the tree importances of Lambda_tilde for the weight and the horizon.
def _h3b_data(seed: int, n: int = 600):
    """Return a profile ``(n, 2, 4)`` with ``x`` drawn per state.

    The profile repeats ``x`` over 2 draws. The function returns ``x``, the
    repeated profile and the curvature weights. The curvature weights are
    integers 1..4 and the profile is uniform on [0, 1]^4, from
    ``np.random.default_rng(seed)``. Column 2 is ``lambda_tilde``.
    """
    rng = np.random.default_rng(seed)
    x = rng.uniform(size=(n, 4))
    curvature = rng.integers(1, 5, n).astype(float)
    return x, np.repeat(x[:, None, :], 2, axis=1), curvature


def test_h3b_known_ordering_lambda_irrelevant_for_the_weight_and_first_for_the_horizon() -> (
    None
):
    """Make sure that H3b passes when Lambda_tilde leads only the horizon.

    Reference: manufactured truth, 600 states x 2 draws, ``x ~ U[0, 1]^4``
    drawn per state and repeated over its draws (the targets are per state).
    Column 2 is Lambda_tilde. The weight is ``w* = 0.5 1{x0 > 0.5} + 0.25 1{x1
    > 0.3}`` (dyadic, and it depends on x0 and x1 only). The curvature weights
    are integers 1..4, and ``ln T = 3 x2 + 0.5 x0``.

    After the splits on x0 and x1, every leaf of the weight tree is pure with
    an exactly zero impurity (dyadic values and integer weights make the leaf
    mean and squared mean exact). So no split on x2 can improve it. The
    importance of Lambda_tilde is exactly 0.0 in the full fit and in every
    resample, and the interval is [0.0, 0.0], inside the band [0, 0.2). In the
    horizon tree the first three splits are on x2 (impurity decrease 0.703 of
    0.771 of the total, a 9-fold margin over any x0 split, which gains at most
    0.0039). So ``D`` is about 0.96 and positive in every resample, stability
    is exactly 1.0 and the lower bound of D is at least 0.9 (the plan's bound.
    A separate check saw at least 0.982 over 8 seeds).

    Tolerance: exact equalities for the zeros and ``>= 0.9`` for D, fixed
    before the run.
    """

    x, profile, curvature = _h3b_data(31)
    w_star = 0.5 * (x[:, 0] > 0.5) + 0.25 * (x[:, 1] > 0.3)
    log_t = 3.0 * x[:, 2] + 0.5 * x[:, 0]
    out = h3b_importances(profile, w_star, curvature, log_t, CONFIG, SYSTEM)
    weight = out["weight_lambda"]
    assert weight["importance"] == 0.0 and weight["ci"] == [0.0, 0.0]
    assert weight["pass"] is True and weight["n_failed_resamples"] == 0
    assert (
        out["stability"] == 1.0
        and out["D"]["ci"][0] >= 0.9
        and out["D"]["value"] >= 0.9
    )
    assert (
        out["D"]["pass"] is True
        and out["pass"] is True
        and out["reason"] is None
    )
    assert out["degenerate_fits"] == {
        "weight_tree": 0,
        "horizon_tree": 0,
        "full_data": {"weight_tree": False, "horizon_tree": False},
    }
    assert (
        out["nan_resamples"] == 0
        and out["max_leaf_nodes"] == 8
        and out["n_resamples"] == 200
    )


def test_h3b_reversed_ordering_fails_both_parts() -> None:
    """Make sure that both H3b parts fail when Lambda_tilde leads the weight.

    Reference: manufactured truth on the data of the previous test with the
    roles reversed: ``w* = 0.5 1{x2 > 0.5}`` (so the only split of the weight
    tree is on Lambda_tilde = x2) and ``ln T = 3 x0 + 0.5 x2`` (x0 dominates
    the horizon tree). The weight importance of x2 is then exactly 1.0 in every
    resample (a single feature carries all the impurity decrease, 1.0 / 1.0).
    So the interval is [1.0, 1.0]. The plan asked for >= 0.2, and the exact
    value is a tighter check. That misses the band [0, 0.2): ``pass`` is False
    and, as a fail, there is no inconclusive reason. D is about -0.95, so its
    upper bound is at most -0.9 (at most -0.978 over 8 seeds in a separate
    check). Stability is exactly 0.0, and the combined result is not a pass.
    """

    x, profile, curvature = _h3b_data(31)
    out = h3b_importances(
        profile,
        0.5 * (x[:, 2] > 0.5),
        curvature,
        3.0 * x[:, 0] + 0.5 * x[:, 2],
        CONFIG,
        SYSTEM,
    )
    assert out["weight_lambda"]["importance"] == 1.0 and out["weight_lambda"][
        "ci"
    ] == [1.0, 1.0]
    assert out["weight_lambda"]["pass"] is False
    assert (
        out["D"]["ci"][1] <= -0.9
        and out["stability"] == 0.0
        and out["D"]["pass"] is False
    )
    assert out["pass"] is False and out["reason"] is None


def test_h3b_construction_leaf_count_row_expansion_and_point_fit() -> None:
    """Make sure that the H3b trees, rows and point fit are correct.

    The trees have 8 leaves, the draws of a state stay together, and the point
    fit is plain.

    Reference: (a) the estimator parameters, read from
    ``DecisionTreeRegressor.max_leaf_nodes``. (b) The state-to-row expansion of
    the states [2, 0] at 3 draws each is rows [6, 7, 8, 0, 1, 2] (state i owns
    rows 3i..3i+2), worked by hand. (c) The reported full-data importances
    equal those of a ``DecisionTreeRegressor(max_leaf_nodes=8,
    random_state=seed)`` fitted in the test on the flattened rows, with the
    curvature as sample weight for the weight tree (scikit-learn is the
    independent code). The comparison is by exact equality: both fits run the
    same deterministic algorithm on identical inputs (the seed 20261005 is
    below 2**32, so ``sklearn_seed`` is the identity).
    """

    tree_w, tree_t = _h3b_trees(CONFIG.seed)
    assert tree_w.max_leaf_nodes == tree_t.max_leaf_nodes == 8
    assert _state_rows(np.array([2, 0]), 3).tolist() == [6, 7, 8, 0, 1, 2]

    x, profile, curvature = _h3b_data(32, n=200)
    w_star = (
        0.5 * (x[:, 0] > 0.5)
        + 0.25 * (x[:, 1] > 0.3)
        + 0.0625 * (x[:, 3] > 0.9)
    )
    log_t = 3.0 * x[:, 2] + 0.5 * x[:, 0] + 0.1 * x[:, 1]
    out = h3b_importances(profile, w_star, curvature, log_t, CONFIG, SYSTEM)
    flat = profile.reshape(-1, 4)
    ref_w = DecisionTreeRegressor(
        max_leaf_nodes=8, random_state=CONFIG.seed
    ).fit(flat, np.repeat(w_star, 2), sample_weight=np.repeat(curvature, 2))
    ref_t = DecisionTreeRegressor(
        max_leaf_nodes=8, random_state=CONFIG.seed
    ).fit(flat, np.repeat(log_t, 2))
    assert [
        out["weight_tree_importance"][n] for n in PROFILE_NAMES
    ] == ref_w.feature_importances_.tolist()
    assert [
        out["horizon_tree_importance"][n] for n in PROFILE_NAMES
    ] == ref_t.feature_importances_.tolist()
    assert ref_t.get_n_leaves() == 8


def test_h3b_degenerate_fits_are_counted_failed_resamples_and_not_zeros() -> (
    None
):
    """Make sure that a single-leaf tree counts as a failure, not a zero.

    A single-leaf tree has no importance: NaN in a resample (counted), and
    inconclusive if it is the full-data fit.

    Reference, all compared exactly:

    * (a) A constant ``w*``: the full-data weight tree has one leaf (checked
      with ``get_n_leaves() == 1`` of the independent scikit-learn fit, as a
      premise). So the weight part is "not computable" (importance None, pass
      False, reason that names the degenerate full-data fit).
      ``degenerate_fits.weight_tree`` equals the number of resamples (200:
      every resample is constant too), ``nan_resamples`` is 200, and the whole
      result is not a pass.
    * (b) A weight target that is non-zero only on states 20..24 (60 states): a
      resample whose blocks miss all five states has a constant target and a
      single-leaf tree. The expected number of such resamples is replayed with
      ``block_resample_indices`` on the same generator (an independent use of
      the tested helper). It must equal ``degenerate_fits.weight_tree`` and the
      ``n_failed_resamples`` of the weight interval.
    * (c) A constant ``ln T`` makes D not computable and stability 0.0.
    """

    x, profile, curvature = _h3b_data(33, n=60)
    log_t = 3.0 * x[:, 2] + 0.5 * x[:, 0]
    constant = np.full(60, 0.5)
    assert (
        DecisionTreeRegressor(max_leaf_nodes=8)
        .fit(profile.reshape(-1, 4), np.repeat(constant, 2))
        .get_n_leaves()
        == 1
    )  # premise
    out = h3b_importances(profile, constant, curvature, log_t, CONFIG, SYSTEM)
    weight = out["weight_lambda"]
    assert weight["importance"] is None and weight["pass"] is False
    assert "degenerate full-data fit" in weight["reason"]
    assert (
        out["degenerate_fits"]["weight_tree"] == 200
        and out["nan_resamples"] == 200
    )
    assert out["degenerate_fits"]["full_data"] == {
        "weight_tree": True,
        "horizon_tree": False,
    }
    assert out["weight_tree_importance"]["lambda_tilde"] is None
    assert out["pass"] is False and not _has_nan(out)

    sparse = np.zeros(60)
    sparse[20:25] = 0.5
    out = h3b_importances(profile, sparse, curvature, log_t, CONFIG, SYSTEM)
    expected = sum(
        not np.isin(idx, np.arange(20, 25)).any()
        for idx in block_resample_indices(
            60, 200, 5, make_rng(CONFIG.seed, SYSTEM, "h3b-bootstrap")
        )
    )
    assert (
        expected > 0
    )  # premise: the replay finds resamples that miss all five states
    assert out["degenerate_fits"]["weight_tree"] == expected
    assert out["weight_lambda"]["n_failed_resamples"] == expected
    assert out["degenerate_fits"]["full_data"]["weight_tree"] is False

    out = h3b_importances(
        profile, 0.5 * (x[:, 0] > 0.5), curvature, constant, CONFIG, SYSTEM
    )
    assert out["D"]["value"] is None and out["D"]["pass"] is False
    assert "degenerate full-data fit" in out["D"]["reason"]
    assert (
        out["stability"] == 0.0
        and out["degenerate_fits"]["horizon_tree"] == 200
    )


# H3c (regime excess error), H2c (the closed form beats simple rules) and
# the wiring of h3_regimes.
def test_h3c_ratio_of_means_paired_resampling_and_closed_bound() -> None:
    """Make sure that H3c is a paired ratio of means with a closed bound.

    H3c is ``mean(A5) / mean(A4)`` with one index array, at level 1 -
    0.05/3. It passes if and only if hi <= 1.05.

    Reference:

    * (a) Hand ratios. A5 = A4 gives exactly 1 in every resample (x / x = 1 in
      IEEE arithmetic), so ``ci == [1, 1]`` and pass. A5 = 1.2 A4 gives 1.2 in
      every resample to within a few ulp, so ``ci == [1.2, 1.2]`` to 1e-12 and
      no pass (the bound 1.2 exceeds 1.05).
    * (b) A random pair (60 states, ``default_rng(21)``, A4 uniform on [1, 2],
      A5 = A4 (1 + 0.1 u) with u uniform): the point ratio equals ``np.mean(a5)
      / np.mean(a4)`` (abs 1e-12). The interval equals
      ``bootstrap.block_bootstrap`` of the ratio at ``make_rng(seed, system,
      "h3c-ratio")``, level 1 - 0.05/3, exactly (the same index array in the
      numerator and the denominator).
    * (c) The closed bound (an upper bound of exactly 1.05 passes) is tested
      through ``criterion_verdict``, which has its own tests. The case A5 =
      1.05 A4 is exact only up to round-off, so it is not asserted exactly here
      (see ``test_h3c_closed_edge_at_exactly_1_05_passes`` for an exact case).
    * (d) Fewer than 50 states: pass False with the reason "n_states < 50".
    """

    rng = np.random.default_rng(21)
    a4 = rng.uniform(1.0, 2.0, 60)
    same = h3c_ratio(a4, a4, CONFIG, SYSTEM)
    assert same["ci"] == [1.0, 1.0] and same["A5_over_A4_mse"] == 1.0
    assert same["pass"] is True and same["reason"] is None
    assert (
        same["level"] == LEVEL
        and same["n_states"] == 60
        and same["n_failed_resamples"] == 0
    )
    worse = h3c_ratio(1.2 * a4, a4, CONFIG, SYSTEM)
    assert worse["ci"] == pytest.approx([1.2, 1.2], abs=1e-12)
    assert worse["pass"] is False and worse["reason"] is None
    assert "fail" not in worse

    a5 = a4 * (1.0 + 0.1 * rng.uniform(size=60))
    out = h3c_ratio(a5, a4, CONFIG, SYSTEM)
    assert out["A5_over_A4_mse"] == pytest.approx(
        np.mean(a5) / np.mean(a4), abs=1e-12
    )
    reference = block_bootstrap(
        lambda idx: float(a5[idx].mean() / a4[idx].mean()),
        60,
        200,
        5,
        make_rng(CONFIG.seed, SYSTEM, "h3c-ratio"),
        LEVEL,
    )
    assert out["ci"] == [reference[1], reference[2]]

    short = h3c_ratio(a4[:30], a4[:30], CONFIG, SYSTEM)
    assert short["pass"] is False and short["reason"] == "n_states < 50"
    with pytest.raises(ValueError):
        h3c_ratio(a4[:30], a4[:20], CONFIG, SYSTEM)


def _scores(**state_mse: np.ndarray) -> dict[str, RuleScores]:
    """Return rule scores that carry only ``state_mse_ref``.

    H2c and H3c read only that field.
    """
    return {
        name: RuleScores(
            mse=np.zeros(1),
            state_mse_ref=mse,
            regret=np.zeros(1),
            agreement=0.0,
            km_median=0.0,
            rmst=0.0,
        )
        for name, mse in state_mse.items()
    }


def _calibration(
    cp_sq: float, plp_sq: float, n: int = 6, draws: int = 2
) -> SplitData:
    """Return a calibration split with fixed errors at H_ref.

    H_ref is the second of the horizons 8 and 30. The CP squared error is
    ``cp_sq`` and the PLP squared error is ``plp_sq``. The other horizon holds
    a large value (100) that must never be read.
    """
    cp = np.zeros((n, draws, 2))
    plp = np.zeros((n, draws, 2))
    cp[:, :, 1] = np.sqrt(cp_sq) * np.where(
        np.arange(draws) % 2 == 0, 1.0, -1.0
    )
    plp[:, :, 1] = np.sqrt(plp_sq)
    cp[:, :, 0], plp[:, :, 0] = (
        100.0,
        100.0,
    )  # the other horizon must not be read
    zeros = np.zeros((n, draws, 2))
    evals = EvaluationDraws(
        horizons=np.array([8, 30]),
        cp_err=cp,
        plp_err=plp,
        verify_noise=zeros,
        distance=np.zeros((n, draws)),
        est_nu=np.zeros((n, draws)),
        growth_proxy=np.zeros((n, draws)),
        gain_proxy=zeros,
        inputs=np.zeros((n, draws, 1)),
        noise_sens=np.zeros((n, draws)),
    )
    return SplitData(moments=None, evals=evals)


def test_h2c_chooses_the_better_single_forecaster_on_calibration_and_reports_a4o() -> (
    None
):
    """Make sure that H2c picks the better single forecaster on calibration.

    The difference A4o - A2 is reported only.

    Reference: hand-built data. The calibration squared errors at H_ref are
    0.25 for CP (A0) and 4.0 for PLP (A1), so the realized calibration MSEs are
    0.25 and 4.0 and the choice is A0. On the test scores A1 has the smaller
    per-state MSE (0.1 against 0.2), which the old rule would have picked. A
    tie (equal squares) goes to A0. The value at the other horizon (100) must
    not be read: the column is located by the horizon value, not by position.
    The entry ``A4_minus_A0`` exists and ``A4_minus_A1`` does not.

    ``A4o_minus_A2.mean`` is the hand mean of ``a4o - a2``. Tolerance
    ``abs=1e-12``: one reduction of 60 numbers (the six hand values tiled ten
    times, each of order 1), so round-off is below 60 * 1.1e-16 * 1 = 7e-15,
    two orders under the tolerance. Its interval is at level 0.95, and it has
    ``role == "reported"`` and no ``pass``.
    """

    # The six hand states are tiled ten times (60 states), because each part
    # has the 50-state minimum of the verdict guards. Every mean is the same.
    a2 = np.tile(np.array([1.0, 1.5, 2.0, 2.5, 3.0, 3.5]), 10)
    a4 = a2 - 0.5
    a4o = a2 - np.tile(np.array([0.1, 0.2, 0.3, 0.4, 0.5, 0.6]), 10)
    scores = _scores(
        A2=a2, A4=a4, A4o=a4o, A0=np.full(60, 0.2), A1=np.full(60, 0.1)
    )
    out = h2c_state_dependence(scores, _calibration(0.25, 4.0), CONFIG, SYSTEM)
    assert out["best_single"] == "A0"
    assert out["calibration_mse"] == {"A0": 0.25, "A1": 4.0}
    assert "A4_minus_A0" in out and "A4_minus_A1" not in out
    assert out["A4_minus_A0"]["mean"] == pytest.approx(
        np.mean(a4 - 0.2), abs=1e-12
    )
    reported = out["A4o_minus_A2"]
    assert reported["mean"] == pytest.approx(
        -0.35, abs=1e-12
    )  # mean of -0.1 .. -0.6
    # Counted bootstrap, with the resamples of the other H2c parts (the
    # generator make_rng(seed, system, "bootstrap", "H2c")). It is bitwise
    # equal to the earlier block_bootstrap when nothing fails. Failures are
    # counted.
    reference = block_bootstrap(
        lambda idx: float(np.mean((a4o - a2)[idx])),
        60,
        200,
        5,
        make_rng(CONFIG.seed, SYSTEM, "bootstrap", "H2c"),
        0.95,
    )
    assert (
        reported["ci"] == [reference[1], reference[2]]
        and reported["mean"] == reference[0]
    )
    assert reported["n_failed_resamples"] == 0
    assert (
        reported["level"] == 0.95
        and reported["role"] == "reported"
        and "pass" not in reported
    )
    assert reported["relative"] == pytest.approx(-0.35 / np.mean(a2), abs=1e-12)
    assert (
        out["A4_minus_A2"]["pass"] is True
    )  # a4 - a2 = -0.5 in every resample
    assert (
        out["A4_minus_A0"]["pass"] is False and out["pass"] is False
    )  # a4 - 0.2 > 0 everywhere
    tie = h2c_state_dependence(scores, _calibration(1.0, 1.0), CONFIG, SYSTEM)
    assert tie["best_single"] == "A0"
    flipped = h2c_state_dependence(
        scores, _calibration(4.0, 0.25), CONFIG, SYSTEM
    )
    assert flipped["best_single"] == "A1" and "A4_minus_A1" in flipped
    with pytest.raises(ValueError):
        h2c_state_dependence(
            scores, SplitData(moments=None, evals=None), CONFIG, SYSTEM
        )


def test_h3_regimes_wiring_keys_and_arguments(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Make sure that ``h3_regimes`` returns H3a, H3b, H3c and regime_curve.

    It calls the helpers.

    Reference: the key sets of the plan, written out below, and no ``p_eff``
    key anywhere. The helpers are checked against direct calls on the same
    arrays: H3c equals ``h3c_ratio`` of the scores, H3b equals
    ``h3b_importances`` of the construction arrays, and H3a uses the first
    evaluation draw (its ``n_per_regime`` counts the states of ``regime[:,
    0]``). The profile function is replaced by a lookup of fixed arrays (the
    unit under test is the wiring, not the proxies), and the regime map is a
    real tree.

    Tolerance: exact equality of dicts (the same deterministic code on the same
    inputs). This is a wiring check, not independent evidence of the
    statistics, which the tests above check.
    """
    from lpcstudy.hypotheses.h3 import importances
    from lpcstudy.hypotheses.h3 import regime_cost
    from lpcstudy.hypotheses.h3 import regimes
    from lpc.blend.weight import curvature, oracle_weight

    rng = np.random.default_rng(55)
    n_test, n_con, n_hor, n_draws = 60, 80, 30, 2

    def moments_of(n: int) -> EnsembleMoments:
        """Return ensemble moments for ``n`` states."""
        t = realizable_triples(
            rng, n // 3, n // 3, n - 2 * (n // 3), inside=(0.1, 0.9)
        )
        e_c, e_p, cross = (
            np.repeat(t[k][:, None], n_hor, axis=1) for k in ("E_C", "E_P", "C")
        )
        zeros = np.zeros_like(e_c)
        return EnsembleMoments(
            horizons=np.arange(1, n_hor + 1),
            mean_cp=zeros,
            mean_plp=zeros,
            sq_cp=e_c,
            sq_plp=e_p,
            cross=cross,
            analog_seed=np.ones(n),
            est_seed=np.ones(n),
            noise_sens=np.zeros(n),
        )

    test_m, con_m = moments_of(n_test), moments_of(n_con)
    profiles = {
        "test": rng.normal(size=(n_test, n_draws, 4)),
        "construction": rng.normal(size=(n_con, n_draws, 4)),
    }
    monkeypatch.setattr(
        regimes,
        "deployable_profile",
        lambda ev, proxies, noise, lt: profiles[ev],
    )
    tree = DecisionTreeRegressor(max_leaf_nodes=3, random_state=1).fit(
        profiles["test"].reshape(-1, 4), rng.normal(size=(n_test * n_draws, 2))
    )
    leaf_ids = np.unique(tree.apply(profiles["test"].reshape(-1, 4)))
    rmap = RegimeMap(
        tree=tree,
        leaf_ids=leaf_ids,
        weights=np.full((len(leaf_ids), n_hor), 0.5),
        horizons_km=np.array([20.0, 10.0, 30.0]),
    )
    rules = FittedRules(
        proxies=None,
        global_weights=None,
        predictor=None,
        regimes={3: rmap},
        chosen_regimes=3,
    )
    cell = Cell(
        system="lorenz63",
        noise=0.01,
        library_size=0,
        label="stub",
        setup=None,
        splits={
            "test": SplitData(test_m, "test"),
            "construction": SplitData(con_m, "construction"),
        },
        oracles={},
        horizons=np.arange(1, n_hor + 1),
    )
    durations = rng.integers(1, 30, (n_test, n_draws))
    a5 = RuleScores(
        mse=np.zeros(1),
        state_mse_ref=rng.uniform(1, 2, n_test),
        regret=np.zeros(1),
        agreement=0.0,
        km_median=0.0,
        rmst=0.0,
        durations=durations,
        events=np.ones((n_test, n_draws), dtype=bool),
    )
    a4 = RuleScores(
        mse=np.zeros(1),
        state_mse_ref=rng.uniform(1, 2, n_test),
        regret=np.zeros(1),
        agreement=0.0,
        km_median=0.0,
        rmst=0.0,
    )
    out = regimes.h3_regimes(cell, rules, {"A5": a5, "A4": a4}, CONFIG)

    assert set(out) == {
        "H3a",
        "H3b",
        "H3c",
        "regime_curve",
    } and "p_eff" not in json.dumps(out)
    assert set(out["H3a"]) == {
        "chosen_K",
        "pairs",
        "logrank_p_raw",
        "logrank_p_holm",
        "n_per_regime",
        "n_km_not_reached",
        "n_empty_regimes",
        "n_degenerate_pairs",
        "iqr_lt",
        "iqr_lt_mean",
        "threshold",
        "verdict",
        "pass",
        "reason",
        "n_events_per_regime",
        "n_censored_per_regime",
    }  # the event counts are new, and no earlier key changed
    assert set(out["H3b"]) == {
        "weight_lambda",
        "D",
        "stability",
        "weight_tree_importance",
        "horizon_tree_importance",
        "degenerate_fits",
        "nan_resamples",
        "n_states",
        "n_resamples",
        "max_leaf_nodes",
        "threshold",
        "verdict",
        "pass",
        "reason",
    }
    assert set(out["H3c"]) == {
        "A5_over_A4_mse",
        "ci",
        "ci_mc_se",
        "level",
        "n_states",
        "n_failed_resamples",
        "threshold",
        "verdict",
        "pass",
        "reason",
    }
    assert out["H3c"] == regime_cost.h3c_ratio(
        a5.state_mse_ref, a4.state_mse_ref, CONFIG, SYSTEM
    )
    col = CONFIG.reference_horizon - 1
    assert out["H3b"] == importances.h3b_importances(
        profiles["construction"],
        oracle_weight(con_m)[:, col],
        curvature(con_m)[:, col],
        np.log(state_horizon_target(con_m, 0.01, CONFIG.primary_threshold)),
        CONFIG,
        SYSTEM,
    )
    first = rmap.assign(profiles["test"])[:, 0]
    assert out["H3a"]["n_per_regime"] == [
        int(np.sum(first == k)) for k in range(3)
    ]
    assert out["H3a"]["chosen_K"] == 3 and set(out["regime_curve"]) == {
        "regret_ratio_by_K",
        "realized_K",
    }


def test_h2c_a4o_minus_a2_counts_failed_resamples() -> None:
    """Make sure that failed resamples of A4o - A2 are counted, not dropped.

    Reference: a hand-built situation. One of 60 states has a NaN squared error
    for A4o, so every resample that contains it has a NaN mean. With blocks of
    5 over 60 states, a resample misses it with probability about (1 -
    5/56)^12 = 0.33, so many of the 200 resamples fail. The counted helper
    puts failures at the unfavorable tail (``percentile_interval``). The bounds
    become infinite when the count reaches ``floor((B - 1) a) + 1 = 5`` at B =
    200, level 0.95 (a = 0.025). The point estimate is NaN. The number of
    failures equals a replay of the same resamples with
    ``block_resample_indices`` at ``make_rng(config.seed, system, "bootstrap",
    "H2c")`` (an independent use of the tested helper). Tolerance: exact.
    """

    n = 60
    a2 = np.linspace(1.0, 2.0, n)
    a4o = a2 - 0.1
    a4o[7] = np.nan
    scores = _scores(
        A2=a2, A4=a2 - 0.5, A4o=a4o, A0=np.full(n, 0.2), A1=np.full(n, 0.1)
    )
    out = h2c_state_dependence(
        scores, _calibration(0.25, 4.0, n=n), CONFIG, SYSTEM
    )["A4o_minus_A2"]
    expected = sum(
        bool((idx == 7).any())
        for idx in block_resample_indices(
            n, 200, 5, make_rng(CONFIG.seed, SYSTEM, "bootstrap", "H2c")
        )
    )
    assert expected >= 5  # premise: enough failures to reach the threshold
    assert out["n_failed_resamples"] == expected
    assert out["ci"] == [-np.inf, np.inf] and np.isnan(out["mean"])


def test_h2b_combined_verdict_uses_both_parts() -> None:
    """Make sure that the H2b verdict combines parts (i) and (ii).

    A straddling (i) is inconclusive and a failing (i) fails.

    Reference: hand-built outcomes with 60 states (above the 50-state minimum).
    Part (ii) is the tiled six-state table (every resample mean is at least
    0.175: a pass, as in the library-change test of a clear rise). For part
    (i):

    * (a) All states fixed at 0.5 for rho = 1% and 0.5 +- 0.125 (alternating by
      state) at 2%: the per-state Spearman is +1/-1 alternately, every block of
      5 has mean +-0.2 and the resample means straddle 0. So (i) is
      inconclusive ("interval meets band edge"), although an earlier version
      of the code gave ``pass`` False. The combined verdict is inconclusive,
      ``pass`` False, and the reason names ``noise`` and not
      ``library_change``.
    * (b) All states fall with rho: Spearman -1 in every resample, interval
      [-1, -1], entirely below the open band, so (i) fails. With (ii) missing
      (inconclusive), one fail still fails the criterion (v3 section 7):
      verdict "fail", reason None.
    * (c) (i) rising in every state and (ii) passing: verdict pass.

    Tolerance: all exact.
    """

    n = 60
    tiled = np.tile(TABLE, (10, 1))
    sign = np.where(np.arange(n) % 2 == 0, 1.0, -1.0)
    base = np.full(n, 0.5)
    straddle = {0.01: _stub_cell(base), 0.02: _stub_cell(base + 0.125 * sign)}
    out = h2b_knob_response(straddle, _library_cells(tiled), CONFIG)
    assert (
        out["noise"]["verdict"] == "inconclusive"
        and out["noise"]["pass"] is False
    )
    assert (
        out["noise"]["ci"][0] < 0.0 < out["noise"]["ci"][1]
    )  # premise: it straddles 0
    assert out["library_change"]["verdict"] == "pass"
    assert out["verdict"] == "inconclusive" and out["pass"] is False
    assert (
        out["reason"].startswith("noise: ")
        and "library_change" not in out["reason"]
    )

    falling = {0.01: _stub_cell(base), 0.02: _stub_cell(base - 0.125)}
    cells = _library_cells(tiled)
    del cells[(0.01, 1_000)]
    out = h2b_knob_response(falling, cells, CONFIG)
    assert out["noise"]["verdict"] == "fail" and out["noise"]["ci"] == [
        -1.0,
        -1.0,
    ]
    assert out["library_change"]["verdict"] == "inconclusive"
    assert (
        out["verdict"] == "fail"
        and out["pass"] is False
        and out["reason"] is None
    )

    rising = {0.01: _stub_cell(base), 0.02: _stub_cell(base + 0.125)}
    out = h2b_knob_response(rising, _library_cells(tiled), CONFIG)
    assert (
        out["verdict"] == "pass"
        and out["pass"] is True
        and out["reason"] is None
    )


def test_h3c_closed_edge_at_exactly_1_05_passes() -> None:
    """Make sure that an H3c upper bound of exactly 1.05 passes.

    Reference: the boundary convention (H3c closed, v3 section 2) and exact
    arithmetic. With A4 = 20.0 and A5 = 21.0 in all 60 states, every resample
    mean is an exact integer. So every resample ratio is the correctly rounded
    21/20, which is the float literal 1.05 (both are the nearest double to the
    real number 1.05). The interval is [1.05, 1.05]: pass. A5 = 21.000001
    gives a ratio above the bound: not a pass (a fail, no reason). Tolerance:
    exact.
    """

    edge = h3c_ratio(np.full(60, 21.0), np.full(60, 20.0), CONFIG, SYSTEM)
    assert edge["ci"] == [1.05, 1.05] and edge["A5_over_A4_mse"] == 1.05
    assert (
        edge["verdict"] == "pass"
        and edge["pass"] is True
        and edge["reason"] is None
    )
    over = h3c_ratio(np.full(60, 21.000001), np.full(60, 20.0), CONFIG, SYSTEM)
    assert (
        over["verdict"] == "fail"
        and over["pass"] is False
        and over["reason"] is None
    )


def test_h3b_weight_band_is_open_at_0_2(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Make sure that an H3b weight upper bound of exactly 0.2 does not pass.

    The weight-importance band is [0, 0.2).

    Reference: the boundary convention (H3b weight band strict at 0.2, v3
    section 2). The interval of the weight column is replaced by the hand value
    (0.0, 0.2, 0) through a wrapper around ``percentile_interval`` (first call,
    the weight column. The second call, for D, is the real function), on the
    data of the known-ordering test, where the real interval is [0, 0]. The
    unit under test is the edge convention passed to ``criterion_verdict``.
    With upper 0.2 the interval is not inside the open band and not entirely
    outside it, so the result is inconclusive ("interval meets band edge").
    With upper 0.19999999999999998 (the float below) it passes. Tolerance:
    exact.
    """
    from lpcstudy.hypotheses.h3 import importances
    from lpcstudy.hypotheses.h3 import regime_cost
    from lpcstudy.statistics import intervals

    x, profile, curvature = _h3b_data(31)
    w_star = 0.5 * (x[:, 0] > 0.5) + 0.25 * (x[:, 1] > 0.3)
    log_t = 3.0 * x[:, 2] + 0.5 * x[:, 0]
    real = intervals.percentile_interval
    for upper, verdict in (
        (0.2, "inconclusive"),
        (np.nextafter(0.2, 0.0), "pass"),
    ):
        calls = []

        def fake(values, level, upper=upper, calls=calls):
            """Return the hand interval on the first call, else the real one."""
            calls.append(1)
            return (
                (0.0, float(upper), 0)
                if len(calls) == 1
                else real(values, level)
            )

        monkeypatch.setattr(importances, "percentile_interval", fake)
        monkeypatch.setattr(regime_cost, "percentile_interval", fake)
        out = importances.h3b_importances(
            profile, w_star, curvature, log_t, CONFIG, SYSTEM
        )
        assert out["weight_lambda"]["verdict"] == verdict, upper
        assert out["weight_lambda"]["pass"] is (verdict == "pass")
        if verdict == "inconclusive":
            assert out["weight_lambda"]["reason"] == "interval meets band edge"


# Verdicts of H1c, H2c, H2d and the gain bound. Every reference is a hand
# table, a closed-form value, a polyfit slope, or the earlier
# ``block_bootstrap`` (an independent code path). The code under test
# classifies nothing in a reference.


def test_h1c_ratio_block_closed_band_edges_and_state_minimum() -> None:
    """Make sure that the H1c band edges and state minimum are correct.

    The band [0.8, 1.25] is closed. Fewer than 50 states is inconclusive, and
    fewer than 10 gives no number.

    Reference: hand cases.

    * 60 ratios equal to 1.25 (0.8) give the interval [1.25, 1.25] ([0.8,
      0.8]): the median of 60 equal floats is that float exactly (an even count
      averages x and x, which is x). So the interval touches the closed edge
      and passes. 1.5 is outside: fail.
    * Values alternating 0.7 and 1.0 (60 states) have resample medians in [0.7,
      1.0] and the 95% interval straddles 0.8: inconclusive "interval meets
      band edge".
    * 49 equal ratios give inconclusive "n_states < 50" although the interval
      would pass, and the interval is still reported. Nine ratios give no
      median and no interval (None), with the same reason.
    * ``with_verdict=False`` (the CP) adds no verdict key.
    * Two non-finite ratios among 60 finite ones are excluded and counted.

    Tolerance: all exact.
    """

    def block(value: float, n: int = 60) -> dict:
        """Return the H1c ratio block of ``n`` equal values."""
        return h1c_ratio_block(np.full(n, value), CONFIG, SYSTEM)

    for value, ci, verdict in (
        (1.25, [1.25, 1.25], "pass"),
        (0.8, [0.8, 0.8], "pass"),
        (1.5, [1.5, 1.5], "fail"),
    ):
        out = block(value)
        assert (
            out["median_ratio"] == value
            and out["ci"] == ci
            and out["n_states"] == 60
        )
        assert out["verdict"] == verdict and out["reason"] is None
        assert out["pass"] is (verdict == "pass")
        assert (
            out["n_failed_resamples"] == 0 and out["n_excluded_nonfinite"] == 0
        )
    alternating = h1c_ratio_block(np.tile([0.7, 1.0], 30), CONFIG, SYSTEM)
    assert alternating["verdict"] == "inconclusive"
    assert (
        alternating["reason"] == "interval meets band edge"
        and alternating["pass"] is False
    )
    assert 0.7 <= alternating["ci"][0] < 0.8 < alternating["ci"][1] <= 1.0
    short = block(1.0, 49)
    assert (
        short["verdict"] == "inconclusive"
        and short["reason"] == "n_states < 50"
    )
    assert short["ci"] == [1.0, 1.0] and short["n_states"] == 49
    tiny = block(1.0, 9)
    assert (
        tiny["median_ratio"] is None
        and tiny["ci"] is None
        and tiny["n_states"] == 9
    )
    assert (
        tiny["verdict"] == "inconclusive" and tiny["reason"] == "n_states < 50"
    )
    reported = h1c_ratio_block(
        np.full(60, 1.0), CONFIG, SYSTEM, with_verdict=False
    )
    assert set(reported) == {
        "median_ratio",
        "ci",
        "n_states",
        "n_excluded_nonfinite",
        "n_failed_resamples",
    }
    mixed = h1c_ratio_block(
        np.concatenate([np.full(60, 1.0), [np.nan, np.inf]]), CONFIG, SYSTEM
    )
    assert mixed["n_states"] == 60 and mixed["n_excluded_nonfinite"] == 2
    assert mixed["verdict"] == "pass"


@pytest.mark.parametrize("n_states", [51, 60])
def test_regression_h1c_h2c_h2d_numbers_equal_block_bootstrap_at_the_same_generator(
    n_states: int,
) -> None:
    """Make sure that the counted intervals equal ``block_bootstrap`` bitwise.

    This is a regression guard against the earlier code path, which stays in
    ``lpcstudy.statistics``. With no failed resample, the estimate and both
    bounds of the H1c median (generator ``make_rng(seed, system, "bootstrap",
    "H1c")``), the H2c mean differences (``... "H2c"``) and the H2d excess
    (``... "H2d"``) are the same floats. The size 51 is the smoke size of the
    H1c PLP ratios. The synthetic data come from ``default_rng(11)``.
    Tolerance: exact (``==``) on floats. Non-finite ratios are excluded before
    the median, so the reference runs on the finite ones.
    """

    rng = np.random.default_rng(11)
    ratios = rng.uniform(0.5, 1.5, n_states)
    block = h1c_ratio_block(np.concatenate([ratios, [np.nan]]), CONFIG, SYSTEM)
    est, lo, hi = block_bootstrap(
        lambda idx: float(np.median(ratios[idx])),
        n_states,
        200,
        5,
        make_rng(CONFIG.seed, SYSTEM, "bootstrap", "H1c"),
        0.95,
    )
    assert (block["median_ratio"], *block["ci"]) == (est, lo, hi) and block[
        "n_failed_resamples"
    ] == 0

    a2 = rng.uniform(1.0, 2.0, n_states)
    a4 = a2 * rng.uniform(0.7, 1.1, n_states)
    a0 = a2 * rng.uniform(0.9, 1.3, n_states)
    a3 = a2 * rng.uniform(0.8, 1.0, n_states)
    scores = _scores(A2=a2, A4=a4, A4o=a4, A0=a0, A1=a0, A3=a3)
    h2c = h2c_state_dependence(scores, _calibration(0.25, 4.0), CONFIG, SYSTEM)
    for name, other in (("A4_minus_A2", a2), ("A4_minus_A0", a0)):
        diff = a4 - other
        est, lo, hi = block_bootstrap(
            lambda idx: float(np.mean(diff[idx])),
            n_states,
            200,
            5,
            make_rng(CONFIG.seed, SYSTEM, "bootstrap", "H2c"),
            0.95,
        )
        assert (h2c[name]["mean"], *h2c[name]["ci"]) == (est, lo, hi)
        assert h2c[name]["n_failed_resamples"] == 0
    h2d = h2d_empirical_comparison(scores, CONFIG, SYSTEM)
    est, lo, hi = block_bootstrap(
        lambda idx: float(a4[idx].mean() / a3[idx].mean() - 1.0),
        n_states,
        200,
        5,
        make_rng(CONFIG.seed, SYSTEM, "bootstrap", "H2d"),
        0.95,
    )
    assert (h2d["in_distribution_excess"], *h2d["ci"]) == (est, lo, hi)
    assert h2d["n_failed_resamples"] == 0


def _horizon_stub(
    tables: dict[str, np.ndarray], growth: np.ndarray, h_max: int = 40
) -> Cell:
    """Build a cell whose first-passage horizons are the tables.

    The thresholds are (0.1, 0.2, 0.3, 0.5). ``tables["PLP"]`` and
    ``tables["CP"]`` are ``(n, 4)`` integer first horizons (0 = never), for
    ``n`` states. The root-mean-square error is a step function: 0.05 up to the
    first passage, then the midpoint between the crossed threshold and the next
    one (1.0 above the last). So the first horizon above threshold k is exactly
    the table entry (noise 0).
    """
    thetas = np.array([0.1, 0.2, 0.3, 0.5])
    levels = np.append((thetas[:-1] + thetas[1:]) / 2.0, 1.0)

    def curves(table: np.ndarray) -> np.ndarray:
        """Return the r.m.s. error curves of a first-passage table."""
        out = np.full((len(table), h_max), 0.05)
        for i, row in enumerate(table):
            for k, first in enumerate(row):
                if first > 0:
                    out[i, first - 1 :] = levels[k]
        return out**2

    zeros = np.zeros((len(growth), h_max))
    moments = EnsembleMoments(
        horizons=np.arange(1, h_max + 1),
        mean_cp=zeros,
        mean_plp=zeros,
        sq_cp=curves(tables["CP"]),
        sq_plp=curves(tables["PLP"]),
        cross=zeros,
        analog_seed=np.ones(len(growth)),
        est_seed=np.ones(len(growth)),
        noise_sens=np.zeros(len(growth)),
    )
    return Cell(
        system="lorenz63",
        noise=0.0,
        library_size=0,
        label="stub",
        setup=None,
        splits={"test": SplitData(moments, None)},
        oracles={"test": SimpleNamespace(growth=growth)},
        horizons=np.arange(1, h_max + 1),
    )


def _h1c_stub_world(n_good: int) -> tuple[Cell, float]:
    """Build the H1c stub world, and return the cell and the slope ratio.

    The ratio is that of the CP slope to the PLP slope. There are ``n_good``
    good states (PLP horizons [10, 14, 17, 21] plus a shift 0..4, growth set
    to 1/slope). Six more states follow: one with the same horizon at every
    threshold (zero range), two censored with two events, two with growth 0
    and -0.1 (ineligible), and one with infinite growth (whose ratio is inf).
    The CP horizons [6, 12, 16, 24] give the ratio ``slope_cp / slope_plp``,
    about 1.6.
    """
    thetas = np.log([0.1, 0.2, 0.3, 0.5])

    def slope(row: np.ndarray) -> float:
        """Return the polyfit slope of a horizon row on ln(theta)."""
        return np.polyfit(thetas, row, 1)[0]

    plp_row, cp_row = np.array([10, 14, 17, 21]), np.array([6, 12, 16, 24])
    shifts = np.arange(n_good) % 5
    constant, censored = np.array([12, 12, 12, 12]), np.array([10, 14, 0, 0])
    extra = [constant, censored, censored]
    plp = [plp_row + s for s in shifts] + extra + [plp_row] * 3
    cp = [cp_row + s for s in shifts] + extra + [cp_row] * 3
    growth = [1.0 / slope(plp_row)] * n_good + [
        1.0,
        1.0,
        1.0,
        0.0,
        -0.1,
        np.inf,
    ]
    cell = _horizon_stub(
        {"PLP": np.array(plp), "CP": np.array(cp)}, np.array(growth)
    )
    return cell, slope(cp_row) / slope(plp_row)


def test_h1c_horizon_law_decides_on_the_plp_counts_exclusions_and_leaves_cp_without_verdict() -> (
    None
):
    """Make sure that H1c decides on PLP, counts exclusions, and reports CP.

    The test runs end to end on a stub cell.

    Reference: hand-built first-passage tables and ``np.polyfit`` of T on
    ln(theta) (independent of ``ols_slope``). Good states have PLP horizons
    [10, 14, 17, 21] plus a shift 0..4 (a shift does not change the slope),
    with growth set to 1/slope, so every PLP ratio is 1 to round-off (abs
    1e-12: a few operations of order 1). Their CP horizons [6, 12, 16, 24] give
    the ratio slope_cp/slope_plp, about 1.6, outside the band, and the CP must
    have no verdict.

    Extra states for the count rules: two with growth <= 0, one with the same
    horizon at every threshold (zero range) and two censored with two events
    (under three), all ineligible (5 in all). One more has infinite growth,
    whose ratio is inf and is excluded as non-finite (1). With 60 good states
    the PLP passes. With 40 good states it is inconclusive "n_states < 50",
    although the numbers are reported. Counts are exact, and the keys of CP are
    exactly those of the helper without a verdict.
    """

    cell, cp_ratio = _h1c_stub_world(60)
    out = h1c_horizon_law(cell, CONFIG)
    assert out["thresholds"] == [0.1, 0.2, 0.3, 0.5] and out["threshold"] == [
        0.8,
        1.25,
    ]
    plp, cp = out["PLP"], out["CP"]
    assert plp["median_ratio"] == pytest.approx(1.0, abs=1e-12)
    assert plp["ci"] == pytest.approx([1.0, 1.0], abs=1e-12)
    assert plp["n_states"] == 60 and plp["n_excluded_nonfinite"] == 1
    assert plp["n_ineligible_states"] == 5 and plp["n_failed_resamples"] == 0
    assert (
        plp["verdict"] == "pass"
        and plp["reason"] is None
        and plp["pass"] is True
    )
    assert (out["verdict"], out["reason"], out["pass"]) == ("pass", None, True)
    assert (
        out["n_failed_resamples"] == 0 and out["n_states"] == 60
    )  # copied from the PLP
    assert (
        cp["median_ratio"] == pytest.approx(cp_ratio, abs=1e-12)
        and cp_ratio > 1.25
    )
    assert cp["n_states"] == 60 and cp["n_excluded_nonfinite"] == 1
    assert cp["n_ineligible_states"] == 5
    assert not {"verdict", "reason", "pass"} & set(cp)
    small, _ = _h1c_stub_world(40)
    out = h1c_horizon_law(small, CONFIG)
    assert (
        out["PLP"]["n_states"] == 40 and out["PLP"]["median_ratio"] is not None
    )
    assert (out["verdict"], out["reason"], out["pass"]) == (
        "inconclusive",
        "n_states < 50",
        False,
    )
    assert out["n_states"] == 40 and out["n_failed_resamples"] == 0


def test_h1c_horizon_law_capture_holds_the_per_state_ratios_and_reproduces_the_leaves() -> (
    None
):
    """Make sure that ``capture`` gets the per-state H1c ratios.

    ``capture`` is the hook of the dump. The block on the captured ratios is
    the leaf.

    Reference: the stub world of the test above, decided by hand. States 0..59
    are good and eligible. Then a zero-range state, two censored states with
    two events and two states with growth <= 0 are ineligible. The last state
    has infinite growth, so its ratio is inf and it is eligible.

    * (i) ``eligible`` is that mask, ``ratio`` is NaN exactly where it is
      False, and the ratio of the good states is 1 to 1e-12 (a few operations
      of order 1). ``thresholds`` is [0.1, 0.2, 0.3, 0.5].
    * (ii) The returned block is the same with and without ``capture`` (JSON
      text).
    * (iii) **Dump-fidelity check** (reference: the production statistic
      itself, not an independent check of H1c). ``h1c_ratio_block`` applied to
      ``ratio[eligible]`` equals the PLP and CP leaves bitwise (same function,
      same array, same generator label), apart from ``n_ineligible_states``.

    The independent parts are the hand-built mask and NaN placement and the
    ratio 1 to 1e-12. Everything else is exact.
    """

    cell, _ = _h1c_stub_world(60)
    plain = h1c_horizon_law(cell, CONFIG)
    capture: dict = {}
    out = h1c_horizon_law(cell, CONFIG, capture=capture)
    assert json.dumps(out, sort_keys=True) == json.dumps(plain, sort_keys=True)
    assert capture["thresholds"].tolist() == [0.1, 0.2, 0.3, 0.5]
    assert set(capture) == {
        "thresholds",
        "PLP/ratio",
        "PLP/eligible",
        "CP/ratio",
        "CP/eligible",
    }
    want = np.array([True] * 60 + [False] * 5 + [True])
    for name in ("PLP", "CP"):
        eligible, ratio = capture[f"{name}/eligible"], capture[f"{name}/ratio"]
        assert (
            eligible.dtype == bool
            and ratio.dtype == np.float64
            and ratio.shape == (66,)
        )
        assert np.array_equal(eligible, want)
        assert np.isnan(ratio[~eligible]).all() and np.isinf(
            ratio[65]
        )  # the eligible inf state
        again = h1c_ratio_block(
            ratio[eligible], CONFIG, SYSTEM, with_verdict=name == "PLP"
        )
        leaf = {
            k: v for k, v in out[name].items() if k != "n_ineligible_states"
        }
        assert json.dumps(again, sort_keys=True) == json.dumps(
            leaf, sort_keys=True
        )
    assert np.allclose(capture["PLP/ratio"][:60], 1.0, rtol=0.0, atol=1e-12)


def test_h1a_library_scaling_capture_holds_the_seed_errors_and_reproduces_the_statistics() -> (
    None
):
    """Make sure that ``capture`` gets the H1a seed errors and inputs.

    It gets the squared seed errors, sizes, levels and inverse dimension.

    Reference: the synthetic world of the H1a tests (two noise levels, 300
    states, the five library sizes, the Gamma law of the local dimension, fixed
    ``default_rng``). The helper writes the squared seed errors into the cells
    (``analog_seed = sqrt(sq)``). The dumped array is ``analog_seed ** 2`` as
    production forms it, so it is compared to that, not to ``sq``.

    * (i) The returned block is the same with and without ``capture`` (JSON
      text).
    * (ii) ``inverse_dim`` equals ``18 / (19 local_dim)`` (the Levina-Bickel
      correction ``(k - 2) / ((k - 1) local_dim)`` at k = 20, written here).
    * (iii) The medians and the reference of the leaf are reproduced from the
      dumped arrays. This is a **dump-fidelity check** (reference: the
      production statistic itself, not an independent check of H1a). The
      independent parts are the formula ``18 / (19 local_dim)`` and the
      hand-written filter, median and mean. ``sqrt(median(seed_sq[keep], 0))``
      equals ``median_seed_by_n_lib`` and ``mean(inverse_dim[keep])`` equals
      ``inverse_dim_reference``, bitwise. Here ``keep`` is the states where
      every ``seed_sq`` and ``inverse_dim`` is finite (one state is made
      non-finite to exercise the filter). The fit statistics ``ratio`` and
      ``fitted_inverse_dim`` equal ``_median_fit_stats`` on the dumped arrays
      with the production generator label, bitwise.

    Tolerance: all exact.
    """

    rng = np.random.default_rng(11031)
    local = _gamma_local_dim(rng, 300, D_TRUE)
    local[7] = np.nan  # one excluded state
    sq = {
        0.01: _seed_sq(rng, 300, floor_index=1),
        0.02: _seed_sq(rng, 300, floor_index=2),
    }
    cells = _fake_cells(sq, local)
    config = _config()
    plain = h1a_library_scaling(cells, config)
    capture: dict = {}
    out = h1a_library_scaling(cells, config, capture=capture)
    assert json.dumps(out, sort_keys=True) == json.dumps(plain, sort_keys=True)
    assert set(capture) == {
        "noise_levels",
        "n_lib",
        "local_dim",
        "inverse_dim",
        "rho=0.01/seed_sq",
        "rho=0.02/seed_sq",
    }
    assert capture["noise_levels"].tolist() == [0.01, 0.02] and np.array_equal(
        capture["n_lib"], SIZES
    )
    assert np.array_equal(capture["local_dim"], local, equal_nan=True)
    assert np.array_equal(
        capture["inverse_dim"], 18.0 / (19.0 * local), equal_nan=True
    )
    for rho in (0.01, 0.02):
        want = np.column_stack(
            [
                cells[(rho, int(n))].splits["test"].moments.analog_seed**2
                for n in SIZES
            ]
        )
        assert np.array_equal(capture[f"rho={rho:g}/seed_sq"], want)
    keep = np.isfinite(capture["inverse_dim"])
    for rho in (0.01, 0.02):
        keep &= np.isfinite(capture[f"rho={rho:g}/seed_sq"]).all(axis=1)
    assert keep.sum() == 299 and out["n_states"] == 299
    assert (
        float(capture["inverse_dim"][keep].mean())
        == out["inverse_dim_reference"]
    )
    for rho in (0.01, 0.02):
        leaf = out["by_noise"][f"{rho:g}"]
        kept = capture[f"rho={rho:g}/seed_sq"][keep]
        medians = np.median(kept, axis=0)
        assert {
            str(int(n)): float(np.sqrt(v)) for n, v in zip(SIZES, medians)
        } == leaf["median_seed_by_n_lib"]
        point, _ = bootstrap_values(
            lambda idx: _median_fit_stats(
                kept, capture["inverse_dim"][keep], SIZES, idx
            ),
            int(keep.sum()),
            config.bootstrap_resamples,
            config.bootstrap_block,
            make_rng(config.seed, "lorenz63", "bootstrap", "H1a", f"{rho:g}"),
        )
        assert (
            float(point[0]) == leaf["ratio"]
            and float(point[1]) == leaf["fitted_inverse_dim"]
        )


def _h2c_stub_scores(
    d_a2: np.ndarray, d_best: np.ndarray
) -> dict[str, RuleScores]:
    """Return scores for 60 states with set H2c differences.

    The differences are exactly A4 - A2 = ``d_a2`` and A4 - A0 = ``d_best``.
    They are small integers, so the arithmetic is exact.
    """
    n = len(d_a2)
    base = 5.0 + (np.arange(n) % 7)
    a4 = base + d_a2
    return _scores(
        A2=base, A4=a4, A4o=base.copy(), A0=a4 - d_best, A1=np.full(n, 99.0)
    )


def test_h2c_multi_part_verdicts_all_nine_combinations_and_the_open_edge() -> (
    None
):
    """Make sure that the H2c verdict is correct for all nine combinations.

    Each part is pass (difference -1), fail (+1) or inconclusive (straddling).

    Reference: the hand table of v3 section 7 for two parts, classified by
    counting labels: fail if either fails, pass if both pass, else
    inconclusive. The reason lists the inconclusive parts and is None
    otherwise. A part with a constant difference -1 (+1) has the interval [-1,
    -1] ([1, 1]) in every resample, so pass (fail). The alternating -1/+1
    difference (60 states, block 5) has resample means S/60 with S even. So its
    2.5% quantile is strictly negative and its 97.5% quantile strictly
    positive: inconclusive "interval meets band edge" at any seed.

    Open edge (the boundary convention): a difference identically 0 has the
    interval [0, 0], which is not inside the open band (-inf, 0) and lies in
    its closed complement: **fail**, for both parts. The best single
    forecaster is A0 (calibration 0.25 against 4.0). The top-level
    ``n_failed_resamples`` is 0. Tolerance: exact.
    """

    n = 60
    parts = {
        "pass": np.full(n, -1.0),
        "fail": np.full(n, 1.0),
        "inconclusive": np.where(np.arange(n) % 2 == 0, -1.0, 1.0),
    }
    calibration = _calibration(0.25, 4.0, n=n)
    combos = list(itertools.product(parts, repeat=2))
    assert len(combos) == 9
    for first, second in combos:
        out = h2c_state_dependence(
            _h2c_stub_scores(parts[first], parts[second]),
            calibration,
            CONFIG,
            SYSTEM,
        )
        assert out["best_single"] == "A0"
        assert (
            out["A4_minus_A2"]["verdict"] == first
            and out["A4_minus_A0"]["verdict"] == second
        )
        want = (
            "fail"
            if "fail" in (first, second)
            else (
                "pass"
                if (first, second) == ("pass", "pass")
                else "inconclusive"
            )
        )
        assert out["verdict"] == want, (first, second)
        assert out["pass"] is (want == "pass")
        names = [
            name
            for name, v in (("A4_minus_A2", first), ("A4_minus_A0", second))
            if v == "inconclusive"
        ]
        assert out["reason"] == (
            "; ".join(f"{name}: interval meets band edge" for name in names)
            if want == "inconclusive"
            else None
        ), (first, second)
        for name in ("A4_minus_A2", "A4_minus_A0"):
            assert out[name]["pass"] is (out[name]["verdict"] == "pass")
            assert out[name]["n_failed_resamples"] == 0
        assert out["n_failed_resamples"] == 0
    zero = np.zeros(n)
    edge = h2c_state_dependence(
        _h2c_stub_scores(zero, zero), calibration, CONFIG, SYSTEM
    )
    assert edge["A4_minus_A2"]["ci"] == [0.0, 0.0] and edge["A4_minus_A0"][
        "ci"
    ] == [0.0, 0.0]
    assert (
        edge["A4_minus_A2"]["verdict"] == "fail"
        and edge["A4_minus_A0"]["verdict"] == "fail"
    )
    assert edge["verdict"] == "fail" and edge["pass"] is False
    short = h2c_state_dependence(
        _h2c_stub_scores(parts["pass"][:49], parts["pass"][:49]),
        calibration,
        CONFIG,
        SYSTEM,
    )
    assert short["verdict"] == "inconclusive"
    assert (
        short["reason"]
        == "A4_minus_A2: n_states < 50; A4_minus_A0: n_states < 50"
    )


def test_h2d_closed_edge_at_one_tenth_through_the_real_percentile_interval(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Make sure that the H2d band (-inf, 0.10] is closed at 0.10.

    The test uses the real interval code.

    Reference: hand cases and an exact construction.

    * (a) A4 = A3 gives the excess 0 in every resample, so [0, 0] is inside the
      band: pass. A4 = 2 A3 gives exactly 1: [1, 1] is above 0.10: fail.
    * (b) No single resample value can equal 0.10 (fl(0.1) is not a multiple of
      2**-52, and y - 1.0 is exact there), but the interpolated 97.5% quantile
      can. The test replaces ``bootstrap_values`` and keeps the real
      ``block_bootstrap_counted`` and ``percentile_interval``. The stub returns
      1950 values of lo = 0.09999999999999987 and 50 of lo + k * 2**-52. For
      k = 25 the upper bound is 0.1 exactly: pass. (The index is 1999 * 0.975 =
      1949.025, and the weight 0.025 on the step gives 0.025 * 25 * 2**-52 =
      0.625 * 2**-52, which lifts lo to fl(0.1).) For k = 27 it is
      0.10000000000000002, one ulp above the edge: inconclusive "interval meets
      band edge". One run of ``percentile_interval`` checked the values before
      this test was used (k = 23: 0.09999999999999999, 24..26: 0.1, 27:
      0.10000000000000002).
    * (c) A spy on ``criterion_verdict`` records the band and the closedness
      that the function passes.

    Tolerance: exact comparisons.
    """
    from lpcstudy.hypotheses.h2 import knob_response
    from lpcstudy.hypotheses.h2 import learned_comparison
    from lpcstudy.hypotheses.h2 import paired_changes
    from lpcstudy.hypotheses.h2 import separation
    from lpcstudy.hypotheses.h2 import state_dependence
    from lpcstudy.statistics import verdicts
    from lpcstudy.statistics import bootstrap

    rng = np.random.default_rng(5)
    a3 = rng.uniform(1.0, 2.0, 60)
    make = lambda e: RuleScores(
        mse=np.zeros(1),
        state_mse_ref=e,
        regret=np.zeros(1),
        agreement=0.0,
        km_median=0.0,
        rmst=0.0,
    )
    same = learned_comparison.h2d_empirical_comparison(
        {"A3": make(a3), "A4": make(a3)}, CONFIG, SYSTEM
    )
    assert (
        same["ci"] == [0.0, 0.0]
        and same["verdict"] == "pass"
        and same["pass"] is True
    )
    double = learned_comparison.h2d_empirical_comparison(
        {"A3": make(a3), "A4": make(2.0 * a3)}, CONFIG, SYSTEM
    )
    assert (
        double["ci"] == [1.0, 1.0]
        and double["verdict"] == "fail"
        and double["pass"] is False
    )

    low = 0.09999999999999987
    scores = {"A3": make(a3), "A4": make(1.05 * a3)}
    calls = []
    real = verdicts.criterion_verdict
    monkeypatch.setattr(
        separation,
        "criterion_verdict",
        lambda *args, **kwargs: calls.append((args, kwargs))
        or real(*args, **kwargs),
    )
    monkeypatch.setattr(
        paired_changes,
        "criterion_verdict",
        lambda *args, **kwargs: calls.append((args, kwargs))
        or real(*args, **kwargs),
    )
    monkeypatch.setattr(
        knob_response,
        "criterion_verdict",
        lambda *args, **kwargs: calls.append((args, kwargs))
        or real(*args, **kwargs),
    )
    monkeypatch.setattr(
        state_dependence,
        "criterion_verdict",
        lambda *args, **kwargs: calls.append((args, kwargs))
        or real(*args, **kwargs),
    )
    monkeypatch.setattr(
        learned_comparison,
        "criterion_verdict",
        lambda *args, **kwargs: calls.append((args, kwargs))
        or real(*args, **kwargs),
    )
    for k, verdict, upper in (
        (25, "pass", 0.1),
        (27, "inconclusive", 0.10000000000000002),
    ):
        values = np.array([low] * 1950 + [low + k * 2.0**-52] * 50)
        monkeypatch.setattr(
            bootstrap,
            "bootstrap_values",
            lambda *args, _v=values: (0.05, _v),
        )
        out = learned_comparison.h2d_empirical_comparison(scores, CONFIG, SYSTEM)
        assert out["ci"][1] == upper and out["verdict"] == verdict
        assert out["reason"] == (
            None if verdict == "pass" else "interval meets band edge"
        )
        assert (
            out["pass"] is (verdict == "pass")
            and out["n_failed_resamples"] == 0
        )
    assert out["ci"][0] == low
    assert [(args[3], args[4], kwargs) for args, kwargs in calls[-2:]] == [
        ((-np.inf, 0.1), (True, True), {"n_states": 60})
    ] * 2


def test_gain_bound_has_no_bar_and_reports_each_screen() -> None:
    """Make sure that the gain bound has no bar and reports each screen.

    The result has no ``pass`` or ``threshold``. The counts of the screens are
    reported.

    Reference: a hand-built stub with cross moment 0 and zero means, so the
    oracle hybrid error is ``V = E_C E_P / (E_C + E_P)`` (closed form). Both
    forecasters have E = 0.05 from step T0 (r.m.s. 0.2236 > theta 0.2: first
    passage T0) and E = 0.09 from T1 (V = 0.045 > 0.04 = theta^2, while at
    0.05, V = 0.025 < 0.04). So the hybrid crosses at T1 and the gain is T1 -
    T0. Growth 0.05 gives the bound ln2 / 0.1 = 6.93 and, with the +1 step
    tolerance, 7.93: gains 5 and 3 are within, 10 is not.

    Seven states: three good (gains 5, 10, 3), one with CP censored, one with a
    negative cross moment, one with growth 0, and one with growth -1 and CP
    censored (an overlap). So n_states = 3, the fraction is 2/3, the growth
    screen excludes 2, the censored screen 2, the covariance screen 1, the
    median gain is 5 steps and the maximum 10, over 30 steps per Lyapunov time.
    Tolerance: exact up to the division by 30 (abs 1e-12).
    """

    h_max = 20
    horizons = np.arange(1, h_max + 1)
    # (T0, T1, growth, CP censored, negative cross)
    spec = [
        (4, 9, 0.05, False, False),
        (3, 13, 0.05, False, False),
        (5, 8, 0.05, False, False),
        (4, 9, 0.05, True, False),
        (4, 9, 0.05, False, True),
        (4, 9, 0.0, False, False),
        (4, 9, -1.0, True, False),
    ]
    sq_cp, sq_plp, cross = (np.zeros((len(spec), h_max)) for _ in range(3))
    for i, (first, second, _, censored, negative) in enumerate(spec):
        energy = np.full(h_max, 0.01)
        energy[first - 1 :] = 0.05
        energy[second - 1 :] = 0.09
        sq_plp[i] = energy
        sq_cp[i] = 0.01 if censored else energy
        cross[i] = (
            -0.005 if negative else 0.0
        )  # |C| <= sqrt(E_C E_P): a possible moment
    zeros = np.zeros_like(sq_cp)
    moments = EnsembleMoments(
        horizons=horizons,
        mean_cp=zeros,
        mean_plp=zeros,
        sq_cp=sq_cp,
        sq_plp=sq_plp,
        cross=cross,
        analog_seed=np.ones(len(spec)),
        est_seed=np.ones(len(spec)),
        noise_sens=np.zeros(len(spec)),
    )
    cell = Cell(
        system="lorenz63",
        noise=0.0,
        library_size=0,
        label="stub",
        setup=None,
        splits={"test": SplitData(moments, None)},
        oracles={
            "test": SimpleNamespace(growth=np.array([s[2] for s in spec]))
        },
        horizons=horizons,
    )
    out = gain_horizon_bound(cell, CONFIG)
    assert set(out) == {
        "fraction_within_bound",
        "n_states",
        "n_total_states",
        "n_screened_out",
        "median_gain_lyapunov",
        "max_gain_lyapunov",
        "envelope",
        "p1_subset",
    }
    assert "pass" not in out and "threshold" not in out
    assert out["n_states"] == 3 and out["n_total_states"] == 7
    assert out["n_screened_out"] == {
        "growth_nonpositive": 2,
        "censored_single_forecaster": 2,
        "negative_covariance": 1,
    }
    assert out["fraction_within_bound"] == pytest.approx(2.0 / 3.0, abs=1e-12)
    assert out["median_gain_lyapunov"] == pytest.approx(5.0 / 30.0, abs=1e-12)
    assert out["max_gain_lyapunov"] == pytest.approx(10.0 / 30.0, abs=1e-12)


def test_gain_bound_p1_subset_needs_raw_cross_at_every_horizon() -> None:
    """The P1 subset drops a state whose raw cross moment dips below 0 once.

    Reference: hand-built moments, with the counts written out. Eight states
    have growth 0.05 (bound ``ln 2 / 0.1 = 6.93`` steps, 7.93 with the +1 step
    tolerance) and both forecasters cross the tolerance at step 4 (energy 0.05
    > 0.04 = theta^2) with cross moment 0, so ``V = E_C E_P / (E_C + E_P)``
    crosses at the step where the energies reach 0.09. States 0 to 2 gain 5
    steps (within), states 3 to 7 gain 10 (outside). Both
    forecasters have equal energies, so the envelope is each of them, and the
    envelope fraction is 3/8 exactly.

    State 8 gains 5 steps, but its raw cross moment is -0.001 at step 2 alone,
    before the crossing at step 4. The centered covariance at the crossing is
    0, so the v1 screen keeps the state and the P1 subset does not: 4/9 on the
    v1 screen and on the envelope states, 3/8 on the subset, one state counted
    as negative. State 9 has mean errors 0.1 and raw cross 0.005 at every
    step: its centered covariance is -0.005, so the v1 screen drops it. With a
    gain within the bound it enters the envelope states (5/10) and the subset
    (4/9). The fractions are ratios of small integers, compared exactly.
    """
    h_max = 20
    horizons = np.arange(1, h_max + 1)
    n_states = 10
    second = np.array([9, 9, 9, 14, 14, 14, 14, 14, 9, 7])
    energy = np.full((n_states, h_max), 0.01)
    energy[:, 3:] = 0.05
    for i, step in enumerate(second):
        energy[i, step - 1 :] = 0.09
    cross = np.zeros_like(energy)
    cross[8, 1] = -0.001
    cross[9] = 0.005
    mean = np.zeros_like(energy)
    mean[9] = 0.1

    def result(keep: slice) -> dict:
        """Return the gain bound of the states in ``keep``."""
        moments = EnsembleMoments(
            horizons=horizons,
            mean_cp=mean[keep],
            mean_plp=mean[keep],
            sq_cp=energy[keep],
            sq_plp=energy[keep],
            cross=cross[keep],
            analog_seed=np.ones(n_states)[keep],
            est_seed=np.ones(n_states)[keep],
            noise_sens=np.zeros(n_states)[keep],
        )
        cell = Cell(
            system="lorenz63",
            noise=0.0,
            library_size=0,
            label="stub",
            setup=None,
            splits={"test": SplitData(moments, None)},
            oracles={
                "test": SimpleNamespace(growth=np.full(n_states, 0.05)[keep])
            },
            horizons=horizons,
        )
        return gain_horizon_bound(cell, CONFIG)

    eight = result(slice(0, 8))
    screens = {"growth_nonpositive": 0, "censored_envelope": 0}
    assert eight["envelope"] == {
        "fraction_within_bound": 3 / 8,
        "n_states": 8,
        "n_screened_out": screens,
    }
    assert eight["p1_subset"] == {
        "fraction_within_bound": 3 / 8,
        "n_states": 8,
        "n_raw_cross_negative": 0,
    }
    nine = result(slice(0, 9))
    assert nine["n_states"] == 9 and nine["fraction_within_bound"] == 4 / 9
    assert nine["n_screened_out"]["negative_covariance"] == 0
    assert nine["p1_subset"] == {
        "fraction_within_bound": 3 / 8,
        "n_states": 8,
        "n_raw_cross_negative": 1,
    }
    ten = result(slice(0, 10))
    assert ten["n_states"] == 9
    assert ten["n_screened_out"]["negative_covariance"] == 1
    assert ten["envelope"] == {
        "fraction_within_bound": 5 / 10,
        "n_states": 10,
        "n_screened_out": screens,
    }
    assert ten["p1_subset"] == {
        "fraction_within_bound": 4 / 9,
        "n_states": 9,
        "n_raw_cross_negative": 1,
    }


def _gain_cell(
    sq_cp: np.ndarray, sq_plp: np.ndarray, cross: np.ndarray, mean: np.ndarray
) -> Cell:
    """Return a stub core cell with noise 0.1 and growth 0.05 for each state.

    The mean errors are ``mean`` for CP and ``-mean`` for PLP.
    """
    n_states, h_max = sq_cp.shape
    horizons = np.arange(1, h_max + 1)
    moments = EnsembleMoments(
        horizons=horizons,
        mean_cp=mean,
        mean_plp=-mean,
        sq_cp=sq_cp,
        sq_plp=sq_plp,
        cross=cross,
        analog_seed=np.ones(n_states),
        est_seed=np.ones(n_states),
        noise_sens=np.zeros(n_states),
    )
    return Cell(
        system="lorenz63",
        noise=0.1,
        library_size=0,
        label="stub",
        setup=None,
        splits={"test": SplitData(moments, None)},
        oracles={"test": SimpleNamespace(growth=np.full(n_states, 0.05))},
        horizons=horizons,
    )


def _p1d_prime_states() -> Cell:
    """Return five hand-built states for the P1(d') check.

    With theta = 0.2 and rho = 0.1, a forecaster loses accuracy at an energy
    above 0.03, and the envelope reaches the looser level above 0.06.
    """
    low, mid, high = 0.01, 0.04, 0.07
    sq = np.full((5, 8), low)
    sq[0, 4:] = high
    sq[1, 3:] = mid
    sq[1, 4:] = high
    sq[2, 3:] = mid
    sq[3, 3:] = mid
    sq[3, 5:] = high
    sq_cp, sq_plp = sq.copy(), sq.copy()
    sq_cp[0, 1] = mid
    sq_plp[0, 2:4] = mid
    cross, mean = np.zeros_like(sq), np.zeros_like(sq)
    cross[1], mean[1] = -0.005, 0.1
    return _gain_cell(sq_cp, sq_plp, cross, mean)


def test_p1d_prime_check_counts_screens_and_steps() -> None:
    """The check of P1(d') counts each screen, the gains and the bounds.

    Reference: the horizons below, read by hand from the arrays. The criteria
    are those of 2026-10-21-draft-gain-screen-decision.md, section 4.

    * State 0: CP exceeds at step 2 alone and PLP at steps 3 and 4, so the
      later first crossing is 3, but the envelope crosses at 5. The looser
      level is also at 5. The blend energy there is 0.035. Gain 0, bound 0.
    * State 1: the raw cross moment is -0.005 and the centered covariance is
      +0.005, so only the raw screen excludes it.
    * State 2: the envelope never reaches the looser level.
    * State 3: envelope 4, looser level 6, blend 6. Gain 2, bound 2.
    * State 4: the envelope is censored at both levels.

    The counts are integers and the medians are halves of integers, compared
    exactly.
    """
    cell = _p1d_prime_states()
    out = p1d_prime_check(cell, CONFIG)
    assert out == {
        "n_total_states": 5,
        "n_checked": 2,
        "n_violations": 0,
        "n_screened_out": {
            "censored_envelope": 1,
            "censored_at_twice_the_error": 2,
            "negative_raw_cross": 1,
        },
        "gain_steps": {"median": 1.0, "max": 2},
        "bound_steps": {"median": 1.0, "max": 2},
    }
    row = gain_horizon_bound(cell, CONFIG)
    assert row["envelope"]["n_states"] == 4
    assert row["p1_subset"]["n_states"] == 3
    assert row["p1_subset"]["n_raw_cross_negative"] == 1


def test_p1d_prime_check_reports_a_violation(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A blend that lasts too long, or stops too early, is a violation.

    Reference: the hand-built states above. A blend energy of 0 never crosses
    the tolerance, and an energy of 1 crosses at step 1. Each breaks one side
    of the bound on both checked states.
    """
    cell = _p1d_prime_states()
    for energy in (0.0, 1.0):
        monkeypatch.setattr(
            gain_bound, "hybrid_mse", lambda m, w: np.full((5, 8), energy)
        )
        assert p1d_prime_check(cell, CONFIG)["n_violations"] == 2


# Counters for cases that the code once handled without a report. Every
# count is an exact integer from a hand-built input. The values beside the
# counters are bitwise those of the earlier code. The older tests of this
# file check them, and the tests below check them again where a closure of
# the old expression is available.
def test_boot_returns_the_old_interval_and_the_dropped_count() -> None:
    """Make sure that ``_boot`` is ``block_bootstrap`` plus the NaN count.

    Reference: ``bootstrap.block_bootstrap`` (separately tested against a
    verbatim copy of the code before a refactor) at a fresh
    ``make_rng(CONFIG.seed, SYSTEM, "bootstrap", "B1")``. The statistic is NaN
    on calls 4, 11 and 25 of the 200 resamples (a fresh closure per function:
    the call order is the resamples, then the point). The count is 3 by
    construction. Tolerance: none (``==``).
    """

    x_values = np.random.default_rng(31).standard_normal(60)

    def nan_on(calls: set[int]):
        """Return a mean statistic that is NaN on the given call numbers."""
        counter = itertools.count()
        return lambda idx: (
            float("nan")
            if next(counter) in calls
            else float(np.mean(x_values[idx]))
        )

    got = _boot(
        CONFIG,
        nan_on({4, 11, 25}),
        60,
        make_rng(CONFIG.seed, SYSTEM, "bootstrap", "B1"),
        LEVEL,
    )
    assert got[3] == 3
    assert got[:3] == block_bootstrap(
        nan_on({4, 11, 25}),
        60,
        CONFIG.bootstrap_resamples,
        CONFIG.bootstrap_block,
        make_rng(CONFIG.seed, SYSTEM, "bootstrap", "B1"),
        LEVEL,
    )


def test_v7_reports_the_dropped_resamples_of_each_bootstrap(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Wiring check: ``V7.n_dropped_resamples`` maps the counts of the slope
    and each level.

    This is a wiring test, not numerical evidence. ``block_bootstrap_dropped``
    is replaced by a stub returning the counts 5, 6 and 7 in call order (slope,
    then rho = 0.01 and 0.02, the order of the code), and the result must carry
    them under the right keys. With a bad state (a non-finite delta) no
    bootstrap runs and the counts are 0. On ordinary data (medians of finite
    numbers cannot be NaN) the real counts are 0.
    """
    from lpcstudy.hypotheses import criteria
    from lpcstudy.validation import estimator_efficiency

    levels = np.array([0.01, 0.02])
    nu = np.linspace(1.0, 2.0, 60)
    deltas = np.outer(nu, levels) * np.exp(
        np.random.default_rng(32).normal(0, 0.05, (60, 2))
    )
    real = estimator_efficiency.v7_efficiency(levels, deltas, nu, CONFIG, SYSTEM)
    assert real["n_dropped_resamples"] == {
        "slope": 0,
        "efficiency": {"0.01": 0, "0.02": 0},
    }

    counts = iter([5, 6, 7])
    monkeypatch.setattr(
        criteria,
        "block_bootstrap_dropped",
        lambda *a, **k: (1.0, 0.9, 1.1, next(counts)),
    )
    stub = estimator_efficiency.v7_efficiency(levels, deltas, nu, CONFIG, SYSTEM)
    assert stub["n_dropped_resamples"] == {
        "slope": 5,
        "efficiency": {"0.01": 6, "0.02": 7},
    }

    bad = deltas.copy()
    bad[3, 0] = np.nan
    flagged = estimator_efficiency.v7_efficiency(levels, bad, nu, CONFIG, SYSTEM)
    assert flagged["n_nonfinite"] == 1 and flagged["pass"] is False
    assert flagged["n_dropped_resamples"] == {
        "slope": 0,
        "efficiency": {"0.01": 0, "0.02": 0},
    }


def _stats_with_fit(monkeypatch: pytest.MonkeyPatch, fit) -> np.ndarray:
    """``_median_fit_stats`` on a benign table with ``_fit_seed_law`` replaced
    by ``fit``.
    """
    from lpcstudy.hypotheses.h1 import library_scaling

    monkeypatch.setattr(library_scaling, "_fit_seed_law", fit)
    table = np.tile(SIZES**-0.5, (8, 1)) + 1e-4
    return library_scaling._median_fit_stats(table, np.full(8, 0.5), SIZES, np.arange(8))


def test_h1a_fit_at_a_bound_and_covariance_warnings_are_counted(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Make sure that a 2/d at a fit bound and the warnings are counted.

    A 2/d at a bound of ``curve_fit`` is flagged, and each ``OptimizeWarning``
    is counted.

    Reference: hand-built fits. ``_fit_seed_law`` is replaced by stubs that
    return a chosen 2/d and emit a chosen number of ``OptimizeWarning`` (the
    class that scipy's ``curve_fit`` uses), so the expected counts are known by
    construction. The bounds are [0.01, 10.0] (``H1A_EXPONENT_BOUNDS``) and "at
    a bound" means within 1e-6 (``H1A_BOUND_TOL``): 0.01, 0.010000099 (distance
    9.9e-8), 10.0 and 9.9999995 are flagged. 0.01001 (distance 1e-5), 9.99 and
    0.5 are not.

    Tolerance: it comes from the solver, which keeps iterates strictly inside
    the bounds: an exponent constrained at 0.01 returned 0.0100000000250 (a
    distance of 2.5e-11), four orders below 1e-6. A different warning class is
    issued again (not swallowed), and a fit that returns NaN is not at a bound.
    The first three entries (ratio, fitted 1/d, floor) are those of the fit,
    bitwise.
    """

    def make_fit(two_over_d: float, n_optimize: int, n_other: int = 0):
        """Return a fit stub with a set 2/d and warning counts."""
        def fit(sizes, medians):
            """Emit the set warnings, then return the set fit."""
            for _ in range(n_optimize):
                warnings.warn(
                    "Covariance of the parameters could not be estimated",
                    OptimizeWarning,
                )
            for _ in range(n_other):
                warnings.warn("something else", UserWarning)
            return two_over_d, 1e-6

        return fit

    for value, flagged in (
        (0.01, 1.0),
        (0.010000099, 1.0),
        (10.0, 1.0),
        (9.9999995, 1.0),
        (0.01001, 0.0),
        (9.99, 0.0),
        (0.5, 0.0),
    ):
        out = _stats_with_fit(monkeypatch, make_fit(value, 0))
        assert out[3] == flagged and out[4] == 0.0, value
        assert (
            out[1] == value / 2.0 and out[2] == 1e-6
        )  # fitted 1/d and floor of the fit

    with warnings.catch_warnings():
        warnings.simplefilter(
            "error"
        )  # an OptimizeWarning must not reach the caller
        assert _stats_with_fit(monkeypatch, make_fit(0.5, 3))[4] == 3.0
    with pytest.warns(UserWarning, match="something else") as seen:
        out = _stats_with_fit(monkeypatch, make_fit(0.5, 2, n_other=1))
    assert (
        out[4] == 2.0 and len(seen) == 1
    )  # the other warning is passed on, once
    assert math.isnan(
        _stats_with_fit(monkeypatch, lambda s, m: (np.nan, np.nan))[0]
    )
    nan_fit = _stats_with_fit(monkeypatch, lambda s, m: (np.nan, np.nan))
    assert nan_fit[3] == 0.0 and nan_fit[4] == 0.0

    def raises(sizes, medians):
        """Emit one OptimizeWarning, then raise ValueError."""
        warnings.warn("Covariance", OptimizeWarning)
        raise ValueError("non-finite residuals")

    raised = _stats_with_fit(monkeypatch, raises)
    assert math.isnan(raised[0]) and raised[3] == 0.0 and raised[4] == 1.0


def test_h1a_real_fit_at_the_lower_bound_is_flagged_and_matches_the_warning_record() -> (
    None
):
    """Make sure that a real fit below the lower bound 0.01 is flagged.

    The fit is the real ``curve_fit``, on data whose least-squares 2/d is
    below 0.01.

    Reference: the medians ``n^(-0.001) + 1e-8`` (a true exponent 2/d = 0.001,
    below the lower bound 0.01) on the three library sizes 1e3, 1e4, 1e5. The
    constrained fit ends at the bound (probe: 0.0100000000250), so the flag is
    1. The warning count is compared with an independent record of the warnings
    of the same ``_fit_seed_law`` call, made here with
    ``warnings.catch_warnings(record=True)``. Three data points for three
    parameters leave no degrees of freedom, so scipy warns that the covariance
    cannot be estimated: expected 1. A well-determined data set (exponent 0.5
    over 5 sizes) is not at a bound.
    """

    sizes = np.array([1e3, 1e4, 1e5])
    medians = sizes**-0.001 + 1e-8
    with warnings.catch_warnings(record=True) as record:
        warnings.simplefilter("always")
        two_over_d, _ = _fit_seed_law(sizes, medians)
    expected_warnings = sum(
        issubclass(w.category, OptimizeWarning) for w in record
    )
    assert two_over_d == pytest.approx(
        0.01, abs=1e-6
    )  # premise: the fit sits at the bound
    table = np.tile(medians, (6, 1))
    out = _median_fit_stats(table, np.full(6, 0.5), sizes, np.arange(6))
    assert (
        out[3] == 1.0
        and out[4] == float(expected_warnings)
        and expected_warnings >= 1
    )

    good = np.tile(SIZES**-0.5 + 1e-4, (6, 1))
    mild = _median_fit_stats(good, np.full(6, 0.5), SIZES, np.arange(6))
    assert mild[3] == 0.0


def test_h1a_library_scaling_reports_the_bound_and_warning_counts_per_noise(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Make sure that H1a reports the bound and warning counts per noise level.

    This is a wiring and regression guard, not value evidence. It checks that
    ``by_noise[rho]`` has point and resample counts, and that the old keys are
    still those of the earlier bootstrap.

    The counts are exact by construction: a fit stub always returns the lower
    bound (0.01) and emits one OptimizeWarning per call, so the point fit
    counts 1 and the ``B = 200`` resamples count 200 each. The comparison of
    ``ratio``, ``ratio_ci`` and ``n_failed_resamples`` with
    ``block_bootstrap_counted`` of the ratio helper compares the code with
    itself (the helper is ``_median_fit_stats(...)[0]``, and under the stub the
    ratio is constant). So it only guards the wiring of the joint bootstrap.
    The evidence that the H1a numbers did not change is the DEV-0 smoke
    comparison (0 leaves changed) and the older tests of this file, which
    compare with an independent hand ratio and the hand median fit. Without the
    stub, on ordinary data, the real result has the same keys with nonnegative
    integers.
    """

    from lpcstudy.hypotheses.h1 import library_scaling

    rng = np.random.default_rng(31001)
    sq = _seed_sq(rng, 80, floor_index=1)
    local_dim = _gamma_local_dim(rng, 80, D_TRUE)
    cells = _fake_cells({0.01: sq}, local_dim)
    config = _config(200)

    def pinned(sizes, medians):
        """Emit one OptimizeWarning and return the lower bound."""
        warnings.warn(
            "Covariance of the parameters could not be estimated",
            OptimizeWarning,
        )
        return 0.01, 1e-6

    monkeypatch.setattr(library_scaling, "_fit_seed_law", pinned)
    out = library_scaling.h1a_library_scaling(cells, config)["by_noise"]["0.01"]
    assert out["n_exponent_at_bound"] == {"point": 1, "resamples": 200}
    assert out["n_covariance_warnings"] == {"point": 1, "resamples": 200}
    sq_cells = np.column_stack(
        [np.sqrt(sq[:, j]) ** 2 for j in range(len(SIZES))]
    )
    joint = block_bootstrap_counted(
        lambda idx: _h1a_ratio(
            sq_cells, inverse_dimension(local_dim), SIZES, idx
        ),
        80,
        200,
        config.bootstrap_block,
        make_rng(config.seed, "lorenz63", "bootstrap", "H1a", "0.01"),
        0.95,
    )
    assert (
        out["ratio_ci"] == [joint.lower, joint.upper]
        and out["ratio"] == joint.estimate
    )
    assert out["n_failed_resamples"] == joint.n_failed

    monkeypatch.undo()
    real = library_scaling.h1a_library_scaling(cells, config)["by_noise"]["0.01"]
    for key in ("n_exponent_at_bound", "n_covariance_warnings"):
        assert set(real[key]) == {"point", "resamples"}
        assert all(type(v) is int and v >= 0 for v in real[key].values())
    assert real["n_exponent_at_bound"]["resamples"] <= 200


def test_h1b_counts_floored_states_among_the_regression_states_and_dropped_cp_resamples() -> (
    None
):
    """Make sure that H1b counts floored states and dropped CP resamples.

    ``n_floored`` counts regression states with ``E e^2 - floor < 1e-12``.

    Reference: hand-built squared errors. PLP (floor 0): states 0, 1 and 2 have
    E e^2 = 0.0, 5e-13 and exactly 1e-12. The first two are below the floor and
    count. The third equals it and does not (the floor ``max(., 1e-12)``
    changes nothing there). State 9 has a NaN gain, so it is excluded from both
    regressions and not counted, although its E e^2 is 0 (the count is over
    the states of the regression). CP (floor ``copied = rho^2/k``): states 5
    and 6 have E e^2 equal to ``copied``, a difference of exactly 0.0, and
    count. Expected: PLP = 2, CP = 2, exact.

    The slopes and intervals equal ``block_bootstrap`` of the earlier
    expressions on the same arrays (the floored y values are finite, so no
    resample fails and the counted PLP bootstrap is bitwise equal). The other
    states do not change. A constant CP regressor (all x = 0) makes every CP
    resample NaN: ``CP.n_dropped_resamples == B``.
    """

    config = _config(100)
    cell = _fake_h1b_cell(
        np.random.default_rng(31002), 100, 1.0, 1.0, log_noise=0.1
    )
    m = cell.splits["test"].moments
    copied = cell.noise**2 / cell.setup.n_analogs
    m.sq_plp[:3, 0] = [0.0, 5e-13, 1e-12]
    m.sq_cp[5:7, 0] = copied
    cell.oracles["test"].gains[9, :] = np.nan
    m.sq_plp[9, 0] = 0.0
    out = h1b_seed_amplifier(cell, config)
    assert out["PLP"]["n_floored"] == 2 and out["CP"]["n_floored"] == 2
    assert (
        out["CP"]["n_dropped_resamples"] == 0
        and "n_dropped_resamples" not in out["PLP"]
    )
    gain = cell.oracles["test"].gains[:, 29]
    for name, seed, sq, floor in (
        ("CP", m.analog_seed, m.sq_cp[:, 0], copied),
        ("PLP", m.est_seed, m.sq_plp[:, 0], 0.0),
    ):
        x_all = np.log(gain * seed / np.sqrt(cell.ctx.spec.dim))
        y_all = 0.5 * np.log(np.maximum(sq - floor, 1e-12))
        keep = np.isfinite(x_all) & np.isfinite(y_all)
        x, y = x_all[keep], y_all[keep]
        old = block_bootstrap(
            lambda idx: ols_slope(x[idx], y[idx]),
            len(x),
            config.bootstrap_resamples,
            config.bootstrap_block,
            make_rng(config.seed, SYSTEM, "bootstrap", "H1b"),
        )
        assert (out[name]["slope"], *out[name]["ci"]) == old and len(x) == 99

    flat = _fake_h1b_cell(np.random.default_rng(31003), 100, 1.0, 1.0)
    flat.splits["test"].moments.analog_seed = np.full(
        100, np.sqrt(3.0)
    )  # CP x = ln(1) = 0
    flat.oracles["test"].gains[:, :] = 1.0
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        flat_out = h1b_seed_amplifier(flat, config)
    assert flat_out["CP"]["n_dropped_resamples"] == config.bootstrap_resamples
    assert math.isnan(flat_out["CP"]["slope"]) and all(
        math.isnan(v) for v in flat_out["CP"]["ci"]
    )


def test_per_state_spearman_counted_reports_the_constant_states_and_h2b_carries_them() -> (
    None
):
    """Make sure that states with a constant weight get 0 and are counted.

    A constant state has the same weight at every noise level.

    Reference: the count is formed by hand as the number of rows with a single
    distinct value (an independent definition of "zero rank denominator"). Rows
    0, 1 and 4 are constant. Row 5 is tied only in part (not constant). The
    correlations of the other rows are ``scipy.stats.spearmanr``
    (independent), and the constant rows are 0 by the stated convention
    (``abs=1e-12``: a rank computation and one division). In
    ``h2b_knob_response`` the key ``noise.n_constant_states`` is 3 and
    ``noise.n_dropped_resamples`` is 0 (a mean of finite correlations cannot
    fail), and the mean of the per-state values is the hand mean.
    """

    levels = np.array([0.01, 0.02, 0.04])
    table = np.array(
        [
            [0.0, 0.0, 0.0],
            [0.5, 0.5, 0.5],
            [0.0, 0.25, 0.5],
            [0.25, 0.125, 0.0],
            [0.75, 0.75, 0.75],
            [0.0, 0.0, 0.5],
        ]
    )
    rho, n_constant = _per_state_spearman_counted(levels, table)
    hand_constant = sum(len(np.unique(row)) == 1 for row in table)
    assert n_constant == hand_constant == 3 and type(n_constant) is int
    reference = [
        (
            0.0
            if len(np.unique(row)) == 1
            else sps.spearmanr(levels, row).statistic
        )
        for row in table
    ]
    assert rho == pytest.approx(reference, abs=1e-12, rel=0)

    noise_cells = {
        float(r): _stub_cell(table[:, j]) for j, r in enumerate(levels)
    }
    out = h2b_knob_response(noise_cells, _library_cells(TABLE), CONFIG)["noise"]
    assert out["n_constant_states"] == 3 and out["n_dropped_resamples"] == 0
    assert (
        out["n_failed_resamples"] == 0
    )  # the failure count of the verdict guards, equal to the alias
    assert out["mean_state_spearman"] == pytest.approx(
        np.mean(reference), abs=1e-12, rel=0
    )


def test_h3a_counts_empty_regimes_and_degenerate_pairs() -> None:
    """Make sure that H3a counts empty regimes and degenerate pairs.

    An empty regime has no test state. A degenerate pair has zero log-rank
    variance.

    Reference: a hand-built situation, K = 4. Regime 0 has 30 states with
    events (geometric hazard 0.1, seed 41). Regimes 2 and 3 have 30 states
    each, all censored at 40. Regime 1 has no state. Kaplan-Meier medians [5,
    nan, 10, 20] give the order 0, 2, 3, 1 and the pairs (0, 2), (2, 3), (3,
    1). The first has events in one group (variance positive). The second has
    no event at all (variance exactly 0, a degenerate pair). The third has the
    empty regime (counted as empty, not as degenerate). So
    ``n_empty_regimes == 1`` (K minus the regimes that occur, an independent
    definition), ``n_degenerate_pairs == 1`` and ``n_km_not_reached == 1``. A
    well-populated example has both counts 0. The raw p-values and reasons are
    those of the earlier code (the zero-variance and empty pairs are None).
    """

    rng = np.random.default_rng(41)
    regime = np.repeat([0, 2, 3], 30)
    durations = np.concatenate([rng.geometric(0.1, 30), np.full(60, 40)])
    events = np.concatenate([np.ones(30, dtype=bool), np.zeros(60, dtype=bool)])
    out = h3a_logrank(
        regime,
        durations,
        events,
        np.array([5.0, np.nan, 10.0, 20.0]),
        np.ones(90),
        30,
        4,
    )
    assert out["pairs"] == [[0, 2], [2, 3], [3, 1]]
    assert out["n_empty_regimes"] == 4 - len(np.unique(regime)) == 1
    assert out["n_degenerate_pairs"] == 1 and out["n_km_not_reached"] == 1
    assert out["logrank_p_raw"][0] is not None and out["logrank_p_raw"][1:] == [
        None,
        None,
    ]
    assert (
        "zero log-rank variance" in out["reason"]
        and "empty regime" in out["reason"]
    )

    regime3, durations3, target3 = _regime_data((0.05, 0.45, 0.15), 60, 3)
    clean = h3a_logrank(
        regime3,
        durations3,
        np.ones(len(durations3), dtype=bool),
        np.array([14.0, 2.0, 5.0]),
        target3,
        30,
        3,
    )
    assert clean["n_empty_regimes"] == 0 and clean["n_degenerate_pairs"] == 0


def _old_boot(
    config: StudyConfig,
    stat,
    n_items: int,
    rng: np.random.Generator,
    level: float = 0.95,
):
    """Run the earlier body of ``criteria.bootstrap_statistic`` (the independent reference).

    It takes a generator in place of the earlier integer seed
    ``config.seed + salt``.
    """
    return block_bootstrap_dropped(
        stat,
        n_items,
        config.bootstrap_resamples,
        config.bootstrap_block,
        rng,
        level,
    )


def _inject_first_call(
    monkeypatch: pytest.MonkeyPatch, failing: set[int], value: float
) -> None:
    """Make the first ``bootstrap_values`` call fail on chosen resamples.

    The statistic of the FIRST call returns ``value`` on the calls numbered
    ``failing`` (0-based. Calls 0..B-1 are the resamples, and call B is the
    point estimate). Later calls (part ii) do not change. H2b(i) calls
    ``bootstrap_values`` (the body of ``block_bootstrap_counted``) to keep the
    resample values, so the injection point is that body, not the wrapper.
    """
    from lpcstudy.hypotheses.h2 import knob_response
    from lpcstudy.hypotheses.h2 import paired_changes
    from lpcstudy.hypotheses.h2 import separation
    from lpcstudy.statistics import bootstrap

    real = bootstrap.bootstrap_values
    seen = {"calls": 0}

    def wrapper(statistic, *args, **kwargs):
        """Make the first call fail on the chosen resamples."""
        seen["calls"] += 1
        if seen["calls"] > 1:
            return real(statistic, *args, **kwargs)
        count = {"n": 0}

        def faulty(idx):
            """Return ``value`` on a failing call, else the statistic."""
            k = count["n"]
            count["n"] += 1
            return value if k in failing else statistic(idx)

        return real(faulty, *args, **kwargs)

    monkeypatch.setattr(separation, "bootstrap_values", wrapper)
    monkeypatch.setattr(paired_changes, "bootstrap_values", wrapper)
    monkeypatch.setattr(knob_response, "bootstrap_values", wrapper)


def test_h2b_noise_interval_is_bitwise_the_old_boot_interval_when_nothing_fails() -> (
    None
):
    """Make sure that H2b(i) equals the old interval when nothing fails.

    The comparison is bitwise, with all resamples finite.

    Reference: a copy of the old ``_boot`` body (``block_bootstrap_dropped`` at
    ``make_rng(config.seed, system, "bootstrap", "H2b-noise")``,
    ``PRIMARY_LEVEL``), and a hand loop (``block_resample_indices`` then
    ``np.nanquantile``). Both use the per-state correlations of
    ``_per_state_spearman_counted``, which did not change (only the bootstrap
    path changed).

    Tolerance: none, exact. With no failed resample the percentile computation
    is the same ``np.quantile`` (``block_bootstrap_counted`` is documented as
    bitwise equal to ``block_bootstrap``). The failure count and its alias
    ``n_dropped_resamples`` are 0.
    """

    levels = np.array([0.01, 0.02, 0.04])
    weights = np.random.default_rng(90201).uniform(0.0, 1.0, (60, 3))
    weights[:, 1] += 0.15 * np.random.default_rng(90202).uniform(
        size=60
    )  # a clear but noisy rise
    corr, _ = _per_state_spearman_counted(levels, weights)
    stat = lambda idx: float(np.mean(corr[idx]))
    est, lo, hi, n_dropped = _old_boot(
        CONFIG,
        stat,
        len(corr),
        make_rng(CONFIG.seed, SYSTEM, "bootstrap", "H2b-noise"),
        PRIMARY_LEVEL,
    )
    assert (
        n_dropped == 0 and lo < est < hi
    )  # premise: a non-degenerate interval

    values = np.array(
        [
            stat(idx)
            for idx in block_resample_indices(
                len(corr),
                CONFIG.bootstrap_resamples,
                CONFIG.bootstrap_block,
                make_rng(CONFIG.seed, SYSTEM, "bootstrap", "H2b-noise"),
            )
        ]
    )
    alpha = (1.0 - PRIMARY_LEVEL) / 2.0
    assert (lo, hi) == (
        float(np.nanquantile(values, alpha)),
        float(np.nanquantile(values, 1.0 - alpha)),
    )  # reference is self-consistent

    cells = {float(r): _stub_cell(weights[:, j]) for j, r in enumerate(levels)}
    out = h2b_knob_response(cells, _library_cells(TABLE), CONFIG)["noise"]
    assert out["mean_state_spearman"] == est and out["ci"] == [lo, hi]
    assert out["n_failed_resamples"] == 0 and out["n_dropped_resamples"] == 0
    assert type(out["n_failed_resamples"]) is int


@pytest.mark.parametrize("bad", [float("nan"), float("inf"), float("-inf")])
def test_h2b_noise_failed_resample_goes_to_the_a3_tail_and_threshold_gives_inconclusive(
    monkeypatch: pytest.MonkeyPatch, bad: float
) -> None:
    """Make sure that a failed H2b(i) resample follows the failure rule.

    The failure is counted and widens the interval. At the tail threshold the
    verdict turns inconclusive (the verdict guards). See DEC-0012 (shared
    bootstrap and verdict helpers) in docs/agent/records/decisions.md.

    Reference: the threshold ``floor((B - 1) a) + 1`` with ``a = (1 -
    level)/2`` is formed in the test (B = 200, level ``1 - 0.05/3``: a =
    0.008333, threshold 2).

    * Part A: ``F = threshold - 1`` failures injected into random-looking data.
      The bounds equal ``np.quantile`` of the hand-built resample values with
      the failed ones set to -inf (lower) and +inf (upper), the definition of
      the unfavorable tail. No quantile index reaches the failure, so both stay
      finite and exact. ``n_failed_resamples == F``, and the alias
      ``n_dropped_resamples`` has the same value.
    * Part B: states that all rise (Spearman +1, every resample mean exactly 1,
      interval [1, 1]). With ``F = threshold - 1`` the verdict is still a pass.
      With ``F = threshold`` both bounds are infinite and the verdict is
      inconclusive with the reason of ``criterion_verdict`` (the old code
      dropped the failures and passed).

    Tolerance: exact comparisons. The injected values are in the resamples, not
    in a computation.
    """

    n_res = CONFIG.bootstrap_resamples
    alpha = (1.0 - PRIMARY_LEVEL) / 2.0
    threshold = int(np.floor((n_res - 1) * alpha)) + 1
    assert threshold == 2  # premise of the cases below

    # Part A: F = threshold - 1 = 1 failure, in a resample that is not the
    # point estimate.
    levels = np.array([0.01, 0.02, 0.04])
    weights = np.random.default_rng(90203).uniform(0.0, 1.0, (60, 3))
    corr, _ = _per_state_spearman_counted(levels, weights)
    values = np.array(
        [
            float(np.mean(corr[idx]))
            for idx in block_resample_indices(
                len(corr),
                n_res,
                CONFIG.bootstrap_block,
                make_rng(CONFIG.seed, SYSTEM, "bootstrap", "H2b-noise"),
            )
        ]
    )
    failing = {7}
    mask = np.zeros(n_res, dtype=bool)
    mask[list(failing)] = True
    expected_lo = float(np.quantile(np.where(mask, -np.inf, values), alpha))
    expected_hi = float(
        np.quantile(np.where(mask, np.inf, values), 1.0 - alpha)
    )
    assert np.isfinite(expected_lo) and np.isfinite(expected_hi)
    _inject_first_call(monkeypatch, failing, bad)
    cells = {float(r): _stub_cell(weights[:, j]) for j, r in enumerate(levels)}
    out = h2b_knob_response(cells, _library_cells(TABLE), CONFIG)["noise"]
    assert out["n_failed_resamples"] == len(failing) == threshold - 1
    assert out["n_dropped_resamples"] == out["n_failed_resamples"]
    assert out["ci"] == [expected_lo, expected_hi]
    assert out["mean_state_spearman"] == float(
        np.mean(corr)
    )  # the point call was not injected
    monkeypatch.undo()

    # Part B: all states rise, so every healthy resample mean is exactly 1.
    n = 60
    base = np.full(n, 0.5)
    rising = {0.01: _stub_cell(base), 0.02: _stub_cell(base + 0.125)}
    for count, verdict in (
        (threshold - 1, "pass"),
        (threshold, "inconclusive"),
    ):
        _inject_first_call(monkeypatch, set(range(count)), bad)
        result = h2b_knob_response(
            rising, _library_cells(np.tile(TABLE, (10, 1))), CONFIG
        )
        monkeypatch.undo()
        noise = result["noise"]
        assert (
            noise["n_failed_resamples"] == count
            and noise["n_dropped_resamples"] == count
        )
        assert noise["verdict"] == verdict
        if count < threshold:
            assert (
                noise["ci"] == [1.0, 1.0]
                and noise["reason"] is None
                and noise["pass"]
            )
            assert result["verdict"] == "pass"
        else:
            assert noise["ci"] == [-np.inf, np.inf]
            assert (
                noise["reason"] == "failed resamples >= threshold"
                and not noise["pass"]
            )
            assert (
                result["verdict"] == "inconclusive" and result["pass"] is False
            )
            assert result["reason"].startswith("noise: ")


# The Monte Carlo error of the interval endpoints at the five primary sites.


def test_ci_mc_se_is_persisted_at_the_five_primary_sites_and_only_there(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Make sure that ``ci_mc_se`` is correct and only at the primary sites.

    The key reports the Monte Carlo standard error of the interval endpoints.
    It equals ``endpoint_mc_error`` of the same resample values, exactly.

    Reference: the values are computed again in the test with
    ``bootstrap.bootstrap_values`` at the documented generators (H3c
    ``make_rng(seed, system, "h3c-ratio")``, H2b(i) ``make_rng(seed, system,
    "bootstrap", "H2b-noise")``, H2b(ii) ``make_rng(seed, system,
    "h2b-library-change", "0.01")``). ``endpoint_mc_error`` is tested in
    ``test_statistics``. H2a(i) and H2a(ii) are checked by a spy on the helper:
    ``percentile_interval`` of the array it gets for each part equals ``ci``,
    and the key equals the output of the helper on it. The sites that are not
    primary have no such key: this is asserted for the reported H2b change and
    for each H2e noise level (H2c is not exercised here). Tolerance: exact.
    """
    from lpcstudy.hypotheses.h2 import knob_response
    from lpcstudy.hypotheses.h2 import noise_matching
    from lpcstudy.hypotheses.h2 import paired_changes
    from lpcstudy.hypotheses.h2 import separation
    from lpcstudy.statistics import intervals
    from lpcstudy.hypotheses.h3 import regime_cost

    # H3c
    rng = np.random.default_rng(21)
    a4 = rng.uniform(1.0, 2.0, 60)
    a5 = a4 * (1.0 + 0.1 * rng.uniform(size=60))
    out = regime_cost.h3c_ratio(a5, a4, CONFIG, SYSTEM)
    _, values = bootstrap_values(
        lambda idx: float(a5[idx].mean() / a4[idx].mean()),
        60,
        200,
        5,
        make_rng(CONFIG.seed, SYSTEM, "h3c-ratio"),
    )
    assert out["ci_mc_se"] == list(endpoint_mc_error(values, LEVEL))
    assert all(isinstance(v, float) for v in out["ci_mc_se"])

    # H2b(i) and (ii)
    noise_cells = {
        0.01: _stub_cell(TABLE[:, 2]),
        0.02: _stub_cell(np.minimum(TABLE[:, 2] + 0.125, 1.0)),
    }
    res = knob_response.h2b_knob_response(
        noise_cells, _library_cells(TABLE, (0.01, 0.02)), CONFIG
    )
    diff = TABLE[:, 2] - TABLE[:, 0]
    _, values = bootstrap_values(
        lambda idx: float(np.mean(diff[idx])),
        6,
        200,
        5,
        make_rng(CONFIG.seed, SYSTEM, "h2b-library-change", "0.01"),
    )
    assert res["library_change"]["ci_mc_se"] == list(
        endpoint_mc_error(values, LEVEL)
    )
    rho_levels = np.array([0.01, 0.02])
    w_rho = np.column_stack(
        [paired_changes.split_weights(noise_cells[r], CONFIG) for r in rho_levels]
    )
    corr, _ = paired_changes.per_state_spearman_counted(rho_levels, w_rho)
    _, values = bootstrap_values(
        lambda idx: float(np.mean(corr[idx])),
        len(corr),
        200,
        5,
        make_rng(CONFIG.seed, SYSTEM, "bootstrap", "H2b-noise"),
    )
    assert res["noise"]["ci_mc_se"] == list(endpoint_mc_error(values, LEVEL))
    assert "ci_mc_se" not in res["library_change_reported"]["0.02"]
    n_h2e = 50
    low = np.arange(n_h2e) / 100.0
    h2e = noise_matching.h2e_noise_matching(_h2e_cells(low, low + 0.3), CONFIG)
    assert all("ci_mc_se" not in entry for entry in h2e["by_noise"].values())

    # H2a(i) and (ii): spy on the helper
    seen: list[tuple[np.ndarray, float]] = []
    real = intervals.endpoint_mc_error

    def spy(array: np.ndarray, level: float):  # noqa: ANN202
        """Record the array and level, then call the real function."""
        seen.append((np.array(array), level))
        return real(array, level)

    monkeypatch.setattr(separation, "endpoint_mc_error", spy)
    monkeypatch.setattr(paired_changes, "endpoint_mc_error", spy)
    monkeypatch.setattr(knob_response, "endpoint_mc_error", spy)
    gen = np.random.default_rng(12)
    weights = np.sort(gen.uniform(0.0, 1.0, (200, 3)), axis=1)
    small = gen.uniform(size=(200, 3)) < 0.8
    first = separation.h2a_initial_segments(
        weights,
        small,
        ["1", "2", "4"],
        n_resamples=200,
        block=5,
        seed=3,
        level=LEVEL,
    )
    assert (
        len(seen) == 1
    )  # the main statistic only (the complete-case interval is a sensitivity)
    assert (
        first["ci_mc_se"] == list(real(*seen[0]))
        and None not in first["ci_mc_se"]
    )
    assert list(percentile_interval(*seen[0])[:2]) == first["range_ci"]
    seen.clear()
    data = _synthetic("S0", 300, np.random.default_rng(3))
    part = separation.h2a_part_ii(
        data["w"],
        data["lam"],
        data["x"],
        n_resamples=200,
        block=5,
        seed=2,
        level=LEVEL,
    )
    assert len(seen) == len(part["part_ii"]) >= 2
    for (array, level), item in zip(seen, part["part_ii"].values()):
        assert item["ci_mc_se"] == list(real(array, level))
        assert list(percentile_interval(array, level)[:2]) == item["ci"]


def test_stored_levels_are_found_on_real_producer_output() -> None:
    """Make sure that ``interval_labels.stored_levels`` finds levels in real output.

    Reference: the producers are called on small synthetic inputs of this file
    (H1a, H1d, H2b, H2e, H3b, H3c). The expected number of levels is written
    out from the plan: one for H1a, H1d, H2b (``library_change``) and H3c, two
    for H3b (``weight_lambda`` and ``D``), and one per noise level for H2e
    (two). If a producer renamed a key on a path of ``STORED_LEVEL_PATHS``,
    ``stored_levels`` would return nothing, and the level cross-check of the
    label would stop without a report. Every key of ``STORED_LEVEL_PATHS``
    must be covered here. Each level equals the level of the role of the row.
    Tolerance: exact counts, levels within 1e-12.
    """
    from lpcstudy.hypotheses.h1.estimated_conditions import h1d_correlations
    from lpcstudy.hypotheses.h1.library_scaling import h1a_library_scaling
    from lpcstudy.hypotheses.h2.knob_response import h2b_knob_response
    from lpcstudy.hypotheses.h2.noise_matching import h2e_noise_matching
    from lpcstudy.hypotheses.h3.importances import h3b_importances
    from lpcstudy.hypotheses.h3.regime_cost import h3c_ratio
    from lpcstudy.report import interval_labels

    rng = np.random.default_rng(11005)
    config = _config()
    same = {0.01: _seed_sq(rng, 300, 1), 0.02: _seed_sq(rng, 300, 1)}
    x, profile, curvature = _h3b_data(31)
    n = 50
    idx = np.arange(n)
    low = idx / 100.0
    a4 = np.random.default_rng(21).uniform(1.0, 2.0, 60)
    noise_cells = {
        0.01: _stub_cell(TABLE[:, 2]),
        0.02: _stub_cell(np.minimum(TABLE[:, 2] + 0.125, 1.0)),
    }
    produced = {
        "H1a": h1a_library_scaling(
            _fake_cells(same, _gamma_local_dim(rng, 300, D_TRUE)), config
        ),
        "H1d": h1d_correlations(
            _pairs(np.random.default_rng(21011), 500, (0.7861,) * 4),
            "lorenz63",
            _config(50),
        ),
        "H2b": h2b_knob_response(noise_cells, _library_cells(TABLE), CONFIG),
        "H2e": h2e_noise_matching(_h2e_cells(low, low + 0.3), CONFIG),
        "H3b": h3b_importances(
            profile,
            0.5 * (x[:, 0] > 0.5),
            curvature,
            3.0 * x[:, 2] + 0.5 * x[:, 0],
            CONFIG,
            SYSTEM,
        ),
        "H3c": h3c_ratio(a4 * 1.01, a4, CONFIG, SYSTEM),
    }
    expected = {"H1a": 1, "H1d": 1, "H2b": 1, "H2e": 2, "H3b": 2, "H3c": 1}
    assert set(interval_labels.STORED_LEVEL_PATHS) == set(expected) == set(produced)
    for row in HYPOTHESIS_TABLE:
        if row.key in expected:
            levels = interval_labels.stored_levels(row, produced[row.key])
            assert len(levels) == expected[row.key], row.key
            assert all(
                abs(v - interval_labels.role_level(row)) < 1e-12 for v in levels
            ), row.key


# Paired parts draw the same resamples from fresh generators.
def test_h2c_parts_resample_with_identical_index_arrays() -> None:
    """Make sure that the three H2c differences use the same resamples.

    Each part uses a fresh generator.

    Reference: with the A2 scores equal to those of the best single (A0) and
    A4o equal to A4, the three differences ``A4 - A2``, ``A4 - A0`` and ``A4o -
    A2`` are the same array. So their intervals must be bitwise equal when each
    part draws from its own fresh generator with the same labels. A generator
    shared across the parts would advance and give different intervals. The
    test checks the premise that it can see the difference: the same statistic
    on a generator that has already drawn gives another interval. Tolerance:
    none (``==``).
    """

    rng = np.random.default_rng(14021)
    a2 = rng.uniform(1.0, 2.0, 60)
    a4 = a2 - rng.uniform(0.0, 0.5, 60)
    scores = _scores(A2=a2, A4=a4, A4o=a4, A0=a2, A1=a2 + 1.0)
    out = h2c_state_dependence(scores, _calibration(0.25, 4.0), CONFIG, SYSTEM)
    assert out["best_single"] == "A0"
    first, second, third = (
        out["A4_minus_A2"],
        out["A4_minus_A0"],
        out["A4o_minus_A2"],
    )
    assert (
        first["ci"] == second["ci"] == third["ci"]
        and first["mean"] == second["mean"]
    )
    assert first["n_failed_resamples"] == second["n_failed_resamples"] == 0
    diff = a4 - a2
    stat = lambda idx: float(np.mean(diff[idx]))
    used = make_rng(CONFIG.seed, SYSTEM, "bootstrap", "H2c")
    block_bootstrap(stat, 60, 200, 5, used, 0.95)  # the generator has advanced
    advanced = block_bootstrap(stat, 60, 200, 5, used, 0.95)
    assert [advanced[1], advanced[2]] != first[
        "ci"
    ]  # premise: sharing would be visible


def test_qn_profiles_share_one_resample_set_from_a_fresh_generator_each(
    monkeypatch,
) -> None:
    """Make sure that both Q-N profiles bootstrap from the same generator state.

    The profiles are the oracle and the deployable profile.

    Reference: ``qn_profile_block`` is replaced by a recorder (its numerical
    content is tested elsewhere). The ``boot_seed`` it gets for each profile
    must be a generator in the initial state of ``make_rng(seed, system,
    "bootstrap", "Q-N")``: the same state for both profiles, equal to a fresh
    one (a shared generator would have advanced). The data stubs only supply
    shapes. Tolerance: none (bit-generator state equality).
    """
    from lpcstudy.hypotheses import noise_redundancy

    n = 8
    states: list[dict] = []

    def record(*args, boot_seed, **kwargs):
        """Record the generator state of ``boot_seed``."""
        states.append(boot_seed.bit_generator.state)
        return {}

    monkeypatch.setattr(noise_redundancy, "qn_profile_block", record)
    monkeypatch.setattr(
        noise_redundancy, "oracle_profile", lambda cell, split, config: np.zeros((n, 4))
    )
    monkeypatch.setattr(
        noise_redundancy,
        "deployable_profile",
        lambda ev, proxies, noise, lt: np.zeros((n, 1, 4)),
    )
    monkeypatch.setattr(
        noise_redundancy,
        "oracle_weight",
        lambda m: np.full((n, CONFIG.reference_horizon), 0.5),
    )
    monkeypatch.setattr(
        noise_redundancy, "state_horizon_target", lambda m, noise, thr: np.ones(n)
    )
    split = SimpleNamespace(moments=None, evals=None)
    cell = SimpleNamespace(
        system=SYSTEM,
        noise=0.01,
        splits={s: split for s in ("construction", "calibration", "test")},
    )
    noise_redundancy.qn_noise_redundancy(cell, SimpleNamespace(proxies=None), CONFIG)
    fresh = make_rng(
        CONFIG.seed, SYSTEM, "bootstrap", "Q-N"
    ).bit_generator.state
    assert states == [fresh, fresh]


def test_qn_noise_redundancy_records_the_dump_keys_without_a_key_that_is_also_a_prefix(
    monkeypatch,
) -> None:
    """Make sure that ``qn_noise_redundancy`` records the dump keys.

    With a dump, it records ``x_test``, ``w_star`` and ``log_t`` per kind.

    Reference: the schema of ``lpcstudy/dump/`` (written by hand in the
    test). Per kind (``oracle``, ``deployable``) the keys are ``x_test``,
    ``w_star``, ``log_t`` and, per target (``logit_w_interior``,
    ``w_zero_indicator``, ``log_horizon``), ``pred3``, ``pred4``, ``y`` and
    ``domain``. ``qn_profile_block`` is a stub that fills ``capture`` with
    those target keys, so only the wiring of ``qn_noise_redundancy`` is under
    test. The key set is exact, and no key is also the ``/`` prefix of another
    (a tree built from the keys must not collide). The input is named
    ``log_t``, not ``log_horizon``, because ``log_horizon`` is also the folder
    of the keys of the target. A return to the old name fails here. Tolerance:
    exact.
    """
    from lpcstudy.hypotheses import noise_redundancy

    n = 8
    targets = ("logit_w_interior", "w_zero_indicator", "log_horizon")

    def stub(*args, capture=None, **kwargs):
        """Fill ``capture`` with zero arrays for each target key."""
        capture.update(
            {
                f"{t}/{k}": np.zeros(n)
                for t in targets
                for k in ("pred3", "pred4", "y", "domain")
            }
        )
        return {}

    monkeypatch.setattr(noise_redundancy, "qn_profile_block", stub)
    monkeypatch.setattr(
        noise_redundancy, "oracle_profile", lambda cell, split, config: np.zeros((n, 4))
    )
    monkeypatch.setattr(
        noise_redundancy,
        "deployable_profile",
        lambda ev, proxies, noise, lt: np.zeros((n, 1, 4)),
    )
    monkeypatch.setattr(
        noise_redundancy,
        "oracle_weight",
        lambda m: np.full((n, CONFIG.reference_horizon), 0.5),
    )
    monkeypatch.setattr(
        noise_redundancy, "state_horizon_target", lambda m, noise, thr: np.ones(n)
    )
    split = SimpleNamespace(moments=None, evals=None)
    cell = SimpleNamespace(
        system=SYSTEM,
        noise=0.01,
        splits={s: split for s in ("construction", "calibration", "test")},
    )
    dump = StateDump()
    noise_redundancy.qn_noise_redundancy(
        cell, SimpleNamespace(proxies=None), CONFIG, dump=dump
    )
    keys = set(dump._qn[SYSTEM])
    expected = {
        f"{kind}/{name}"
        for kind in ("oracle", "deployable")
        for name in (
            "x_test",
            "w_star",
            "log_t",
            *(
                f"{t}/{k}"
                for t in targets
                for k in ("pred3", "pred4", "y", "domain")
            ),
        )
    }
    assert keys == expected
    assert not any(
        other.startswith(key + "/") for key in keys for other in keys
    )


def test_qn_profile_block_capture_holds_the_predictions_and_changes_nothing() -> (
    None
):
    """Make sure that ``capture`` gets the Q-N predictions and changes nothing.

    ``capture`` is the hook of the state dump. It gets the predictions of both
    models, the targets and the domains.

    Reference: independent fits in the test with the literal parameters of the
    regressor test (as in the Q-N test above, not ``qn_regressor``) on the same
    data. ``pred3`` and ``pred4`` equal them exactly (the same deterministic
    fit of the same library on the same arrays: no tolerance is claimed beyond
    equality).

    * (i) The returned block is the same with and without ``capture`` (JSON
      text).
    * (ii) The target ``y`` is the logit of ``w*`` inside the interior and the
      placeholder 0.0 outside it, the indicator, and the log horizon.
      ``domain`` is the interior mask for the logit and all True for the
      others.
    * (iii) ``noise_redundancy.delta_r2`` of the captured arrays on the domain
      rows gives the ``delta_r2`` leaf bitwise (it is the same call on the same
      arrays).
    """

    d = _qn_synthetic(500, 200, 31)
    args = (
        d["x_train"],
        d["x_test"],
        d["w_train"],
        d["w_test"],
        d["log_t_train"],
        d["log_t_test"],
    )
    kwargs = dict(seed=5, n_resamples=100, block=5, boot_seed=11)
    plain = qn_profile_block(*args, **kwargs)
    capture: dict = {}
    out = qn_profile_block(*args, capture=capture, **kwargs)
    assert json.dumps(out, sort_keys=True) == json.dumps(plain, sort_keys=True)

    def fit_predict(cols, rows, y):
        """Fit the reference regressor on ``cols`` and predict ``x_test``."""
        return _reference_fit_predict(d, cols, rows, y, d["x_test"])

    int_tr = (d["w_train"] > 0) & (d["w_train"] < 1)
    int_te = (d["w_test"] > 0) & (d["w_test"] < 1)
    inner = lambda w, rows: np.where(rows, w, 0.5)
    logit = lambda w, rows: np.log(inner(w, rows) / (1 - inner(w, rows)))
    everyone = np.ones(500, bool)
    cases = {
        "logit_w_interior": (
            int_tr,
            logit(d["w_train"], int_tr),
            int_te,
            logit(d["w_test"], int_te),
        ),
        "w_zero_indicator": (
            everyone,
            (d["w_train"] == 0).astype(float),
            np.ones(200, bool),
            (d["w_test"] == 0).astype(float),
        ),
        "log_horizon": (
            everyone,
            d["log_t_train"],
            np.ones(200, bool),
            d["log_t_test"],
        ),
    }
    assert set(capture) == {
        f"{t}/{k}" for t in cases for k in ("pred3", "pred4", "y", "domain")
    }
    assert int_te.sum() < 200  # the placeholder is exercised
    for name, (rows_tr, y_tr, rows_te, y_te) in cases.items():
        assert np.array_equal(
            capture[f"{name}/pred3"], fit_predict([0, 1, 2], rows_tr, y_tr)
        )
        assert np.array_equal(
            capture[f"{name}/pred4"], fit_predict([0, 1, 2, 3], rows_tr, y_tr)
        )
        assert np.array_equal(capture[f"{name}/y"], y_te)
        assert np.array_equal(capture[f"{name}/domain"], rows_te)
        rows = np.flatnonzero(rows_te)
        assert (
            delta_r2(
                capture[f"{name}/y"],
                capture[f"{name}/pred3"],
                capture[f"{name}/pred4"],
                rows,
            )
            == out[name]["delta_r2"]
        )
    assert (capture["logit_w_interior/y"][~int_te] == 0.0).all()
