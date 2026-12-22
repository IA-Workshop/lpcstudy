"""Compute the statistics that decide each pre-registered hypothesis.

The study design is docs/study/proposal_and_methods_v3.md (v3). The study
compares an analog forecaster (*CP*, context parroting) with a physics-based
forecaster (*PLP*, latent-state propagation) on three chaotic systems. CP
copies the future of the nearest past delay vector. PLP estimates the hidden
state, then integrates the known equations. The study asks if four local
predictability conditions decide how to blend the two forecasters.

This module turns the finished forecast errors into numbers. It covers each
hypothesis (H1a to H1d, H2a to H2e, H3a to H3c), the gain bound, the
estimator check V7 and the secondary question Q-N. For each one, it computes
a point estimate, a block-bootstrap confidence interval and a verdict. A
*moving-block bootstrap* resamples blocks of consecutive states with
replacement, so their serial dependence stays. A *state* is a start point
of a forecast on the trajectory. The *seed* of a forecaster is its initial
error: ``eps_s`` for CP and ``delta`` for PLP. ``e_C`` and ``e_P`` are the
CP and PLP forecast errors against the noise-free truth. The *best weight*
``w*`` on CP minimizes the mean squared error of ``w e_C + (1 - w) e_P``
over the noise draws (Theorem P1 in docs/study/proposal_and_methods_v3.md).
The identifiers are those of v3, as :mod:`lpcstudy.identifiers` lists them.
The allocators are those of v3, section 5: A2 (one global weight for each
horizon), A3 (a learned allocator that predicts the two errors), A4 (the
deployable closed form), A4o (A4 with the exact seeds), A5 (the regime
lookup) and A* (the oracle best weight of each state).

Callers: :mod:`lpcstudy.experiments` builds the cells and the scores with
:mod:`lpcstudy.pipeline`, :mod:`lpcstudy.oracle` and
:mod:`lpcstudy.allocation`. Then it calls the functions here one time for
each system. :mod:`lpcstudy.clip_sensitivity` runs some of them again on
changed inputs. The resampling and the verdict rules come from
:mod:`lpcstudy.statistics`. The study verdict is "supported" only if all
three systems pass.

Conventions of the code:

* Each function returns a plain ``dict`` that can be written as JSON. It
  holds the point estimate, its interval and the pre-registered threshold.
* A criterion with a pass or fail rule also returns a ``verdict``. A
  *verdict* is "pass", "fail" or "inconclusive", from an interval and a
  target band. An inconclusive verdict has a ``reason``. The helpers of
  :mod:`lpcstudy.statistics` make the verdicts. See DEC-0008 A1 (boundary
  convention) and DEC-0008 A3 (verdict guards) in
  docs/agent/records/decisions.md. The key ``pass`` is
  ``verdict == "pass"`` (v3, section 7). The gain bound has no pass or fail
  bar (v3, section 2), so it has no verdict.
* The primary endpoints H2a, H2b and H3c use Bonferroni-adjusted intervals
  at level ``1 - 0.05/3``: the 5 % error rate is split over three
  endpoints. All other intervals have the level 95 %.
* A result that cannot be computed is inconclusive and gives the reason. A
  result whose interval touches a band edge is also inconclusive. The
  *failure rule*: a resample *fails* if its value is not finite. Each
  failure goes to the unfavorable tail: ``-inf`` for the lower bound,
  ``+inf`` for the upper bound. The failures are counted in
  ``n_failed_resamples`` and widen the interval. They are never dropped.
  H3a has no equivalence margin, so its verdict is only "pass" or
  "inconclusive".
* The bands and bounds below are pre-registered. The branches that apply
  them are conservative: closed or open band edges, the 50-state minimum
  and the order of the guards. Change them only with the approval of the
  owner.
"""

from __future__ import annotations

import warnings

import numpy as np
from scipy.optimize import OptimizeWarning, curve_fit
from scipy.stats import rankdata
from sklearn.ensemble import HistGradientBoostingRegressor
from sklearn.tree import DecisionTreeRegressor

from .allocation import (
    NOISE_SENS_FLOOR,
    deployable_profile,
    regime_regret,
    state_horizon_target,
)
from .config import StudyConfig
from .data import make_rng, sklearn_seed
from .dump import StateDump
from .identifiers import check_keys
from .oracle import (
    characteristic_horizon,
    curvature,
    hybrid_mse,
    inverse_dimension,
    oracle_weight,
)
from .pipeline import Cell, FittedRules, RuleScores, SplitData
from .statistics import (
    MIN_STATES,
    block_bootstrap_counted,
    block_bootstrap_dropped,
    bootstrap_values,
    combine_verdicts,
    criterion_verdict,
    endpoint_mc_error,
    holm_adjust,
    kaplan_meier,
    logrank_parts,
    logrank_test,
    ols_slope,
    partial_correlation,
    percentile_interval,
    spearman,
)

# Confidence level of the primary endpoints H2a, H2b and H3c
# (dimensionless). The 5 % error rate is split over three endpoints
# (Bonferroni).
PRIMARY_LEVEL = 1.0 - 0.05 / 3.0
# Confidence level of every other interval (dimensionless).
H1_LEVEL = 0.95
# Names of the four columns of the deployable LPC profile, in column order:
# recurrence, observability, instability and noise sensitivity.
PROFILE_NAMES = (
    "log_eps_tilde",
    "log_nu_tilde",
    "lambda_tilde",
    "log_noise_sens",
)
H2B_LIBRARY_SIZES = (1_000, 10_000)
"""Library sizes of H2b (ii), in points: paired change in w*, 10^3 to 10^4."""
H2E_NOISES = (0.01, 0.02)
"""Noise levels of H2e, as fractions of sigma_x. Both levels must pass."""
H2E_LIBRARY_SIZES = (1_000, 100_000)
"""Library sizes of H2e, in points.

H2e uses the change of the error correlation from 10^3 to 10^5.
"""
H3B_LEAVES = 8
"""Fixed number of leaves of each H3b tree.

See DEC-0008 A3 (verdict guards) in docs/agent/records/decisions.md.
"""
H3A_ALPHA = 0.01
"""Bound on each Holm-adjusted log-rank p of H3a (v3, section 2).

Each adjusted p must be less than this value (dimensionless).
"""
H3C_BOUND = 1.05
"""Bound on the upper end of the H3c MSE ratio (closed, dimensionless)."""

# The pre-registered bands. Each band is (lower, upper) for the interval of
# a statistic. If an edge is closed, an interval that touches it is inside.
# The closed or open edges are part of the rule.
#
# H1a band on the ratio (1/d_fit) / (1/d_LB), closed (dimensionless).
H1A_BAND = (0.75, 1.25)
# H1b band on the slope, closed (dimensionless).
H1B_BAND = (0.8, 1.2)
# H1d band [0.7, inf) on each Spearman correlation, closed (dimensionless).
H1D_BAND = (0.7, float("inf"))
# H1c band on the PLP horizon ratio, closed (dimensionless).
H1C_BAND = (0.8, 1.25)
# H2c band: the upper bound must be less than 0. The edge 0 is open
# (squared error units).
H2C_BAND = (float("-inf"), 0.0)
# Which edges of H2C_BAND are closed, (lower, upper).
H2C_CLOSED = (True, False)
# H2d band: the upper bound must be at most 0.10. The edge is closed
# (dimensionless).
H2D_BAND = (float("-inf"), 0.10)
H1C_MIN_INTERVAL = 10
"""Fewest finite H1c ratios for which the code computes an interval.

For 10 to 49 states, the result gives the interval, but the verdict reads
``n_states < 50``. Fewer than 10 states give no number.
"""
H1A_EXPONENT_BOUNDS = (0.01, 10.0)
"""Bounds of the fitted ``2/d`` in :func:`_fit_seed_law` (dimensionless).

The solver is ``curve_fit``. A fit at a bound is a constrained estimate.
The result counts these fits in ``n_exponent_at_bound``.
"""
H1A_BOUND_TOL = 1e-6
"""Distance from a bound at which a ``2/d`` counts as at the bound.

The trust-region solver keeps its iterates strictly inside the bounds. An
exponent constrained at 0.01 returned 0.0100000000250, a distance of
2.5e-11. Thus 1e-6 separates a constrained fit from a free fit by four
orders of magnitude (dimensionless).
"""


def _boot(
    config: StudyConfig,
    stat,
    n_items: int,
    rng: np.random.Generator,
    level: float = 0.95,
) -> tuple[float, float, float, int]:
    """Return a block-bootstrap estimate, interval and dropped count.

    The estimate and the bounds are those of ``statistics.block_bootstrap``.
    The last number counts the resamples with a NaN statistic, which
    ``np.nanquantile`` drops. The two callers, V7 and the CP part of H1b,
    give this count as ``n_dropped_resamples``. The call consumes the
    generator. Thus each call needs its own generator
    ``make_rng(config.seed, system, "bootstrap", ...)``.

    Parameters
    ----------
    config : StudyConfig
        Study configuration: number of resamples and block length.
    stat : callable
        Statistic of an index array of resampled states.
    n_items : int
        Number of states.
    rng : np.random.Generator
        Generator of the resample indices.
    level : float
        Confidence level (dimensionless).

    Returns
    -------
    tuple of (float, float, float, int)
        Estimate, lower bound, upper bound and number of dropped resamples.
    """
    return block_bootstrap_dropped(
        stat,
        n_items,
        config.bootstrap_resamples,
        config.bootstrap_block,
        rng,
        level,
    )


# Research question 1 (RQ1, "mechanism", v3, section 2): do the four
# conditions predict the error of each forecaster with the forms of the
# theory?
def v7_efficiency(
    levels: np.ndarray,
    deltas: np.ndarray,
    nu: np.ndarray,
    config: StudyConfig,
    system: str,
) -> dict:
    """Check that the estimator reaches the Cramer-Rao scaling (check V7).

    The Cramer-Rao bound is the smallest error of an unbiased estimator of
    the state. Here, the estimation error ``delta`` must grow in proportion
    to the noise level ``rho``, with the factor ``nu`` of each state. V7 is
    a check of the validation gate (v3, section 6, E0), and it is decided as
    check V2 is. It has two parts, each on medians over the sweep states:

    * The median over states of the least-squares slope of ``ln delta_i``
      on ``ln rho`` is in [0.9, 1.1] (v3, section 6).
    * At each ``rho``, the median over states of ``delta_i / (rho nu_i)``
      is in [0.9, 1.1], with the oracle ``nu_i`` of each state (Methods v2,
      section M10).

    The intervals are only reported. They do not enter the two flags. A
    state with a non-finite or non-positive ``delta`` at a level, or a
    non-finite or non-positive ``nu_i``, is counted in ``n_nonfinite`` and
    kept. Its statistics are NaN, so the median is NaN and ``pass`` is
    False.

    Parameters
    ----------
    levels : np.ndarray
        Noise levels ``rho``, shape ``(L,)`` for ``L`` levels, as fractions
        of sigma_x. At least two distinct positive values.
    deltas : np.ndarray
        Root-mean-square whitened estimation error ``delta_i(rho)``, shape
        ``(n, L)`` for ``n`` states (dimensionless: the states are
        whitened).
    nu : np.ndarray
        Oracle ``nu_i`` of each state, shape ``(n,)``. It is noise-free, and
        the states are the same at each level (dimensionless).
    config : StudyConfig
        Study configuration: the bootstrap settings.
    system : str
        System name. The bootstrap generators are ``make_rng(config.seed,
        system, "bootstrap", "V7", "slope")`` and ``(..., "V7",
        f"efficiency-{rho:g}")``.

    Returns
    -------
    dict
        ``median_slope``, its reported interval ``ci``, ``threshold`` and
        ``slope_pass``. For each level: ``efficiency_median_by_noise``, its
        reported interval ``efficiency_ci_by_noise`` and
        ``efficiency_pass_by_noise``. Also ``n_states``, ``n_nonfinite``
        and ``n_dropped_resamples``: the NaN resamples that the intervals
        ``slope`` and ``efficiency[rho]`` dropped. ``pass`` is True if the
        slope and each level pass. The bands are closed.

    Raises
    ------
    ValueError
        If the shapes disagree or the levels are not at least two distinct
        positive values.
    """
    levels = np.asarray(levels, dtype=float)
    deltas = np.asarray(deltas, dtype=float)
    nu = np.asarray(nu, dtype=float)
    if (
        levels.ndim != 1
        or deltas.ndim != 2
        or deltas.shape[1] != len(levels)
        or nu.shape != (deltas.shape[0],)
    ):
        raise ValueError(
            f"V7 needs levels (L,), deltas (n, L), nu (n,); got "
            f"{levels.shape}, {deltas.shape}, {nu.shape}"
        )
    if len(np.unique(levels)) < 2 or not np.all(levels > 0):
        raise ValueError(
            f"V7 needs at least two distinct positive levels; got {levels}"
        )
    low, high = 0.9, 1.1
    bad = ~np.all(np.isfinite(deltas) & (deltas > 0), axis=1) | ~(
        np.isfinite(nu) & (nu > 0)
    )
    n_bad = int(bad.sum())
    safe_deltas = np.where(
        bad[:, None], np.nan, deltas
    )  # counted in n_nonfinite, fails pass
    safe_nu = np.where(bad, np.nan, nu)
    log_delta = np.log(safe_deltas)
    centered = np.log(levels) - np.log(levels).mean()
    slopes = (
        (log_delta - log_delta.mean(axis=1, keepdims=True))
        @ centered
        / np.sum(centered**2)
    )
    efficiency = safe_deltas / (levels[None, :] * safe_nu[:, None])
    nan_ci = (
        float("nan"),
        float("nan"),
    )  # no bootstrap on NaN statistics (all-NaN quantile)
    dropped_slope = (
        0  # no bootstrap runs when a state is bad, so nothing is dropped
    )
    if n_bad:
        est, lo, hi = float(np.median(slopes)), *nan_ci
    else:
        est, lo, hi, dropped_slope = _boot(
            config,
            lambda idx: float(np.median(slopes[idx])),
            len(slopes),
            make_rng(config.seed, system, "bootstrap", "V7", "slope"),
        )
    out_eff, out_ci, out_pass, out_dropped = {}, {}, {}, {}
    for i, rho in enumerate(levels):
        key = f"{rho:g}"
        out_eff[key] = float(np.median(efficiency[:, i]))
        out_dropped[key] = 0
        if n_bad:
            out_ci[key] = list(nan_ci)
        else:
            _, boot_lo, boot_hi, dropped = _boot(
                config,
                lambda idx: float(np.median(efficiency[idx, i])),
                len(efficiency),
                make_rng(
                    config.seed,
                    system,
                    "bootstrap",
                    "V7",
                    f"efficiency-{rho:g}",
                ),
            )
            out_ci[key], out_dropped[key] = [boot_lo, boot_hi], int(dropped)
        out_pass[key] = bool(low <= out_eff[key] <= high)
    slope_pass = bool(low <= est <= high)
    return {
        "median_slope": est,
        "ci": [lo, hi],
        "threshold": [low, high],
        "slope_pass": slope_pass,
        "efficiency_median_by_noise": out_eff,
        "efficiency_ci_by_noise": out_ci,
        "efficiency_pass_by_noise": out_pass,
        "n_states": int(len(nu)),
        "n_nonfinite": n_bad,
        "n_dropped_resamples": {
            "slope": int(dropped_slope),
            "efficiency": out_dropped,
        },
        "pass": bool(slope_pass and all(out_pass.values()) and n_bad == 0),
    }


def v7_noise_scaling(
    noise_cells: dict[float, Cell], config: StudyConfig
) -> dict:
    """Run check V7 on the cells of the noise sweep.

    Parameters
    ----------
    noise_cells : dict[float, Cell]
        Cells of the noise sweep, keyed by noise level (fraction of sigma_x).
        The cells hold the same test-sweep states at each level.
    config : StudyConfig
        Study configuration.

    Returns
    -------
    dict
        The result of :func:`v7_efficiency`, with the levels in ascending
        order.
    """
    levels = sorted(noise_cells)
    deltas = np.column_stack(
        [noise_cells[r].splits["test"].moments.est_seed for r in levels]
    )
    nu = noise_cells[levels[0]].oracles["test"].nu
    return v7_efficiency(
        np.array(levels), deltas, nu, config, noise_cells[levels[0]].system
    )


def _floor_power_law(
    log_n: np.ndarray, log_c2: float, exponent: float, log_f2: float
) -> np.ndarray:
    """Return the model ``ln(c^2 n^(-b) + f^2)`` of the CP seed error.

    The power term is the error from the finite library. The floor ``f^2`` is
    an error that more data cannot remove.

    Parameters
    ----------
    log_n : np.ndarray
        ``ln n``, with ``n`` the library size (points).
    log_c2, exponent, log_f2 : float
        ``ln c^2``, the exponent ``b = 2/d`` and ``ln f^2``. Here ``d`` is the
        local dimension (dimensionless).

    Returns
    -------
    np.ndarray
        The model value of ``ln eps^2`` (log of squared error units).
    """
    return np.log(
        np.exp(log_c2) * np.exp(log_n) ** (-exponent) + np.exp(log_f2)
    )


def _fit_seed_law(
    sizes: np.ndarray, mean_sq: np.ndarray
) -> tuple[float, float]:
    """Fit ``eps^2 = c^2 n_lib^(-2/d) + f^2`` and return ``(2/d, f^2)``.

    Here ``eps`` is the CP seed error and ``n_lib`` is the library size. The
    solver keeps ``2/d`` in ``H1A_EXPONENT_BOUNDS``. This is a silent clip,
    so a result at a bound is a constrained estimate. The caller
    :func:`_median_fit_stats` counts it in ``n_exponent_at_bound``.

    ``curve_fit`` warns (``OptimizeWarning``) if it cannot estimate the
    parameter covariance. The fit has three parameters, so the warning occurs
    for three library sizes or fewer, as in the smoke preset. The covariance
    is not used. The caller counts the warnings in ``n_covariance_warnings``.

    Parameters
    ----------
    sizes : np.ndarray
        Library sizes ``n_lib`` (points).
    mean_sq : np.ndarray
        Squared seed error at each size (squared error units).

    Returns
    -------
    tuple of (float, float)
        ``2/d`` (dimensionless) and ``f^2`` (squared error units). If the fit
        does not converge, both are NaN.
    """
    log_n = np.log(sizes)
    guess = (
        np.log(mean_sq[0]) + 2 * 0.5 * log_n[0],
        1.0,
        np.log(mean_sq[-1] * 0.5),
    )
    try:
        params, _ = curve_fit(
            _floor_power_law,
            log_n,
            np.log(mean_sq),
            p0=guess,
            bounds=(
                [-50, H1A_EXPONENT_BOUNDS[0], -60],
                [50, H1A_EXPONENT_BOUNDS[1], 10],
            ),
            maxfev=20_000,
        )
    except RuntimeError:
        return float("nan"), float("nan")
    return float(params[1]), float(np.exp(params[2]))


def _median_fit_stats(
    seed_sq: np.ndarray,
    inverse_dim: np.ndarray,
    sizes: np.ndarray,
    rows: np.ndarray,
) -> np.ndarray:
    """Return the seed-law fit on the medians of ``rows``, as five numbers.

    The fit is :func:`_fit_seed_law` on the column medians of
    ``seed_sq[rows]``. The reference is the mean of ``inverse_dim[rows]``.
    The ratio is the fitted ``1/d`` over the reference. The first three
    entries are NaN in each of these cases, so the resample fails and the
    caller counts it:

    * a median is not positive and finite,
    * the fit raises ``ValueError`` (``curve_fit`` does for non-finite
      residuals, and ``_fit_seed_law`` catches only ``RuntimeError``),
    * the fit returns NaN.

    A reference that is not positive gives a NaN ratio. The last two entries
    are counts and are never NaN. They do not change the first three:

    * 1.0 if the fitted ``2/d`` is in ``H1A_BOUND_TOL`` of a bound, else 0.
    * The number of ``OptimizeWarning`` of the fit. These warnings are not
      issued again. Each other warning is issued again unchanged.

    Parameters
    ----------
    seed_sq : np.ndarray
        Squared CP seed errors, shape ``(n, S)`` for ``n`` states and ``S``
        library sizes (squared error units).
    inverse_dim : np.ndarray
        Estimate of ``1/d`` of each state, shape ``(n,)`` (dimensionless).
    sizes : np.ndarray
        Library sizes, shape ``(S,)`` (points).
    rows : np.ndarray
        Indices of the states of this resample.

    Returns
    -------
    np.ndarray
        Ratio, fitted ``1/d``, ``f^2``, the at-bound flag and the warning
        count, shape ``(5,)``.
    """
    medians = np.median(seed_sq[rows], axis=0)
    two_over_d, floor_sq = float("nan"), float("nan")
    n_warnings = 0
    if np.all(np.isfinite(medians) & (medians > 0)):
        try:
            with warnings.catch_warnings(record=True) as caught:
                warnings.simplefilter("always")
                two_over_d, floor_sq = _fit_seed_law(sizes, medians)
        except ValueError:
            pass
        for note in caught:
            if issubclass(note.category, OptimizeWarning):
                n_warnings += 1
            else:
                warnings.warn_explicit(
                    note.message,
                    note.category,
                    note.filename,
                    note.lineno,
                    source=note.source,
                )
    fitted = two_over_d / 2.0
    reference = float(inverse_dim[rows].mean())
    ratio = (
        fitted / reference
        if np.isfinite(fitted) and reference > 0
        else float("nan")
    )
    at_bound = np.isfinite(two_over_d) and (
        min(abs(two_over_d - bound) for bound in H1A_EXPONENT_BOUNDS)
        <= H1A_BOUND_TOL
    )
    return np.array(
        [ratio, fitted, floor_sq, float(at_bound), float(n_warnings)]
    )


def h1a_library_scaling(
    library_cells: dict[tuple[float, int], Cell],
    config: StudyConfig,
    capture: dict | None = None,
) -> dict:
    """Test H1a: the CP seed shrinks with the library size.

    H1a is "The analog seed shrinks with library size as nearest-neighbor
    theory predicts" (v3, section 2).

    CP looks up similar past states in a library of ``n_lib`` points. Theory
    gives a CP error that falls as ``n_lib^(-1/d)``, with ``d`` the local
    dimension of the attractor. H1a fits ``eps_s^2 ~ b^2 n_lib^(-2/d) + f^2``.
    It compares the fitted ``1/d`` with the Levina-Bickel estimate of ``1/d``,
    a standard estimator of the local dimension. See DEC-0008 A4 (definitions)
    in docs/agent/records/decisions.md.

    At each noise level, the fit uses the median over states of the squared CP
    seed error at each library size. The median is robust to heavy tails. The
    reference ``1/d_LB`` is the mean over states of ``S / (k - 1)``
    (:func:`lpcstudy.oracle.inverse_dimension`). This mean is exactly
    unbiased for ``1/d``. The median of ``S / (k - 1)`` has a bias of -1.7 %,
    and the old reference ``1 / median(local_dim)`` has a bias of +3.7 %.

    The statistic is the ratio ``(1/d_fit) / (1/d_LB)``. Its 95 % interval is
    joint: one resampled set of states gives the numerator and the
    denominator. At each noise level, the ratio passes if and only if the
    interval is in the closed band [0.75, 1.25]. It fails if and only if the
    interval misses the band, and else it is inconclusive. H1a passes if and
    only if each noise level passes (v3, section 7). The floor ``f`` is only
    reported. The old condition "floor increasing in rho" is removed.

    These states are excluded from both parts and counted in
    ``n_excluded_nonfinite``: a state with a non-finite seed error at a
    library size and noise level, or with a non-finite reference. If fewer
    than ``statistics.MIN_STATES`` (50) states stay, the verdict is
    inconclusive ("n_states < 50"). A non-finite point estimate is
    inconclusive ("not computable"). The failure rule applies to the
    resamples, and each noise level counts its failures in
    ``n_failed_resamples``.

    Parameters
    ----------
    library_cells : dict[tuple[float, int], Cell]
        Cells keyed by ``(rho, n_lib)``, all on the same test-sweep states.
    config : StudyConfig
        Study configuration.
    capture : dict, optional
        The opt-in state dump. If given, the function puts in it references
        to arrays that it computes and uses. The caller copies them, as
        ``StateDump.record_extra`` does, and this function never writes to
        them. The keys are ``noise_levels`` and ``n_lib`` (the sorted levels
        and sizes), ``local_dim`` and ``inverse_dim`` (for each test-sweep
        state, before the finite filter), and ``rho=<g>/seed_sq``. This last
        array has the shape ``(n, S)`` for ``S`` library sizes. It holds the
        squared CP seed errors before the filter. No extra value is computed
        for the dump, and no value flows back.

    Returns
    -------
    dict
        ``inverse_dim_reference``, ``reference_estimator``, ``n_states``,
        ``n_excluded_nonfinite``, ``band``, ``level``, ``verdict``,
        ``reason``, ``pass`` and ``by_noise[rho]``. Each ``by_noise`` entry
        holds ``fitted_inverse_dim``, ``ci_inverse_dim`` (marginal, reported
        only), ``ratio``, ``ratio_ci``, ``n_failed_resamples``, ``verdict``,
        ``reason``, ``floor_rms`` and ``median_seed_by_n_lib`` (square root of
        the median). It also holds two counts, each ``{point, resamples}``:
        ``n_exponent_at_bound`` (fits with ``2/d`` at a bound of
        ``curve_fit``) and ``n_covariance_warnings`` (``OptimizeWarning``).

    Raises
    ------
    ValueError
        If the cells do not share the same ``local_dim`` (the same states),
        or a seed error has a different number of states.
    """
    noises = sorted({k[0] for k in library_cells})
    sizes = np.array(sorted({k[1] for k in library_cells}), dtype=float)
    first = library_cells[(noises[0], int(sizes[0]))]
    local_dim = first.oracles["test"].local_dim
    for key, cell in library_cells.items():
        if not np.array_equal(
            cell.oracles["test"].local_dim, local_dim, equal_nan=True
        ):
            raise ValueError(
                f"cell {key} has a different local_dim: the library cells "
                f"must share the test-sweep states"
            )
    inverse_all = inverse_dimension(local_dim)
    seed_sq = {
        rho: np.column_stack(
            [
                library_cells[(rho, int(n))].splits["test"].moments.analog_seed
                ** 2
                for n in sizes
            ]
        )
        for rho in noises
    }
    if capture is not None:
        capture.update(
            {
                "noise_levels": np.array(noises),
                "n_lib": sizes,
                "local_dim": local_dim,
                "inverse_dim": inverse_all,
                **{f"rho={rho:g}/seed_sq": sq for rho, sq in seed_sq.items()},
            }
        )
    finite = np.isfinite(inverse_all)
    for rho, sq in seed_sq.items():
        if sq.shape[0] != len(local_dim):
            raise ValueError(
                f"rho={rho:g}: {sq.shape[0]} seed errors for {len(local_dim)} "
                f"local dimensions"
            )
        finite &= np.all(np.isfinite(sq), axis=1)
    keep = np.flatnonzero(
        finite
    )  # time order kept; one state set for every rho
    n_states = len(keep)
    inverse = inverse_all[keep]
    nan_pair = [float("nan"), float("nan")]
    out: dict = {
        "inverse_dim_reference": (
            float(inverse.mean()) if n_states else float("nan")
        ),
        "reference_estimator": (
            "mean over states of S/(k-1), S = sum_j ln(T_k/T_j), k = 20 "
            "(Levina-Bickel with the k-1 normalization; exactly unbiased for "
            "1/d under the Poisson law)"
        ),
        "n_states": int(n_states),
        "n_excluded_nonfinite": int(len(local_dim) - n_states),
        "band": list(H1A_BAND),
        "level": H1_LEVEL,
        "by_noise": {},
    }
    system = first.system
    for rho in noises:
        sq = seed_sq[rho][keep]
        if n_states:
            point, values = bootstrap_values(
                lambda idx: _median_fit_stats(sq, inverse, sizes, idx),
                n_states,
                config.bootstrap_resamples,
                config.bootstrap_block,
                make_rng(config.seed, system, "bootstrap", "H1a", f"{rho:g}"),
            )
            ratio_lo, ratio_hi, n_failed = percentile_interval(
                values[:, 0], H1_LEVEL
            )
            inv_lo, inv_hi, _ = percentile_interval(values[:, 1], H1_LEVEL)
            medians = np.median(sq, axis=0)
        else:
            point = np.array([np.nan, np.nan, np.nan, 0.0, 0.0])
            values = np.zeros((0, 5))
            ratio_lo = ratio_hi = inv_lo = inv_hi = float("nan")
            n_failed, medians = 0, np.full(len(sizes), np.nan)
        verdict, reason = criterion_verdict(
            float(point[0]), ratio_lo, ratio_hi, H1A_BAND, n_states=n_states
        )
        out["by_noise"][f"{rho:g}"] = {
            "fitted_inverse_dim": float(point[1]),
            "ci_inverse_dim": [inv_lo, inv_hi],
            "ratio": float(point[0]),
            "ratio_ci": [ratio_lo, ratio_hi],
            "n_failed_resamples": int(n_failed),
            "n_exponent_at_bound": {
                "point": int(point[3]),
                "resamples": int(values[:, 3].sum()),
            },
            "n_covariance_warnings": {
                "point": int(point[4]),
                "resamples": int(values[:, 4].sum()),
            },
            "verdict": verdict,
            "reason": reason,
            "floor_rms": float(np.sqrt(point[2])),
            "median_seed_by_n_lib": {
                str(int(n)): float(np.sqrt(v)) for n, v in zip(sizes, medians)
            },
        }
    parts = out["by_noise"]
    out["verdict"] = combine_verdicts(v["verdict"] for v in parts.values())
    out["reason"] = (
        "; ".join(
            f"rho={k}: {v['reason']}"
            for k, v in parts.items()
            if v["verdict"] == "inconclusive"
        )
        if out["verdict"] == "inconclusive"
        else None
    )
    out["pass"] = bool(out["verdict"] == "pass")
    return out


def h1b_seed_amplifier(cell: Cell, config: StudyConfig) -> dict:
    """Test H1b, "PLP error = seed x amplifier" (v3, section 2).

    At the reference horizon ``H_ref``, the regression of ``log rms(e_H)`` on
    ``log(g_H seed / sqrt(m))`` must have the slope 1. Here ``g_H`` is the
    error gain, ``seed`` the initial error and ``m`` the dimension.

    Only the PLP regression decides. Its 95 % interval passes in the closed
    band [0.8, 1.2], fails if it misses the band, and else is inconclusive.
    See DEC-0008 A1 (boundary convention) in docs/agent/records/decisions.md.
    The CP slope and interval have no verdict. They are a diagnostic, because
    the copied observation noise contaminates the CP regression. A state with
    a non-finite pair (``x``, ``y``) is excluded from that regression and
    counted in ``n_excluded_nonfinite``. The PLP verdict applies the minimum
    of 50 states after the exclusion. A CP exclusion never removes states
    from the PLP regression.

    The squared error enters as ``max(E e^2 - floor, 1e-12)``. The floor of
    CP is the copied noise variance, and the floor of PLP is 0. If the bound
    1e-12 applies, ``y`` is fixed at ``0.5 ln 1e-12 = -13.8``, an outlier
    with high leverage. The state stays and is counted in ``n_floored``. For
    PLP this count is a sentinel that must read 0.

    The two regressions each use a new generator ``make_rng(config.seed,
    system, "bootstrap", "H1b")``, so their resamples are paired. If the
    numbers of kept states differ, the index arrays differ. The failure rule
    applies to the PLP slope, with the count ``PLP.n_failed_resamples``. The
    CP interval drops non-finite resamples (``block_bootstrap_dropped``). It
    is only reported, and ``CP.n_dropped_resamples`` counts the drops.

    Parameters
    ----------
    cell : Cell
        Core cell.
    config : StudyConfig
        Study configuration.

    Returns
    -------
    dict
        ``CP`` (``slope``, ``ci``, ``n_excluded_nonfinite``, ``n_floored``,
        ``n_dropped_resamples``) and ``PLP`` (``slope``, ``ci``,
        ``n_excluded_nonfinite``, ``n_floored``, ``n_failed_resamples``).
        Also ``threshold`` [0.8, 1.2], ``n_states`` and
        ``n_excluded_nonfinite`` of the PLP regression, ``verdict``,
        ``reason`` and ``pass``.
    """
    m = cell.splits["test"].moments
    o = cell.oracles["test"]
    col = m.at(config.reference_horizon)
    gain = o.gains[:, config.reference_horizon - 1]
    dim = cell.ctx.spec.dim
    copied = cell.noise**2 / cell.setup.n_analogs
    res: dict = {}
    for name, seed_err, sq, floor in (
        ("CP", m.analog_seed, m.sq_cp[:, col], copied),
        ("PLP", m.est_seed, m.sq_plp[:, col], 0.0),
    ):
        x_all = np.log(gain * seed_err / np.sqrt(dim))
        y_all = 0.5 * np.log(np.maximum(sq - floor, 1e-12))
        keep = np.isfinite(x_all) & np.isfinite(
            y_all
        )  # excluded and counted
        x, y = x_all[keep], y_all[keep]
        n_excluded = int(len(x_all) - len(x))
        n_floored = int(
            ((sq - floor) < 1e-12)[keep].sum()
        )  # the floor binds: y = -13.8
        stat = lambda idx: ols_slope(x[idx], y[idx])
        n_dropped = 0
        if len(x) == 0:
            est = lo = hi = float("nan")
            n_failed = 0
        elif name == "CP":
            est, lo, hi, n_dropped = _boot(
                config,
                stat,
                len(x),
                make_rng(config.seed, cell.system, "bootstrap", "H1b"),
            )
            n_failed = 0
        else:
            interval = block_bootstrap_counted(
                stat,
                len(x),
                config.bootstrap_resamples,
                config.bootstrap_block,
                make_rng(config.seed, cell.system, "bootstrap", "H1b"),
                H1_LEVEL,
            )
            est, lo, hi, n_failed = (
                interval.estimate,
                interval.lower,
                interval.upper,
                interval.n_failed,
            )
        res[name] = {
            "slope": est,
            "ci": [lo, hi],
            "n_excluded_nonfinite": n_excluded,
            "n_floored": n_floored,
        }
        if name == "CP":
            res[name]["n_dropped_resamples"] = int(n_dropped)
        else:
            res[name]["n_failed_resamples"] = int(n_failed)
            n_states = int(len(x))
    verdict, reason = criterion_verdict(
        res["PLP"]["slope"], *res["PLP"]["ci"], H1B_BAND, n_states=n_states
    )
    res.update(
        {
            "threshold": list(H1B_BAND),
            "n_states": n_states,
            "n_excluded_nonfinite": res["PLP"]["n_excluded_nonfinite"],
            "verdict": verdict,
            "reason": reason,
            "pass": bool(verdict == "pass"),
        }
    )
    return res


def h1c_ratio_block(
    ratios: np.ndarray,
    config: StudyConfig,
    system: str,
    *,
    with_verdict: bool = True,
) -> dict:
    """Return the median of the H1c ratios and its 95 % bootstrap interval.

    Non-finite ratios are excluded and counted in ``n_excluded_nonfinite``.
    ``n_states`` is the number of finite ratios. For at least
    ``H1C_MIN_INTERVAL`` (10) of them, ``block_bootstrap_counted`` gives the
    interval with a new ``make_rng(config.seed, system, "bootstrap", "H1c")``.
    PLP and CP use the same labels. The failure rule applies, with the count
    ``n_failed_resamples``. For fewer ratios, ``median_ratio`` and ``ci`` are
    None, so a number that was not computed does not appear.
    ``criterion_verdict`` applies the 50-state minimum (inconclusive,
    ``n_states < 50``). This minimum can only make a verdict inconclusive.
    The band is [0.8, 1.25], closed (v3, section 2).

    Parameters
    ----------
    ratios : np.ndarray
        ``Lambda_bar x slope`` of each eligible state (dimensionless).
    config : StudyConfig
        Study configuration: resamples, block length and seed.
    system : str
        System name, a label of the bootstrap generator.
    with_verdict : bool, optional
        If True, add ``verdict``, ``reason`` and ``pass``. False for CP, which
        has no verdict, because v3 section 2 names PLP for H1c.

    Returns
    -------
    dict
        ``median_ratio``, ``ci``, ``n_states``, ``n_excluded_nonfinite`` and
        ``n_failed_resamples``. With a verdict, also ``verdict``, ``reason``
        and ``pass``.
    """
    values = np.asarray(ratios, dtype=float)
    finite = np.isfinite(values)
    kept = values[finite]
    out: dict = {
        "median_ratio": None,
        "ci": None,
        "n_states": int(kept.size),
        "n_excluded_nonfinite": int((~finite).sum()),
        "n_failed_resamples": 0,
    }
    estimate = lower = upper = float("nan")
    if kept.size >= H1C_MIN_INTERVAL:
        interval = block_bootstrap_counted(
            lambda idx: float(np.median(kept[idx])),
            int(kept.size),
            config.bootstrap_resamples,
            config.bootstrap_block,
            make_rng(config.seed, system, "bootstrap", "H1c"),
            H1_LEVEL,
        )
        estimate, lower, upper = (
            interval.estimate,
            interval.lower,
            interval.upper,
        )
        out.update(
            median_ratio=estimate,
            ci=[lower, upper],
            n_failed_resamples=int(interval.n_failed),
        )
    if with_verdict:
        verdict, reason = criterion_verdict(
            estimate, lower, upper, H1C_BAND, n_states=int(kept.size)
        )
        out.update(_decision(verdict, reason))
    return out


def h1c_horizon_law(
    cell: Cell, config: StudyConfig, capture: dict | None = None
) -> dict:
    """Test H1c: the horizon grows with the log tolerance at rate 1/Lambda.

    H1c is "Horizon law: horizon grows with log tolerance at rate 1/Lambda"
    (v3, section 2).

    The *horizon* ``T`` of a forecast is the number of steps until its error
    first exceeds the tolerance ``theta``. For each state, ``T`` must change
    linearly with ``ln theta``, with the slope ``1 / Lambda_bar``. Here
    ``Lambda_bar`` is the local growth rate of errors of the state (per step).
    Thus the ratio ``Lambda_bar x slope`` of each state must be 1.

    Only the PLP median decides (v3, section 2, "(PLP)"). Its 95 % interval
    passes in the closed band [0.8, 1.25], fails if it misses the band, and
    else is inconclusive. The 50-state minimum applies. The CP median and
    interval have no verdict. A state is eligible if it has at least three
    events at the admissible thresholds, horizons above one step, positive
    growth and horizons that are not all equal. ``n_ineligible_states``
    counts the other states, and ``n_excluded_nonfinite`` counts the
    non-finite ratios. :func:`h1c_ratio_block` gives the bootstrap of both
    medians, with the generator labels ``(seed, system, "bootstrap", "H1c")``.

    Parameters
    ----------
    cell : Cell
        Core cell.
    config : StudyConfig
        Study configuration.
    capture : dict, optional
        The opt-in state dump. If given, the function puts in it references
        to arrays that it makes. The caller copies them, as
        ``StateDump.record_extra`` does. The keys are ``thresholds`` and, for
        ``PLP`` and ``CP``, ``<name>/ratio`` and ``<name>/eligible`` (bool).
        The ratio array has the ratio of each state, NaN for a state that is
        not eligible. The ratios of the eligible states, in order, are the
        input of :func:`h1c_ratio_block`. No extra value is computed for the
        dump, and no value flows back.

    Returns
    -------
    dict
        ``thresholds``, ``threshold`` [0.8, 1.25], and ``PLP`` and ``CP``:
        the result of :func:`h1c_ratio_block` plus ``n_ineligible_states``.
        Only ``PLP`` has ``verdict``, ``reason`` and ``pass``. The top level
        repeats the PLP ``verdict``, ``reason``, ``pass``,
        ``n_failed_resamples`` and ``n_states``, as each criterion result
        does.
    """
    m = cell.splits["test"].moments
    growth = cell.oracles["test"].growth
    thetas = np.array(config.admissible_thresholds(cell.noise))
    res: dict = {"thresholds": thetas.tolist()}
    if capture is not None:
        capture["thresholds"] = thetas
    for name, mse in (("PLP", m.sq_plp), ("CP", m.sq_cp)):
        passages = [
            characteristic_horizon(mse, m.horizons, cell.noise, t)
            for t in thetas
        ]
        horizons = np.column_stack([horizon for horizon, _ in passages])
        events = np.column_stack([event for _, event in passages])
        ratios, eligible = [], np.zeros(len(horizons), dtype=bool)
        for i in range(len(horizons)):
            ok = events[i] & (horizons[i] > 1)
            if ok.sum() >= 3 and growth[i] > 0 and np.ptp(horizons[i][ok]) > 0:
                ratios.append(
                    growth[i]
                    * ols_slope(
                        np.log(thetas[ok]), horizons[i][ok].astype(float)
                    )
                )
                eligible[i] = True
        if capture is not None:
            per_state = np.full(len(horizons), np.nan)
            per_state[eligible] = ratios
            capture.update(
                {f"{name}/ratio": per_state, f"{name}/eligible": eligible}
            )
        res[name] = h1c_ratio_block(
            np.asarray(ratios), config, cell.system, with_verdict=name == "PLP"
        )
        res[name]["n_ineligible_states"] = int(len(horizons) - len(ratios))
    res["threshold"] = list(H1C_BAND)
    res.update(
        {
            key: res["PLP"][key]
            for key in (
                "verdict",
                "reason",
                "pass",
                "n_failed_resamples",
                "n_states",
            )
        }
    )
    return res


# H1d pairs with a verdict: the two seeds and the growth rate.
H1D_TESTED = ("analog_seed", "estimation_seed", "growth")
# H1d pairs that are only reported: noise sensitivity N-hat against N.
H1D_REPORTED = ("nhat",)


def h1d_correlations(
    pairs: dict[str, tuple[np.ndarray, np.ndarray]],
    system: str,
    config: StudyConfig,
) -> dict:
    """Return the Spearman correlation of each proxy with its oracle (H1d).

    A *proxy* is a quantity that the deployed rule computes from the data.
    Its *oracle* is the true value, which only the study knows. The Spearman
    correlation is the correlation of the ranks, so it measures how well the
    proxy orders the states. Each pair has a 95 % percentile interval from the
    moving-block bootstrap, with the resamples and block length of ``config``
    (2000 and 5 in the study). The generator is ``make_rng(config.seed,
    system, "bootstrap", "H1d", name)``.

    The lower bound of each tested pair (``analog_seed``,
    ``estimation_seed``, ``growth``) must be in ``[0.7, inf)``, closed (v3,
    section 2). The verdict is ``combine_verdicts`` of the three. The pair
    ``nhat`` (N-hat against N) has an interval and no verdict (v3, sections 2
    and 8). Each pair loses only its own non-finite states, which are counted.
    Thus missing values of a reported pair never remove states of a tested
    pair. A pair with fewer than ``statistics.MIN_STATES`` (50) states, or with
    a correlation that cannot be computed, is inconclusive. The failure rule
    applies to the resamples.

    Parameters
    ----------
    pairs : dict[str, tuple[np.ndarray, np.ndarray]]
        ``(proxy, oracle)`` for each name. The names are exactly
        ``analog_seed``, ``estimation_seed``, ``growth`` and ``nhat``. The
        arrays are 1-D, of equal length, in time order.
    system : str
        System name, a label of the generator.
    config : StudyConfig
        Study configuration: bootstrap settings and master seed.

    Returns
    -------
    dict
        ``rows``: for each name, ``spearman``, ``interval``,
        ``n_failed_resamples``, ``n_states`` and ``n_excluded_nonfinite``, and
        for a tested pair also ``verdict`` and ``reason``. Also ``threshold``
        0.7, ``level``, ``n_states`` (the smallest of the tested pairs),
        ``n_excluded_nonfinite`` (the largest of the tested pairs),
        ``verdict``, ``reason`` and ``pass``.

    Raises
    ------
    ValueError
        If the names are not the four above, or a pair is not two 1-D arrays
        of equal length.
    """
    if set(pairs) != {*H1D_TESTED, *H1D_REPORTED}:
        raise ValueError(
            f"pairs must be exactly {[*H1D_TESTED, *H1D_REPORTED]}; "
            f"got {sorted(pairs)}"
        )
    rows: dict = {}
    for name in (*H1D_TESTED, *H1D_REPORTED):
        proxy, oracle = (np.asarray(v, dtype=float) for v in pairs[name])
        if proxy.ndim != 1 or proxy.shape != oracle.shape:
            raise ValueError(
                f"{name}: need two 1-D arrays of equal length; got "
                f"{proxy.shape} and {oracle.shape}"
            )
        keep = np.isfinite(proxy) & np.isfinite(oracle)
        a_values, b_values = proxy[keep], oracle[keep]
        n_states = len(a_values)
        if n_states >= 2:
            interval = block_bootstrap_counted(
                lambda idx: spearman(a_values[idx], b_values[idx]),
                n_states,
                config.bootstrap_resamples,
                config.bootstrap_block,
                make_rng(config.seed, system, "bootstrap", "H1d", name),
                H1_LEVEL,
            )
            est, lo, hi, n_failed = (
                interval.estimate,
                interval.lower,
                interval.upper,
                interval.n_failed,
            )
        else:
            est = lo = hi = float("nan")
            n_failed = 0
        rows[name] = {
            "spearman": est,
            "interval": [lo, hi],
            "n_failed_resamples": int(n_failed),
            "n_states": int(n_states),
            "n_excluded_nonfinite": int(len(proxy) - n_states),
        }
        if name in H1D_TESTED:
            rows[name]["verdict"], rows[name]["reason"] = criterion_verdict(
                est, lo, hi, H1D_BAND, n_states=n_states
            )
    tested = [rows[name] for name in H1D_TESTED]
    verdict = combine_verdicts(row["verdict"] for row in tested)
    reason = (
        "; ".join(
            f"{name}: {rows[name]['reason']}"
            for name in H1D_TESTED
            if rows[name]["verdict"] == "inconclusive"
        )
        if verdict == "inconclusive"
        else None
    )
    return {
        "rows": rows,
        "threshold": H1D_BAND[0],
        "level": H1_LEVEL,
        "n_states": min(row["n_states"] for row in tested),
        "n_excluded_nonfinite": max(
            row["n_excluded_nonfinite"] for row in tested
        ),
        "verdict": verdict,
        "reason": reason,
        "pass": bool(verdict == "pass"),
    }


def h1d_proxies(cell: Cell, rules: FittedRules, config: StudyConfig) -> dict:
    """Test H1d: the deployable estimates track their exact values.

    H1d is "Deployable estimates of recurrence, observability and
    instability track their exact values" (v3, section 2).

    The lower bound of each Spearman interval must reach 0.7. The tested pairs
    use the first evaluation draw: (eps-hat, eps_s), (delta-hat, delta) and
    (Lambda-hat, Lambda-bar). Two values are only reported. (N-hat, N) has an
    interval and no verdict. The Spearman correlation of the PLP seed with
    ``rho nu`` is a plain number. See :func:`h1d_correlations`.

    Parameters
    ----------
    cell : Cell
        Core cell.
    rules : FittedRules
        Fitted rules, with the seed proxies.
    config : StudyConfig
        Study configuration.

    Returns
    -------
    dict
        The result of :func:`h1d_correlations` plus
        ``estimation_seed_vs_cramer_rao``.
    """
    split = cell.splits["test"]
    ev, m, o = split.evals, split.moments, cell.oracles["test"]
    eps_hat, delta_hat = rules.proxies.seeds(ev, cell.noise)
    pairs = {
        "analog_seed": (eps_hat[:, 0], m.analog_seed),
        "estimation_seed": (delta_hat[:, 0], m.est_seed),
        "growth": (ev.growth_proxy[:, 0], o.growth),
        "nhat": (ev.noise_sens[:, 0], m.noise_sens),
    }
    out = h1d_correlations(pairs, cell.system, config)
    out["estimation_seed_vs_cramer_rao"] = spearman(
        m.est_seed, cell.noise * o.nu
    )
    return out


def _oracle_profile(cell: Cell, split: str, config: StudyConfig) -> np.ndarray:
    """Return the oracle profile of one split, one row for each state.

    The four columns are ``ln(eps_s/rho)``, ``ln(delta/rho)``, the growth rate
    per Lyapunov time, and the log noise sensitivity. The log adds the floor
    ``NOISE_SENS_FLOOR``, so that it is always defined.

    Parameters
    ----------
    cell : Cell
        Cell of the states.
    split : str
        Name of the split.
    config : StudyConfig
        Study configuration: the steps per Lyapunov time.

    Returns
    -------
    np.ndarray
        Profile, shape ``(n, 4)`` for ``n`` states (dimensionless).
    """
    m, o = cell.splits[split].moments, cell.oracles[split]
    return np.column_stack(
        [
            np.log(m.analog_seed / cell.noise),
            np.log(m.est_seed / cell.noise),
            o.growth * config.steps_per_lyapunov,
            np.log(m.noise_sens + NOISE_SENS_FLOOR),
        ]
    )


QN_SMALL = 0.05
"""Q-N bound between a small and a substantial gain (v3, section 7).

The gain is ``Delta R^2`` (dimensionless).
"""


def qn_regressor(seed: int) -> HistGradientBoostingRegressor:
    """Return the gradient-boosted regressor of Q-N (Methods v2, section M10).

    The value ``l2_regularization=1.0`` is part of the design. It was in the
    pilot code, and it is documented here. See DEC-0008 A4 (definitions) in
    docs/agent/records/decisions.md. ``early_stopping=False`` is explicit.
    For 10^4 samples or fewer, the default ``'auto'`` does the same, so no
    earlier result changes. The scikit-learn seed is ``sklearn_seed(seed,
    "qn-regressor")``.

    Parameters
    ----------
    seed : int
        Master seed (``config.seed``).

    Returns
    -------
    HistGradientBoostingRegressor
        Regressor that is not fitted.
    """
    return HistGradientBoostingRegressor(
        max_iter=300,
        learning_rate=0.05,
        max_leaf_nodes=15,
        min_samples_leaf=20,
        l2_regularization=1.0,
        early_stopping=False,
        random_state=sklearn_seed(seed, "qn-regressor"),
    )


def _masked_logit(weight: np.ndarray, rows: np.ndarray) -> np.ndarray:
    """Return the logit ``ln(w / (1 - w))`` of ``weight`` on ``rows``, else 0.

    Outside ``rows``, the placeholder weight 0.5 (logit 0) replaces the
    weight, so the logarithm is defined at each state. The code never reads
    the placeholder.

    Parameters
    ----------
    weight : np.ndarray
        Weights in ``[0, 1]`` (dimensionless).
    rows : np.ndarray
        Boolean mask of the rows to transform.

    Returns
    -------
    np.ndarray
        Logits (dimensionless).
    """
    inner = np.where(rows, weight, 0.5)
    return np.log(inner / (1.0 - inner))


def _r2(y: np.ndarray, pred: np.ndarray, idx: np.ndarray) -> float:
    """Return ``1 - SS_res / SS_tot`` of ``pred`` against ``y`` on rows ``idx``.

    This is the coefficient of determination: 1 for a perfect fit, 0 for a fit
    that is not better than the mean. The value is NaN if it is not defined:
    no rows, or a constant ``y``.

    Parameters
    ----------
    y, pred : np.ndarray
        Target and prediction, shape ``(n,)``.
    idx : np.ndarray
        Row indices. Repeats are permitted.

    Returns
    -------
    float
        The coefficient of determination (dimensionless).
    """
    if idx.size == 0:
        return float("nan")
    total = np.sum((y[idx] - y[idx].mean()) ** 2)
    if total == 0.0:
        return float("nan")
    return float(1.0 - np.sum((y[idx] - pred[idx]) ** 2) / total)


def delta_r2(
    y: np.ndarray,
    pred_three: np.ndarray,
    pred_four: np.ndarray,
    idx: np.ndarray,
) -> float:
    """Return the out-of-sample gain ``R^2(F4) - R^2(F3)`` on rows ``idx``.

    This is the statistic of Q-N. ``F3`` is the model with three predictors,
    and ``F4`` adds the fourth. Each ``R^2`` is ``1 - SS_res / SS_tot``, with
    ``SS_tot`` about the mean of ``y[idx]``. Thus a resample with repeated
    rows needs only the resampled ``idx``. The value is NaN if the rows are
    empty or ``y`` is constant on them. The bootstrap then counts a failed
    resample.

    Parameters
    ----------
    y : np.ndarray
        Target, shape ``(n,)``.
    pred_three, pred_four : np.ndarray
        Predictions of the models with three and four columns, shape ``(n,)``.
    idx : np.ndarray
        Row indices. Repeats are permitted.

    Returns
    -------
    float
        ``R^2(F4) - R^2(F3)`` (dimensionless).
    """
    return _r2(y, pred_four, idx) - _r2(y, pred_three, idx)


def qn_reading(lower: float, upper: float) -> str:
    """Return the reading of a Q-N interval for ``Delta R^2`` (v3, section 7).

    A *reading* is the fixed words for an interval. It is not a pass or fail
    verdict. The code compares the unrounded float64 bounds:

    * upper bound < 0.05 and lower bound <= 0: ``"reduces"`` (N reduces to
      the other three conditions),
    * lower bound > 0 and upper bound < 0.05: ``"distinct but small"``,
    * lower bound > 0 and upper bound >= 0.05: ``"substantial"``,
    * all other cases, a NaN bound included: ``"undetermined"``.

    The table is pre-registered. Keep the strict and non-strict comparisons
    exactly as they are.

    Parameters
    ----------
    lower, upper : float
        Interval bounds (dimensionless).

    Returns
    -------
    str
        One of the four readings.
    """
    if np.isnan(lower) or np.isnan(upper):
        return "undetermined"
    if upper < QN_SMALL and lower <= 0.0:
        return "reduces"
    if lower > 0.0 and upper < QN_SMALL:
        return "distinct but small"
    if lower > 0.0 and upper >= QN_SMALL:
        return "substantial"
    return "undetermined"


def _qn_reading_reason(
    lower: float, upper: float, n_test: int
) -> tuple[str, str | None]:
    """Return the Q-N reading, and the reason if the cause is not the table.

    Each of these cases has its own reason: too few test states, a NaN bound,
    and an infinite bound (the failed resamples are at or above the
    threshold).

    Parameters
    ----------
    lower, upper : float
        Interval bounds (dimensionless).
    n_test : int
        Number of test states in the domain of the target.

    Returns
    -------
    tuple of (str, str or None)
        The reading, and the reason or None.
    """
    if n_test < MIN_STATES:
        return "undetermined", f"n_states < {MIN_STATES}"
    reading = qn_reading(lower, upper)
    if np.isnan(lower) or np.isnan(upper):
        return reading, "not computable"
    if np.isinf(lower) or np.isinf(upper):
        return reading, "failed resamples >= threshold"
    return reading, None


def qn_targets(
    x_train: np.ndarray,
    x_test: np.ndarray,
    w_train: np.ndarray,
    w_test: np.ndarray,
    log_t_train: np.ndarray,
    log_t_test: np.ndarray,
) -> dict[str, tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]]:
    """Make sure that the Q-N inputs are valid, and return the three targets.

    :func:`qn_profile_block` and the profile ablation of
    ``lpcstudy.ablation`` use this function, so they fit and score the same
    targets.

    Parameters
    ----------
    x_train, x_test : np.ndarray
        Profiles, shape ``(n, 4)`` (dimensionless).
    w_train, w_test : np.ndarray
        Oracle weights ``w*(H_ref)`` in ``[0, 1]`` (dimensionless).
    log_t_train, log_t_test : np.ndarray
        Logs of the state horizons (horizons in steps).

    Returns
    -------
    dict
        ``logit_w_interior``, ``w_zero_indicator`` and ``log_horizon``. Each
        is ``(train domain, train target, test domain, test target)``. Outside
        its domain, a target holds a placeholder that the code never reads.

    Raises
    ------
    ValueError
        If the profiles do not have four columns, the lengths disagree, or
        ``w*`` is not finite or not in ``[0, 1]``.
    """
    if x_train.shape[1] != 4 or x_test.shape[1] != 4:
        raise ValueError("profiles need four columns")
    if not (
        len(x_train) == len(w_train) == len(log_t_train)
        and len(x_test) == len(w_test) == len(log_t_test)
    ):
        raise ValueError("profile, weight and horizon lengths disagree")
    for weight in (w_train, w_test):
        if (
            not np.all(np.isfinite(weight))
            or weight.min() < 0.0
            or weight.max() > 1.0
        ):
            raise ValueError("w* must be finite and inside [0, 1]")

    interior_train = (w_train > 0.0) & (w_train < 1.0)
    interior_test = (w_test > 0.0) & (w_test < 1.0)
    everywhere_train = np.ones(len(w_train), bool)
    everywhere_test = np.ones(len(w_test), bool)
    return {
        "logit_w_interior": (
            interior_train,
            _masked_logit(w_train, interior_train),
            interior_test,
            _masked_logit(w_test, interior_test),
        ),
        "w_zero_indicator": (
            everywhere_train,
            (w_train == 0.0).astype(float),
            everywhere_test,
            (w_test == 0.0).astype(float),
        ),
        "log_horizon": (
            everywhere_train,
            log_t_train,
            everywhere_test,
            log_t_test,
        ),
    }


def qn_profile_block(
    x_train: np.ndarray,
    x_test: np.ndarray,
    w_train: np.ndarray,
    w_test: np.ndarray,
    log_t_train: np.ndarray,
    log_t_test: np.ndarray,
    *,
    seed: int,
    n_resamples: int,
    block: int,
    boot_seed: int | np.random.Generator,
    level: float = 0.95,
    capture: dict | None = None,
) -> dict:
    """Return the Q-N gains ``Delta R^2`` of F4 over F3 for one profile.

    Q-N asks how much the fourth condition, noise sensitivity N, adds to the
    first three. See DEC-0008 A4 (definitions) in
    docs/agent/records/decisions.md. ``F3`` uses the first three columns of
    the profile, and ``F4`` uses all four. :func:`qn_regressor` fits each
    target under squared loss:

    * ``logit_w_interior``: ``logit w*``, trained on the interior training
      states (``0 < w* < 1``) and scored on the interior test states.
    * ``w_zero_indicator``: ``1{w* = 0}`` on all states, so ``R^2`` is the
      Brier skill score. Predictions outside ``[0, 1]`` are counted, not
      clipped.
    * ``log_horizon``: the log state horizon on all states, with no reading.

    The three intervals come from one bootstrap of a vector statistic, so
    they share the resample indices. Each resample applies the interior
    filter over all test states in time order. The failure rule applies.
    The intervals resample test states with the fitted models fixed, so they
    omit the training variability (v3, and Methods v2, section E3). The same
    integer ``boot_seed`` for several profiles gives them the same resamples.
    The reading of the first two targets is :func:`qn_reading` of the
    interval. With fewer than 50 test states in the domain, it is
    "undetermined" with a reason.

    Parameters
    ----------
    x_train, x_test : np.ndarray
        Profiles, shape ``(n, 4)``, of the training splits (construction plus
        calibration) and of the test split (dimensionless).
    w_train, w_test : np.ndarray
        Oracle weights ``w*(H_ref)`` in ``[0, 1]`` (dimensionless).
    log_t_train, log_t_test : np.ndarray
        Logs of the state horizons (horizons in steps).
    seed : int
        Master seed of :func:`qn_regressor`.
    n_resamples, block : int
        Number of resamples and block length (states).
    boot_seed : int or np.random.Generator
        Randomness of the resample indices.
    level : float, optional
        Confidence level, 95 %, because Q-N is an estimate (v3, section 7).
    capture : dict, optional
        The opt-in state dump. If given, the function puts in it references to
        arrays that it computed, keyed ``<target>/<name>``. For each target:
        the two predictions on each test state (``pred3``, ``pred4``), the
        target ``y`` (placeholder 0.0 outside its domain) and the ``domain``
        mask. No extra value is computed for the dump, and no value flows back.

    Returns
    -------
    dict
        ``logit_w_interior``, ``w_zero_indicator`` and ``log_horizon``. Each
        has ``r2_three``, ``r2_four``, ``delta_r2``, ``ci``,
        ``n_failed_resamples``, ``n_train`` and ``n_test``. The first two also
        have ``reading`` and ``reason``, and the indicator also has
        ``n_pred_outside_unit``. Also ``noise_sens_r2_from_three``: the ``R^2``
        of N predicted from the other three columns.

    Raises
    ------
    ValueError
        If the profiles do not have four columns, the lengths disagree, or
        ``w*`` is not finite or not in ``[0, 1]``.
    """
    targets = qn_targets(
        x_train, x_test, w_train, w_test, log_t_train, log_t_test
    )
    names = list(targets)
    pred3, pred4 = {}, {}
    for name, (rows_train, y_train, _, _) in targets.items():
        pred3[name] = (
            qn_regressor(seed)
            .fit(x_train[rows_train][:, :3], y_train[rows_train])
            .predict(x_test[:, :3])
        )
        pred4[name] = (
            qn_regressor(seed)
            .fit(x_train[rows_train], y_train[rows_train])
            .predict(x_test)
        )

    def stat(idx: np.ndarray) -> np.ndarray:
        """Return the three ``Delta R^2`` values of one resample ``idx``."""
        out = []
        for name in names:
            _, _, rows_test, y_test = targets[name]
            out.append(
                delta_r2(y_test, pred3[name], pred4[name], idx[rows_test[idx]])
            )
        return np.array(out)

    point, values = bootstrap_values(
        stat, len(w_test), n_resamples, block, boot_seed
    )
    if capture is not None:
        for name in names:
            _, _, rows_test, y_test = targets[name]
            capture.update(
                {
                    f"{name}/pred3": pred3[name],
                    f"{name}/pred4": pred4[name],
                    f"{name}/y": y_test,
                    f"{name}/domain": rows_test,
                }
            )
    out: dict = {}
    for col, name in enumerate(names):
        rows_train, _, rows_test, y_test = targets[name]
        full = np.flatnonzero(rows_test)
        interval, n_failed = _interval_block(values[:, col], level)
        entry = {
            "r2_three": _r2(y_test, pred3[name], full),
            "r2_four": _r2(y_test, pred4[name], full),
            "delta_r2": float(point[col]),
            "ci": interval,
            "n_failed_resamples": n_failed,
            "n_train": int(rows_train.sum()),
            "n_test": int(rows_test.sum()),
        }
        if name != "log_horizon":
            entry["reading"], entry["reason"] = _qn_reading_reason(
                interval[0], interval[1], entry["n_test"]
            )
        if name == "w_zero_indicator":
            entry["n_pred_outside_unit"] = {
                "three": int(np.sum((pred3[name] < 0.0) | (pred3[name] > 1.0))),
                "four": int(np.sum((pred4[name] < 0.0) | (pred4[name] > 1.0))),
            }
        out[name] = entry
    n_pred = (
        qn_regressor(seed)
        .fit(x_train[:, :3], x_train[:, 3])
        .predict(x_test[:, :3])
    )
    out["noise_sens_r2_from_three"] = _r2(
        x_test[:, 3], n_pred, np.arange(len(x_test))
    )
    return out


QN_PROFILES: tuple[str, str] = ("oracle", "deployable")
"""The two Q-N profiles: oracle (primary) and deployable (secondary)."""


def qn_data(cell: Cell, rules: FittedRules, config: StudyConfig) -> dict:
    """Return the training and test data of Q-N for the two profiles.

    The training data are the construction split, then the calibration
    split. The test data are the test split. The targets are ``w*(H_ref)``
    and the log characteristic horizon of the oracle hybrid at
    ``primary_threshold`` (:func:`state_horizon_target`). The oracle profile
    is :func:`_oracle_profile`. The deployable profile is the first
    evaluation draw of :func:`deployable_profile`. :func:`qn_noise_redundancy`
    and the profile ablation use this function, so they see the same arrays.
    The function draws no random numbers.

    Parameters
    ----------
    cell : Cell
        Core cell.
    rules : FittedRules
        Fitted rules, with the seed proxies of the deployable profile.
    config : StudyConfig
        Study configuration.

    Returns
    -------
    dict
        ``w_train``, ``w_test``, ``log_t_train`` and ``log_t_test``, and for
        each kind of ``QN_PROFILES`` the pair ``(x_train, x_test)``.
    """
    col = config.reference_horizon - 1
    lt = config.steps_per_lyapunov

    def targets(split: str) -> tuple[np.ndarray, np.ndarray]:
        """Return ``w*(H_ref)`` and the log state horizon of one split."""
        m = cell.splits[split].moments
        t = state_horizon_target(m, cell.noise, config.primary_threshold)
        return oracle_weight(m)[:, col], np.log(t)

    def profiles(kind: str, split: str) -> np.ndarray:
        """Return the oracle or deployable profile of one split."""
        if kind == "oracle":
            return _oracle_profile(cell, split, config)
        ev = cell.splits[split].evals
        return deployable_profile(ev, rules.proxies, cell.noise, lt)[:, 0, :]

    train_splits = ("construction", "calibration")
    pairs = [targets(s) for s in train_splits]
    w_test, log_t_test = targets("test")
    out: dict = {
        "w_train": np.concatenate([w for w, _ in pairs]),
        "w_test": w_test,
        "log_t_train": np.concatenate([t for _, t in pairs]),
        "log_t_test": log_t_test,
    }
    for kind in QN_PROFILES:
        out[kind] = (
            np.concatenate([profiles(kind, s) for s in train_splits]),
            profiles(kind, "test"),
        )
    return out


def qn_noise_redundancy(
    cell: Cell,
    rules: FittedRules,
    config: StudyConfig,
    dump: StateDump | None = None,
) -> dict:
    """Estimate Q-N: can noise sensitivity reduce to the other three conditions?

    Q-N is "How much does N add to the other three?" (v3, section 2). It is
    an estimate, not a pass or fail criterion (v3, section 7). The comparison
    is nested and out of sample. The models train on the construction and
    calibration states and score on the test states. This occurs for the
    oracle profile (primary) and the deployable profile (secondary). See
    :func:`qn_profile_block` for the three targets, the intervals and the
    readings. All targets and the two profiles share the resamples. Each
    profile has a new ``make_rng(config.seed, system, "bootstrap", "Q-N")``,
    because a shared generator would advance. The result gives the counts of
    ``w* = 0`` and ``w* = 1`` over the test states.

    Parameters
    ----------
    cell : Cell
        Core cell.
    rules : FittedRules
        Fitted rules, with the seed proxies of the deployable profile.
    config : StudyConfig
        Study configuration.
    dump : StateDump, optional
        The opt-in state dump. It receives copies of the test profile, the
        targets and the predictions of the two models, for each profile kind.
        It changes no computed value.

    Returns
    -------
    dict
        ``role`` ("estimate"), ``primary`` ("oracle"), ``n_w_zero``,
        ``n_w_one``, ``n_test``, ``threshold`` (a text description of the
        reading table), and the blocks ``oracle`` and ``deployable`` of
        :func:`qn_profile_block`.
    """
    data = qn_data(cell, rules, config)
    w_train, w_test = data["w_train"], data["w_test"]
    log_t_train, log_t_test = data["log_t_train"], data["log_t_test"]
    out: dict = {
        "role": "estimate",
        "primary": "oracle",
        "n_w_zero": int(np.sum(w_test == 0.0)),
        "n_w_one": int(np.sum(w_test == 1.0)),
        "n_test": int(len(w_test)),
    }
    for kind in QN_PROFILES:
        x_train, x_test = data[kind]
        captured: dict | None = None if dump is None else {}
        out[kind] = qn_profile_block(
            x_train,
            x_test,
            w_train,
            w_test,
            log_t_train,
            log_t_test,
            seed=config.seed,
            n_resamples=config.bootstrap_resamples,
            block=config.bootstrap_block,
            boot_seed=make_rng(config.seed, cell.system, "bootstrap", "Q-N"),
            capture=captured,
        )
        if dump is not None and captured is not None:
            dump.record_qn(
                cell.system,
                kind,
                {
                    "x_test": x_test,
                    "w_star": w_test,
                    "log_t": log_t_test,
                    **captured,
                },
            )
    out["threshold"] = (
        "estimate, no pass/fail: reading of the oracle Delta R^2 interval for "
        "the interior logit and for 1{w*=0} by the table of v3 section 7 "
        "(upper bound < 0.05 and lower bound <= 0: reduces; lower bound > 0 "
        "and upper bound < 0.05: distinct but small; lower bound > 0 and upper "
        "bound >= 0.05: substantial; otherwise undetermined)"
    )
    return out


# Research question 2 (RQ2, "decision", v3, section 2): does an allocation
# from the conditions beat simple alternatives?
H2A_RANGE_BAND = (-np.inf, 0.1)
"""H2a part (i) band: the interval must be below 0.1, open edge.

The statistic is the median range of ``w*`` (dimensionless).
"""
H2A_PARTIAL_BAND = (-0.1, 0.1)
"""H2a part (ii) band: each interval must be inside this open band.

The statistic is a partial correlation (dimensionless).
"""


def quadratic_controls(seeds: np.ndarray) -> np.ndarray:
    """Return the controls ``[x1, x2, x1^2, x2^2, x1 x2]`` of the seeds.

    Here ``x = (ln(eps_s / rho), ln(delta / rho))``, centered on the mean of
    the given rows. See DEC-0008 A4 (definitions) in
    docs/agent/records/decisions.md. The centering does not change the span
    of ``[1, Q]``, because a translated polynomial of degree 2 is a
    polynomial of degree 2. Thus a partial correlation does not depend on
    it. The centering only
    improves the condition of the least-squares design.
    ``partial_correlation`` adds the intercept.

    Parameters
    ----------
    seeds : np.ndarray
        ``ln(eps_s / rho)`` and ``ln(delta / rho)``, shape ``(n, 2)``
        (dimensionless).

    Returns
    -------
    np.ndarray
        Controls, shape ``(n, 5)`` (dimensionless).

    Raises
    ------
    ValueError
        If ``seeds`` does not have the shape ``(n, 2)`` or has a non-finite
        entry.
    """
    x = np.asarray(seeds, dtype=float)
    if x.ndim != 2 or x.shape[1] != 2 or not np.all(np.isfinite(x)):
        raise ValueError(
            f"seeds must be a finite (n, 2) array; got shape {x.shape}"
        )
    x = x - x.mean(axis=0)
    return np.column_stack(
        [x[:, 0], x[:, 1], x[:, 0] ** 2, x[:, 1] ** 2, x[:, 0] * x[:, 1]]
    )


def _partial_corr(
    target: np.ndarray, variable: np.ndarray, controls: np.ndarray
) -> float:
    """Return the partial correlation of ``target`` and ``variable``.

    The partial correlation is given ``controls``. The value is NaN if it is
    not defined: a constant target or variable on the given rows (an
    indicator with one class in a resample), or too few rows for the
    least-squares fit. The bootstrap of the caller counts a non-finite value
    as a failed resample. This function replaces no value.

    Parameters
    ----------
    target, variable : np.ndarray
        The two variables, shape ``(n,)``.
    controls : np.ndarray
        Controls, shape ``(n, c)`` for ``c`` controls.

    Returns
    -------
    float
        The partial correlation (dimensionless).
    """
    if (
        target.size <= controls.shape[1] + 2
        or np.ptp(target) == 0.0
        or np.ptp(variable) == 0.0
    ):
        return float("nan")
    with np.errstate(invalid="ignore", divide="ignore"):
        return partial_correlation(target, variable, controls)


def _interval_block(
    values: np.ndarray, level: float
) -> tuple[list[float], int]:
    """Return ``[lower, upper]`` and the failed count of a column of values."""
    lo, hi, n_failed = percentile_interval(values, level)
    return [lo, hi], n_failed


def h2a_initial_segments(
    w_cols: np.ndarray,
    small: np.ndarray,
    horizon_labels: list[str],
    *,
    n_resamples: int,
    block: int,
    seed: int | np.random.Generator,
    level: float = PRIMARY_LEVEL,
) -> dict:
    """Return H2a part (i): the median range of ``w*`` over the first horizons.

    Let ``L`` be the number of leading horizons at which both root-mean-square
    errors are small (the linear regime). A state is eligible if and only if
    ``L >= 2``. Its range (maximum minus minimum of ``w*``) is over the first
    ``L`` horizons. The statistic is the median of the ranges of the eligible
    states. See DEC-0008 A4 (definitions) in docs/agent/records/decisions.md.
    The block bootstrap is over all states in time order, at ``level``. Each
    resample evaluates the eligibility again. The complete-case version (``L``
    equal to all horizons) is a sensitivity, with its interval from the same
    resamples and no verdict. The failure rule applies: an empty eligible set
    gives a non-finite resample.

    The verdict is ``criterion_verdict`` for the band ``(-inf, 0.1)``, with
    the upper edge open. It passes if and only if the upper bound is less than
    0.1. It fails if and only if the lower bound is at least 0.1. It is
    inconclusive for fewer than 50 eligible states.

    Parameters
    ----------
    w_cols : np.ndarray
        Weights ``w*``, shape ``(n, k)``, at the ``k`` horizons of at least 1
        Lyapunov time (LT), in time order (dimensionless).
    small : np.ndarray
        Boolean, shape ``(n, k)``. True if both root-mean-square errors are at
        most ``linear_regime_rms``.
    horizon_labels : list[str]
        Labels of the ``k`` horizons (LT) for the span keys, for example
        ``["1", "2", "4"]``.
    n_resamples, block : int
        Number of resamples and block length (states).
    seed : int or np.random.Generator
        Randomness of the resample indices.
    level : float, optional
        Confidence level (``1 - 0.05/3``).

    Returns
    -------
    dict
        ``median_range``, ``range_ci``, ``ci_mc_se``,
        ``range_n_failed_resamples``, ``n_eligible_states``,
        ``n_excluded_states``, ``n_noncontiguous_states``, ``range_by_span``,
        ``complete_case``, ``part_i_verdict`` and ``part_i_reason``.
        ``n_noncontiguous_states`` counts the states with at least two small
        horizons that are not an initial segment. ``range_by_span`` gives the
        median and the count of the states for each value of ``L``.

    Raises
    ------
    ValueError
        If the arrays disagree in shape, there are fewer than two horizons, or
        ``w_cols`` is not finite.
    """
    w_arr = np.asarray(w_cols, dtype=float)
    ok = np.asarray(small, dtype=bool)
    n_states, n_cols = w_arr.shape
    if ok.shape != w_arr.shape or len(horizon_labels) != n_cols or n_cols < 2:
        raise ValueError(
            "w_cols and small must share a shape (n, k) with k >= 2 "
            "and one label per horizon"
        )
    if not np.all(np.isfinite(w_arr)):
        raise ValueError("w_cols holds non-finite weights")
    leading = np.cumprod(ok, axis=1).astype(bool)
    length = leading.sum(axis=1)
    eligible = length >= 2
    complete = length == n_cols
    high = np.where(leading, w_arr, -np.inf).max(axis=1)
    low = np.where(leading, w_arr, np.inf).min(axis=1)
    spread = np.where(eligible, high - low, np.nan)

    def median_of(rows: np.ndarray) -> float:
        """Return the median range of the states ``rows``, or NaN."""
        return float(np.median(spread[rows])) if rows.size else float("nan")

    def stat(idx: np.ndarray) -> np.ndarray:
        """Return the eligible and complete-case medians of one resample."""
        return np.array(
            [median_of(idx[eligible[idx]]), median_of(idx[complete[idx]])]
        )

    point, values = bootstrap_values(stat, n_states, n_resamples, block, seed)
    interval, n_failed = _interval_block(values[:, 0], level)
    interval_cc, n_failed_cc = _interval_block(values[:, 1], level)
    n_eligible = int(eligible.sum())
    verdict, reason = criterion_verdict(
        float(point[0]),
        interval[0],
        interval[1],
        H2A_RANGE_BAND,
        (True, False),
        n_states=n_eligible,
    )
    by_span = {}
    for span in range(2, n_cols + 1):
        rows = np.flatnonzero(length == span)
        by_span["-".join(horizon_labels[:span])] = {
            "median": median_of(rows),
            "n_states": int(rows.size),
        }
    admitted_before = ok.sum(axis=1) >= 2
    return {
        "median_range": float(point[0]),
        "range_ci": interval,
        "ci_mc_se": list(endpoint_mc_error(values[:, 0], level)),
        "range_n_failed_resamples": n_failed,
        "n_eligible_states": n_eligible,
        "n_excluded_states": int(n_states - n_eligible),
        "n_noncontiguous_states": int(
            (admitted_before & (ok.sum(axis=1) != length)).sum()
        ),
        "range_by_span": by_span,
        "complete_case": {
            "median_range": float(point[1]),
            "range_ci": interval_cc,
            "n_failed_resamples": n_failed_cc,
            "n_states": int(complete.sum()),
        },
        "part_i_verdict": verdict,
        "part_i_reason": reason,
    }


def h2a_part_ii(
    w_ref: np.ndarray,
    growth_scaled: np.ndarray,
    seeds: np.ndarray,
    *,
    n_resamples: int,
    block: int,
    seed: int | np.random.Generator,
    level: float = PRIMARY_LEVEL,
) -> dict:
    """Return H2a part (ii): does the weight depend on instability, given seeds?

    ``w*`` is the oracle weight at ``H_ref``, in ``[0, 1]``, with no clip
    constant. The controls are ``Q(x) = [x1, x2, x1^2, x2^2, x1 x2]``, with
    ``x = (ln(eps_s/rho), ln(delta/rho))``. A *partial correlation* is the
    correlation of two variables after the part that the controls explain is
    removed from both. See DEC-0008 A4 (definitions) in
    docs/agent/records/decisions.md. The parts are:

    * (ii-a) the partial correlation of ``1{w* = 0}`` with ``Lambda_tilde``
      given ``Q``, over all states,
    * (ii-b) the same for ``logit w*``, over the states with ``0 < w* < 1``,
    * (ii-c) the same for ``1{w* = 1}`` over all states. This part is added
      only if ``w* = 1`` in strictly more than 5 % of the states. The full
      sample decides this one time.

    All parts use ``level`` and the same resample indices. Each resample
    applies the domain filter over all states in time order and fits the
    least squares again. The failure rule applies, for example to a constant
    indicator or too few rows. Each part has ``criterion_verdict`` for the
    open band ``(-0.1, 0.1)``. A part is inconclusive if its full-sample
    domain has fewer than 50 states or its estimate cannot be computed. Part
    (ii) passes if and only if each part passes. It fails if and only if a
    part fails. Under the null at the band edge, the probability of a false
    fail is at most ``k * alpha / 2``, with ``alpha = 0.05/3`` and ``k`` the
    number of parts. This union bound counts only the near edge.

    Parameters
    ----------
    w_ref : np.ndarray
        Oracle weights ``w*(H_ref)``, shape ``(n,)``, in ``[0, 1]``, in time
        order (dimensionless).
    growth_scaled : np.ndarray
        ``Lambda_tilde`` of each state, shape ``(n,)`` (growth rate per
        Lyapunov time).
    seeds : np.ndarray
        ``ln(eps_s / rho)`` and ``ln(delta / rho)``, shape ``(n, 2)``.
    n_resamples, block : int
        Number of resamples and block length (states).
    seed : int or np.random.Generator
        Randomness of the shared resample indices.
    level : float, optional
        Confidence level (``1 - 0.05/3``).

    Returns
    -------
    dict
        ``part_ii``: the parts ``zero``, ``interior`` and, if added, ``one``.
        Each has ``partial_corr``, ``ci``, ``ci_mc_se``, ``n_states``,
        ``n_failed_resamples``, ``verdict`` and ``reason``. Also
        ``n_w_zero``, ``n_w_one``, ``controls`` and ``part_ii_verdict``.

    Raises
    ------
    ValueError
        If the arrays disagree in length, or ``w_ref`` is not finite or not
        in ``[0, 1]``.
    """
    weight = np.asarray(w_ref, dtype=float)
    lam = np.asarray(growth_scaled, dtype=float)
    n_states = len(weight)
    if len(lam) != n_states or len(seeds) != n_states:
        raise ValueError(
            "w_ref, growth_scaled and seeds must have the same length"
        )
    if (
        not np.all(np.isfinite(weight))
        or weight.min() < 0.0
        or weight.max() > 1.0
    ):
        raise ValueError("w_ref must be finite and inside [0, 1]")
    controls = quadratic_controls(seeds)
    is_zero, is_one = weight == 0.0, weight == 1.0
    interior = ~is_zero & ~is_one
    n_zero, n_one, n_interior = (
        int(is_zero.sum()),
        int(is_one.sum()),
        int(interior.sum()),
    )
    add_one = (
        20 * n_one > n_states
    )  # strictly more than 5% of the states, in integers
    logit = _masked_logit(weight, interior)
    indicators = {"zero": is_zero.astype(float), "one": is_one.astype(float)}
    names = ["zero", "interior"] + (["one"] if add_one else [])
    domain_size = {"zero": n_states, "interior": n_interior, "one": n_states}

    def stat(idx: np.ndarray) -> np.ndarray:
        """Return the partial correlation of each part of resample ``idx``."""
        out = []
        for name in names:
            rows = idx[interior[idx]] if name == "interior" else idx
            target = (
                logit[rows] if name == "interior" else indicators[name][rows]
            )
            out.append(_partial_corr(target, lam[rows], controls[rows]))
        return np.array(out)

    point, values = bootstrap_values(stat, n_states, n_resamples, block, seed)
    parts, verdicts = {}, []
    for col, name in enumerate(names):
        interval, n_failed = _interval_block(values[:, col], level)
        verdict, reason = criterion_verdict(
            float(point[col]),
            interval[0],
            interval[1],
            H2A_PARTIAL_BAND,
            (False, False),
            n_states=domain_size[name],
        )
        parts[name] = {
            "partial_corr": float(point[col]),
            "ci": interval,
            "ci_mc_se": list(
                endpoint_mc_error(values[:, col], level)
            ),
            "n_states": domain_size[name],
            "n_failed_resamples": n_failed,
            "verdict": verdict,
            "reason": reason,
        }
        verdicts.append(verdict)
    return {
        "part_ii": parts,
        "n_w_zero": n_zero,
        "n_w_one": n_one,
        "controls": (
            "x1, x2, x1^2, x2^2, x1*x2 with x = (ln(eps_s/rho), "
            "ln(delta/rho)) centered on the full-sample mean"
        ),
        "part_ii_verdict": combine_verdicts(verdicts),
    }


def h2a_separation(cell: Cell, config: StudyConfig) -> dict:
    """Test H2a (primary): past 1 LT, the seeds set the weight, not instability.

    H2a is "Separation: once the seeds are fixed, w* does not depend on
    horizon or instability" (v3, section 2). See DEC-0008 A4 (definitions) in
    docs/agent/records/decisions.md. It has two parts:

    * (i) the median range of ``w*`` over initial segments of the horizons 1,
      2 and 4 LT in the small-error regime (:func:`h2a_initial_segments`),
    * (ii) the partial correlations of ``w*(H_ref)`` with ``Lambda_tilde``
      given quadratic seed controls (:func:`h2a_part_ii`).

    The two bootstraps use ``make_rng(config.seed, system, label)``, both at
    the level ``1 - 0.05/3``. H2a passes if and only if both parts pass. It
    fails if and only if a part fails. ``pass`` is ``verdict == "pass"``. In
    the *small-error regime*, the root-mean-square errors of the two
    forecasters are at most ``config.linear_regime_rms`` at the leading
    horizons. This is the operational form of assumption A6 of
    docs/study/methods_experimental_procedures_v2.md (small seeds, no
    saturation).

    Parameters
    ----------
    cell : Cell
        Core cell.
    config : StudyConfig
        Study configuration.

    Returns
    -------
    dict
        The keys of :func:`h2a_initial_segments` and :func:`h2a_part_ii`, plus
        ``verdict``, ``pass``, ``threshold``, ``median_range_unrestricted``,
        ``short_horizon_range_median`` and ``unconditional_spearman_w_lambda``.
        The last one uses the unclipped ``w*`` in ``[0, 1]``.
    """
    m = cell.splits["test"].moments
    o = cell.oracles["test"]
    lt = config.steps_per_lyapunov
    w_star = oracle_weight(m)
    long_horizons = [h for h in config.eval_horizons_lyapunov if h >= 1.0]
    cols = [m.at(int(h * lt)) for h in long_horizons]
    # Small-error regime (assumption A6 of Methods v2): the root-mean-square
    # errors of both forecasters are at most config.linear_regime_rms.
    small = (np.sqrt(m.sq_cp[:, cols]) <= config.linear_regime_rms) & (
        np.sqrt(m.sq_plp[:, cols]) <= config.linear_regime_rms
    )
    out = h2a_initial_segments(
        w_star[:, cols],
        small,
        [f"{h:g}" for h in long_horizons],
        n_resamples=config.bootstrap_resamples,
        block=config.bootstrap_block,
        seed=make_rng(config.seed, cell.system, "h2a-initial-segments"),
        level=PRIMARY_LEVEL,
    )
    out["median_range_unrestricted"] = float(
        np.median(np.ptp(w_star[:, cols], axis=1))
    )
    w_ref = w_star[:, m.at(config.reference_horizon)]
    seeds = np.column_stack(
        [np.log(m.analog_seed / cell.noise), np.log(m.est_seed / cell.noise)]
    )
    lam = o.growth * lt
    out.update(
        h2a_part_ii(
            w_ref,
            lam,
            seeds,
            n_resamples=config.bootstrap_resamples,
            block=config.bootstrap_block,
            seed=make_rng(config.seed, cell.system, "h2a-two-part"),
            level=PRIMARY_LEVEL,
        )
    )
    out["unconditional_spearman_w_lambda"] = spearman(w_ref, lam)
    out["short_horizon_range_median"] = float(
        np.median(
            np.ptp(
                w_star[
                    :,
                    [m.at(int(h * lt)) for h in config.eval_horizons_lyapunov],
                ],
                axis=1,
            )
        )
    )
    out["verdict"] = combine_verdicts(
        [out["part_i_verdict"], out["part_ii_verdict"]]
    )
    out["threshold"] = (
        "(i) upper bound of the median range over initial segments "
        "(small-error regime) < 0.1; (ii) each part's interval inside "
        "(-0.1, 0.1)"
    )
    out["pass"] = bool(out["verdict"] == "pass")
    return out


def _per_state_spearman_counted(
    levels: np.ndarray, values: np.ndarray
) -> tuple[np.ndarray, int]:
    """Return the Spearman correlation of each row of ``values`` and ``levels``.

    Ties, for example weights clipped to 0 at several levels, get average
    ranks. Thus a state with the same weight at each level scores 0, not +1.
    This 0 is the convention that defines the H2b part (i) estimand. It moves
    the mean toward 0 and cannot change its sign. The states with this score
    have a zero rank denominator, and the function returns their count.

    The count is of ``not (denom > 0)``, which also includes a NaN
    denominator. ``rankdata`` propagates NaN, so ``np.where`` scores 0 for a
    row with a non-finite weight, and the count must include it. With
    ``denom == 0``, such a row would score 0 without a count. Such a row
    cannot occur now. The weights are ``oracle_weight`` of moments from errors
    clipped at +-10, so they are finite. :func:`h2b_knob_response` uses them
    without a change.

    Parameters
    ----------
    levels : np.ndarray
        The levels, shape ``(L,)``.
    values : np.ndarray
        Values of each state at each level, shape ``(n, L)``.

    Returns
    -------
    tuple[np.ndarray, int]
        The correlation of each state, and the number of states that score 0
        by the convention.
    """
    ranks = rankdata(values, axis=1)
    lev = rankdata(levels)
    lev_c = lev - lev.mean()
    ranks_c = ranks - ranks.mean(axis=1, keepdims=True)
    denom = np.sqrt(np.sum(ranks_c**2, axis=1) * np.sum(lev_c**2))
    return (
        np.where(denom > 0, ranks_c @ lev_c / np.maximum(denom, 1e-300), 0.0),
        int((~(denom > 0)).sum()),
    )


def _decision(verdict: str, reason: str | None) -> dict:
    """Return the ``verdict``, ``reason`` and ``pass`` keys of a result.

    ``verdict`` is "pass", "fail" or "inconclusive". ``reason`` is the reason
    from ``criterion_verdict`` for an inconclusive result, and None for a pass
    or a fail. ``pass`` is ``verdict == "pass"``.

    Parameters
    ----------
    verdict : str
        The verdict.
    reason : str or None
        The reason of an inconclusive verdict.

    Returns
    -------
    dict
        The three keys.
    """
    return {"verdict": verdict, "reason": reason, "pass": verdict == "pass"}


def _combined_decision(parts: dict[str, tuple[str, str | None]]) -> dict:
    """Return ``verdict``, ``reason`` and ``pass`` of a criterion with parts.

    The verdict is ``combine_verdicts`` of the parts (v3, section 7: all parts
    must pass, and one fail makes a fail). The reason lists the inconclusive
    parts. It is None if the combined verdict is not inconclusive.

    Parameters
    ----------
    parts : dict[str, tuple[str, str or None]]
        Verdict and reason of each part, keyed by part name.

    Returns
    -------
    dict
        The keys of :func:`_decision`.
    """
    verdict = combine_verdicts(v for v, _ in parts.values())
    reason = (
        "; ".join(
            f"{name}: {why}"
            for name, (v, why) in parts.items()
            if v == "inconclusive"
        )
        if verdict == "inconclusive"
        else None
    )
    return _decision(verdict, reason)


def _split_weights(cell: Cell, config: StudyConfig) -> np.ndarray:
    """Return the oracle weights ``w*(H_ref)`` of the test-sweep states."""
    m = cell.splits["test"].moments
    return oracle_weight(m)[:, m.at(config.reference_horizon)]


def _missing_cells(cells: dict, wanted: list[tuple[float, int]]) -> list[str]:
    """Return the names of the cells in ``wanted`` that are not in ``cells``."""
    return [
        f"rho={rho:g} n_lib={n}" for rho, n in wanted if (rho, n) not in cells
    ]


def _paired_change(
    low: np.ndarray,
    high: np.ndarray,
    config: StudyConfig,
    level: float,
    labels: tuple[str, ...],
    name: str,
    statistic: str = "mean",
    mc_error: bool = False,
) -> tuple[dict, str, str | None]:
    """Return the bootstrap interval of a mean or median of paired differences.

    Each state has a value in a ``low`` cell and in a ``high`` cell, for
    example the weight at two library sizes. Thus the difference of each state
    is *paired*. One index array, the block resample of the states, serves
    both cells. The generator is ``make_rng(config.seed, *labels)``, and the
    labels of the callers start with the system. The failure rule applies.
    If ``mc_error`` is True, the result also has ``ci_mc_se``, from
    ``statistics.endpoint_mc_error`` on the same resample values. Only the
    primary H2b part (ii) sets it. The estimate and the interval are those of
    ``block_bootstrap_counted``. This function calls its body
    (``bootstrap_values``, then ``percentile_interval``), bit for bit the same.

    Parameters
    ----------
    low, high : np.ndarray
        Values of each state in the two cells, shape ``(n,)``.
    config, level, labels, name, statistic, mc_error
        Study configuration, confidence level, generator labels, result key,
        ``"mean"`` or ``"median"``, and the flag for ``ci_mc_se``.

    Returns
    -------
    tuple[dict, str, str | None]
        ``{<name>, ci, level, n_states, n_failed_resamples,
        n_zero_difference}``, plus ``ci_mc_se`` if ``mc_error`` is True. Then
        the verdict and the reason of the criterion "lower bound > 0" (strict)
        from ``criterion_verdict``.

    Raises
    ------
    ValueError
        If ``low`` and ``high`` are not 1-D arrays of the same shape.
    """
    if low.shape != high.shape or low.ndim != 1:
        raise ValueError(
            "paired cells must hold the same states; "
            f"got {low.shape}, {high.shape}"
        )
    diff = high - low
    center = np.mean if statistic == "mean" else np.median
    point, values = bootstrap_values(
        lambda idx: float(center(diff[idx])),
        len(diff),
        config.bootstrap_resamples,
        config.bootstrap_block,
        make_rng(config.seed, *labels),
    )
    lower, upper, n_failed = percentile_interval(values, level)
    verdict, reason = criterion_verdict(
        float(point),
        lower,
        upper,
        (0.0, np.inf),
        (False, True),
        n_states=len(diff),
    )
    out = {
        name: float(point),
        "ci": [lower, upper],
        "level": level,
        "n_states": int(len(diff)),
        "n_failed_resamples": n_failed,
        "n_zero_difference": int(np.count_nonzero(diff == 0.0)),
    }
    if mc_error:
        out["ci_mc_se"] = list(endpoint_mc_error(values, level))
    return out, verdict, reason


def _unavailable(
    level: float, missing: list[str], name: str
) -> tuple[dict, str, str]:
    """Return a paired change that cannot be computed: no value, inconclusive.

    A missing cell gives None entries, not NaN, and a reason that names the
    cells. No value is invented.

    Parameters
    ----------
    level : float
        Confidence level (dimensionless).
    missing : list[str]
        Names of the missing cells.
    name : str
        Key of the statistic.

    Returns
    -------
    tuple[dict, str, str]
        The result, "inconclusive" and the reason.
    """
    return (
        {
            name: None,
            "ci": None,
            "level": level,
            "n_states": None,
            "n_failed_resamples": None,
            "n_zero_difference": None,
        },
        "inconclusive",
        "missing cell(s): " + ", ".join(missing),
    )


def h2b_knob_response(
    noise_cells: dict[float, Cell],
    library_cells: dict[tuple[float, int], Cell],
    config: StudyConfig,
) -> dict:
    """Test H2b (primary): ``w*`` rises with the noise level and library size.

    H2b is "w* rises with noise level, and with library size below
    saturation" (v3, section 2). It has two parts and a combined verdict:

    * (i) ``noise``: the mean over states of the Spearman correlation of
      ``w*(H_ref)`` with ``rho`` of each state, at the level ``1 - 0.05/3``.
      It passes if and only if the lower bound is above 0 (strict). It fails
      if and only if the interval is at or below 0. Else it is inconclusive
      (``criterion_verdict``, with the 50-state guard). The generator is
      ``make_rng(config.seed, system, "bootstrap", "H2b-noise")``.
    * (ii) ``library_change``: the mean over states of ``w*_i(H_ref, 10^4) -
      w*_i(H_ref, 10^3)`` at ``rho = config.core_noise`` (1 %). One block
      index array serves both sizes, at the level ``1 - 0.05/3``. It passes if
      and only if the lower bound is above 0 (strict). A missing cell gives
      ``mean_change = None``, an inconclusive verdict and the missing cells in
      ``reason``. The failure rule applies.
    * The verdict is ``combine_verdicts`` of (i) and (ii) (v3, section 7: one
      fail makes a fail). The reason lists the inconclusive parts.

    Part (i) gives three counts, which change no treatment.
    ``n_constant_states`` counts the states with the same weight at each
    level, which score 0 (a zero rank denominator). This tie convention is
    conservative for "> 0", because it moves the mean toward 0. At pilot
    size, 20 % to 40 % of the states have ``w* = 0`` at each level.
    ``n_failed_resamples`` counts the resamples that the failure rule places
    in the unfavorable tail. At the threshold ``floor((B - 1) a) + 1``, both
    bounds are infinite and the verdict is inconclusive. A mean of finite
    correlations cannot fail, so the expected count is 0.
    ``n_dropped_resamples`` is an alias with the same value. It is a published
    key, and no resample is dropped.

    Reported only, at 95 % (v3, section 7, Methods v2, section M12):
    ``library_curves`` gives the mean and the median of ``w*(H_ref)`` with
    intervals for each ``n_lib`` at each ``rho`` of the library sweep. All
    sizes share each resample. ``library_change_reported`` is the change from
    10^3 to 10^4 at each other ``rho`` of the sweep (``0.02``). The library
    Spearman of each ``rho`` and the old saturation rule (median ``w*`` at the
    largest ``n_lib`` below 0.95) are removed (Methods v2, section M14).

    Parameters
    ----------
    noise_cells : dict[float, Cell]
        Noise sweep at the core library size, keyed by noise level.
    library_cells : dict[tuple[float, int], Cell]
        Library sweep, keyed ``(rho, n_lib)``.
    config : StudyConfig
        Study configuration.

    Returns
    -------
    dict
        ``noise``, ``library_change``, ``library_curves``,
        ``library_change_reported``, ``threshold``, ``verdict``, ``reason``
        and ``pass``.
    """
    res: dict = {}
    system = noise_cells[min(noise_cells)].system
    rho_levels = np.array(sorted(noise_cells))
    w_rho = np.column_stack(
        [_split_weights(noise_cells[r], config) for r in rho_levels]
    )
    rho_corr, n_constant = _per_state_spearman_counted(rho_levels, w_rho)
    # The body of block_bootstrap_counted, to keep the resample values for
    # ci_mc_se.
    point, noise_values = bootstrap_values(
        lambda idx: float(np.mean(rho_corr[idx])),
        len(rho_corr),
        config.bootstrap_resamples,
        config.bootstrap_block,
        make_rng(config.seed, system, "bootstrap", "H2b-noise"),
    )
    lo, hi, noise_failed = percentile_interval(noise_values, PRIMARY_LEVEL)
    est = float(point)
    medians = np.median(w_rho, axis=0)
    res["noise"] = {
        "median_w_by_noise": dict(zip(map(str, rho_levels), medians.tolist())),
        "mean_state_spearman": est,
        "ci": [lo, hi],
        "ci_mc_se": list(
            endpoint_mc_error(noise_values, PRIMARY_LEVEL)
        ),
        "monotone_medians": bool(np.all(np.diff(medians) > 0)),
        "n_constant_states": n_constant,
        "n_failed_resamples": int(noise_failed),
        "n_dropped_resamples": int(noise_failed),
    }
    noise_verdict, noise_reason = criterion_verdict(
        est, lo, hi, (0.0, np.inf), (False, True), n_states=len(rho_corr)
    )
    res["noise"].update(_decision(noise_verdict, noise_reason))

    rho = config.core_noise
    wanted = [(rho, n) for n in H2B_LIBRARY_SIZES]
    missing = _missing_cells(library_cells, wanted)
    fields, verdict, reason = (
        _unavailable(PRIMARY_LEVEL, missing, "mean_change")
        if missing
        else _paired_change(
            *(_split_weights(library_cells[key], config) for key in wanted),
            config,
            PRIMARY_LEVEL,
            (system, "h2b-library-change", f"{rho:g}"),
            "mean_change",
            mc_error=True,
        )
    )
    res["library_change"] = {
        **fields,
        "rho": rho,
        "n_lib": list(H2B_LIBRARY_SIZES),
        **_decision(verdict, reason),
    }

    res["library_curves"] = {}
    res["library_change_reported"] = {}
    for other in sorted({k[0] for k in library_cells}):
        sizes = sorted(n for r, n in library_cells if r == other)
        weights = np.column_stack(
            [_split_weights(library_cells[(other, n)], config) for n in sizes]
        )
        n_sizes = len(sizes)
        _, values = bootstrap_values(
            lambda idx: np.concatenate(
                [weights[idx].mean(axis=0), np.median(weights[idx], axis=0)]
            ),
            len(weights),
            config.bootstrap_resamples,
            config.bootstrap_block,
            make_rng(config.seed, system, "h2b-curves", f"{other:g}"),
        )
        curve = {}
        for j, n in enumerate(sizes):
            mean_lo, mean_hi, mean_failed = percentile_interval(
                values[:, j], 0.95
            )
            med_lo, med_hi, med_failed = percentile_interval(
                values[:, n_sizes + j], 0.95
            )
            curve[str(n)] = {
                "mean": float(weights[:, j].mean()),
                "mean_ci": [mean_lo, mean_hi],
                "median": float(np.median(weights[:, j])),
                "median_ci": [med_lo, med_hi],
                "level": 0.95,
                "n_states": int(len(weights)),
                "n_failed_resamples": {
                    "mean": mean_failed,
                    "median": med_failed,
                },
            }
        res["library_curves"][f"{other:g}"] = curve
        if other != rho:
            pair = [(other, n) for n in H2B_LIBRARY_SIZES]
            gone = _missing_cells(library_cells, pair)
            fields, _, _ = (
                _unavailable(0.95, gone, "mean_change")
                if gone
                else _paired_change(
                    *(
                        _split_weights(library_cells[key], config)
                        for key in pair
                    ),
                    config,
                    0.95,
                    (system, "h2b-library-change", f"{other:g}"),
                    "mean_change",
                )
            )
            res["library_change_reported"][f"{other:g}"] = {
                **fields,
                "role": "reported",
                "unavailable_reason": (
                    ("missing cell(s): " + ", ".join(gone)) if gone else None
                ),
            }
    res["threshold"] = (
        "(i) per-state Spearman of w* with rho: CI lower bound > 0; (ii) mean "
        "paired change in w*(H_ref) from n_lib 10^3 to 10^4 at rho = 1%: CI "
        "lower bound > 0 (both at level 1 - 0.05/3)"
    )
    res.update(
        _combined_decision(
            {
                "noise": (res["noise"]["verdict"], res["noise"]["reason"]),
                "library_change": (
                    res["library_change"]["verdict"],
                    res["library_change"]["reason"],
                ),
            }
        )
    )
    return res


def h2e_noise_matching(
    library_cells: dict[tuple[float, int], Cell], config: StudyConfig
) -> dict:
    """Test H2e: the CP-PLP error correlation changes with library size.

    H2e is "Noise matching: CP and PLP errors become correlated as the library
    grows" (v3, section 2). The correlation ``r_i(rho, n_lib)`` of each state
    is over the oracle noise draws, of the CP and PLP errors at ``H_ref``
    (``ensemble.draw_correlation``, two-pass Pearson). At each ``rho`` of
    ``H2E_NOISES``, the statistic is the median over states of
    ``r_i(rho, 10^5) - r_i(rho, 10^3)``. Its 95 % interval uses one block
    index array for both cells. ``pass`` needs the lower bound above 0
    (strict) at 1 % and at 2 %.

    A state with a constant CP or PLP error over the draws has the
    correlation 0 exactly in both cells (Methods v2, section M11). The result
    gives the count of such states in each cell (``zero_variance_corr``, for
    CP constant, PLP constant and both). It also gives the count of states
    with a change of exactly 0 (``n_zero_difference``). A median with an atom
    at 0 can put the lower bound at exactly 0, which is inconclusive. This is
    intended.

    The generator is ``make_rng(config.seed, system, "h2e", f"{rho:g}")``. A
    missing cell for a ``rho`` gives ``median_change = None`` and a reason
    that names the cell. The smoke preset has neither 10^5 nor 2 %. No NaN is
    invented. Non-finite correlations are not dropped. They make the estimate
    or a resample non-finite, so they are counted and widen the interval.

    Parameters
    ----------
    library_cells : dict[tuple[float, int], Cell]
        Library sweep, keyed ``(rho, n_lib)``, with ``err_corr`` moments.
    config : StudyConfig
        Study configuration.

    Returns
    -------
    dict
        ``by_noise``: for each ``rho``, ``median_change``, ``ci``, ``level``,
        ``n_states``, ``n_failed_resamples``, ``n_zero_difference``,
        ``verdict``, ``reason`` and ``pass``. Also ``corr_curve[rho][n_lib]``
        (median correlation of each available cell),
        ``zero_variance_corr[rho][n_lib]``, ``threshold``, ``verdict``,
        ``reason`` and ``pass``.

    Raises
    ------
    ValueError
        If the moments of a cell have no ``err_corr``, ``cp_constant`` or
        ``plp_constant``.
    """
    ref = config.reference_horizon
    corr: dict[tuple[float, int], np.ndarray] = {}
    out: dict = {"corr_curve": {}, "zero_variance_corr": {}}
    for rho, n in sorted(library_cells):
        cell = library_cells[(rho, n)]
        m = cell.splits["test"].moments
        if (
            m.err_corr is None
            or m.cp_constant is None
            or m.plp_constant is None
        ):
            raise ValueError(
                f"cell (rho={rho:g}, n_lib={n}) has no err_corr; H2e needs "
                "moments from ensemble_moments"
            )
        col = m.at(ref)
        corr[(rho, n)] = m.err_corr[:, col]
        cp_const, plp_const = m.cp_constant[:, col], m.plp_constant[:, col]
        out["corr_curve"].setdefault(f"{rho:g}", {})[str(n)] = float(
            np.median(corr[(rho, n)])
        )
        out["zero_variance_corr"].setdefault(f"{rho:g}", {})[str(n)] = {
            "cp_constant": int(cp_const.sum()),
            "plp_constant": int(plp_const.sum()),
            "both_constant": int((cp_const & plp_const).sum()),
            "n_nonfinite": int((~np.isfinite(corr[(rho, n)])).sum()),
            "n_states": int(len(cp_const)),
        }
    parts: dict[str, tuple[str, str | None]] = {}
    by_noise: dict = {}
    for rho in H2E_NOISES:
        wanted = [(rho, n) for n in H2E_LIBRARY_SIZES]
        missing = _missing_cells(library_cells, wanted)
        fields, verdict, reason = (
            _unavailable(0.95, missing, "median_change")
            if missing
            else _paired_change(
                corr[wanted[0]],
                corr[wanted[1]],
                config,
                0.95,
                (library_cells[wanted[0]].system, "h2e", f"{rho:g}"),
                "median_change",
                "median",
            )
        )
        by_noise[f"{rho:g}"] = {**fields, **_decision(verdict, reason)}
        parts[f"rho={rho:g}"] = (verdict, reason)
    out["by_noise"] = by_noise
    out["threshold"] = (
        "median per-state change in CP-PLP error correlation at H_ref, n_lib "
        "10^3 to 10^5: 95% CI lower bound > 0 at rho = 1% and 2%"
    )
    out.update(_combined_decision(parts))
    return out


def h2c_state_dependence(
    scores: dict[str, RuleScores],
    calibration: SplitData,
    config: StudyConfig,
    system: str,
) -> dict:
    """Test H2c: A4 beats A2 and the better single forecaster at ``H_ref``.

    H2c is "The closed-form allocator beats a global weight and the better
    single forecaster" (v3, section 2). A0 is CP alone and A1 is PLP alone.
    The calibration split selects the better single forecaster, not the test
    data of the differences. See DEC-0008 A4 (definitions) in
    docs/agent/records/decisions.md. It is the one of A0 and A1 with the
    smaller realized MSE at ``H_ref`` on the evaluation draws of the
    calibration split, against the noise-free truth, as on the test split. A
    tie goes to A0. The result gives the two values as ``calibration_mse``.

    Each decided part uses ``block_bootstrap_counted`` with a new
    ``make_rng(config.seed, system, "bootstrap", "H2c")``. Each part has its
    own new generator, so the index arrays of the parts are identical. A
    shared generator would advance. The failure rule applies. The verdict of
    a part is ``criterion_verdict`` for the band ``(-inf, 0)``, with the upper
    edge open, at 95 % and with the 50-state minimum. Thus a difference with
    the upper bound 0 is not below 0, and it fails. The criterion is
    ``combine_verdicts`` of the two parts (v3, section 7). The top-level
    ``n_failed_resamples`` is the larger count of the two parts.

    ``A4o_minus_A2`` is only reported, with no pass. It is the paired mean
    difference of the squared errors at ``H_ref``, at 95 %, on the same
    states and resamples as the other differences. It uses
    ``block_bootstrap_counted``, so it gives ``n_failed_resamples``. If no
    resample fails, it is bit for bit equal to ``block_bootstrap``.

    Parameters
    ----------
    scores : dict[str, RuleScores]
        Scores of the test split.
    calibration : SplitData
        Calibration split of the core cell, with evaluation draws. Only
        ``evals.cp_err`` and ``evals.plp_err`` at ``H_ref`` are read.
    config : StudyConfig
        Study configuration.
    system : str
        System name, a label of the bootstrap generator.

    Returns
    -------
    dict
        ``best_single``, ``calibration_mse``, and the mean paired differences
        with intervals. ``A4_minus_A2`` and ``A4_minus_<best>`` each have
        ``mean``, ``ci``, ``relative``, ``n_failed_resamples``, ``verdict``,
        ``reason`` and ``pass``. ``A4o_minus_A2`` is only reported. Also the
        ``verdict``, ``reason``, ``pass`` and ``n_failed_resamples`` of the
        criterion.

    Raises
    ------
    ValueError
        If the calibration split has no evaluation draws, does not include
        ``H_ref``, or has a calibration MSE that is not finite.
    """
    evals = calibration.evals
    if evals is None or config.reference_horizon not in evals.horizons:
        raise ValueError(
            "H2c needs calibration evaluation draws that include H_ref"
        )
    col = int(np.nonzero(evals.horizons == config.reference_horizon)[0][0])
    calibration_mse = {
        "A0": float(np.mean(evals.cp_err[:, :, col] ** 2)),
        "A1": float(np.mean(evals.plp_err[:, :, col] ** 2)),
    }
    if not all(np.isfinite(v) for v in calibration_mse.values()):
        raise ValueError(
            f"calibration MSE at H_ref is not finite: {calibration_mse}"
        )
    a4 = scores["A4"].state_mse_ref
    best_single = (
        "A0" if calibration_mse["A0"] <= calibration_mse["A1"] else "A1"
    )
    out = {"best_single": best_single, "calibration_mse": calibration_mse}
    for other in ("A2", best_single):
        diff = a4 - scores[other].state_mse_ref
        boot = block_bootstrap_counted(
            lambda idx: float(np.mean(diff[idx])),
            len(diff),
            config.bootstrap_resamples,
            config.bootstrap_block,
            make_rng(config.seed, system, "bootstrap", "H2c"),
            H1_LEVEL,
        )
        verdict, reason = criterion_verdict(
            boot.estimate,
            boot.lower,
            boot.upper,
            H2C_BAND,
            H2C_CLOSED,
            n_states=len(diff),
        )
        out[f"A4_minus_{other}"] = {
            "mean": boot.estimate,
            "ci": [boot.lower, boot.upper],
            "relative": boot.estimate
            / float(scores[other].state_mse_ref.mean()),
            "n_failed_resamples": boot.n_failed,
            **_decision(verdict, reason),
        }
    parts = {
        name: out[name] for name in ("A4_minus_A2", f"A4_minus_{best_single}")
    }
    out.update(
        _combined_decision(
            {
                name: (part["verdict"], part["reason"])
                for name, part in parts.items()
            }
        )
    )
    out["n_failed_resamples"] = max(
        part["n_failed_resamples"] for part in parts.values()
    )
    diff_o = scores["A4o"].state_mse_ref - scores["A2"].state_mse_ref
    boot = block_bootstrap_counted(
        lambda idx: float(np.mean(diff_o[idx])),
        len(diff_o),
        config.bootstrap_resamples,
        config.bootstrap_block,
        make_rng(config.seed, system, "bootstrap", "H2c"),
        0.95,
    )
    out["A4o_minus_A2"] = {
        "mean": boot.estimate,
        "ci": [boot.lower, boot.upper],
        "level": 0.95,
        "n_failed_resamples": boot.n_failed,
        "relative": boot.estimate / float(scores["A2"].state_mse_ref.mean()),
        "role": "reported",
    }
    return out


def h2d_empirical_comparison(
    scores: dict[str, RuleScores], config: StudyConfig, system: str
) -> dict:
    """Test H2d: the MSE of A4 is within 10 % of the MSE of A3.

    H2d is "The closed form is within 10% of a learned allocator" (v3,
    section 2). Its part (ii) is removed in v3. The statistic is
    ``mean(A4) / mean(A3) - 1`` over states. The verdict uses the 95 %
    interval (``make_rng(config.seed, system, "bootstrap", "H2d")``) for the
    band ``(-inf, 0.10]``, closed at 0.10 (v3: "upper bound <= 0.10"). It
    passes if the upper bound is at most 0.10. It fails if the lower bound is
    above 0.10, and else it is inconclusive, with the 50-state minimum. The
    failure rule applies.

    No single resample value can be equal to 0.10. Near 0.1, the subtraction
    is exact on a multiple of ``2**-52``, and 0.1 is not such a multiple. But
    the interpolated percentile bound can be equal to 0.10, so the code must
    handle the edge.

    Parameters
    ----------
    scores : dict[str, RuleScores]
        Scores of the core test split.
    config : StudyConfig
        Study configuration.
    system : str
        System name, a label of the bootstrap generator.

    Returns
    -------
    dict
        ``in_distribution_excess``, ``ci``, ``n_failed_resamples``,
        ``verdict``, ``reason`` and ``pass``.
    """
    a3, a4 = scores["A3"].state_mse_ref, scores["A4"].state_mse_ref
    boot = block_bootstrap_counted(
        lambda idx: float(a4[idx].mean() / a3[idx].mean() - 1.0),
        len(a3),
        config.bootstrap_resamples,
        config.bootstrap_block,
        make_rng(config.seed, system, "bootstrap", "H2d"),
        H1_LEVEL,
    )
    verdict, reason = criterion_verdict(
        boot.estimate,
        boot.lower,
        boot.upper,
        H2D_BAND,
        (True, True),
        n_states=len(a3),
    )
    return {
        "in_distribution_excess": boot.estimate,
        "ci": [boot.lower, boot.upper],
        "n_failed_resamples": boot.n_failed,
        **_decision(verdict, reason),
    }


def gain_horizon_bound(cell: Cell, config: StudyConfig) -> dict:
    """Compare the horizon gain of the blend with ``ln 2 / (2 Lambda_bar)``.

    The gain is the number of steps that the oracle blend stays accurate past
    the better of the two single forecasters. The result compares it with the
    bound of Theorem P1, with no pass or fail bar (v3, section 2). Thus it has
    no ``pass`` and no ``threshold``. The states must have positive growth,
    uncensored single-forecaster horizons (the error crossed the tolerance)
    and a nonnegative error covariance at the crossing of the better
    forecaster. A *censored* run is still accurate at the cutoff.
    ``n_screened_out`` gives the number of states that each screen excludes.
    The screens overlap, so each count is over all ``n_total_states``, and a
    state can be in more than one. The screen is that of v1: the covariance
    screen is centered and at one horizon. The code does not compute the
    subset that satisfies the hypotheses of Theorem P1 at each horizon, and
    the report row stays marked pending.

    Parameters
    ----------
    cell : Cell
        Core cell.
    config : StudyConfig
        Study configuration.

    Returns
    -------
    dict
        ``fraction_within_bound`` (fraction of states in the bound, with a
        tolerance of +1 step for the discretization), ``n_states`` (the states
        that pass each screen), ``n_total_states``, ``n_screened_out``
        (``growth_nonpositive``, ``censored_single_forecaster``,
        ``negative_covariance``, where a NaN covariance counts as negative),
        and the median and maximum gain in Lyapunov times.
    """
    m = cell.splits["test"].moments
    growth = cell.oracles["test"].growth
    theta = config.primary_threshold
    t_cp, ev_cp = characteristic_horizon(m.sq_cp, m.horizons, cell.noise, theta)
    t_plp, ev_plp = characteristic_horizon(
        m.sq_plp, m.horizons, cell.noise, theta
    )
    t_hyb, _ = characteristic_horizon(
        hybrid_mse(m, oracle_weight(m)), m.horizons, cell.noise, theta
    )
    better = np.maximum(t_cp, t_plp)
    col = np.clip(better - 1, 0, len(m.horizons) - 1)
    rows = np.arange(len(better))
    cov = m.cross[rows, col] - m.mean_cp[rows, col] * m.mean_plp[rows, col]
    ok = (growth > 0) & ev_cp & ev_plp & (cov >= 0)
    gain = (t_hyb - better)[ok]
    bound = np.log(2.0) / (2.0 * growth[ok])
    within = gain <= bound + 1.0
    frac = float(within.mean()) if within.size else float("nan")
    return {
        "fraction_within_bound": frac,
        "n_states": int(ok.sum()),
        "n_total_states": int(len(growth)),
        "n_screened_out": {
            "growth_nonpositive": int((~(growth > 0)).sum()),
            "censored_single_forecaster": int((~(ev_cp & ev_plp)).sum()),
            "negative_covariance": int((~(cov >= 0)).sum()),
        },
        "median_gain_lyapunov": (
            float(np.median(gain)) / config.steps_per_lyapunov
            if gain.size
            else float("nan")
        ),
        "max_gain_lyapunov": (
            float(np.max(gain)) / config.steps_per_lyapunov
            if gain.size
            else float("nan")
        ),
    }


# Research question 3 (RQ3, "compression", v3, section 2): can a few
# regimes of the four conditions carry the weight and the horizon?
def _finite_or_none(value: float) -> float | None:
    """Return ``value`` as a float, or None if it is not finite.

    A degenerate fit is not a number, and JSON writes None as null.
    """
    return float(value) if np.isfinite(value) else None


def h3a_logrank(
    first_regime: np.ndarray,
    durations: np.ndarray,
    events: np.ndarray,
    horizons_km: np.ndarray,
    horizon_target: np.ndarray,
    lt: int,
    chosen_k: int,
) -> dict:
    """Test H3a, "regimes separate forecast horizons" (v3, section 2).

    The states are put in regimes. A log-rank test compares the time to
    failure (the realized horizon) of two groups, with censored runs. The
    test covers many pairs, so Holm's step-down method adjusts the p-values.
    There is one observation per state, the first evaluation draw. The caller
    gives the regime, realized horizon and event flag of that draw, so the
    test does not treat repeated draws of a state as independent.

    The regimes are in the order of their Kaplan-Meier median horizon, with
    ``np.argsort(kind="stable")``. A NaN median (not reached) maps to
    infinity, so it comes last, and ``n_km_not_reached`` counts these
    regimes. A tie goes in regime-index order, so the pairs do not depend on
    the CPU. The family is all ``K_real - 1`` consecutive pairs.

    A pair with an empty regime or a zero log-rank variance
    (``logrank_parts``) is not computed. Its raw p is None, and it enters the
    Holm family at p = 1 (conservative). There is no minimum of states for
    each regime. The full sample of test states needs at least
    ``MIN_STATES`` = 50, else the result is inconclusive with the reason
    ``"n_states < 50"``. ``pass`` needs each pair computed and each adjusted
    p < 0.01 (strict). No equivalence margin is set, so H3a cannot fail. Each
    other result is inconclusive, with the reason. Fewer than two regimes give
    no pair, and the result is inconclusive. See DEC-0008 A3 (verdict guards)
    in docs/agent/records/decisions.md.

    Parameters
    ----------
    first_regime : np.ndarray
        Regime index of each test state at the first draw, shape ``(n,)``.
    durations, events : np.ndarray
        Realized horizon (steps) and event flag of the A5 rule at that draw,
        shape ``(n,)``.
    horizons_km : np.ndarray
        Kaplan-Meier median horizon of each regime (steps), shape
        ``(K_real,)``.
    horizon_target : np.ndarray
        Characteristic horizon of each state (steps), shape ``(n,)``, for the
        reported spread.
    lt : int
        Steps per Lyapunov time.
    chosen_k : int
        The number of regimes that the K rule chose.

    Returns
    -------
    dict
        ``chosen_K``, ``pairs`` (regime indices, in test order),
        ``logrank_p_raw`` (None if not computed), ``logrank_p_holm``,
        ``n_per_regime``, ``n_events_per_regime``,
        ``n_censored_per_regime``, ``n_km_not_reached``, ``n_empty_regimes``,
        ``n_degenerate_pairs``, ``iqr_lt``, ``iqr_lt_mean``, ``threshold``,
        ``verdict``, ``reason`` and ``pass``.

    Notes
    -----
    The counts for each regime are in regime-index order, on the same
    first-draw states and event flags as the test. Events plus censored runs
    equal ``n_per_regime``. They are reported beside the p-values, because the
    test sets no minimum for each regime, and a regime with one event can give
    an extreme p. They enter no decision. ``n_empty_regimes`` counts the
    regimes with no test state. It is independent of ``n_km_not_reached``,
    which counts the regimes with a Kaplan-Meier median (from the calibration
    split) that is not reached. ``n_degenerate_pairs`` counts the pairs with a
    log-rank variance of 0, which are not computed. ``logrank_test`` would
    return p = 1 for them. A pair with an empty regime is not in this count.
    ``iqr_lt`` is the interquartile range of the characteristic horizon of
    each regime, in Lyapunov times (None for fewer than 2 states).
    ``iqr_lt_mean`` is their mean, weighted by regime size (the old
    ``mean_iqr_lyapunov``, None if no regime has 2 states).
    """
    n_regimes = len(horizons_km)
    n_states = len(first_regime)
    counts = [int(np.sum(first_regime == k)) for k in range(n_regimes)]
    # The events and the censored states of each regime, reported beside the
    # p-values. Only reported: no code below uses them.
    events_per_regime = [
        int(np.count_nonzero(events[first_regime == k]))
        for k in range(n_regimes)
    ]
    censored_per_regime = [c - e for c, e in zip(counts, events_per_regime)]
    iqr: list[float | None] = []
    for k in range(n_regimes):
        members = first_regime == k
        if members.sum() >= 2:
            q75, q25 = np.percentile(horizon_target[members] / lt, [75, 25])
            iqr.append(float(q75 - q25))
        else:
            iqr.append(None)
    n_empty_regimes = int(sum(c == 0 for c in counts))
    spread = [(v, c) for v, c in zip(iqr, counts) if v is not None]
    iqr_mean = (
        float(
            np.average([v for v, _ in spread], weights=[c for _, c in spread])
        )
        if spread
        else None
    )

    order = np.argsort(np.nan_to_num(horizons_km, nan=np.inf), kind="stable")
    pairs = [(int(a), int(b)) for a, b in zip(order[:-1], order[1:])]
    raw: list[float | None] = []
    why: list[str] = []
    n_degenerate_pairs = 0
    for a, b in pairs:
        in_a, in_b = first_regime == a, first_regime == b
        if not (in_a.any() and in_b.any()):
            raw.append(None)
            why.append(f"pair ({a}, {b}): empty regime")
        elif (
            logrank_parts(
                durations[in_a], events[in_a], durations[in_b], events[in_b]
            )[1]
            <= 0
        ):
            raw.append(None)
            why.append(f"pair ({a}, {b}): zero log-rank variance")
            n_degenerate_pairs += 1
        else:
            raw.append(
                logrank_test(
                    durations[in_a], events[in_a], durations[in_b], events[in_b]
                )
            )
    adjusted = (
        holm_adjust([1.0 if p is None else p for p in raw]) if pairs else []
    )
    decided = bool(pairs) and not why
    if (
        n_states < MIN_STATES
    ):  # the minimum applies to the full sample, not to each regime
        verdict, reason = "inconclusive", f"n_states < {MIN_STATES}"
    elif decided and max(adjusted) < H3A_ALPHA:
        verdict, reason = "pass", None
    elif not pairs:
        verdict, reason = (
            "inconclusive",
            "fewer than two regimes: no pair to test",
        )
    elif why:
        verdict, reason = "inconclusive", "; ".join(why)
    else:
        verdict, reason = "inconclusive", (
            f"largest Holm-adjusted p {max(adjusted):.3g} " f">= {H3A_ALPHA}"
        )
    return {
        "chosen_K": chosen_k,
        "pairs": [list(pair) for pair in pairs],
        "logrank_p_raw": raw,
        "logrank_p_holm": adjusted,
        "n_per_regime": counts,
        "n_events_per_regime": events_per_regime,
        "n_censored_per_regime": censored_per_regime,
        "n_km_not_reached": int(np.isnan(horizons_km).sum()),
        "n_empty_regimes": n_empty_regimes,
        "n_degenerate_pairs": n_degenerate_pairs,
        "iqr_lt": iqr,
        "iqr_lt_mean": iqr_mean,
        "threshold": (
            "all Holm-adjusted log-rank p between consecutive regimes < "
            f"{H3A_ALPHA}"
        ),
        **_decision(verdict, reason),
    }


def _h3b_trees(
    seed: int,
) -> tuple[DecisionTreeRegressor, DecisionTreeRegressor]:
    """Return the weight tree and the horizon tree of H3b, each with 8 leaves.

    ``max_leaf_nodes = 8`` is fixed, so the estimand does not depend on the
    number of regimes K that the data choose. See DEC-0008 A3 (verdict guards)
    in docs/agent/records/decisions.md.

    Parameters
    ----------
    seed : int
        Master seed.

    Returns
    -------
    tuple of DecisionTreeRegressor
        The weight tree and the horizon tree, not fitted.
    """
    return (
        DecisionTreeRegressor(
            max_leaf_nodes=H3B_LEAVES,
            random_state=sklearn_seed(seed, "h3b-weight-tree"),
        ),
        DecisionTreeRegressor(
            max_leaf_nodes=H3B_LEAVES,
            random_state=sklearn_seed(seed, "h3b-horizon-tree"),
        ),
    )


def _state_rows(idx: np.ndarray, n_draws: int) -> np.ndarray:
    """Return the rows of the flat ``(n * E, p)`` profile of the states ``idx``.

    State ``i`` has the rows ``i * E, ..., i * E + E - 1``: all of its ``E``
    draws. The rows of ``idx`` are concatenated in the order of ``idx``, so a
    resample keeps the draws of a state together.

    Parameters
    ----------
    idx : np.ndarray
        State indices.
    n_draws : int
        Number of draws ``E`` of each state.

    Returns
    -------
    np.ndarray
        Row indices, shape ``(len(idx) * E,)``.
    """
    return (idx[:, None] * n_draws + np.arange(n_draws)).ravel()


def h3b_importances(
    con_profile: np.ndarray,
    w_target: np.ndarray,
    curvature_ref: np.ndarray,
    t_target: np.ndarray,
    config: StudyConfig,
    system: str,
) -> dict:
    """Test H3b, "instability sets the horizon, not the weight" (v3, section 2).

    A regression tree splits the states into groups at thresholds of the
    profile columns. The *impurity importance* of a column is its share of the
    total error reduction of the splits. H3b requires that ``Lambda_tilde`` is
    important for the horizon, but not for the weight. Two trees with
    ``max_leaf_nodes = 8`` fit the deployable profiles of the construction
    states. The fixed count keeps the estimand independent of K. The weight
    tree fits ``w*(H_ref)`` with the curvature ``c`` at ``H_ref`` as the sample
    weight (the curvature-weighted regret of Theorem P3(a),
    proposal_and_methods_v3.md). The horizon tree fits ``ln T``, with no
    weights. The ``E`` draws of a state share its target. The point estimate
    is the fit on all data. See DEC-0008 A3 (verdict guards) in
    docs/agent/records/decisions.md.

    The interval is a moving-block bootstrap of the construction states, at
    95 %, with ``make_rng(config.seed, system, "h3b-bootstrap")``. All draws of
    a state stay together, and each resample fits both trees again, with the
    curvature of the resampled rows. The intervals are percentile intervals.
    The importances are in [0, 1], and under the hypothesis the weight
    importance is at the bound 0, where a basic interval is anti-conservative.
    The intervals take the fitted proxies as fixed. Their coverage is not
    sure, because the split column can change between resamples. For this
    reason, the result gives ``stability``. The parts are:

    * ``weight_lambda``: the importance of ``Lambda_tilde`` in the weight
      tree. It passes if and only if the interval is in [0, 0.2).
    * ``D``: ``imp_t(Lambda_tilde)`` minus the largest ``imp_t`` of the other
      columns, from the joint importance vector of each resample. It passes if
      and only if the lower bound is above 0 (strict).
    * ``stability``: the fraction of the ``B`` resamples with ``D > 0``
      (strict). A failed resample and ``D = 0`` count as "not first".

    A tree with one leaf has no split. Its importances are 0/0, so they cannot
    be computed, and they are not zero. ``tree_.n_leaves == 1`` finds such a
    fit. In a resample, the failure rule applies. A degenerate fit on all data
    makes that part inconclusive. ``pass`` needs both parts to pass.

    Parameters
    ----------
    con_profile : np.ndarray
        Deployable profile of the construction states, shape ``(n, E, 4)``
        for ``n`` states and ``E`` draws, in time order.
    w_target, curvature_ref, t_target : np.ndarray
        ``w*(H_ref)`` (dimensionless), the curvature ``c`` at ``H_ref``
        (squared error units) and ``ln T`` (log of steps) of each state,
        shape ``(n,)``.
    config : StudyConfig
        Study configuration: seed and bootstrap settings.
    system : str
        System name, a label of the bootstrap generator.

    Returns
    -------
    dict
        ``weight_lambda``, ``D``, ``stability``, ``weight_tree_importance``
        and ``horizon_tree_importance`` (vectors of the fit on all data, keyed
        by column, None if degenerate), ``degenerate_fits``,
        ``nan_resamples``, ``n_states``, ``n_resamples``, ``max_leaf_nodes``,
        ``threshold``, ``verdict``, ``reason`` and ``pass``.

    Raises
    ------
    ValueError
        If the shapes disagree, or the profile does not have
        ``len(PROFILE_NAMES)`` columns.
    """
    n_states, n_draws, n_coords = con_profile.shape
    if n_coords != len(PROFILE_NAMES) or any(
        a.shape != (n_states,) for a in (w_target, curvature_ref, t_target)
    ):
        raise ValueError(
            f"H3b needs a profile (n, E, {len(PROFILE_NAMES)}) and three (n,) "
            f"targets; got {con_profile.shape}, {w_target.shape}, "
            f"{curvature_ref.shape}, {t_target.shape}"
        )
    flat = con_profile.reshape(-1, n_coords)
    lam = PROFILE_NAMES.index("lambda_tilde")
    others = np.array([j for j in range(n_coords) if j != lam])

    def importances(idx: np.ndarray) -> np.ndarray:
        """Return the importances of the two trees fit on the states ``idx``."""
        rows = _state_rows(idx, n_draws)
        tree_w, tree_t = _h3b_trees(config.seed)
        tree_w.fit(
            flat[rows],
            np.repeat(w_target[idx], n_draws),
            sample_weight=np.repeat(curvature_ref[idx], n_draws),
        )
        tree_t.fit(flat[rows], np.repeat(t_target[idx], n_draws))
        failed = np.full(
            n_coords, np.nan
        )  # a single-leaf tree has no importance (0/0)
        return np.concatenate(
            [
                (
                    tree_w.feature_importances_
                    if tree_w.tree_.n_leaves > 1
                    else failed
                ),
                (
                    tree_t.feature_importances_
                    if tree_t.tree_.n_leaves > 1
                    else failed
                ),
            ]
        )

    point, values = bootstrap_values(
        importances,
        n_states,
        config.bootstrap_resamples,
        config.bootstrap_block,
        make_rng(config.seed, system, "h3b-bootstrap"),
    )
    imp_w, imp_t = point[:n_coords], point[n_coords:]
    d_values = values[:, n_coords + lam] - values[:, n_coords + others].max(
        axis=1
    )
    d_point = imp_t[lam] - imp_t[others].max()
    w_lo, w_hi, w_failed = percentile_interval(values[:, lam], 0.95)
    d_lo, d_hi, d_failed = percentile_interval(d_values, 0.95)
    parts = {
        "weight_lambda": criterion_verdict(
            imp_w[lam], w_lo, w_hi, (0.0, 0.2), (True, False), n_states=n_states
        ),
        "D": criterion_verdict(
            d_point, d_lo, d_hi, (0.0, np.inf), (False, True), n_states=n_states
        ),
    }
    degenerate_point = {
        "weight_tree": bool(np.isnan(imp_w).all()),
        "horizon_tree": bool(np.isnan(imp_t).all()),
    }
    for name, tree in (("weight_lambda", "weight_tree"), ("D", "horizon_tree")):
        verdict, reason = parts[name]
        if reason == "not computable" and degenerate_point[tree]:
            parts[name] = (
                verdict,
                f"not computable: degenerate full-data fit ({tree} has a "
                "single leaf)",
            )
    stability = (
        float(np.count_nonzero(d_values > 0.0) / len(d_values))
        if len(d_values)
        else None
    )
    out = {
        "weight_lambda": {
            "importance": _finite_or_none(imp_w[lam]),
            "ci": [w_lo, w_hi],
            "level": 0.95,
            "band": [0.0, 0.2],
            "n_failed_resamples": w_failed,
            **_decision(*parts["weight_lambda"]),
        },
        "D": {
            "value": _finite_or_none(d_point),
            "ci": [d_lo, d_hi],
            "level": 0.95,
            "n_failed_resamples": d_failed,
            **_decision(*parts["D"]),
        },
        "stability": stability,
        "weight_tree_importance": {
            n: _finite_or_none(v) for n, v in zip(PROFILE_NAMES, imp_w)
        },
        "horizon_tree_importance": {
            n: _finite_or_none(v) for n, v in zip(PROFILE_NAMES, imp_t)
        },
        "degenerate_fits": {
            "weight_tree": int(
                np.isnan(values[:, :n_coords]).any(axis=1).sum()
            ),
            "horizon_tree": int(
                np.isnan(values[:, n_coords:]).any(axis=1).sum()
            ),
            "full_data": degenerate_point,
        },
        "nan_resamples": int(np.isnan(values).any(axis=1).sum()),
        "n_states": int(n_states),
        "n_resamples": int(len(values)),
        "max_leaf_nodes": H3B_LEAVES,
        "threshold": (
            "weight tree: Lambda_tilde importance interval inside [0, 0.2); "
            "horizon tree: D = importance(Lambda_tilde) - max(other "
            "importances) lower bound > 0"
        ),
    }
    out.update(_combined_decision(parts))
    return out


def h3c_ratio(
    a5_state_mse: np.ndarray,
    a4_state_mse: np.ndarray,
    config: StudyConfig,
    system: str,
) -> dict:
    """Test H3c (primary): the cost of regimes, ``mean(A5) / mean(A4)``.

    H3c is "A few regimes cost almost nothing against the closed form" (v3,
    section 2). A5 uses the discrete regimes, and A4 uses the closed-form
    weights. The statistic, at ``H_ref``, is a ratio of means. The numerator
    and the denominator use the same block index array, so the ratio is
    paired on states. The level is ``1 - 0.05/3``, and the generator is
    ``make_rng(config.seed, system, "h3c-ratio")``. It passes if and only if
    the upper bound is at most 1.05 (closed). The failure rule applies. The
    interval takes the fitted A4 and A5 as fixed.

    Parameters
    ----------
    a5_state_mse, a4_state_mse : np.ndarray
        Realized squared error of each state at ``H_ref`` for A5 and A4, shape
        ``(n,)`` (squared error units).
    config : StudyConfig
        Study configuration.
    system : str
        System name, a label of the bootstrap generator.

    Returns
    -------
    dict
        ``A5_over_A4_mse``, ``ci``, ``ci_mc_se``, ``level``, ``n_states``,
        ``n_failed_resamples``, ``threshold``, ``verdict``, ``reason`` and
        ``pass``.

    Raises
    ------
    ValueError
        If the two arrays are not 1-D with the same shape.
    """
    if a5_state_mse.shape != a4_state_mse.shape or a5_state_mse.ndim != 1:
        raise ValueError(
            "need two (n,) arrays; "
            f"got {a5_state_mse.shape}, {a4_state_mse.shape}"
        )
    # The body of block_bootstrap_counted (same seed, bit for bit the same),
    # to keep the resample values for ci_mc_se.
    point, values = bootstrap_values(
        lambda idx: float(a5_state_mse[idx].mean() / a4_state_mse[idx].mean()),
        len(a5_state_mse),
        config.bootstrap_resamples,
        config.bootstrap_block,
        make_rng(config.seed, system, "h3c-ratio"),
    )
    lower, upper, n_failed = percentile_interval(values, PRIMARY_LEVEL)
    verdict, reason = criterion_verdict(
        float(point),
        lower,
        upper,
        (-np.inf, H3C_BOUND),
        (True, True),
        n_states=len(a5_state_mse),
    )
    return {
        "A5_over_A4_mse": _finite_or_none(float(point)),
        "ci": [lower, upper],
        "ci_mc_se": list(
            endpoint_mc_error(values, PRIMARY_LEVEL)
        ),
        "level": PRIMARY_LEVEL,
        "n_states": int(len(a5_state_mse)),
        "n_failed_resamples": n_failed,
        "threshold": H3C_BOUND,
        **_decision(verdict, reason),
    }


def h3_regimes(
    cell: Cell,
    rules: FittedRules,
    scores: dict[str, RuleScores],
    config: StudyConfig,
) -> dict:
    """Test H3a to H3c and give the regime curve.

    The three tests are sufficiency, structure and the cost of regimes.

    Parameters
    ----------
    cell : Cell
        Core cell.
    rules : FittedRules
        Fitted rules, with the regime maps.
    scores : dict[str, RuleScores]
        Test scores, for H3a and H3c.
    config : StudyConfig
        Study configuration.

    Returns
    -------
    dict
        Results of H3a (:func:`h3a_logrank`), H3b (:func:`h3b_importances`)
        and H3c (:func:`h3c_ratio`), and the reported ``regime_curve``: the
        regret ratio and the realized number of regimes for each requested
        ``K``.
    """
    test = cell.splits["test"]
    m, ev = test.moments, test.evals
    col = config.reference_horizon - 1
    lt = config.steps_per_lyapunov
    profile = deployable_profile(ev, rules.proxies, cell.noise, lt)
    curve = {
        k: regime_regret(rmap, profile, m, col)[1]
        for k, rmap in rules.regimes.items()
    }
    realized = {k: rmap.n_regimes for k, rmap in rules.regimes.items()}

    chosen = rules.chosen_regimes
    rmap = rules.regimes[chosen]
    regime = rmap.assign(profile)
    t_state = state_horizon_target(m, cell.noise, config.primary_threshold)
    a5 = scores["A5"]
    h3a = h3a_logrank(
        regime[:, 0],
        a5.durations[:, 0],
        a5.events[:, 0],
        rmap.horizons_km,
        t_state,
        lt,
        chosen,
    )

    regime_curve = {
        "regret_ratio_by_K": {str(k): v for k, v in curve.items()},
        "realized_K": {str(k): v for k, v in realized.items()},
    }

    con = cell.splits["construction"]
    con_profile = deployable_profile(con.evals, rules.proxies, cell.noise, lt)
    h3b = h3b_importances(
        con_profile,
        oracle_weight(con.moments)[:, col],
        curvature(con.moments)[:, col],
        np.log(
            state_horizon_target(
                con.moments, cell.noise, config.primary_threshold
            )
        ),
        config,
        cell.system,
    )

    h3c = h3c_ratio(
        scores["A5"].state_mse_ref,
        scores["A4"].state_mse_ref,
        config,
        cell.system,
    )
    out = {"H3a": h3a, "H3b": h3b, "H3c": h3c, "regime_curve": regime_curve}
    check_keys(out)
    return out


# Reported results with no verdict: oracle recovery, score summaries and
# the data of the figures.
def oracle_recovery(scores: dict[str, RuleScores], config: StudyConfig) -> dict:
    """Return the fraction of the oracle gain over A2 that a rule keeps.

    The value 1 means that the deployable rule equals the oracle. The value 0
    means that it is not better than A2. The value is NaN if the oracle has no
    gain.

    Parameters
    ----------
    scores : dict[str, RuleScores]
        Scores of each rule.
    config : StudyConfig
        Study configuration: the reference horizon.

    Returns
    -------
    dict
        ``A4_vs_A4o``, ``A5_vs_Astar``, ``A4_vs_Astar`` (dimensionless) and
        ``mse_at_href``, the MSE of each rule at ``H_ref``.
    """
    ref = config.reference_horizon - 1
    mse = {k: float(v.mse[ref]) for k, v in scores.items()}

    def gain(rule: str, oracle: str) -> float:
        """Return the fraction of ``rule`` against ``oracle``, or NaN."""
        denom = mse["A2"] - mse[oracle]
        return (mse["A2"] - mse[rule]) / denom if denom > 0 else float("nan")

    return {
        "A4_vs_A4o": gain("A4", "A4o"),
        "A5_vs_Astar": gain("A5", "A*"),
        "A4_vs_Astar": gain("A4", "A*"),
        "mse_at_href": mse,
    }


def summarize_scores(
    scores: dict[str, RuleScores], horizons: np.ndarray, config: StudyConfig
) -> dict:
    """Return a JSON summary of the rule scores at the evaluation horizons.

    Parameters
    ----------
    scores : dict[str, RuleScores]
        Scores of each rule.
    horizons : np.ndarray
        Horizons of the score arrays (steps).
    config : StudyConfig
        Study configuration: the evaluation horizons.

    Returns
    -------
    dict
        For each rule: ``mse``, ``regret`` (keyed by horizon in LT),
        ``agreement_href``, ``km_median_lyapunov``, ``rmst_lyapunov`` and
        ``mse_href``.
    """
    cols = [
        int(np.nonzero(horizons == h)[0][0])
        for h in config.eval_horizons
        if h in horizons
    ]
    labels = [
        f"{lt:g}LT"
        for h, lt in zip(config.eval_horizons, config.eval_horizons_lyapunov)
        if h in horizons
    ]
    ref = int(np.nonzero(horizons == config.reference_horizon)[0][0])
    return {
        k: {
            "mse": dict(zip(labels, v.mse[cols].tolist())),
            "regret": dict(zip(labels, v.regret[cols].tolist())),
            "agreement_href": v.agreement,
            "km_median_lyapunov": v.km_median,
            "rmst_lyapunov": v.rmst,
            "mse_href": float(v.mse[ref]),
        }
        for k, v in scores.items()
    }


def weight_profiles(cell: Cell, config: StudyConfig) -> dict:
    """Return the median and quartiles of the oracle weight at each horizon.

    The figures use these values.

    Parameters
    ----------
    cell : Cell
        Cell of the test states.
    config : StudyConfig
        Study configuration.

    Returns
    -------
    dict
        ``horizons`` (steps), ``median``, ``q25`` and ``q75`` (dimensionless).
    """
    m = cell.splits["test"].moments
    w = oracle_weight(m)
    return {
        "horizons": m.horizons.tolist(),
        "median": np.median(w, axis=0).tolist(),
        "q25": np.percentile(w, 25, axis=0).tolist(),
        "q75": np.percentile(w, 75, axis=0).tolist(),
    }


def km_curves(scores: dict[str, RuleScores], horizon_max: int) -> dict:
    """Return the Kaplan-Meier survival curve of the horizons of each rule.

    A Kaplan-Meier curve estimates the fraction of forecasts that are still
    accurate at each horizon, with censored runs. The figures use these
    curves.

    Parameters
    ----------
    scores : dict[str, RuleScores]
        Scores of each rule. A rule with no durations is left out.
    horizon_max : int
        Last horizon of the curves (steps).

    Returns
    -------
    dict
        The survival values of each rule (dimensionless).
    """
    return {
        k: kaplan_meier(v.durations, v.events, horizon_max).survival.tolist()
        for k, v in scores.items()
        if v.durations.size
    }
