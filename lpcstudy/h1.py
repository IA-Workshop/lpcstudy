"""Hypotheses H1a to H1d: how the errors scale.

H1a is the scaling of the analog seed error with the library size, H1b the
growth of a seed error, H1c the horizon law, and H1d the rank correlations of
the deployable proxies. See :mod:`lpcstudy.criteria` for the result format.
"""

from __future__ import annotations

import warnings

import numpy as np
from scipy.optimize import OptimizeWarning, curve_fit

from .config import StudyConfig
from .criteria import H1_LEVEL, _boot, _decision
from .data import make_rng
from .oracle import characteristic_horizon, inverse_dimension
from .records import Cell, FittedRules
from .statistics import (
    block_bootstrap_counted,
    bootstrap_values,
    combine_verdicts,
    criterion_verdict,
    ols_slope,
    percentile_interval,
    spearman,
)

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
    local_dim = _shared_dimension(library_cells)
    inverse_all = inverse_dimension(local_dim)
    seed_sq = _seed_errors(library_cells, noises, sizes, len(local_dim))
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
    for sq in seed_sq.values():
        finite &= np.all(np.isfinite(sq), axis=1)
    keep = np.flatnonzero(finite)  # time order; one state set for every rho
    inverse = inverse_all[keep]
    system = next(iter(library_cells.values())).system
    parts = {
        f"{rho:g}": _scaling_part(
            sq[keep],
            inverse,
            sizes,
            config,
            make_rng(config.seed, system, "bootstrap", "H1a", f"{rho:g}"),
        )
        for rho, sq in seed_sq.items()
    }
    verdict = combine_verdicts(v["verdict"] for v in parts.values())
    return {
        "inverse_dim_reference": (
            float(inverse.mean()) if len(keep) else float("nan")
        ),
        "reference_estimator": (
            "mean over states of S/(k-1), S = sum_j ln(T_k/T_j), k = 20 "
            "(Levina-Bickel with the k-1 normalization; exactly unbiased for "
            "1/d under the Poisson law)"
        ),
        "n_states": int(len(keep)),
        "n_excluded_nonfinite": int(len(local_dim) - len(keep)),
        "band": list(H1A_BAND),
        "level": H1_LEVEL,
        "by_noise": parts,
        "verdict": verdict,
        "reason": (
            "; ".join(
                f"rho={k}: {v['reason']}"
                for k, v in parts.items()
                if v["verdict"] == "inconclusive"
            )
            if verdict == "inconclusive"
            else None
        ),
        "pass": bool(verdict == "pass"),
    }


def _shared_dimension(
    library_cells: dict[tuple[float, int], Cell],
) -> np.ndarray:
    """Return the local dimension per state, which every cell must share."""
    local_dim = library_cells[min(library_cells)].oracles["test"].local_dim
    for key, cell in library_cells.items():
        if not np.array_equal(
            cell.oracles["test"].local_dim, local_dim, equal_nan=True
        ):
            raise ValueError(
                f"cell {key} has a different local_dim: the library cells "
                f"must share the test-sweep states"
            )
    return local_dim


def _seed_errors(
    library_cells: dict[tuple[float, int], Cell],
    noises: list[float],
    sizes: np.ndarray,
    n_states: int,
) -> dict[float, np.ndarray]:
    """Return the squared analog seed errors ``(n, sizes)`` per noise level."""
    seed_sq = {}
    for rho in noises:
        cells = [library_cells[(rho, int(n))] for n in sizes]
        seed_sq[rho] = np.column_stack(
            [cell.splits["test"].moments.analog_seed**2 for cell in cells]
        )
        if len(seed_sq[rho]) != n_states:
            raise ValueError(
                f"rho={rho:g}: {len(seed_sq[rho])} seed errors for {n_states} "
                f"local dimensions"
            )
    return seed_sq


def _scaling_part(
    seed_sq: np.ndarray,
    inverse: np.ndarray,
    sizes: np.ndarray,
    config: StudyConfig,
    rng: np.random.Generator,
) -> dict:
    """Return the H1a fit, its intervals and its verdict at one noise level."""
    n_states = len(seed_sq)
    if n_states:
        point, values = bootstrap_values(
            lambda idx: _median_fit_stats(seed_sq, inverse, sizes, idx),
            n_states,
            config.bootstrap_resamples,
            config.bootstrap_block,
            rng,
        )
        ratio_lo, ratio_hi, n_failed = percentile_interval(
            values[:, 0], H1_LEVEL
        )
        inv_lo, inv_hi, _ = percentile_interval(values[:, 1], H1_LEVEL)
        medians = np.median(seed_sq, axis=0)
    else:
        point = np.array([np.nan, np.nan, np.nan, 0.0, 0.0])
        values = np.zeros((0, 5))
        ratio_lo = ratio_hi = inv_lo = inv_hi = float("nan")
        n_failed, medians = 0, np.full(len(sizes), np.nan)
    verdict, reason = criterion_verdict(
        float(point[0]), ratio_lo, ratio_hi, H1A_BAND, n_states=n_states
    )
    return {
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
