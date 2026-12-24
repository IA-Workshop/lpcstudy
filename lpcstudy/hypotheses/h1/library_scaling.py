"""Test H1a: a larger library gives a closer past example."""

from __future__ import annotations

import warnings

import numpy as np
from scipy.optimize import OptimizeWarning, curve_fit

from lpc.conditions.local_dimension import inverse_dimension
from lpc.randomness import make_rng
from lpcstudy.config import StudyConfig
from lpcstudy.hypotheses.criteria import H1_LEVEL
from lpcstudy.records import Cell
from lpcstudy.statistics.bootstrap import bootstrap_values
from lpcstudy.statistics.intervals import percentile_interval
from lpcstudy.statistics.verdicts import combine_verdicts, criterion_verdict

# The pre-registered bands. Each band is (lower, upper) for the interval of
# a statistic. If an edge is closed, an interval that touches it is inside.
# The closed or open edges are part of the rule.
#
# H1a band on the ratio (1/d_fit) / (1/d_LB), closed (dimensionless).
H1A_BAND = (0.75, 1.25)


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
    (:func:`lpc.conditions.local_dimension.inverse_dimension`). This mean is
    exactly unbiased for ``1/d``. The median of ``S / (k - 1)`` has a bias of
    -1.7 %, and the old reference ``1 / median(local_dim)`` has a bias of +3.7
    %.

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
    than ``verdicts.MIN_STATES`` (50) states stay, the verdict is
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
