"""Test H1a: a larger library gives a closer past example.

The analog forecaster (CP) looks up similar past states in a library of
``n_lib`` points. Theory gives a CP seed error that falls as
``n_lib^(-1/d)``, with ``d`` the local dimension of the attractor. H1a fits
``eps_s^2 ~ b^2 n_lib^(-2/d) + f^2`` and compares the fitted ``1/d`` with the
Levina-Bickel estimate, a standard estimator of the local dimension. The
floor ``f`` is an error that more data cannot remove. It is only reported.

See DEC-0008 A4 (definitions) in docs/agent/records/decisions.md.
"""

from __future__ import annotations

import warnings
from dataclasses import dataclass

import numpy as np
from scipy.optimize import OptimizeWarning, curve_fit

from lpc.conditions.local_dimension import inverse_dimension
from lpc.randomness import make_rng
from lpcstudy.config import StudyConfig
from lpcstudy.hypotheses.criteria import (
    H1_LEVEL,
    combined_decision,
    interval_block,
)
from lpcstudy.records import Cell
from lpcstudy.statistics.bootstrap import bootstrap_values
from lpcstudy.statistics.verdicts import criterion_verdict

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

    Parameters
    ----------
    log_n : np.ndarray
        ``ln n``, with ``n`` the library size (points).
    log_c2, exponent, log_f2 : float
        ``ln c^2``, the exponent ``b = 2/d`` and ``ln f^2``.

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

    The solver keeps ``2/d`` in ``H1A_EXPONENT_BOUNDS`` with no warning, so a
    result at a bound is a constrained estimate. If the fit does not converge,
    both values are NaN.

    ``curve_fit`` warns (``OptimizeWarning``) if it cannot estimate the
    covariance of the three parameters: for three library sizes or fewer, as
    in the smoke preset. The covariance is not used.

    Parameters
    ----------
    sizes : np.ndarray
        Library sizes ``n_lib`` (points).
    mean_sq : np.ndarray
        Squared seed error at each size (squared error units).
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

    The arrays are those of :class:`_SeedTable`. The fit uses the median over
    states, which is robust to heavy tails.

    Returns
    -------
    np.ndarray
        The ratio of the fitted ``1/d`` to the mean of ``inverse_dim[rows]``,
        the fitted ``1/d``, ``f^2``, 1.0 if ``2/d`` is at a bound, and the
        number of covariance warnings. The first three are NaN if there is no
        fit, so the caller counts a failed resample. A reference that is not
        positive gives a NaN ratio. The last two are never NaN.
    """
    medians = np.median(seed_sq[rows], axis=0)
    two_over_d, floor_sq, n_warnings = float("nan"), float("nan"), 0
    if np.all(np.isfinite(medians) & (medians > 0)):
        two_over_d, floor_sq, n_warnings = _counted_fit(sizes, medians)
    fitted = two_over_d / 2.0
    reference = float(inverse_dim[rows].mean())
    comparable = np.isfinite(fitted) and reference > 0
    ratio = fitted / reference if comparable else float("nan")
    return np.array(
        [
            ratio,
            fitted,
            floor_sq,
            float(_is_at_bound(two_over_d)),
            float(n_warnings),
        ]
    )


def _counted_fit(
    sizes: np.ndarray, medians: np.ndarray
) -> tuple[float, float, int]:
    """Return ``2/d``, ``f^2`` and the number of covariance warnings.

    ``curve_fit`` raises ``ValueError`` for non-finite residuals. The fit is
    then NaN.
    """
    two_over_d, floor_sq = float("nan"), float("nan")
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        try:
            two_over_d, floor_sq = _fit_seed_law(sizes, medians)
        except ValueError:
            pass
    return two_over_d, floor_sq, _count_covariance_warnings(caught)


def _count_covariance_warnings(caught: list[warnings.WarningMessage]) -> int:
    """Count each ``OptimizeWarning``, and issue each other warning again."""
    n_warnings = 0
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
    return n_warnings


def _is_at_bound(two_over_d: float) -> bool:
    """Return True if a finite ``2/d`` is at a bound of the solver."""
    distance = min(abs(two_over_d - bound) for bound in H1A_EXPONENT_BOUNDS)
    return bool(np.isfinite(two_over_d) and distance <= H1A_BOUND_TOL)


def h1a_library_scaling(
    library_cells: dict[tuple[float, int], Cell],
    config: StudyConfig,
    capture: dict | None = None,
) -> dict:
    """Test H1a: the CP seed shrinks with the library size.

    H1a is "The analog seed shrinks with library size as nearest-neighbor
    theory predicts" (v3, section 2). Each noise level must pass (v3, section
    7). All levels use the same states.

    Parameters
    ----------
    library_cells : dict[tuple[float, int], Cell]
        Cells keyed by ``(rho, n_lib)``, all on the same test-sweep states.
    config : StudyConfig
        Study configuration.
    capture : dict, optional
        State dump. It receives references to the arrays of
        :func:`_dump_arrays`. The caller copies them. No value flows back.
    """
    noises = sorted({k[0] for k in library_cells})
    sizes = np.array(sorted({k[1] for k in library_cells}), dtype=float)
    local_dim = _shared_dimension(library_cells)
    inverse_all = inverse_dimension(local_dim)
    seed_sq = _seed_errors(library_cells, noises, sizes, len(local_dim))
    if capture is not None:
        capture.update(_dump_arrays(sizes, local_dim, inverse_all, seed_sq))
    keep = _finite_states(inverse_all, seed_sq)
    inverse = inverse_all[keep]
    system = next(iter(library_cells.values())).system
    parts = {}
    for rho, sq in seed_sq.items():
        rng = make_rng(config.seed, system, "bootstrap", "H1a", f"{rho:g}")
        table = _SeedTable(sq[keep], inverse, sizes)
        parts[f"{rho:g}"] = _scaling_part(table, config, rng)
    return {
        "inverse_dim_reference": (
            float(inverse.mean()) if len(keep) else float("nan")
        ),
        "reference_estimator": REFERENCE_ESTIMATOR,
        "n_states": int(len(keep)),
        "n_excluded_nonfinite": int(len(local_dim) - len(keep)),
        "band": list(H1A_BAND),
        "level": H1_LEVEL,
        "by_noise": parts,
        **combined_decision(
            {
                f"rho={rho}": (part["verdict"], part["reason"])
                for rho, part in parts.items()
            }
        ),
    }


REFERENCE_ESTIMATOR = (
    "mean over states of S/(k-1), S = sum_j ln(T_k/T_j), k = 20 "
    "(Levina-Bickel with the k-1 normalization; exactly unbiased for "
    "1/d under the Poisson law)"
)
"""Text of the result that names the reference ``1/d_LB``.

The median of ``S / (k - 1)`` has a bias of -1.7 %, and the old reference
``1 / median(local_dim)`` has a bias of +3.7 %.
"""


@dataclass(frozen=True)
class _SeedTable:
    """Hold the data of the H1a fit at one noise level.

    Attributes
    ----------
    seed_sq : np.ndarray
        Squared CP seed error, shape ``(states, sizes)`` (squared error
        units).
    inverse_dim : np.ndarray
        Levina-Bickel estimate of ``1/d`` of each state (dimensionless).
    sizes : np.ndarray
        Library sizes (points).
    """

    seed_sq: np.ndarray
    inverse_dim: np.ndarray
    sizes: np.ndarray


def _dump_arrays(
    sizes: np.ndarray,
    local_dim: np.ndarray,
    inverse_dim: np.ndarray,
    seed_sq: dict[float, np.ndarray],
) -> dict[str, np.ndarray]:
    """Return the arrays of the state dump, before the finite filter.

    ``rho=<g>/seed_sq`` has the shape ``(states, sizes)``.
    """
    return {
        "noise_levels": np.array(list(seed_sq)),
        "n_lib": sizes,
        "local_dim": local_dim,
        "inverse_dim": inverse_dim,
        **{f"rho={rho:g}/seed_sq": sq for rho, sq in seed_sq.items()},
    }


def _finite_states(
    inverse_dim: np.ndarray, seed_sq: dict[float, np.ndarray]
) -> np.ndarray:
    """Return the states, in time order, that are finite in every array.

    One non-finite value at one size and noise level excludes the state from
    every level.
    """
    finite = np.isfinite(inverse_dim)
    for sq in seed_sq.values():
        finite &= np.all(np.isfinite(sq), axis=1)
    return np.flatnonzero(finite)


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
    table: _SeedTable, config: StudyConfig, rng: np.random.Generator
) -> dict:
    """Return the H1a fit, its intervals and its verdict at one noise level.

    The interval of the ratio is joint: one resampled set of states gives the
    numerator and the denominator. It passes in the closed band [0.75, 1.25].
    ``ci_inverse_dim`` is marginal and only reported.
    """
    point, values = _bootstrap_fit(table, config, rng)
    ratio_ci, n_failed = _column_interval(values[:, 0])
    inverse_ci, _ = _column_interval(values[:, 1])
    verdict, reason = criterion_verdict(
        float(point[0]), *ratio_ci, H1A_BAND, n_states=len(table.seed_sq)
    )
    count = lambda col: {
        "point": int(point[col]),
        "resamples": int(values[:, col].sum()),
    }
    return {
        "fitted_inverse_dim": float(point[1]),
        "ci_inverse_dim": inverse_ci,
        "ratio": float(point[0]),
        "ratio_ci": ratio_ci,
        "n_failed_resamples": int(n_failed),
        "n_exponent_at_bound": count(3),
        "n_covariance_warnings": count(4),
        "verdict": verdict,
        "reason": reason,
        "floor_rms": float(np.sqrt(point[2])),
        "median_seed_by_n_lib": _median_seeds(table),
    }


def _bootstrap_fit(
    table: _SeedTable, config: StudyConfig, rng: np.random.Generator
) -> tuple[np.ndarray, np.ndarray]:
    """Return :func:`_median_fit_stats` on all states and on each resample.

    With no states, the point is NaN and there are no resamples.
    """
    if not len(table.seed_sq):
        return np.array([np.nan, np.nan, np.nan, 0.0, 0.0]), np.zeros((0, 5))
    return bootstrap_values(
        lambda idx: _median_fit_stats(
            table.seed_sq, table.inverse_dim, table.sizes, idx
        ),
        len(table.seed_sq),
        config.bootstrap_resamples,
        config.bootstrap_block,
        rng,
    )


def _column_interval(values: np.ndarray) -> tuple[list[float], int]:
    """Return the 95 % interval and failed count, NaN with no resamples."""
    if not len(values):
        return [float("nan"), float("nan")], 0
    return interval_block(values, H1_LEVEL)


def _median_seeds(table: _SeedTable) -> dict[str, float]:
    """Return the root of the median squared seed error per library size."""
    if len(table.seed_sq):
        medians = np.median(table.seed_sq, axis=0)
    else:
        medians = np.full(len(table.sizes), np.nan)
    return {
        str(int(n)): float(np.sqrt(v)) for n, v in zip(table.sizes, medians)
    }
