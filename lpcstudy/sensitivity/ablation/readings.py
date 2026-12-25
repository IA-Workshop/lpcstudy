"""Compare a rule with one part removed to the full rule."""

from __future__ import annotations

from collections.abc import Collection
from dataclasses import dataclass

import numpy as np

from lpcstudy.cells.scoring import score_rules
from lpcstudy.config import StudyConfig
from lpcstudy.records import Cell
from lpcstudy.statistics.bootstrap import bootstrap_values
from lpcstudy.statistics.intervals import endpoint_mc_error, percentile_interval
from lpcstudy.statistics.verdicts import MIN_STATES

A4_LEVEL: float = 1.0 - 0.05 / 3.0
"""Interval level of ablation (a), draft section 6.1 (dimensionless)."""
A5_LEVEL: float = 1.0 - 0.05 / 3.0
"""Interval level of row (b3), A5 without ``X``, draft section 7.2.

The level is dimensionless.
"""
PROFILE_LEVEL: float = 0.95
"""Interval level of rows (b1) and (b2) (dimensionless).

It must stay equal to the level of Q-N. Then the row that drops N
reproduces Q-N bit for bit.
"""
RATIO_MARGIN: float = 1.05
"""Margin of the MSE-ratio reading table (dimensionless).

It is the band of H3c, and the comparisons with it are closed, as in H3c.
"""
IDENTIFIABLE_CHANGE: float = 1e-6
"""Largest weight change of the boundary rule (dimensionless).

*Boundary rule*: if a coefficient set to 0 in the full A4 changes no test
weight by more than this value, the coefficient is fitted at its bound 0.
Then both rows of the coefficient read "not identifiable".

The fit is on a log scale, and ``exp(x)`` never reaches 0. Thus a
coefficient that the data do not support is a small positive number. On
development data, ``b`` was 1e-16 to 1e-7 with a weight change of at most
8.4e-8. A ``b'`` that was not at the bound was 2.4e-3 to 1.3e-2. A weight
change of 1e-6 moves ``r`` by about 1e-5 at most.
"""
UNDEFINED_FLOOR: float = 1e-300
"""Floor of the denominator of ``closed_form_weight``.

A denominator below the floor gives an undefined weight.
"""


def ratio_reading(lower: float, upper: float) -> str:
    """Return the reading of an MSE-ratio interval (six possible readings).

    The table is that of draft section 6.2, revised. The first matching row
    applies, on the unrounded float64 bounds. The comparisons with the margin
    are closed, as in H3c:

    * a NaN or infinite bound: ``"undetermined"``.
    * upper < 1: ``"lowers"`` (removal of the term lowers the MSE).
    * lower <= 1 and upper <= 1.05: ``"negligible"`` (at this precision).
    * lower > 1 and upper <= 1.05: ``"small"`` (the term is necessary, but
      its contribution is small).
    * lower > 1.05: ``"substantial"``.
    * lower > 1 and upper > 1.05: ``"needed, size not determined"``.
    * otherwise: ``"undetermined"``.

    :func:`ratio_reading_reason` applies its guards first.
    """
    if not (np.isfinite(lower) and np.isfinite(upper)):
        return "undetermined"
    if upper < 1.0:
        return "lowers"
    if lower <= 1.0 and upper <= RATIO_MARGIN:
        return "negligible"
    if lower > 1.0 and upper <= RATIO_MARGIN:
        return "small"
    if lower > RATIO_MARGIN:
        return "substantial"
    if lower > 1.0:
        return "needed, size not determined"
    return "undetermined"


def ratio_reading_reason(
    lower: float,
    upper: float,
    n_states: int,
    identifiable: bool = True,
) -> tuple[str, str | None]:
    """Return the ratio reading and its reason, with the guards first.

    The reason is None if no guard applies. The guards, in order:

    1. Fewer than ``MIN_STATES`` (50) states, a NaN bound, or an infinite
       bound (failed resamples): "undetermined", with the reason.
    2. ``identifiable`` False (the boundary rule, ablation (a) only):
       "not identifiable".

    Parameters
    ----------
    lower, upper : float
        Bounds of the interval of the ratio (dimensionless).
    n_states : int
        Number of test states.
    identifiable : bool, optional
        False if the boundary rule applies.
    """
    if n_states < MIN_STATES:
        return "undetermined", f"n_states < {MIN_STATES}"
    if np.isnan(lower) or np.isnan(upper):
        return "undetermined", "not computable"
    if np.isinf(lower) or np.isinf(upper):
        return "undetermined", "failed resamples >= threshold"
    if not identifiable:
        return "not identifiable", "fitted at the boundary"
    return ratio_reading(lower, upper), None


def finite_or_none(value: float) -> float | None:
    """Return ``value``, or ``None`` if it is not finite (JSON has no NaN)."""
    return float(value) if np.isfinite(value) else None


@dataclass(frozen=True)
class PairedBootstrap:
    """Hold the settings of a moving-block bootstrap over the test states.

    The bootstrap resamples blocks of consecutive states with replacement,
    so their serial dependence stays.

    Attributes
    ----------
    level : float
        Level of the intervals (dimensionless).
    n_resamples : int
        Number of resamples.
    block : int
        Block length (states).
    generator : np.random.Generator
        Source of the resample indices. The bootstrap consumes it.
    """

    level: float
    n_resamples: int
    block: int
    generator: np.random.Generator


def _ratio_row(
    ratio: float, values: np.ndarray, level: float
) -> tuple[dict, tuple[float, float]]:
    """Return the numbers of one variant, and its interval bounds.

    ``values`` are the ratios of the resamples (dimensionless).
    """
    lower, upper, n_failed = percentile_interval(values, level)
    return {
        "mse_ratio": finite_or_none(ratio),
        "ci": [lower, upper],
        "ci_mc_se": list(endpoint_mc_error(values, level)),
        "n_failed_resamples": n_failed,
    }, (lower, upper)


def ratio_rows(
    variant_mse: dict[str, np.ndarray],
    base_mse: np.ndarray,
    bootstrap: PairedBootstrap,
    not_identifiable: Collection[str] = (),
) -> dict[str, dict]:
    """Return the MSE ratios of variants to a base rule, with intervals.

    The statistic of a variant is ``mean(variant[idx]) / mean(base[idx])``,
    the form of H3c. One index array ``idx`` serves both means, so the ratio
    is paired on states. All variants share the resamples. A resample with a
    value that is not finite *fails*, and the row counts it.

    Parameters
    ----------
    variant_mse : dict[str, np.ndarray]
        Squared error of each test state at ``H_ref``, for each variant.
    base_mse : np.ndarray
        The same for the base rule (A4 or A5).
    bootstrap : PairedBootstrap
        Settings of the intervals.
    not_identifiable : collection of str, optional
        The variants to which the boundary rule applies.
    """
    names = list(variant_mse)

    def ratios(idx: np.ndarray) -> np.ndarray:
        """Return the ratio of each variant on the resample ``idx``."""
        denominator = base_mse[idx].mean()
        return np.array(
            [variant_mse[k][idx].mean() / denominator for k in names]
        )

    point, values = bootstrap_values(
        ratios,
        len(base_mse),
        bootstrap.n_resamples,
        bootstrap.block,
        bootstrap.generator,
    )
    out = {}
    for col, name in enumerate(names):
        row, bounds = _ratio_row(point[col], values[:, col], bootstrap.level)
        reading, reason = ratio_reading_reason(
            *bounds, len(base_mse), identifiable=name not in not_identifiable
        )
        out[name] = {
            **row,
            "mse_href": float(variant_mse[name].mean()),
            "reading": reading,
            "reason": reason,
        }
    return out


def reference_mse(
    weight: np.ndarray, cell: Cell, config: StudyConfig
) -> np.ndarray:
    """Return the squared error of each test state at ``H_ref``.

    ``weight`` is a weight on CP with no horizon axis, shape ``(n, E)`` for
    ``n`` states and ``E`` noise draws (dimensionless). It is broadcast over
    the horizons as ``scoring.rule_weights`` does for A4, then scored exactly
    as A4 is. The result has the shape ``(n,)`` (squared error units).
    """
    test = cell.splits["test"]
    full = np.broadcast_to(weight[..., None], test.evals.cp_err.shape).copy()
    scores = score_rules(
        {"variant": full}, test, cell.horizons, config, config.primary_threshold
    )
    return scores["variant"].state_mse_ref
