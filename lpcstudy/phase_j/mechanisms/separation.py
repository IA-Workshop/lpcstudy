"""Ask why the separation of H2a holds or fails."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from lpcstudy.phase_j.allocation_scores import allocation_targets
from lpcstudy.phase_j.mechanisms.descriptions import (
    curve_by_group,
    group_median,
    spearman_row,
    terciles,
)
from lpcstudy.phase_j.system_data import SystemData
from lpcstudy.phase_j.targets import MOMENTS

AMPLITUDE_LIMIT: float = 0.5
"""Largest RMS error of a kept mismatch entry (fraction of ``sigma_x``).

This is the restriction of part (i) of H2a."""
MIN_KEPT: int = 50
"""Fewest kept states of an E-H2a horizon that enters the reading."""
MIN_CURVE: int = 10
"""Fewest states of a tercile for a point of a figure curve."""
NEAR_ZERO: float = 0.1
"""Margin of E-H2a (dimensionless).

A Spearman interval in ``(-0.1, 0.1)`` reads as no association."""


# E-H2a: directional amplification.
def amplification_mismatch(
    e_c: np.ndarray, e_p: np.ndarray, ref: int, limit: float = AMPLITUDE_LIMIT
) -> tuple[np.ndarray, np.ndarray]:
    """Return the mismatch ``m(H)`` of each state and horizon, and the mask.

    ``m = ln[E_C(H) / E_C(H_0)] - ln[E_P(H) / E_P(H_0)]``, where ``H_0`` is
    the column ``ref``. An entry is kept where ``sqrt(E_C)`` and
    ``sqrt(E_P)`` are at most ``limit`` at ``H`` and at ``H_0``, and each
    moment is positive. The inputs have the shape ``(n, k)`` for ``n``
    states and ``k`` horizons. ``m`` is NaN only where a moment is not
    positive. The mask is True for the kept entries.
    """
    positive = (e_c > 0) & (e_p > 0)
    small = (np.sqrt(e_c) <= limit) & (np.sqrt(e_p) <= limit) & positive
    kept = small & small[:, ref : ref + 1]
    with np.errstate(divide="ignore", invalid="ignore"):
        m = np.where(
            positive & positive[:, ref : ref + 1],
            np.log(e_c / e_c[:, ref : ref + 1])
            - np.log(e_p / e_p[:, ref : ref + 1]),
            np.nan,
        )
    return m, kept


def error_correlation(
    e_c: np.ndarray, e_p: np.ndarray, cross: np.ndarray
) -> np.ndarray:
    """Return the uncentered correlation ``C / sqrt(E_C E_P)``.

    The result is NaN where ``E_C`` or ``E_P`` is not positive.
    """
    with np.errstate(divide="ignore", invalid="ignore"):
        return np.where(
            (e_c > 0) & (e_p > 0), cross / np.sqrt(e_c * e_p), np.nan
        )


def h2a_block(data: SystemData, index: np.ndarray) -> dict:
    """Return the E-H2a block of one system on the test states.

    The block uses the oracle moments at the horizons ``1..H_max`` (steps).
    """
    e_c, e_p = data.test["E_C"], data.test["E_P"]
    curves = _amplification(data)
    rows = {
        str(int(h)): _horizon_row(data, curves, int(h), index)
        for h in data.horizons
    }
    return {
        "reference_horizon": curves.ref + 1,
        "steps_per_lt": data.steps_per_lt,
        "amplitude_limit": AMPLITUDE_LIMIT,
        "I_tercile_cuts": curves.cuts,
        "n_states": len(curves.rate),
        "n_nonpositive_moments": int(np.sum((e_c <= 0) | (e_p <= 0))),
        "n_corr_undefined": int(np.sum(~np.isfinite(curves.corr))),
        "by_horizon": rows,
        "reading": h2a_reading(rows, curves.ref + 1),
        "figure": _h2a_figure(curves),
    }


@dataclass(frozen=True)
class _Amplification:
    """Hold the curves of E-H2a on the horizons ``1..H_max``.

    Attributes
    ----------
    ref : int
        Column of the reference horizon ``H_0``.
    mismatch, kept : np.ndarray
        Result of :func:`amplification_mismatch`.
    drift : np.ndarray
        ``w*(H) - w*(H_0)`` (dimensionless).
    corr : np.ndarray
        Uncentered error correlation. NaN where it is undefined.
    rate, groups, cuts
        ``I`` of each state, its tercile, and the two cut points.
    """

    ref: int
    mismatch: np.ndarray
    kept: np.ndarray
    drift: np.ndarray
    corr: np.ndarray
    rate: np.ndarray
    groups: np.ndarray
    cuts: list[float]


def _amplification(data: SystemData) -> _Amplification:
    """Compute the curves of E-H2a from the oracle moments."""
    e_c, e_p, cross = (data.test[k] for k in MOMENTS)
    ref = int(data.horizons[data.ref_index]) - 1
    w_star = allocation_targets(e_c, e_p, cross).w_star
    rate = data.test["profile_oracle"][:, 2]
    return _Amplification(
        ref,
        *amplification_mismatch(e_c, e_p, ref),
        w_star - w_star[:, ref : ref + 1],
        error_correlation(e_c, e_p, cross),
        rate,
        *terciles(rate),
    )


def _horizon_row(
    data: SystemData, curves: _Amplification, h: int, index: np.ndarray
) -> dict:
    """Return the row of E-H2a at the horizon ``h`` (steps)."""
    col = h - 1
    groups, keep = curves.groups, curves.kept[:, col]
    m, drift, corr = (
        x[:, col] for x in (curves.mismatch, curves.drift, curves.corr)
    )
    row = {
        "horizon": data.horizon_label(h),
        "n_kept": int(keep.sum()),
        "median_m": float(np.median(m[keep])) if keep.any() else None,
        "median_m_by_tercile": group_median(m, keep, groups),
        "median_drift_by_tercile": group_median(drift, keep, groups),
        "median_abs_drift_by_tercile": group_median(
            np.abs(drift), keep, groups
        ),
        "median_corr_by_tercile": group_median(corr, np.isfinite(corr), groups),
    }
    if col != curves.ref:
        row["spearman_m_I"] = spearman_row(m, curves.rate, index, keep)
        row["spearman_abs_m_I"] = spearman_row(
            np.abs(m), curves.rate, index, keep
        )
    return row


def _h2a_figure(curves: _Amplification) -> dict:
    """Return the median curves of each tercile of ``I``."""
    kept, defined, groups = (
        curves.kept,
        np.isfinite(curves.corr),
        curves.groups,
    )
    # Entries outside the masks are placeholders. They are never read.
    mismatch = np.where(kept, curves.mismatch, 0.0)
    corr = np.where(defined, curves.corr, 0.0)
    return {
        "H": list(range(1, kept.shape[1] + 1)),
        "n_kept": kept.sum(axis=0).tolist(),
        "median_m": curve_by_group(mismatch, kept, groups, MIN_CURVE),
        "median_drift": curve_by_group(curves.drift, kept, groups, MIN_CURVE),
        "median_corr": curve_by_group(corr, defined, groups, MIN_CURVE),
    }


def h2a_reading(rows: dict, ref: int) -> dict:
    """Return the E-H2a reading of the horizon rows.

    ``docs/phase_j.md`` gives the reading rule. ``ref`` is ``H_0`` (steps).
    """
    usable = {
        h: r
        for h, r in rows.items()
        if int(h) > ref and r["n_kept"] >= MIN_KEPT
    }
    if not usable:
        return {"reading": "not determined (fewer than 50 kept states)"}
    support = [h for h, r in usable.items() if _supports_growth(r)]
    null = [h for h, r in usable.items() if _shows_no_association(r)]
    if support:
        text = "consistent"
    elif len(null) == len(usable):
        text = "not consistent"
    else:
        text = "not determined"
    return {
        "reading": text,
        "horizons_used": list(usable),
        "horizons_supporting": support,
        "horizons_null": null,
    }


def _supports_growth(row: dict) -> bool:
    """Return True if instability enters ``w*`` through uneven growth.

    The Spearman interval is past the margin on one side, and the median
    ``|drift|`` of the high-``I`` tercile is more than that of the low one.
    """
    lower, upper = row["spearman_m_I"]["ci"]
    low, _, high = row["median_abs_drift_by_tercile"]
    beyond = (lower is not None and lower > NEAR_ZERO) or (
        upper is not None and upper < -NEAR_ZERO
    )
    return beyond and low is not None and high is not None and high > low


def _shows_no_association(row: dict) -> bool:
    """Return True if the Spearman interval is inside the margin."""
    lower, upper = row["spearman_m_I"]["ci"]
    if lower is None or upper is None:
        return False
    return lower > -NEAR_ZERO and upper < NEAR_ZERO
