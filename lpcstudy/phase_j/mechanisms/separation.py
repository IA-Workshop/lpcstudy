"""Ask why the separation of H2a holds or fails."""

from __future__ import annotations

import numpy as np

from lpcstudy.phase_j.allocation_scores import allocation_targets
from lpcstudy.phase_j.mechanisms.descriptions import (
    curve_by_group,
    group_median,
    spearman_row,
    terciles,
)
from lpcstudy.phase_j.system_data import SystemData

AMPLITUDE_LIMIT: float = 0.5
"""Largest RMS error of a kept mismatch entry (fraction of ``sigma_x``).

This is the restriction of part (i) of H2a."""
MIN_KEPT: int = 50
"""Fewest kept states of an E-H2a horizon that enters the reading."""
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
    t = data.test
    e_c, e_p, cross = t["E_C"], t["E_P"], t["C"]
    ref = int(data.horizons[data.ref_index]) - 1
    m, kept = amplification_mismatch(e_c, e_p, ref)
    w_star = allocation_targets(e_c, e_p, cross).w_star
    drift = w_star - w_star[:, ref : ref + 1]
    corr = error_correlation(e_c, e_p, cross)
    rate = t["profile_oracle"][:, 2]
    groups, cuts = terciles(rate)
    everywhere = np.isfinite(corr)
    rows = {}
    for column, h in enumerate(data.horizons):
        col = int(h) - 1
        keep = kept[:, col]
        row = {
            "horizon": data.horizon_label(int(h)),
            "n_kept": int(keep.sum()),
            "median_m": float(np.median(m[keep, col])) if keep.any() else None,
            "median_m_by_tercile": group_median(m[:, col], keep, groups),
            "median_drift_by_tercile": group_median(
                drift[:, col], keep, groups
            ),
            "median_abs_drift_by_tercile": group_median(
                np.abs(drift[:, col]), keep, groups
            ),
            "median_corr_by_tercile": group_median(
                corr[:, col], everywhere[:, col], groups
            ),
        }
        if col != ref:
            row["spearman_m_I"] = spearman_row(m[:, col], rate, index, keep)
            row["spearman_abs_m_I"] = spearman_row(
                np.abs(m[:, col]), rate, index, keep
            )
        rows[str(int(h))] = row
    reading = h2a_reading(rows, ref + 1)
    grid = np.arange(1, e_c.shape[1] + 1)
    return {
        "reference_horizon": ref + 1,
        "steps_per_lt": data.steps_per_lt,
        "amplitude_limit": AMPLITUDE_LIMIT,
        "I_tercile_cuts": cuts,
        "n_states": int(len(rate)),
        "n_nonpositive_moments": int(np.sum((e_c <= 0) | (e_p <= 0))),
        "n_corr_undefined": int(np.sum(~everywhere)),
        "by_horizon": rows,
        "reading": reading,
        "figure": {
            "H": grid.tolist(),
            "n_kept": kept.sum(axis=0).tolist(),
            # Entries outside ``kept`` are placeholders. They are never read.
            "median_m": curve_by_group(
                np.where(kept, m, 0.0), kept, groups, 10
            ),
            "median_drift": curve_by_group(drift, kept, groups, 10),
            "median_corr": curve_by_group(
                np.where(everywhere, corr, 0.0), everywhere, groups, 10
            ),
        },
    }


def h2a_reading(rows: dict, ref: int) -> dict:
    """Return the E-H2a reading of the horizon rows.

    The module docstring gives the reading rule.
    """
    usable = [
        (h, r)
        for h, r in rows.items()
        if int(h) > ref and r["n_kept"] >= MIN_KEPT
    ]
    if not usable:
        return {"reading": "not determined (fewer than 50 kept states)"}
    support, null = [], []
    for h, r in usable:
        lower, upper = r["spearman_m_I"]["ci"]
        low_drift, _, high_drift = r["median_abs_drift_by_tercile"]
        beyond = (lower is not None and lower > NEAR_ZERO) or (
            upper is not None and upper < -NEAR_ZERO
        )
        larger = (
            low_drift is not None
            and high_drift is not None
            and high_drift > low_drift
        )
        if beyond and larger:
            support.append(h)
        if (
            lower is not None
            and upper is not None
            and lower > -NEAR_ZERO
            and upper < NEAR_ZERO
        ):
            null.append(h)
    if support:
        text = "consistent"
    elif len(null) == len(usable):
        text = "not consistent"
    else:
        text = "not determined"
    return {
        "reading": text,
        "horizons_used": [h for h, _ in usable],
        "horizons_supporting": support,
        "horizons_null": null,
    }
