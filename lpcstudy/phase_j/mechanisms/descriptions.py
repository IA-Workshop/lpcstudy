"""Describe the shape of a sample."""

from __future__ import annotations

import math
import warnings

import numpy as np
from scipy.stats import kurtosis, rankdata, skew

from lpcstudy.phase_j.estimates import SHAPLEY_LEVEL
from lpcstudy.sensitivity.ablation.conditions import CONDITIONS
from lpcstudy.statistics.intervals import endpoint_mc_error, percentile_interval

TOP_SHARE: float = 0.01
"""Tail of E-H3c: the top 1 % of the states (dimensionless)."""
QUANTILES: tuple[float, ...] = (0.05, 0.25, 0.5, 0.75, 0.95)
"""Quantiles of the marginal summaries (dimensionless)."""


# Statistical tools of the three blocks.
def terciles(values: np.ndarray) -> tuple[np.ndarray, list[float]]:
    """Return the tercile labels 0, 1, 2 (low to high) and the two cut points.

    A value equal to a cut point goes to the lower group.
    """
    cuts = np.quantile(values, [1.0 / 3.0, 2.0 / 3.0])
    return np.searchsorted(cuts, values, side="left"), [float(c) for c in cuts]


def spearman(x: np.ndarray, y: np.ndarray) -> float:
    """Return Spearman's rho, the Pearson correlation of the average ranks.

    The result is NaN if one variable is constant.
    """
    rx, ry = rankdata(x), rankdata(y)
    rx, ry = rx - rx.mean(), ry - ry.mean()
    den = math.sqrt(float(np.sum(rx**2) * np.sum(ry**2)))
    return float(np.sum(rx * ry) / den) if den > 0 else float("nan")


def _interval_record(point: float, values: np.ndarray, level: float) -> dict:
    """Return the record of a point estimate and its percentile interval.

    The interval follows the failure rule of ``percentile_interval``. A
    value that is not finite in the record becomes None.
    """
    lower, upper, n_failed = percentile_interval(values, level)
    return {
        "estimate": point if np.isfinite(point) else None,
        "ci": [
            float(lower) if np.isfinite(lower) else None,
            float(upper) if np.isfinite(upper) else None,
        ],
        "ci_mc_se": list(endpoint_mc_error(values, level)),
        "n_failed_resamples": n_failed,
        "level": level,
    }


def spearman_row(
    x: np.ndarray,
    y: np.ndarray,
    index: np.ndarray,
    mask: np.ndarray | None = None,
    level: float = SHAPLEY_LEVEL,
) -> dict:
    """Return Spearman's rho on the masked states, with a paired interval.

    Each resample keeps its draws of the masked states. A state drawn two
    times counts two times. A resample with fewer than 3 kept states, or
    with a constant variable, fails, and the record counts it (failure
    rule).
    """
    keep = np.ones(len(x), bool) if mask is None else mask
    point = spearman(x[keep], y[keep]) if keep.sum() >= 3 else float("nan")
    values = np.empty(len(index))
    for b, rows in enumerate(index):
        rows = rows[keep[rows]]
        values[b] = spearman(x[rows], y[rows]) if rows.size >= 3 else np.nan
    row = _interval_record(point, values, level)
    row["n_states"] = int(keep.sum())
    return row


def median_row(
    values: np.ndarray,
    index: np.ndarray,
    mask: np.ndarray | None = None,
    level: float = SHAPLEY_LEVEL,
) -> dict:
    """Return the median of the masked states, with a resample interval.

    A resample with no masked state has a NaN median. Thus it fails, and
    ``percentile_interval`` counts it (failure rule).
    """
    keep = np.ones(len(values), bool) if mask is None else mask
    point = float(np.median(values[keep])) if keep.any() else float("nan")
    picked = np.where(keep[index], values[index], np.nan)
    with warnings.catch_warnings():
        # An all-NaN resample warns. The interval counts it as failed.
        warnings.simplefilter("ignore", RuntimeWarning)
        boot = np.nanmedian(picked, axis=1)
    row = _interval_record(point, boot, level)
    row["n_states"] = int(keep.sum())
    return row


def bimodality_coefficient(values: np.ndarray) -> float:
    """Return the Sarle bimodality coefficient of a sample.

    ``BC = (g^2 + 1) / (k + 3 (n - 1)^2 / ((n - 2)(n - 3)))``. Here ``g`` is
    the sample skewness, ``k`` the sample excess kurtosis (both with the
    bias correction), and ``n`` the sample size. ``BC > 5/9`` suggests more
    than one mode.
    """
    n = len(values)
    g = float(skew(values, bias=False))
    k = float(kurtosis(values, bias=False))
    return (g**2 + 1.0) / (k + 3.0 * (n - 1) ** 2 / ((n - 2) * (n - 3)))


def tail_share(values: np.ndarray, share: float = TOP_SHARE) -> float:
    """Return the share of ``sum(values)`` in the top ``share`` of the entries.

    The top count is ``ceil(share n)``, and at least 1. The result is NaN if
    the sum is 0.

    Raises
    ------
    ValueError
        If a value is negative.
    """
    if np.any(values < 0):
        raise ValueError("tail_share needs non-negative values")
    k = max(1, math.ceil(share * len(values)))
    total = float(values.sum())
    return (
        float(np.sort(values)[-k:].sum() / total) if total > 0 else float("nan")
    )


def autocorrelation(values: np.ndarray, lags: int) -> list[float]:
    """Return the sample autocorrelations at the lags ``1..lags``.

    The function removes the mean and uses the biased estimate (divisor
    ``n``). The result is NaN at each lag if the values are constant.
    """
    centred = values - values.mean()
    den = float(np.sum(centred**2))
    if den == 0:
        return [float("nan")] * lags
    return [
        float(np.sum(centred[:-k] * centred[k:]) / den)
        for k in range(1, lags + 1)
    ]


def variance_split(values: np.ndarray, groups: np.ndarray) -> dict:
    """Return the variance in the groups and between the groups.

    The variances use the population form (divisor ``n``). Thus
    ``within + between = total`` (the law of total variance).
    """
    total = float(np.var(values))
    mean = float(values.mean())
    within = between = 0.0
    for g in np.unique(groups):
        part = values[groups == g]
        within += float(np.sum((part - part.mean()) ** 2))
        between += len(part) * (float(part.mean()) - mean) ** 2
    n = len(values)
    return {
        "total": total,
        "within": within / n,
        "between": between / n,
        "within_share": within / n / total if total > 0 else float("nan"),
    }


def marginal_summary(profile: np.ndarray) -> dict:
    """Return the quantiles, skewness, kurtosis and BC of each coordinate.

    The kurtosis is the excess kurtosis.
    """
    out = {}
    for j, name in enumerate(CONDITIONS):
        x = profile[:, j]
        out[name] = {
            "quantiles": dict(
                zip(
                    (f"{q:g}" for q in QUANTILES),
                    (float(v) for v in np.quantile(x, QUANTILES)),
                )
            ),
            "skewness": float(skew(x, bias=False)),
            "excess_kurtosis": float(kurtosis(x, bias=False)),
            "bimodality_coefficient": bimodality_coefficient(x),
        }
    return out


def pair_spearman(profile: np.ndarray) -> dict[str, float]:
    """Return Spearman's rho of each pair of profile coordinates."""
    out = {}
    for j in range(4):
        for k in range(j + 1, 4):
            out[CONDITIONS[j] + CONDITIONS[k]] = spearman(
                profile[:, j], profile[:, k]
            )
    return out


def group_median(
    values: np.ndarray, mask: np.ndarray, groups: np.ndarray
) -> list[float | None]:
    """Return the median of the masked values of each tercile, or None."""
    out: list[float | None] = []
    for g in range(3):
        keep = mask & (groups == g)
        out.append(float(np.median(values[keep])) if keep.any() else None)
    return out


def curve_by_group(
    values: np.ndarray, mask: np.ndarray, groups: np.ndarray, min_count: int
) -> list[list[float | None]]:
    """Return the median of each tercile and column.

    The median is None where fewer than ``min_count`` values are masked.
    """
    out = []
    for g in range(3):
        row: list[float | None] = []
        for h in range(values.shape[1]):
            keep = mask[:, h] & (groups == g)
            row.append(
                float(np.median(values[keep, h]))
                if keep.sum() >= min_count
                else None
            )
        out.append(row)
    return out
