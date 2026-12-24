"""Give each estimate of phase J an interval and a reading."""

from __future__ import annotations

import numpy as np

from lpc.randomness import make_rng
from lpcstudy.phase_j.allocation_scores import kish_size
from lpcstudy.sensitivity.ablation.conditions import (
    CONDITIONS,
    SUBSETS,
    shapley_weight,
)
from lpcstudy.sensitivity.ablation.readings import ratio_reading_reason
from lpcstudy.statistics.bootstrap import block_resample_indices
from lpcstudy.statistics.intervals import endpoint_mc_error, percentile_interval
from lpcstudy.statistics.multiple_tests import holm_adjust
from lpcstudy.statistics.verdicts import MIN_STATES

MIN_EFFECTIVE: int = MIN_STATES
"""Smallest Kish effective size for a determined ratio reading.

See the math spec, section M-2, rule 1.
"""
SHAPLEY_LEVEL: float = 0.95
"""Confidence level of the Shapley rows and the reference columns.

These rows are estimates without a reading (dimensionless).
"""
FULL: tuple[int, ...] = SUBSETS[-1]
"""Condition indices of the full profile, ``(0, 1, 2, 3)``."""


# Bootstrap rows and readings.
def resample_indices(
    n_items: int, n_resamples: int, block: int, rng: np.random.Generator
) -> np.ndarray:
    """Return the shared moving-block index sets ``(B, n)``.

    The blocks come from ``bootstrap.block_resample_indices``.
    """
    return np.stack(
        list(block_resample_indices(n_items, n_resamples, block, rng))
    )


def bootstrap_generator(seed: int, system: str) -> np.random.Generator:
    """Return the phase J bootstrap random stream of one system."""
    return make_rng(seed, system, "bootstrap", "phase-J-contrib")


def resampled_mean(
    values: np.ndarray, index: np.ndarray, mask: np.ndarray | None = None
) -> np.ndarray:
    """Return the mean of ``values`` on each resample of ``index`` ``(B, n)``.

    With ``mask``, only the masked states count. A resample with no masked
    state gives NaN.
    """
    if mask is None:
        return values[index].mean(axis=1)
    keep = mask[index]
    count = keep.sum(axis=1)
    total = np.where(keep, values[index], 0.0).sum(axis=1)
    with np.errstate(invalid="ignore", divide="ignore"):
        return np.where(count > 0, total / np.maximum(count, 1), np.nan)


def masked_mean(values: np.ndarray, mask: np.ndarray | None) -> float:
    """Return the mean of the masked values. NaN if the mask selects nothing."""
    if mask is None:
        return float(values.mean())
    return float(values[mask].mean()) if mask.any() else float("nan")


def safe_ratio(num: np.ndarray, den: np.ndarray) -> np.ndarray:
    """Return ``num / den``. NaN where ``den <= 0``."""
    with np.errstate(invalid="ignore", divide="ignore"):
        return np.where(den > 0, num / np.where(den > 0, den, 1.0), np.nan)


def finite_or_none(value: float) -> float | None:
    """Return the value as a float, or None if it is not finite."""
    return float(value) if np.isfinite(value) else None


def interval_record(values: np.ndarray, level: float) -> dict:
    """Return the percentile interval of resampled values, with its record.

    Returns
    -------
    dict
        ``ci`` (None for an infinite bound), ``ci_raw``, ``ci_mc_se`` (Monte
        Carlo error of the endpoints), ``n_failed_resamples`` and ``level``.
    """
    lower, upper, n_failed = percentile_interval(values, level)
    return {
        "ci": [finite_or_none(lower), finite_or_none(upper)],
        "ci_raw": (lower, upper),
        "ci_mc_se": list(endpoint_mc_error(values, level)),
        "n_failed_resamples": n_failed,
        "level": level,
    }


def guarded_reading(
    lower: float,
    upper: float,
    n_states: int,
    n_eff: tuple[float, ...] = (),
) -> tuple[str, str | None]:
    """Return the ratio reading with its three guards.

    The guards are the state count, the failures and the effective sizes.

    The first two guards are those of ``readings.ratio_reading_reason``: fewer
    than 50 states, or an infinite bound. Then, if an effective size of
    ``n_eff`` is not finite or is below ``MIN_EFFECTIVE``, the reading is
    "undetermined", with the reason "n_eff < 50".

    Returns
    -------
    tuple[str, str | None]
        The reading, and its reason or None.
    """
    reading, reason = ratio_reading_reason(lower, upper, n_states)
    if reason is None and any(
        not np.isfinite(v) or v < MIN_EFFECTIVE for v in n_eff
    ):
        return "undetermined", f"n_eff < {MIN_EFFECTIVE}"
    return reading, reason


def guard_sizes(
    kappa: np.ndarray, reference_excess: np.ndarray
) -> tuple[float, float]:
    """Return the two effective sizes of the guard: Kish(kappa) and Kish(x).

    ``x`` is the excess of the reference rule for each state, in moment form.
    For an oracle row it is ``V(g) - V(w*)``. For a deployable row it is the
    substituted ``mean_j V(g_ij) - V(w*)`` (math spec, addendum R2). The
    realized excess would measure draw noise, not concentration. A ratio reads
    "undetermined" if the smaller size is below 50.
    """
    return (kish_size(kappa), kish_size(reference_excess))


def ratio_row(
    num: np.ndarray,
    den: np.ndarray,
    index: np.ndarray,
    level: float,
    *,
    mask: np.ndarray | None = None,
    read: bool = True,
    n_eff: tuple[float, ...] = (),
) -> dict:
    """Return ``mean(num) / mean(den)`` with its paired interval and reading.

    A resample with an empty mask or a mean denominator ``<= 0`` fails.
    With ``read`` False, the row is an estimate without a reading.
    ``n_eff`` gives the effective sizes of the guard.
    """
    point = safe_ratio(
        np.array(masked_mean(num, mask)), np.array(masked_mean(den, mask))
    )
    values = safe_ratio(
        resampled_mean(num, index, mask), resampled_mean(den, index, mask)
    )
    row = {
        "ratio": finite_or_none(float(point)),
        **interval_record(values, level),
    }
    lower, upper = row.pop("ci_raw")
    n_states = int(mask.sum()) if mask is not None else len(num)
    row["n_states"] = n_states
    if read:
        row["reading"], row["reason"] = guarded_reading(
            lower, upper, n_states, n_eff
        )
    return row


def difference_row(
    first: np.ndarray,
    second: np.ndarray,
    index: np.ndarray,
    level: float,
    *,
    mask: np.ndarray | None = None,
) -> dict:
    """Return ``mean(first) - mean(second)``, its interval and its p-value.

    The p-value is one-sided: ``p = (1 + #{diff* <= 0 or failed}) / (B + 1)``
    (math spec, sections M-3 and M-7). It is small if the difference is
    positive on almost every resample.
    """
    diff = first - second
    values = resampled_mean(diff, index, mask)
    row = {
        "difference": finite_or_none(masked_mean(diff, mask)),
        **interval_record(values, level),
    }
    row.pop("ci_raw")
    bad = ~np.isfinite(values) | (values <= 0.0)
    row["p_value"] = float((1 + int(bad.sum())) / (len(values) + 1))
    return row


def add_holm(rows: dict[str, dict], alpha: float = 0.05) -> None:
    """Add the Holm-adjusted p-values of a family to its rows, in place.

    Each row gets ``p_holm``, and ``detected`` if ``p_holm <= alpha``.
    """
    names = list(rows)
    adjusted = holm_adjust([rows[k]["p_value"] for k in names])
    for name, p in zip(names, adjusted):
        rows[name]["p_holm"] = p
        rows[name]["detected"] = bool(p <= alpha)


def estimate_row(
    values: np.ndarray, index: np.ndarray, level: float = SHAPLEY_LEVEL
) -> dict:
    """Return the mean of the values of each state, with its interval.

    The row has no reading.
    """
    row = {
        "estimate": float(values.mean()),
        **interval_record(resampled_mean(values, index), level),
    }
    row.pop("ci_raw")
    return row


# Shapley shares.
def shapley_values(loss: dict[tuple[int, ...], np.ndarray]) -> np.ndarray:
    """Compute the Shapley shares of the four conditions from 16 subset losses.

    ``phi_X = sum_{S not containing X} w(|S|) [L(S) - L(S + X)]``, with the
    value ``v(S) = -L(S)``. Thus ``sum_X phi_X = L(empty) - L(F)``, with ``F``
    the full profile. A loss can be an array, with one value for each
    resample. The result has a leading axis of length 4.
    """
    out = []
    for j in range(len(CONDITIONS)):
        out.append(
            sum(
                shapley_weight(len(s))
                * (loss[s] - loss[tuple(sorted((*s, j)))])
                for s in SUBSETS
                if j not in s
            )
        )
    return np.array(out)


def shapley_rows(
    per_state: dict[tuple[int, ...], np.ndarray], index: np.ndarray
) -> dict:
    """Return the Shapley rows, estimates at 95%, from the losses of each state.

    ``per_state`` maps each of the 16 subsets to its loss for each test state.
    """
    point = shapley_values({s: float(v.mean()) for s, v in per_state.items()})
    boot = shapley_values(
        {s: resampled_mean(v, index) for s, v in per_state.items()}
    )
    total = float(per_state[()].mean() - per_state[FULL].mean())
    rows = {}
    for j, name in enumerate(CONDITIONS):
        row = {
            "phi": float(point[j]),
            "share": float(point[j] / total) if total != 0 else None,
            **interval_record(boot[j], SHAPLEY_LEVEL),
        }
        row.pop("ci_raw")
        rows[name] = row
    return {
        "rows": rows,
        "sum": float(point.sum()),
        "empty_minus_full": total,
    }
