"""Describe three mechanisms behind the hypothesis results (experiment E).

This is experiment E of phase J, "mechanisms and cross-system differences".
See docs/archive/notes/2026-10-26-phase-j-lpc-contribution-plan.md, section
4.E. The design of the study is docs/study/proposal_and_methods_v3.md (v3).
The mathematics specification
docs/archive/notes/2026-10-26-phase-j-math-spec.md takes precedence. It sets
the reference horizon ``H_0 = H_ref = 1`` Lyapunov time (30 steps). It also
keeps only the horizons where both root-mean-square (RMS) errors are at most
``0.5 sigma_x``, as in part (i) of H2a.

All numbers are development estimates, exploratory, from one development
realization. Each result has a *reading* ("consistent", "not consistent" or
"not determined"): fixed words, written before any phase J result of
experiment E was seen. The module makes no causal claim, and no result goes
beside a confirmatory result. The module runs offline on the state dump of
schema ``lpcstudy.states/3`` (``lpcstudy.dump``) and on ``results.json``.

Terms:

* *CP* and *PLP* are the analog and the physics-based forecasters.
  ``E_C``, ``E_P`` and ``C`` are ``E[e_C^2]``, ``E[e_P^2]`` and
  ``E[e_C e_P]``, the means over the noise draws of a state (squared error
  units). ``w*`` is the best weight on CP (Theorem P1, v3 section 3).
* The *profile* has four coordinates, the local predictability conditions:
  recurrence R, observability O, instability I and noise sensitivity N.
  The *oracle* profile uses the true state, the *deployable* profile only
  the observations.
* A *tercile* group is one of three equal-count groups (0 low, 2 high).
* Spearman's rho is the correlation of the ranks.
* A *moving-block bootstrap* resamples blocks of consecutive states with
  replacement, so their serial dependence stays.
* *failure rule*: a resample *fails* if its value is not finite. Each
  failure goes to the unfavorable tail: ``-inf`` for the lower bound,
  ``+inf`` for the upper bound.

E-H2a, directional amplification (:func:`h2a_block`)
    H2a is "separation: once the seeds are fixed, w* does not depend on
    horizon or instability" (v3 section 2). For each test state, the
    *mismatch* is ``m(H) = ln[E_C(H) / E_C(H_0)] - ln[E_P(H) / E_P(H_0)]``.
    An entry is kept only if ``sqrt(E_C)`` and ``sqrt(E_P)`` are at most
    0.5 at ``H`` and at ``H_0``. The other entries are excluded and
    counted. For each tercile of ``I`` (the oracle growth rate), the block
    gives the median ``m``, the median *drift* ``w*(H) - w*(H_0)`` (same
    entries), and the uncentered error correlation ``C / sqrt(E_C E_P)``.
    The correlation uses every state, because it needs no restriction. The
    association of ``m`` with ``I`` is Spearman's rho, with a 95 %
    moving-block interval. The interval uses the shared index sets, and
    each resample keeps only its kept states.

    Reading, fixed in advance. The usable horizons are the horizons after
    ``H_0`` with at least 50 kept states.

    * "consistent" if at one usable horizon both statements are true. This
      agrees with the reading of the student that instability enters
      ``w*(H)`` through uneven growth.

      - The interval of Spearman(m, I) is past the margin ``NEAR_ZERO`` on
        one side: lower bound > 0.1 or upper bound < -0.1.
      - The median ``|drift|`` of the high-``I`` tercile is more than that
        of the low tercile.
    * "not consistent" if at each usable horizon the interval is in
      ``(-0.1, 0.1)``.
    * "not determined (fewer than 50 kept states)" if no horizon is usable.
    * "not determined" in all other cases.

    The margin is the same on the two sides. Thus the two determined words
    make claims about the true Spearman that contradict. See addendum S2
    (E-H2a words contradict) in the mathematics specification.

E-H2e, library size and correlation (:func:`h2e_block`)
    H2e is "noise matching: CP and PLP errors become correlated as the
    library grows" (v3 section 2). The block uses the *sweep states*, the
    first ``n_test_sweep`` test states. For each noise level of the library
    sweep, it compares the smallest and the largest library of the sweep
    (``10^3`` and ``10^5`` in the full preset):

    * ``Delta corr = corr(10^5) - corr(10^3)`` of the H2e error correlation
      (``sweep/.../err_corr_href``). This correlation is centered over the
      oracle draws. It is 0 by convention where an error is constant over
      the draws, and these states are counted.
    * ``Delta R = (ln seed_sq(10^5) - ln seed_sq(10^3)) / 2``, from
      ``h1a/rho=<g>/seed_sq``. This is the change of ``R = ln(eps / rho)``.
      A seed that is not finite or not positive is excluded and counted.

    The block gives the results for each tercile of R, O, I and N (the
    oracle profile of the core cell) and of ``Delta R``. The plan stated
    the candidate mechanism before the data were seen: the correlation
    increases most where R decreases most. Thus ``median Delta corr > 0``
    and Spearman(Delta corr, Delta R) ``< 0``.

    Reading, fixed in advance. It has two parts. The primary part uses all
    valid states (the H2e convention). The sensitivity part uses the states
    whose correlation is not 0 at the two sizes.

    * "consistent" if the interval of the median ``Delta corr`` is above 0
      and the interval of Spearman is below 0.
    * "not consistent" if the Spearman interval is above 0, or the interval
      of the median is below 0.
    * "not determined" in all other cases.

    The final reading is the primary reading if the two parts agree. If
    not, it is "not determined (depends on the zero-variance convention)".

E-H3c, A5 against A4 for each system (:func:`h3c_block`, :func:`h3c_reading`)
    H3c is "a few regimes cost almost nothing against the closed form" (v3
    section 2). A4 is the closed-form allocation rule, and A5 is the regime
    lookup. The block gives the H3c ratio and interval of the run, with no
    verdict word. Then, for each system, it gives these descriptions:

    * the share of the top 1 % of states in the loss of A5 and of A4 for
      each state (``core/state_mse`` at ``H_ref``), and in ``|A5 - A4|``;
    * the lag autocorrelations of the difference for each state, in time
      order, and of its block means (the bootstrap block of the run);
    * the chosen number of regimes K and the leaf occupancy
      (``core/a5_leaf``, ``a5_leaf_calibration``);
    * the variance of ``w*(H_ref)`` in and between the leaves, over
      (state, draw) pairs;
    * the marginals of the oracle and the deployable profile (quantiles,
      skewness, excess kurtosis, and the Sarle bimodality coefficient
      ``BC``), and the Spearman correlation of each pair of coordinates;
    * where the top 1 % of the ``|A5 - A4|`` states are in the profile (the
      mean percentile of each coordinate, and the share in the high-I
      tercile);
    * two geometric proxies of the switch between the two lobes of
      Lorenz-63: the percentile of ``|x_t|``, and a sign change of ``x`` in
      the delay window.

    The plan stated the candidate explanation before the data were seen.
    The wide interval of Lorenz-63 comes from a heavy-tailed loss in the
    high-I states. The narrow interval of Rossler comes from a profile with
    almost one mode.

    Reading for each seed, fixed in advance:

    * "not determined (an H3c interval is missing)" if a system has no H3c
      interval.
    * "not determined (pattern not reproduced)" unless Lorenz-63 has the
      widest and Rossler the narrowest H3c interval.
    * Lorenz-63 part: "consistent" if the top 1 % of states have at least
      10 % of ``sum |A5 - A4|`` and their median I percentile is at least
      2/3. "Not consistent" if that share is below 5 % or the percentile is
      below 1/2.
    * Rossler part: "consistent" if each coordinate of the deployable
      profile (pooled over the draws, which is the input of the A5 tree)
      has ``BC < 5/9`` (the Sarle rule for one mode). "Not consistent" if
      two or more coordinates have ``BC > 5/9``.
    * Overall: "consistent" if both parts are "consistent", "not
      consistent" if one part is "not consistent", and "not determined" in
      all other cases.

Random numbers: the interval indices of E-H2e come from ``make_rng(seed,
system, "bootstrap", "phase-J-H2e")``. E-H2a uses the shared index sets of
``contribution.bootstrap_generator``. Nothing else is random.
"""

from __future__ import annotations

import math
import warnings

import numpy as np
from scipy.stats import kurtosis, rankdata, skew

from .ablation import CONDITIONS
from .contribution import (
    SHAPLEY_LEVEL,
    SystemData,
    allocation_targets,
    resample_indices,
)
from .data import make_rng
from .statistics import endpoint_mc_error, percentile_interval

AMPLITUDE_LIMIT: float = 0.5
"""Largest RMS error of a kept mismatch entry (fraction of ``sigma_x``).

This is the restriction of part (i) of H2a."""
MIN_KEPT: int = 50
"""Fewest kept states of an E-H2a horizon that enters the reading."""
NEAR_ZERO: float = 0.1
"""Margin of E-H2a (dimensionless).

A Spearman interval in ``(-0.1, 0.1)`` reads as no association."""
TOP_SHARE: float = 0.01
"""Tail of E-H3c: the top 1 % of the states (dimensionless)."""
HEAVY_TAIL: float = 0.10
"""Smallest share of the sum for a heavy tail in E-H3c (dimensionless).

This share is 10 times the share of the top 1 % in the count."""
LIGHT_TAIL: float = 0.05
"""Share of the sum below which the E-H3c tail is not heavy (dimensionless)."""
UNIMODAL_BC: float = 5.0 / 9.0
"""Limit of the Sarle bimodality coefficient (dimensionless).

It is the value of the coefficient for a uniform distribution."""
QUANTILES: tuple[float, ...] = (0.05, 0.25, 0.5, 0.75, 0.95)
"""Quantiles of the marginal summaries (dimensionless)."""
MAX_LAG: int = 5
"""Largest lag of the autocorrelation of the difference for each state."""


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


def _group_median(
    values: np.ndarray, mask: np.ndarray, groups: np.ndarray
) -> list[float | None]:
    """Return the median of the masked values of each tercile, or None."""
    out: list[float | None] = []
    for g in range(3):
        keep = mask & (groups == g)
        out.append(float(np.median(values[keep])) if keep.any() else None)
    return out


def _curve_by_group(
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
            "median_m_by_tercile": _group_median(m[:, col], keep, groups),
            "median_drift_by_tercile": _group_median(
                drift[:, col], keep, groups
            ),
            "median_abs_drift_by_tercile": _group_median(
                np.abs(drift[:, col]), keep, groups
            ),
            "median_corr_by_tercile": _group_median(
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
            "median_m": _curve_by_group(
                np.where(kept, m, 0.0), kept, groups, 10
            ),
            "median_drift": _curve_by_group(drift, kept, groups, 10),
            "median_corr": _curve_by_group(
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


# E-H2e: library size and correlation.
def h2e_block(
    data: SystemData,
    arrays: dict[str, np.ndarray],
    seed: int,
    n_resamples: int,
    block: int,
) -> dict:
    """Return the E-H2e block for each noise level of the library sweep.

    The block uses the sweep states. ``n_resamples`` and ``block`` are the
    number of resamples and the block length (states) of the interval.
    """
    n_sweep = int(arrays["meta/n_test_sweep"])
    profile = data.test["profile_oracle"][:n_sweep]
    sizes = [int(v) for v in arrays["h1a/n_lib"]]
    ends = (int(np.argmin(sizes)), int(np.argmax(sizes)))
    index = resample_indices(
        n_sweep,
        n_resamples,
        block,
        make_rng(seed, data.system, "bootstrap", "phase-J-H2e"),
    )
    strata = {
        name: terciles(profile[:, j]) for j, name in enumerate(CONDITIONS)
    }
    levels = {}
    for rho in arrays["h1a/noise_levels"]:
        key = f"{float(rho):g}"
        errors = arrays[f"h1a/rho={key}/seed_sq"]
        levels[key] = _h2e_level(
            tuple(errors[:, column] for column in ends),
            tuple(
                arrays[f"sweep/rho={key}|n_lib={sizes[column]}/err_corr_href"]
                for column in ends
            ),
            strata,
            index,
        )
    return {
        "n_sweep_states": n_sweep,
        "library_ends": [sizes[column] for column in ends],
        "levels": levels,
    }


def _h2e_level(
    seed_sq: tuple[np.ndarray, np.ndarray],
    corr: tuple[np.ndarray, np.ndarray],
    strata: dict[str, tuple[np.ndarray, list]],
    index: np.ndarray,
) -> dict:
    """Return E-H2e at one noise level.

    ``seed_sq`` and ``corr`` hold the squared analog seed errors and the error
    correlations per state, at the smallest and at the largest library.
    """
    (s_lo, s_hi), (c_lo, c_hi) = seed_sq, corr
    seed_ok = np.isfinite(s_lo) & np.isfinite(s_hi) & (s_lo > 0) & (s_hi > 0)
    with np.errstate(divide="ignore", invalid="ignore"):
        delta_r = np.where(seed_ok, 0.5 * (np.log(s_hi) - np.log(s_lo)), np.nan)
    corr_ok = np.isfinite(c_lo) & np.isfinite(c_hi)
    delta_c = np.where(corr_ok, c_hi - c_lo, np.nan)
    valid = seed_ok & corr_ok
    defined = valid & (c_lo != 0.0) & (c_hi != 0.0)
    parts = {}
    for part, mask in (("all", valid), ("both_defined", defined)):
        # Outside ``mask``, the inputs are placeholders. They are never read.
        parts[part] = {
            "median_delta_corr": median_row(delta_c, index, mask),
            "spearman_delta_corr_delta_R": spearman_row(
                np.where(valid, delta_c, 0.0),
                np.where(valid, delta_r, 0.0),
                index,
                mask,
            ),
        }
        parts[part]["reading"] = h2e_part_reading(parts[part])
    primary = parts["all"]["reading"]
    final = (
        primary
        if primary == parts["both_defined"]["reading"]
        else "not determined (depends on the zero-variance convention)"
    )
    return {
        "n_valid": int(valid.sum()),
        "n_seed_excluded": int((~seed_ok).sum()),
        "n_corr_nonfinite": int((~corr_ok).sum()),
        "n_corr_zero_smallest": int(np.sum(corr_ok & (c_lo == 0.0))),
        "n_corr_zero_largest": int(np.sum(corr_ok & (c_hi == 0.0))),
        "n_both_defined": int(defined.sum()),
        "median_corr": {
            "smallest": float(np.median(c_lo[corr_ok])),
            "largest": float(np.median(c_hi[corr_ok])),
        },
        "median_delta_R": float(np.median(delta_r[valid])),
        "by_tercile": _h2e_terciles(delta_c, delta_r, valid, strata),
        "parts": parts,
        "reading": final,
        "figure": {
            "delta_R": delta_r[valid].tolist(),
            "delta_corr": delta_c[valid].tolist(),
            "zero_at_smallest": (c_lo == 0.0)[valid].tolist(),
        },
    }


def _h2e_terciles(
    delta_c: np.ndarray,
    delta_r: np.ndarray,
    valid: np.ndarray,
    strata: dict[str, tuple[np.ndarray, list]],
) -> dict[str, dict]:
    """Return the changes by tercile of each condition and of ``delta_R``."""
    by = {}
    for name, (groups, cuts) in strata.items():
        by[name] = {
            "cuts": cuts,
            "median_delta_corr": _group_median(delta_c, valid, groups),
            "mean_delta_corr": [
                (
                    float(delta_c[valid & (groups == g)].mean())
                    if (valid & (groups == g)).any()
                    else None
                )
                for g in range(3)
            ],
            "median_delta_R": _group_median(delta_r, valid, groups),
        }
    dr_groups = np.full(len(valid), -1)  # invalid states: no group
    dr_groups[valid], dr_cuts = terciles(delta_r[valid])
    by["delta_R"] = {
        "cuts": dr_cuts,
        "median_delta_corr": _group_median(delta_c, valid, dr_groups),
        "median_delta_R": _group_median(delta_r, valid, dr_groups),
    }
    return by


def h2e_part_reading(part: dict) -> str:
    """Return the E-H2e reading of one state set (see the module docstring)."""
    m_lo, m_hi = part["median_delta_corr"]["ci"]
    s_lo, s_hi = part["spearman_delta_corr_delta_R"]["ci"]
    if (s_lo is not None and s_lo > 0) or (m_hi is not None and m_hi < 0):
        return "not consistent"
    if m_lo is not None and m_lo > 0 and s_hi is not None and s_hi < 0:
        return "consistent"
    return "not determined"


# E-H3c: A5 against A4 for each system.
def h3c_block(
    data: SystemData,
    arrays: dict[str, np.ndarray],
    system_results: dict,
    block: int,
) -> dict:
    """Return the E-H3c descriptions of one system.

    The block computes no interval. The only interval is the H3c interval
    of the run. ``block`` is the bootstrap block length (states).
    """
    t = data.test
    ref = data.ref_index
    h3c = system_results["H3c"]
    loss5 = t["state_mse/A5"][:, ref]
    loss4 = t["state_mse/A4"][:, ref]
    diff = loss5 - loss4
    n = len(diff)
    k = max(1, math.ceil(TOP_SHARE * n))
    top = np.argsort(np.abs(diff), kind="stable")[-k:]
    top5 = np.argsort(loss5, kind="stable")[-k:]
    oracle = t["profile_oracle"]
    deploy = t["profile_deployable"].reshape(-1, 4)
    n_blocks = n // block
    means = diff[: n_blocks * block].reshape(n_blocks, block).mean(axis=1)
    leaf_test = arrays["core/a5_leaf"]
    leaf_cal = arrays["core/a5_leaf_calibration"]
    h = int(data.horizons[ref]) - 1
    w_star = allocation_targets(
        t["E_C"][:, h], t["E_P"][:, h], t["C"][:, h]
    ).w_star
    w_pairs = np.repeat(w_star, leaf_test.shape[1])

    sorted_abs = np.sort(np.abs(diff))[::-1]
    cumulative = np.cumsum(sorted_abs) / sorted_abs.sum()
    return {
        "H3c": {
            "ratio": h3c.get("A5_over_A4_mse"),
            "ci": h3c.get("ci"),
            "level": h3c.get("level"),
            "width": (
                h3c["ci"][1] - h3c["ci"][0]
                if None not in h3c.get("ci", [None, None])
                else None
            ),
            "n_failed_resamples": h3c.get("n_failed_resamples"),
        },
        "n_states": n,
        "top_count": k,
        "mean_loss": {"A5": float(loss5.mean()), "A4": float(loss4.mean())},
        "tail_share": {
            "A5": tail_share(loss5),
            "A4": tail_share(loss4),
            "abs_difference": tail_share(np.abs(diff)),
        },
        "autocorrelation_difference": autocorrelation(diff, MAX_LAG),
        "block_means": {
            "block": block,
            "lag1_autocorrelation": autocorrelation(means, 1)[0],
            "variance_ratio": (
                float(np.var(means) * block / np.var(diff))
                if np.var(diff) > 0
                else None
            ),
        },
        "chosen_K": int(system_results["fitted"]["chosen_K"]),
        "occupancy_test": _leaf_occupancy(leaf_test),
        "occupancy_calibration": _leaf_occupancy(leaf_cal),
        "w_star_variance_by_leaf": variance_split(w_pairs, leaf_test.ravel()),
        "marginals_oracle": marginal_summary(oracle),
        "marginals_deployable": marginal_summary(deploy),
        "spearman_oracle": pair_spearman(oracle),
        "spearman_deployable": pair_spearman(deploy),
        "top_abs_difference": _state_location(t, diff, top),
        "top_A5_loss": _state_location(t, diff, top5),
        "figure": {
            "cumulative_share": cumulative[: max(10 * k, 100)].tolist(),
            "n_states": n,
            "histograms": _profile_histograms(deploy, oracle[top]),
        },
    }


def _leaf_occupancy(leaves: np.ndarray) -> dict:
    """Count the (state, draw) pairs per leaf of the A5 tree."""
    ids, counts = np.unique(leaves, return_counts=True)
    return {
        "n_leaves_used": int(len(ids)),
        "counts": {str(int(i)): int(c) for i, c in zip(ids, counts)},
        "largest_share": float(counts.max() / counts.sum()),
        "smallest_share": float(counts.min() / counts.sum()),
    }


def _state_location(
    t: dict[str, np.ndarray], diff: np.ndarray, rows: np.ndarray
) -> dict:
    """Describe where the states ``rows`` lie on the attractor.

    The percentiles are ranks among the test states: of each oracle condition
    and of ``|x|``. ``diff`` is the loss of A5 minus the loss of A4 per state.
    """
    oracle, window = t["profile_oracle"], t["delay_clean"]
    n = len(diff)
    pct = (rankdata(oracle, axis=0) - 0.5) / n
    groups, _ = terciles(oracle[:, 2])
    x_pct = (rankdata(np.abs(window[:, 0])) - 0.5) / n
    switch = np.any(np.sign(window) != np.sign(window[:, :1]), axis=1)
    return {
        "mean_percentile": {
            name: float(pct[rows, j].mean())
            for j, name in enumerate(CONDITIONS)
        },
        "median_I_percentile": float(np.median(pct[rows, 2])),
        "share_high_I_tercile": float(np.mean(groups[rows] == 2)),
        "median_abs_x_percentile": float(np.median(x_pct[rows])),
        "share_sign_change_in_window": float(np.mean(switch[rows])),
        "share_of_signed_difference": (
            float(diff[rows].sum() / diff.sum()) if diff.sum() != 0 else None
        ),
    }


def _profile_histograms(
    profile: np.ndarray, top_states: np.ndarray
) -> dict[str, dict]:
    """Return a histogram of each condition, with the ``top_states`` beside.

    The bins cover the 0.1% to 99.9% quantiles; the entries outside them are
    counted.
    """
    bins = 40
    hist = {}
    for j, name in enumerate(CONDITIONS):
        lo, hi = np.quantile(profile[:, j], [0.001, 0.999])
        edges = np.linspace(lo, hi, bins + 1)
        counts, _ = np.histogram(profile[:, j], edges)  # outside: counted
        hist[name] = {
            "edges": edges.tolist(),
            "counts": counts.tolist(),
            "n_outside_shown": int(
                np.sum((profile[:, j] < lo) | (profile[:, j] > hi))
            ),
            "top_states": top_states[:, j].tolist(),
        }
    return hist


def h3c_reading(blocks: dict[str, dict]) -> dict:
    """Return the E-H3c reading of one seed from the blocks of three systems."""
    widths = {s: b["H3c"]["width"] for s, b in blocks.items()}
    needed = ("lorenz63", "rossler", "chua")
    if any(widths.get(s) is None for s in needed):
        return {
            "reading": "not determined (an H3c interval is missing)",
            "widths": widths,
        }
    reproduced = widths["lorenz63"] == max(widths[s] for s in needed) and (
        widths["rossler"] == min(widths[s] for s in needed)
    )
    lorenz = blocks["lorenz63"]
    share = lorenz["tail_share"]["abs_difference"]
    pct = lorenz["top_abs_difference"]["median_I_percentile"]
    if share >= HEAVY_TAIL and pct >= 2.0 / 3.0:
        lorenz_part = "consistent"
    elif share < LIGHT_TAIL or pct < 0.5:
        lorenz_part = "not consistent"
    else:
        lorenz_part = "not determined"
    bc = {
        name: v["bimodality_coefficient"]
        for name, v in blocks["rossler"]["marginals_deployable"].items()
    }
    n_bimodal = sum(v > UNIMODAL_BC for v in bc.values())
    if all(v < UNIMODAL_BC for v in bc.values()):
        rossler_part = "consistent"
    elif n_bimodal >= 2:
        rossler_part = "not consistent"
    else:
        rossler_part = "not determined"
    if not reproduced:
        overall = "not determined (pattern not reproduced)"
    elif "not consistent" in (lorenz_part, rossler_part):
        overall = "not consistent"
    elif lorenz_part == rossler_part == "consistent":
        overall = "consistent"
    else:
        overall = "not determined"
    return {
        "reading": overall,
        "pattern_reproduced": bool(reproduced),
        "widths": widths,
        "lorenz63_part": lorenz_part,
        "lorenz63_tail_share": share,
        "lorenz63_top_median_I_percentile": pct,
        "rossler_part": rossler_part,
        "rossler_bimodality": bc,
    }
