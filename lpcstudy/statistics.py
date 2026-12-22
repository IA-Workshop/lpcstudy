"""Compute survival curves, bootstrap intervals and verdicts, with no dynamics.

The study design is docs/study/proposal_and_methods_v3.md (v3). A *state*
is a start point of a forecast on the trajectory. The *horizon* of a
forecast is the number of steps until its error first exceeds the tolerance.

* A *survival curve* (Kaplan-Meier) summarizes horizons. It includes
  *censored* runs: runs that were still accurate at the cutoff.
* The *log-rank test* and the Holm adjustment compare groups of horizons.
* The *moving-block bootstrap* gives a confidence interval for a statistic
  of the states. It resamples blocks of consecutive states, which keeps the
  serial dependence of neighboring states.
* A *verdict* compares an interval with a target band. It is "pass", "fail"
  or "inconclusive". The verdicts of the three systems combine into one.

Each bootstrap function except ``block_bootstrap`` returns the count of
failed resamples (NaN only, for ``block_bootstrap_dropped``). The callers
are ``analysis``, ``allocation``, ``validation``, ``clip_sensitivity``,
``budget``, ``report``, and ``pipeline`` (only ``kaplan_meier``).
"""

from __future__ import annotations

from collections.abc import Callable, Iterable, Iterator
from dataclasses import dataclass
from typing import Literal

import numpy as np
from scipy import stats as sps

MIN_STATES: int = 50
"""Fewest states that a bootstrap statistic can use: 10 blocks of 5 states.

With fewer states, a verdict is inconclusive. See DEC-0008 A3 (verdict
guards) in docs/agent/records/decisions.md.
"""

# The three verdict words of one criterion.
Verdict = Literal["pass", "fail", "inconclusive"]

# The same words, for the check of a verdict label at run time.
_VERDICTS: tuple[str, ...] = ("pass", "fail", "inconclusive")

V3_SYSTEMS: tuple[str, ...] = ("lorenz63", "rossler", "chua")
"""The three systems of v3, section 7. The overall verdict covers these."""


@dataclass
class SurvivalCurve:
    """Hold a Kaplan-Meier survival curve on the integer horizons 1 to H_max.

    Attributes
    ----------
    times : np.ndarray
        The horizons ``1..H_max`` (steps).
    survival : np.ndarray
        ``S(H) = Pr(T > H)``, with ``T`` the horizon of a run: the fraction
        of runs still accurate after ``H`` steps (dimensionless).
    """

    times: np.ndarray
    survival: np.ndarray

    def median(self) -> float:
        """Return the median horizon: the smallest ``H`` with ``S(H) <= 0.5``.

        The result is in steps. It is NaN if the curve stays above 0.5.
        """
        hit = np.nonzero(self.survival <= 0.5)[0]
        return float(self.times[hit[0]]) if hit.size else float("nan")

    def restricted_mean(self) -> float:
        """Return the restricted mean horizon, cut off at ``H_max`` (steps).

        The value is ``1 + sum_{H < H_max} S(H)``. It is finite also when
        more than half of the runs are still accurate at ``H_max``.
        """
        return float(1.0 + np.sum(self.survival[:-1]))


def kaplan_meier(
    durations: np.ndarray, events: np.ndarray, horizon_max: int
) -> SurvivalCurve:
    """Estimate a survival curve for discrete first-passage times.

    Each run has a duration. For a run with an *event*, it is the step at
    which the error first exceeded the tolerance. A *censored* run never
    exceeded it, and its duration is the cutoff ``horizon_max``. At each
    horizon, the *hazard* is the fraction of the runs still at risk that
    have an event there. The estimate is the product of ``1 - hazard``.

    Where no run is at risk, the hazard is 0, so S carries forward. For
    the callers, this convention changes no value (see the comment in the
    code). ``validation.check_kaplan_meier`` censors at random times, so
    there the convention is the usual carry-forward. It does not occur at
    the n = 20000 of that check. An empty set (n = 0, which no caller
    passes) gives S = 1 at every horizon, a NaN median and a restricted
    mean of ``H_max``. Then ``durations`` must have an integer dtype,
    because ``np.bincount`` rejects floats.

    Parameters
    ----------
    durations : np.ndarray
        Observed horizons (event or censoring time), integers in ``1..H_max``.
    events : np.ndarray
        True if the tolerance was exceeded at ``durations``.
    horizon_max : int
        Censoring horizon (steps).

    Returns
    -------
    SurvivalCurve
        The estimated curve.
    """
    durations = np.asarray(durations).ravel()
    events = np.asarray(events, dtype=bool).ravel()
    times = np.arange(1, horizon_max + 1)
    deaths = np.bincount(durations[events], minlength=horizon_max + 1)[1:]
    exits = np.bincount(durations, minlength=horizon_max + 1)[1:]
    at_risk = len(durations) - np.concatenate([[0], np.cumsum(exits)[:-1]])
    # Hazard 0 where no run is at risk. This replaces no value. Deaths never
    # outnumber the runs at risk, so at_risk = 0 already gives deaths = 0.
    # Also, the callers that use realized_horizon or characteristic_horizon
    # censor only at H_max. With n >= 1, at_risk = 0 before H_max then means
    # that every run had an event. At the last event time t_L, the risk set
    # is exactly the d(t_L) runs that fail. The hazard is d / d = 1 in IEEE
    # arithmetic, and S(t_L) = 0 exactly. So the case occurs only where S = 0.
    hazard = np.where(at_risk > 0, deaths / np.maximum(at_risk, 1), 0.0)
    return SurvivalCurve(times=times, survival=np.cumprod(1.0 - hazard))


def logrank_parts(
    dur_a: np.ndarray, ev_a: np.ndarray, dur_b: np.ndarray, ev_b: np.ndarray
) -> tuple[float, float]:
    """Return the two sums of the log-rank test.

    At each event time, ``n`` runs are at risk, ``n_A`` of them in group A,
    and ``d`` runs have an event, ``d_A`` of them in group A. The first sum
    is ``O - E = sum (d_A - d n_A / n)``, observed minus expected events of
    A if both groups have the same hazard. The second is its variance ``V``,
    the sum of the tie-corrected hypergeometric variances
    ``d (n_A/n)(1 - n_A/n)(n - d)/(n - 1)``, without the terms with n = 1.
    ``logrank_test`` gives ``p = 1.0`` for ``V = 0``. A caller that must
    tell "no information" from "no evidence" reads ``V`` here. An example
    is hypothesis H3a, "regimes separate forecast horizons" (v3 section 2).
    See DEC-0011 O1 (degenerate log-rank pairs) in
    docs/agent/records/decisions.md.

    Parameters
    ----------
    dur_a, ev_a : np.ndarray
        Durations and event indicators of group A.
    dur_b, ev_b : np.ndarray
        Durations and event indicators of group B.

    Returns
    -------
    tuple[float, float]
        ``(O - E, V)``: observed minus expected events of A, and the variance.
    """
    dur = np.concatenate([dur_a, dur_b]).ravel()
    ev = np.concatenate([ev_a, ev_b]).ravel().astype(bool)
    group = np.concatenate([np.zeros(np.size(dur_a)), np.ones(np.size(dur_b))])
    observed_minus_expected, variance = 0.0, 0.0
    for t in np.unique(dur[ev]):
        at_risk = dur >= t
        n_total = at_risk.sum()
        n_a = (at_risk & (group == 0)).sum()
        d_total = (ev & (dur == t)).sum()
        d_a = (ev & (dur == t) & (group == 0)).sum()
        observed_minus_expected += d_a - d_total * n_a / n_total
        if n_total > 1:
            variance += (
                d_total
                * (n_a / n_total)
                * (1 - n_a / n_total)
                * (n_total - d_total)
                / (n_total - 1)
            )
    return float(observed_minus_expected), float(variance)


def logrank_test(
    dur_a: np.ndarray, ev_a: np.ndarray, dur_b: np.ndarray, ev_b: np.ndarray
) -> float:
    """Return the p-value of the two-sample log-rank test.

    The test asks if two groups of horizons have the same hazard. A small
    p-value is evidence that the hazards are different.

    Parameters
    ----------
    dur_a, ev_a : np.ndarray
        Durations and event indicators of group A.
    dur_b, ev_b : np.ndarray
        Durations and event indicators of group B.

    Returns
    -------
    float
        Two-sided p-value (chi-square, 1 degree of freedom); 1.0 if the
        variance is 0 (see ``logrank_parts``).

    Notes
    -----
    ``p = 1.0`` at ``V <= 0`` is a convention, not a measurement. ``V`` is
    a sum of non-negative terms, so ``V < 0`` cannot occur and ``V = 0`` is
    exact. The only caller, ``analysis.h3a_logrank``, reads ``logrank_parts``
    first. For a pair with ``V = 0`` it does not call this function. It
    records the reason and counts the pair in ``H3a.n_degenerate_pairs``.
    """
    observed_minus_expected, variance = logrank_parts(dur_a, ev_a, dur_b, ev_b)
    if variance <= 0:
        return 1.0
    return float(sps.chi2.sf(observed_minus_expected**2 / variance, df=1))


def holm_adjust(p_values: list[float]) -> list[float]:
    """Adjust p-values for a family of tests with the Holm method.

    More tests make a false alarm more probable. The Holm step-down method
    sorts the p-values. It multiplies the smallest by the number of tests,
    the next by one fewer, and so on. Then it keeps the running maximum,
    with a cap at 1.

    Parameters
    ----------
    p_values : list[float]
        Raw p-values.

    Returns
    -------
    list[float]
        Adjusted p-values in the original order.
    """
    p_arr = np.asarray(p_values, dtype=float)
    order = np.argsort(p_arr)
    adjusted = np.empty_like(p_arr)
    running = 0.0
    for rank, idx in enumerate(order):
        running = max(running, min(1.0, (len(p_arr) - rank) * p_arr[idx]))
        adjusted[idx] = running
    return adjusted.tolist()


def block_resample_indices(
    n_items: int,
    n_resamples: int,
    block: int,
    seed: int | np.random.Generator,
) -> Iterator[np.ndarray]:
    """Yield moving-block bootstrap index arrays, one per resample.

    A bootstrap resample draws the data again with replacement. The spread
    of a statistic over the resamples estimates its sampling variation.
    Consecutive states are not independent, so the function draws blocks
    of ``block`` consecutive items. Each block starts at a uniform random
    position. The blocks are joined and cut to ``n_items``. Each start is
    at most ``n_items - block``, or 0, so each index is in
    ``0..n_items - 1``.

    The parts of one criterion can need the same resamples. Then give them
    the same integer seed, or a new generator for each part from the same
    labels, or use one vector statistic. A shared ``Generator`` advances
    between calls, so it gives different resamples.

    Parameters
    ----------
    n_items : int
        Number of items (at least 1).
    n_resamples : int
        Number of resamples (at least 0).
    block : int
        Block length (at least 1).
    seed : int or np.random.Generator
        Integer seed, or a generator that is consumed (it advances).

    Returns
    -------
    Iterator[np.ndarray]
        ``n_resamples`` integer arrays of length ``n_items``, drawn lazily.

    Raises
    ------
    ValueError
        If ``n_items`` or ``block`` is below 1 or ``n_resamples`` is negative.
    """
    if n_items < 1 or block < 1 or n_resamples < 0:
        raise ValueError(
            f"need n_items >= 1, block >= 1, n_resamples >= 0; got "
            f"{n_items}, {block}, {n_resamples}"
        )
    rng = (
        seed
        if isinstance(seed, np.random.Generator)
        else np.random.default_rng(seed)
    )
    return _draw_indices(n_items, n_resamples, block, rng)


def _draw_indices(
    n_items: int, n_resamples: int, block: int, rng: np.random.Generator
) -> Iterator[np.ndarray]:
    """Draw the index arrays of ``block_resample_indices`` from ``rng``.

    This generator function is separate, so the argument check in
    ``block_resample_indices`` runs at the call, not at the first draw.
    """
    n_blocks = int(np.ceil(n_items / block))
    starts_max = max(1, n_items - block + 1)
    for _ in range(n_resamples):
        starts = rng.integers(0, starts_max, n_blocks)
        yield (starts[:, None] + np.arange(block)[None, :]).ravel()[:n_items]


def bootstrap_values(
    statistic: Callable[[np.ndarray], float | np.ndarray],
    n_items: int,
    n_resamples: int,
    block: int,
    seed: int | np.random.Generator,
) -> tuple[float | np.ndarray, np.ndarray]:
    """Evaluate a statistic on block-bootstrap resamples and on all items.

    Parameters
    ----------
    statistic : Callable[[np.ndarray], float | np.ndarray]
        Function of an index array. It returns a scalar, or a 1-D array of
        fixed length ``q`` for quantities that share the resamples. It
        returns NaN if it cannot compute. This function does not catch
        exceptions.
    n_items, n_resamples, block, seed
        As in ``block_resample_indices``.

    Returns
    -------
    point : float or np.ndarray
        ``statistic(np.arange(n_items))``, evaluated after the resamples.
    values : np.ndarray
        Resampled values, shape ``(n_resamples,)`` for a scalar statistic and
        ``(n_resamples, q)`` for a vector statistic. Values that are not
        finite stay in the array.

    Raises
    ------
    ValueError
        If the statistic does not return a scalar or a 1-D array, or if
        its shape changes.
    """
    draws = [
        np.asarray(statistic(idx), dtype=float)
        for idx in block_resample_indices(n_items, n_resamples, block, seed)
    ]
    point = np.asarray(statistic(np.arange(n_items)), dtype=float)
    shapes = {draw.shape for draw in draws} | {point.shape}
    if len(shapes) != 1 or point.ndim > 1:
        raise ValueError(
            f"statistic must return a scalar or a 1-D array of fixed "
            f"shape; got shapes {sorted(shapes)}"
        )
    values = np.stack(draws) if draws else np.empty((0, *point.shape))
    return (float(point) if point.ndim == 0 else point), values


def _check_values(values: np.ndarray, level: float) -> np.ndarray:
    """Check the inputs of an interval and return ``values`` as floats.

    Raises
    ------
    ValueError
        If ``values`` is not 1-D and non-empty, or ``level`` is not in (0, 1).
    """
    resampled = np.asarray(values, dtype=float)
    if resampled.ndim != 1 or resampled.size == 0:
        raise ValueError(
            f"values must be a non-empty 1-D array; got shape {resampled.shape}"
        )
    if not 0.0 < level < 1.0:
        raise ValueError(f"level must lie in (0, 1); got {level}")
    return resampled


def _failures_reach(n_failed: int, n_resamples: int, quantile: float) -> bool:
    """Return True if ``n_failed`` failures reach the ``quantile`` statistic.

    With ``B`` resamples, the linear-interpolation quantile at ``quantile``
    gives weight to a failed value if and only if
    ``n_failed >= floor((B - 1) * quantile) + 1``.
    """
    return n_failed >= int(np.floor((n_resamples - 1) * quantile)) + 1


def _fill_failed(
    resampled: np.ndarray, failed: np.ndarray
) -> tuple[np.ndarray, np.ndarray]:
    """Replace the failed values by the finite minimum and the finite maximum.

    The first array is for the lower bound, with each failure set to the
    smallest finite value. The second is for the upper bound, with each
    failure set to the largest finite value.
    """
    finite = resampled[~failed]
    return (
        np.where(failed, finite.min(), resampled),
        np.where(failed, finite.max(), resampled),
    )


def percentile_interval(
    values: np.ndarray, level: float
) -> tuple[float, float, int]:
    """Return the percentile interval of bootstrap values.

    The interval runs from the ``a`` quantile to the ``1 - a`` quantile of
    the resampled values, with ``a = (1 - level) / 2``. A resample *fails*
    if its value is not finite. The *failure rule* puts each failure at the
    unfavorable tail: ``-inf`` for the lower bound, ``+inf`` for the upper
    bound. A wider interval is unfavorable for both pass and fail. See
    DEC-0008 A3 (verdict guards) in docs/agent/records/decisions.md.

    With ``B`` resamples and ``F`` failures, a bound is infinite if and only
    if the linear-interpolation quantile gives weight to a failed order
    statistic, that is if ``F >= floor((B - 1) a) + 1``. Then both bounds
    are infinite. Otherwise the function replaces each failed value by the
    smallest (lower bound) or largest (upper bound) finite value. This keeps
    the quantile and avoids arithmetic with infinities. With ``F = 0`` the
    result is that of ``np.quantile``.

    Parameters
    ----------
    values : np.ndarray
        1-D resampled values. For a vector statistic, call this function
        once for each column.
    level : float
        Confidence level in (0, 1).

    Returns
    -------
    tuple[float, float, int]
        Lower bound, upper bound and the number of failed resamples.

    Raises
    ------
    ValueError
        If ``values`` is not 1-D and non-empty, or ``level`` is not in (0, 1).

    Notes
    -----
    The threshold uses float64, with ``a = (1 - level)/2`` as computed. If
    ``(B - 1) a`` is an exact integer but the float ``a`` rounds below it,
    the float floor is one lower than in exact arithmetic. Then the
    threshold is one failure lower. For ``B = 21`` at level 0.8,
    ``(B - 1) a = 1.9999999999999996`` gives ``F* = 2``. With ``F = 2`` the
    function returns ``(-inf, inf)``, but exact arithmetic gives a finite
    lower bound (the third order statistic). This is conservative: it gives
    more inconclusive verdicts, never fewer. It agrees with ``np.quantile``
    only for the lower bound, whose float index puts weight 4e-16 on a
    failure. The infinite upper bound at the same time is a convention.
    The case occurs only for some B at levels 0.8 and 0.9: 748 pairs with
    B <= 5000. It does not occur at level 0.95 or ``1 - 0.05/3``, or at B
    in {50, 500, 2000}, so no study verdict changes. The tests pin the case
    ``B = 21``.
    """
    resampled = _check_values(values, level)
    alpha = (1.0 - level) / 2.0
    failed = ~np.isfinite(resampled)
    n_failed = int(failed.sum())
    if _failures_reach(n_failed, resampled.size, alpha):
        return float("-inf"), float("inf"), n_failed
    lower_values, upper_values = _fill_failed(resampled, failed)
    return (
        float(np.quantile(lower_values, alpha)),
        float(np.quantile(upper_values, 1.0 - alpha)),
        n_failed,
    )


@dataclass(frozen=True)
class BootstrapInterval:
    """Hold a point estimate with its percentile interval and failure count.

    Attributes
    ----------
    estimate : float
        Statistic on all items.
    lower, upper : float
        Interval bounds. Each can be infinite (see ``percentile_interval``).
    n_failed : int
        Number of resamples with a value that is not finite.
    n_resamples : int
        Number of resamples.
    level : float
        Confidence level (dimensionless).
    """

    estimate: float
    lower: float
    upper: float
    n_failed: int
    n_resamples: int
    level: float


def block_bootstrap_counted(
    statistic: Callable[[np.ndarray], float],
    n_items: int,
    n_resamples: int,
    block: int,
    seed: int | np.random.Generator,
    level: float = 0.95,
) -> BootstrapInterval:
    """Return a block-bootstrap interval that applies the failure rule.

    The resamples are those of ``block_bootstrap``. With an integer seed and
    no failed resample, the estimate and both bounds are equal to the
    output of ``block_bootstrap`` bit for bit.

    Parameters
    ----------
    statistic : Callable[[np.ndarray], float]
        Function of an index array that returns a scalar, or NaN if it
        cannot compute.
    n_items, n_resamples, block, seed
        As in ``block_resample_indices``.
    level : float, optional
        Confidence level.

    Returns
    -------
    BootstrapInterval
        The estimate, the interval, the failure count and the resample count.

    Raises
    ------
    ValueError
        If the statistic returns an array (use ``bootstrap_values`` and
        ``percentile_interval`` for a vector statistic).
    """
    point, values = bootstrap_values(
        statistic, n_items, n_resamples, block, seed
    )
    if values.ndim != 1:
        raise ValueError(
            "block_bootstrap_counted needs a scalar statistic; use "
            "bootstrap_values and percentile_interval for a vector"
        )
    lower, upper, n_failed = percentile_interval(values, level)
    return BootstrapInterval(
        estimate=float(point),
        lower=lower,
        upper=upper,
        n_failed=n_failed,
        n_resamples=int(values.size),
        level=level,
    )


def endpoint_mc_error(
    values: np.ndarray, level: float
) -> tuple[float | None, float | None]:
    """Return the Monte Carlo error of the two ends of a percentile interval.

    This is statistics code that needs the owner's review before a freeze.

    With ``B`` resamples, not infinitely many, each endpoint has some noise
    for fixed data. This is not sampling error, and it decreases as ``B``
    increases. The rank of the ``q`` quantile among ``B`` resamples is
    Binomial(B, q). So the empirical CDF there has the standard deviation
    ``d = sqrt(q (1 - q) / B)``. Let ``Q`` be the empirical quantile
    (``np.quantile``, linear). Then ``(Q(q + d) - Q(q - d)) / 2`` is the
    half-length of the one-standard-error order-statistic interval. It
    estimates ``d / f(F^-1(q))``, the asymptotic standard deviation of the
    endpoint (Bahadur), with ``F`` the bootstrap CDF and ``f`` its density.
    Here ``q`` is ``a = (1 - level) / 2`` or ``1 - a``, with the same ``d``.
    The quantiles use the array of ``percentile_interval``: a failed value
    becomes the finite minimum (lower end) or maximum (upper end). The
    failure count is the ``n_failed`` of the interval. No value is dropped.

    Both values are None, never a number, if one of these conditions is true:

    1. The bound is infinite by the failure rule (``percentile_interval``
       returns an infinite pair).
    2. The failed resamples reach the binomial window: their count is at
       least ``floor((B - 1) (a - d)) + 1``. Then ``Q(q - d)`` (lower) or
       ``Q(q + d)`` (upper) gives weight to a failed value, and the bound can
       become infinite with a different seed. At ``B = 2000`` the counts are
       43 at level 0.95 and 13 at ``1 - 0.05/3``. The bound thresholds are
       50 and 17.
    3. The window is not inside (0, 1): ``q - d <= 0`` or ``q + d >= 1``.
       An example is ``B = 50`` at level ``1 - 0.05/3``.

    A value of exactly 0 is a tie: the endpoint is on an atom of the
    bootstrap distribution.

    Parameters
    ----------
    values : np.ndarray
        All ``B`` resampled values of a scalar statistic, 1-D, with the
        failed values.
    level : float
        Confidence level in (0, 1).

    Returns
    -------
    tuple[float | None, float | None]
        Standard error of the lower and of the upper endpoint, in the units of
        the statistic.

    Raises
    ------
    ValueError
        If ``values`` is not 1-D and non-empty or ``level`` is outside (0, 1).
    """
    resampled = _check_values(values, level)
    n_resamples = resampled.size
    alpha = (1.0 - level) / 2.0
    spread = float(np.sqrt(alpha * (1.0 - alpha) / n_resamples))
    failed = ~np.isfinite(resampled)
    n_failed = int(failed.sum())
    if _failures_reach(n_failed, n_resamples, alpha):  # condition 1
        return None, None
    if alpha - spread <= 0.0 or (1.0 - alpha) + spread >= 1.0:  # condition 3
        return None, None
    if _failures_reach(n_failed, n_resamples, alpha - spread):  # condition 2
        return None, None
    lower_values, upper_values = _fill_failed(resampled, failed)

    def half_range(array: np.ndarray, q: float) -> float:
        """Return ``(Q(q + d) - Q(q - d)) / 2`` of ``array``."""
        upper = np.quantile(array, q + spread)
        return float((upper - np.quantile(array, q - spread)) / 2.0)

    return (
        half_range(lower_values, alpha),
        half_range(upper_values, 1.0 - alpha),
    )


def interval_verdict(
    lower: float,
    upper: float,
    band: tuple[float, float],
    closed: tuple[bool, bool] = (True, True),
) -> Verdict:
    """Compare an interval with a target band, for the bands of v3 section 2.

    The verdict is "pass" if the interval is inside the band, and "fail" if
    it is fully outside the band. Otherwise it is "inconclusive". A band
    ``(a, b)`` with ``a = -inf`` or ``b = +inf`` is one-sided, and its
    infinite edge is always satisfied. ``closed`` tells if each finite edge
    is in the band. The comparison uses the unrounded float64 values. See
    DEC-0008 A1 (boundary rule) in docs/agent/records/decisions.md.

    Parameters
    ----------
    lower, upper : float
        Interval bounds, ``lower <= upper``. A NaN bound gives
        "inconclusive".
    band : tuple[float, float]
        Band edges ``a < b``.
    closed : tuple[bool, bool], optional
        Whether the lower and upper edges are in the band.

    Returns
    -------
    Verdict
        "pass", "fail" or "inconclusive".

    Raises
    ------
    ValueError
        If the band does not have ``a < b``, or if ``lower > upper``.
    """
    edge_a, edge_b = band
    if not edge_a < edge_b:
        raise ValueError(f"band edges must satisfy a < b; got {band}")
    if lower > upper:
        raise ValueError(
            f"interval needs lower <= upper; got ({lower}, {upper})"
        )
    if np.isnan(lower) or np.isnan(upper):
        return "inconclusive"
    closed_a, closed_b = closed
    inside_a = edge_a == -np.inf or (
        lower >= edge_a if closed_a else lower > edge_a
    )
    inside_b = edge_b == np.inf or (
        upper <= edge_b if closed_b else upper < edge_b
    )
    if inside_a and inside_b:
        return "pass"
    below = edge_a > -np.inf and (
        upper < edge_a if closed_a else upper <= edge_a
    )
    above = edge_b < np.inf and (
        lower > edge_b if closed_b else lower >= edge_b
    )
    return "fail" if below or above else "inconclusive"


def _check_labels(labels: Iterable[object]) -> None:
    """Make sure that each label is one of the three verdict words.

    Raises
    ------
    ValueError
        If a label is not "pass", "fail" or "inconclusive".
    """
    unknown = [label for label in labels if label not in _VERDICTS]
    if unknown:
        raise ValueError(f"unknown verdict(s) {unknown}")


def combine_verdicts(parts: Iterable[Verdict]) -> Verdict:
    """Combine the verdicts of the parts of one criterion (v3, section 7).

    Parameters
    ----------
    parts : Iterable[Verdict]
        One or more verdicts.

    Returns
    -------
    Verdict
        "fail" if a part fails. Otherwise "pass" if all parts pass.
        Otherwise "inconclusive".

    Raises
    ------
    ValueError
        If ``parts`` is empty or has a string that is not a verdict.
    """
    listed = list(parts)
    if not listed:
        raise ValueError("combine_verdicts needs at least one part")
    _check_labels(listed)
    if "fail" in listed:
        return "fail"
    return "pass" if all(part == "pass" for part in listed) else "inconclusive"


def overall_verdict(
    by_system: dict[str, Verdict], required: tuple[str, ...] = V3_SYSTEMS
) -> tuple[str, list[str]]:
    """Combine the verdicts of the systems into one (v3, section 7).

    The result is "supported" if each system in ``required`` is present and
    passes. It is "not supported" if a present system fails, whatever is
    missing. Otherwise it is "inconclusive". A missing system has no pass.
    So a smoke or development run with fewer than the three v3 systems can
    never read "supported". ``required`` is the constant ``V3_SYSTEMS``,
    never the systems of the run configuration. The rule gives a result for
    each mix of the three verdicts and missing systems. Only an empty input
    and bad labels raise an error (see Raises). The intersection-union argument
    of v3 section 7 controls the error rate of "supported" only. "Not
    supported" is a union over the systems. See DEC-0016 (overall verdict
    and its error rate) in docs/agent/records/decisions.md.

    Parameters
    ----------
    by_system : dict[str, Verdict]
        Verdict of each system that was run.
    required : tuple[str, ...], optional
        Systems that must all pass. The default is the three v3 systems.

    Returns
    -------
    tuple[str, list[str]]
        The overall verdict and the systems of ``required`` that are absent,
        in the order of ``required``.

    Raises
    ------
    ValueError
        If ``by_system`` is empty, or has a system that is not in
        ``required`` (a system outside v3 must not decide "not supported"),
        or has a value that is not "pass", "fail" or "inconclusive".
    """
    if not by_system:
        raise ValueError(
            "overall_verdict needs at least one system with a verdict"
        )
    outside = [name for name in by_system if name not in required]
    if outside:
        raise ValueError(
            f"system(s) {outside} are not in required {list(required)}"
        )
    _check_labels(by_system.values())
    missing = [name for name in required if name not in by_system]
    values = list(by_system.values())
    if "fail" in values:
        return "not supported", missing
    if not missing and all(v == "pass" for v in values):
        return "supported", missing
    return "inconclusive", missing


def criterion_verdict(
    estimate: float,
    lower: float,
    upper: float,
    band: tuple[float, float],
    closed: tuple[bool, bool] = (True, True),
    *,
    n_states: int,
) -> tuple[Verdict, str | None]:
    """Return the verdict of one criterion and its reason.

    The verdict guards apply in this order (see ``MIN_STATES``):

    1. If ``n_states < MIN_STATES``: inconclusive, reason "n_states < 50".
    2. If the estimate is not finite, or a bound is NaN: inconclusive,
       reason "not computable".
    3. Otherwise ``interval_verdict``. The reason is None for pass and
       fail. For inconclusive, it is "failed resamples >= threshold" if a
       bound is infinite, and "interval meets band edge" if not.

    Parameters
    ----------
    estimate : float
        Point estimate on all states.
    lower, upper : float
        Interval bounds (see ``percentile_interval``).
    band, closed
        As in ``interval_verdict``.
    n_states : int
        Number of states in the full sample, after the removal of the states
        with a value that is not finite.

    Returns
    -------
    tuple[Verdict, str | None]
        The verdict and the reason.
    """
    if n_states < MIN_STATES:
        return "inconclusive", f"n_states < {MIN_STATES}"
    if not np.isfinite(estimate) or np.isnan(lower) or np.isnan(upper):
        return "inconclusive", "not computable"
    verdict = interval_verdict(lower, upper, band, closed)
    if verdict != "inconclusive":
        return verdict, None
    if np.isinf(lower) or np.isinf(upper):
        return verdict, "failed resamples >= threshold"
    return verdict, "interval meets band edge"


def block_bootstrap_dropped(
    statistic: Callable[[np.ndarray], float],
    n_items: int,
    n_resamples: int,
    block: int,
    seed: int | np.random.Generator,
    level: float = 0.95,
) -> tuple[float, float, float, int]:
    """Bootstrap a statistic of item indices, and drop and count NaN values.

    The items are states in time order. The function resamples blocks of
    consecutive states with replacement, which keeps the remaining serial
    dependence. It drops the NaN resamples (``np.nanquantile``), as
    ``block_bootstrap`` does, and counts them. For the failure rule, which
    puts failed resamples at the unfavorable tail, use
    ``block_bootstrap_counted``. ``np.nanquantile`` does not drop a resample
    of +inf or -inf. That resample stays in the quantiles, and this function
    does not count it. If every resample is NaN
    (``n_dropped == n_resamples``), both bounds are NaN and NumPy gives the
    warning ``All-NaN slice``.

    Parameters
    ----------
    statistic : Callable[[np.ndarray], float]
        Function of an index array returning a scalar.
    n_items : int
        Number of items.
    n_resamples : int
        Number of bootstrap resamples.
    block : int
        Block length.
    seed : int or np.random.Generator
        Seed, or a generator that is consumed.
    level : float, optional
        Confidence level.

    Returns
    -------
    tuple[float, float, float, int]
        Point estimate on all items, lower and upper percentile bounds, and
        the number of NaN resamples that were dropped.
    """
    values = np.empty(n_resamples)
    for r, idx in enumerate(
        block_resample_indices(n_items, n_resamples, block, seed)
    ):
        values[r] = statistic(idx)
    alpha = (1.0 - level) / 2.0
    return (
        float(statistic(np.arange(n_items))),
        float(np.nanquantile(values, alpha)),
        float(np.nanquantile(values, 1.0 - alpha)),
        int(np.isnan(values).sum()),
    )


def block_bootstrap(
    statistic: Callable[[np.ndarray], float],
    n_items: int,
    n_resamples: int,
    block: int,
    seed: int | np.random.Generator,
    level: float = 0.95,
) -> tuple[float, float, float]:
    """Bootstrap a statistic of item indices, and drop NaN values silently.

    The result is the first three items of ``block_bootstrap_dropped``. The
    function drops the NaN resamples without a count (``np.nanquantile``).
    To count them, use ``block_bootstrap_dropped``. For the failure rule,
    use ``block_bootstrap_counted``. The tests keep this function as an
    independent reference for the counted version.

    Parameters
    ----------
    statistic : Callable[[np.ndarray], float]
        Function of an index array returning a scalar.
    n_items : int
        Number of items.
    n_resamples : int
        Number of bootstrap resamples.
    block : int
        Block length.
    seed : int or np.random.Generator
        Seed, or a generator that is consumed.
    level : float, optional
        Confidence level.

    Returns
    -------
    tuple[float, float, float]
        Point estimate on all items, lower and upper percentile bounds.
    """
    return block_bootstrap_dropped(
        statistic, n_items, n_resamples, block, seed, level
    )[:3]


def ols_slope(x_values: np.ndarray, y_values: np.ndarray) -> float:
    """Return the least-squares slope of ``y`` on ``x``, with an intercept."""
    x_c = x_values - x_values.mean()
    return float(np.sum(x_c * (y_values - y_values.mean())) / np.sum(x_c**2))


def partial_correlation(
    target: np.ndarray, variable: np.ndarray, controls: np.ndarray
) -> float:
    """Correlate ``target`` and ``variable`` after removing ``controls``.

    The function regresses each series on the controls and a constant. The
    partial correlation is the correlation of the two residuals.

    Parameters
    ----------
    target : np.ndarray
        Response ``(n,)``.
    variable : np.ndarray
        Variable of interest ``(n,)``.
    controls : np.ndarray
        Control variables ``(n, p)``.

    Returns
    -------
    float
        Partial correlation coefficient.
    """
    design = np.column_stack([np.ones(len(target)), controls])
    resid_t = target - design @ np.linalg.lstsq(design, target, rcond=None)[0]
    resid_v = (
        variable - design @ np.linalg.lstsq(design, variable, rcond=None)[0]
    )
    return float(np.corrcoef(resid_t, resid_v)[0, 1])


def spearman(a_values: np.ndarray, b_values: np.ndarray) -> float:
    """Return the Spearman rank correlation of two series."""
    return float(sps.spearmanr(a_values, b_values).statistic)
