"""Turn bootstrap values into an interval, and give its numerical error."""

from __future__ import annotations

import numpy as np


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


def endpoint_mc_error(
    values: np.ndarray, level: float
) -> tuple[float | None, float | None]:
    """Return the Monte Carlo error of the two ends of a percentile interval.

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
