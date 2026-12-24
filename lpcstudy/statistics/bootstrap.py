"""Resample a time series in blocks, to find how certain a statistic is."""

from __future__ import annotations

from collections.abc import Callable, Iterator
from dataclasses import dataclass

import numpy as np

from lpcstudy.statistics.intervals import percentile_interval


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
