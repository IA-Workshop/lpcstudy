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

    A bootstrap resample draws the data again with replacement. The spread of
    a statistic over the resamples estimates its sampling variation.
    Consecutive states are not independent, so the function draws blocks of
    ``block`` consecutive items. The start of each block is uniform and random.
    The blocks are joined and cut to ``n_items``.

    ``seed`` is an integer, or a generator that advances. To give two
    statistics the same resamples, use the same integer, or a new generator
    from the same labels. The arrays are drawn lazily.

    Raises
    ------
    ValueError
        If ``n_items`` or ``block`` is below 1, or ``n_resamples`` is negative.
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

    ``statistic`` takes an index array. It returns a scalar, or a 1-D array of
    fixed length ``q`` for quantities that share the resamples. It returns NaN
    if it cannot compute. This function does not catch exceptions. The other
    arguments are those of ``block_resample_indices``.

    The result is the value on all items, then the resampled values with the
    shape ``(n_resamples,)`` or ``(n_resamples, q)``. Values that are not
    finite stay in the array.

    Raises
    ------
    ValueError
        If the statistic does not return a scalar or a 1-D array, or if its
        shape changes.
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

    ``statistic`` takes an index array and returns a scalar, or NaN if it
    cannot compute. ``level`` is the confidence level. The other arguments are
    those of ``block_resample_indices``.

    The resamples are those of ``block_bootstrap``. With an integer seed and no
    failed resample, the estimate and both bounds are equal to its output bit
    for bit.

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

    The arguments are those of ``block_bootstrap_counted``, which applies the
    failure rule: it puts failed resamples at the unfavorable tail. This
    function drops the NaN resamples instead (``np.nanquantile``). It does not
    drop or count a resample of +inf or -inf. If every resample is NaN, both
    bounds are NaN, and NumPy gives the warning ``All-NaN slice``.

    The result is the estimate on all items, the lower and upper percentile
    bounds, and the number of dropped resamples.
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

    The result is the first three items of ``block_bootstrap_dropped``: the
    estimate and both bounds, without the count. For the failure rule, use
    ``block_bootstrap_counted``. The tests keep this function as an independent
    reference for the counted version.
    """
    return block_bootstrap_dropped(
        statistic, n_items, n_resamples, block, seed, level
    )[:3]
