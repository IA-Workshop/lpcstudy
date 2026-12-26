"""Estimate how much wrong equations miss, from forecasts of the past.

A stored moment has a known future: the readings that came next. The method
repeats the physics forecast at each stored moment and subtracts that future.
Noise gives misses that cancel in a mean. Wrong equations give a miss that
nearby states share. Thus the mean miss at the stored moments nearest to the
present state estimates the miss of the equations there.

Correcting a model with its past errors at similar states is known (Gao et al.
2006, doi 10.1088/1009-1963/15/4/038; Delle Monache et al. 2011, doi
10.1175/2011mwr3653.1). Here the mean miss is not a correction. It is tested
against the known noise, to say if the equations limit the forecast.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from scipy.spatial import cKDTree
from scipy.stats import norm

from lpc.threads import worker_count


@dataclass(frozen=True)
class PastMisses:
    """Hold the physics forecasts of the stored moments.

    ``L`` counts the stored moments and ``m`` the state variables. A forecast
    can fail: wrong equations can carry a badly fitted state to infinity. Such
    a moment stays in the arrays with values that are not finite. It has no
    place among the nearest moments, and it counts as an infinite miss of the
    whole record.
    """

    states: np.ndarray
    """Fitted whitened state of each stored moment, ``(L, m)``."""

    misses: np.ndarray
    """Forecast minus the noisy reading that came next, ``(L,)``."""

    variances: np.ndarray
    """Variance of each miss that the noise alone explains, ``(L,)``."""

    @property
    def usable(self) -> np.ndarray:
        """Tell which forecasts are finite, ``(L,)``."""
        table = np.column_stack([self.states, self.misses, self.variances])
        return np.isfinite(table).all(axis=1)

    def nearest(self, present: np.ndarray, count: int) -> np.ndarray:
        """Return the usable moments nearest to each finite state, ``(n, k)``.

        Raises
        ------
        ValueError
            If ``count`` is below 2 or above the number of usable moments.
        """
        usable = np.flatnonzero(self.usable)
        if not 2 <= count <= len(usable):
            raise ValueError(f"cannot average {count} of {len(usable)} misses")
        tree = cKDTree(self.states[usable])
        _, near = tree.query(present, k=count, workers=worker_count())
        return usable[near]


def mean_miss(
    past: PastMisses, present: np.ndarray, count: int = 20
) -> tuple[np.ndarray, np.ndarray]:
    """Return the mean miss near each present state, and its variance.

    Each miss has the inverse of its variance as its weight. The variance of
    the mean assumes that the noise of the neighbors is independent.

    Parameters
    ----------
    past : PastMisses
        The forecasts of the stored moments.
    present : np.ndarray
        Fitted whitened present states, ``(n, m)``.
    count : int, optional
        Number of nearest stored moments, at least 2.

    Returns
    -------
    tuple[np.ndarray, np.ndarray]
        The mean and its variance, each ``(n,)``. Both are NaN for a present
        state that is not finite, and everywhere if fewer than ``count`` past
        forecasts are usable: then the record holds no local estimate.

    Raises
    ------
    ValueError
        If ``count`` is below 2 or above the number of stored moments.
    """
    if not 2 <= count <= len(past.misses):
        raise ValueError(f"cannot average {count} of {len(past.misses)} misses")
    mean, variance = np.full((2, len(present)), np.nan)
    if past.usable.sum() < count:
        return mean, variance
    known = np.isfinite(present).all(axis=1)
    near = past.nearest(present[known], count)
    weight = 1.0 / past.variances[near]
    total = weight.sum(axis=1)
    mean[known] = (weight * past.misses[near]).sum(axis=1) / total
    variance[known] = 1.0 / total
    return mean, variance


def systematic_square(
    mean: np.ndarray, variance: np.ndarray, threshold: float = 3.0
) -> np.ndarray:
    """Return the squared miss that the noise does not explain.

    The square of a noisy mean is too large by the variance, so the function
    subtracts it. The result is zero where the mean is less than ``threshold``
    standard errors from zero.

    Raises
    ------
    ValueError
        If ``threshold`` is below 1, where the result could be negative.
    """
    if not threshold >= 1.0:
        raise ValueError(f"threshold must be at least 1, got {threshold}")
    square = mean**2
    return np.where(square < threshold**2 * variance, 0.0, square - variance)


def excess_spread(past: PastMisses, least: float = 0.1) -> float:
    """Return how much larger the past misses are than the noise explains.

    The value is the ratio of the variance that the equations add to the
    variance from the noise, over the whole record. It comes from the median of
    the standardized absolute misses, because a few fits in a wrong minimum can
    dominate a mean. A value below ``least`` counts as 0, right equations.
    """
    standard = np.full(len(past.misses), np.inf)
    usable = past.usable
    standard[usable] = np.abs(past.misses[usable])
    standard[usable] /= np.sqrt(past.variances[usable])
    ratio = (np.median(standard) / norm.ppf(0.75)) ** 2 - 1.0
    return float(ratio) if ratio >= least else 0.0


def expected_square(
    mean: np.ndarray, variance: np.ndarray, excess: float, count: int = 20
) -> np.ndarray:
    """Return the expected squared miss of the equations at each moment.

    The whole record says how large the miss usually is, and the nearest
    stored moments say how large it is here. Both are normal with known
    variances, so the best estimate moves the local mean toward zero by a fixed
    share (empirical Bayes), and its remaining variance is added. With
    ``excess`` 0 the result is 0 everywhere.

    Parameters
    ----------
    mean, variance : np.ndarray
        The output of ``mean_miss``.
    excess : float
        The output of ``excess_spread``.
    count : int, optional
        Number of stored moments in each mean.
    """
    kept = 1.0 - 1.0 / (excess * count + 1.0)
    return (kept * mean) ** 2 + kept * variance


def best_on_past(misses: np.ndarray) -> int:
    """Return the setting whose past forecasts missed least.

    ``misses`` holds one column for each setting of the method, such as a
    window length, ``(L, k)``. The function compares the medians of the
    absolute misses, because a few fits in a wrong minimum can dominate a mean.
    A forecast that is not finite counts as an infinite miss.
    """
    size = np.where(np.isfinite(misses), np.abs(misses), np.inf)
    return int(np.argmin(np.median(size, axis=0)))


def adapt_setting(
    predicted: np.ndarray, usual: int, margin: float = 1.25
) -> np.ndarray:
    """Choose a setting for each moment, ``(n,)``.

    Parameters
    ----------
    predicted : np.ndarray
        Predicted error of each setting, ``(n, k)``.
    usual : int
        The setting that is used without a clear reason to leave it.
    margin : float, optional
        The method leaves ``usual`` only if its predicted error is more than
        ``margin`` times the smallest. It also keeps ``usual`` where a
        prediction is not finite.
    """
    best = np.argmin(predicted, axis=1)
    lowest = np.min(predicted, axis=1)
    clear = predicted[:, usual] > margin * lowest
    usable = np.isfinite(predicted).all(axis=1)
    return np.where(clear & usable, best, usual)
