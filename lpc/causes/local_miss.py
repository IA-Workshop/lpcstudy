"""Estimate the miss of the equations near a state from the whole record.

The past misses of a forecast are a noisy sample of a function of the state.
The method smooths them, and the record itself chooses how. Each candidate
smoother predicts past misses from the other ones, and the smoother with the
smallest error is used for the present. That error also says how far the
estimate can be from the truth.

The choice by leave-one-out prediction is cross-validation (Stone 1974, doi
10.1111/j.2517-6161.1974.tb00994.x). The straight line with tricube weights is
local regression (Cleveland 1979, doi 10.1080/01621459.1979.10481038).
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from scipy.spatial import cKDTree

from lpc.causes.hindcast import PastMisses, excess_spread
from lpc.threads import worker_count


@dataclass(frozen=True)
class SmootherChoices:
    """Hold what the record can choose from."""

    counts: tuple[int, ...] = (10, 20, 40, 80, 160, 320)
    """Numbers of nearest stored moments."""

    slopes: tuple[bool, ...] = (False, True)
    """False takes the mean of the neighbors. True fits a straight line."""

    tested: int = 2500
    """Stored moments that are predicted from the other ones."""

    cut: float = 4.0
    """Larger standardized misses are cut to this many standard deviations,
    because a few fits in a wrong minimum can dominate a mean."""


@dataclass(frozen=True)
class LocalMiss:
    """Hold the estimated miss at each present state, in noise units.

    A value of 1 is the standard deviation that the noise gives to the miss.
    """

    mean: np.ndarray
    """Estimated miss, ``(n,)``. NaN for a state that is not finite."""

    variance: float
    """Variance of the true miss about the estimate."""

    count: int
    """Chosen number of neighbors. 0 if the record allows no choice."""

    slope: bool
    """True if the record chose the straight line."""

    kept: float
    """Chosen factor from 0 to 1 that moves the estimate toward zero."""

    @property
    def square(self) -> np.ndarray:
        """Return the expected squared miss at each present state."""
        return self.mean**2 + self.variance


def estimate_miss(
    past: PastMisses,
    present: np.ndarray,
    gap: int,
    choices: SmootherChoices | None = None,
) -> LocalMiss:
    """Estimate the miss of the equations at each present state.

    Parameters
    ----------
    past : PastMisses
        The forecasts of the stored moments, in the order of time.
    present : np.ndarray
        Fitted whitened present states, ``(n, m)``.
    gap : int
        A stored moment is predicted without the moments that are at most this
        many places away in the record. They share its noise.
    choices : SmootherChoices, optional
        What the record can choose from.

    Returns
    -------
    LocalMiss
        All values are NaN if the record is too short for each choice.
    """
    choices = choices or SmootherChoices()
    place = np.flatnonzero(past.usable)
    counts = [k for k in choices.counts if k + 2 * gap < len(place)]
    mean = np.full(len(present), np.nan)
    if not counts:
        return LocalMiss(mean, np.nan, 0, False, np.nan)
    states = past.states[place]
    limit = choices.cut * np.sqrt(1.0 + excess_spread(past))
    misses = past.misses[place] / np.sqrt(past.variances[place])
    misses = np.clip(misses, -limit, limit)
    tree = cKDTree(states)
    most = max(counts)
    size = min(choices.tested, len(place))
    tested = np.linspace(0, len(place) - 1, size).astype(int)
    _, near = tree.query(
        states[tested], k=most + 2 * gap + 1, workers=worker_count()
    )
    close = np.abs(place[near] - place[tested][:, None]) <= gap
    order = np.argsort(close, axis=1, kind="stable")[:, :most]
    near = np.take_along_axis(near, order, axis=1)

    def smooth(
        at: np.ndarray, near: np.ndarray, count: int, slope: bool
    ) -> np.ndarray:
        """Return the smoothed misses at the states ``at``."""
        near = near[:, :count]
        if slope:
            return fit_lines(states[near] - at[:, None], misses[near])
        return misses[near].mean(axis=1)

    best = (np.inf, counts[0], False, 0.0)
    truth = misses[tested]
    for count in counts:
        for slope in choices.slopes:
            guess = smooth(states[tested], near, count, slope)
            power = guess @ guess
            kept = np.clip(guess @ truth / power, 0.0, 1.0) if power else 0.0
            error = float(np.mean((truth - kept * guess) ** 2))
            best = min(best, (error, count, slope, float(kept)))
    error, count, slope, kept = best
    known = np.isfinite(present).all(axis=1)
    if known.any():
        _, near = tree.query(present[known], k=count, workers=worker_count())
        mean[known] = kept * smooth(present[known], near, count, slope)
    # The noise of a single past miss has variance 1 in these units.
    return LocalMiss(mean, max(error - 1.0, 0.0), count, slope, kept)


def fit_lines(
    offsets: np.ndarray, values: np.ndarray, ridge: float = 0.01
) -> np.ndarray:
    """Fit a straight line to each neighborhood and return its center value.

    Parameters
    ----------
    offsets : np.ndarray
        Neighbor states minus the state of interest, ``(n, k, m)``.
    values : np.ndarray
        Values at the neighbors, ``(n, k)``.
    ridge : float, optional
        Penalty on the slopes as a share of the total weight. It keeps the fit
        stable where the neighbors lie on a surface.
    """
    distance = np.linalg.norm(offsets, axis=2)
    reach = np.maximum(distance.max(axis=1), np.finfo(float).tiny)[:, None]
    # Slightly more than the reach, so that the last neighbor counts too.
    weight = (1.0 - (distance / (1.001 * reach)) ** 3) ** 3
    ones = np.ones(values.shape + (1,))
    design = np.concatenate([ones, offsets / reach[:, :, None]], axis=2)
    weighted = design * weight[:, :, None]
    normal = np.einsum("nki,nkj->nij", weighted, design)
    penalty = ridge * np.eye(design.shape[2])
    penalty[0, 0] = 0.0
    normal += penalty * weight.sum(axis=1)[:, None, None]
    right = np.einsum("nki,nk->ni", weighted, values)
    return np.linalg.solve(normal, right[:, :, None])[:, 0, 0]
