"""Name the cause of each pendulum error, and count the right names.

The rules are in ``docs/agent/notes/2026-12-25-pendulum-causes.md``. Arrays of
all launches have the shape ``(launches, states)``. What is usual for a launch
comes from the other launches only.
"""

from __future__ import annotations

from collections.abc import Callable

import numpy as np
from scipy.stats import norm

from lpc.randomness import make_rng

CANNOT_TELL = -1
NOT_LARGE = -2
"""The predicted error is at most the usual one, so it gets no amplifier."""

SOURCES = ("readings", "equations")
COPY_SOURCES = ("readings", "recurrence")
AMPLIFIERS = ("size", "gain", "alignment")

SHARES = (1 / 3, 2 / 3)
"""The fixed rule names the second source above the upper share."""

ODDS = 0.75
"""The careful rule needs this probability for a name."""

CLEAR = 0.2
"""Least lead of the largest log factor over the second one."""

MEDIAN_SQUARE = 0.455
"""Median of chi-square with one degree of freedom."""

RESAMPLES = 2000


def usual_value(
    values: np.ndarray, statistic: Callable = np.median
) -> np.ndarray:
    """Return a statistic of all other launches, in the shape of the input."""
    parts = [statistic(np.delete(values, k, 0)) for k in range(len(values))]
    return np.repeat(np.array(parts)[:, None], values.shape[1], axis=1)


def equation_share(
    error: np.ndarray, law: np.ndarray, push: np.ndarray
) -> np.ndarray:
    """Return the predicted share of the equations in the squared error.

    The strength of the pushes comes from the mean errors of the other
    launches. ``error`` is signed, ``(launches, states, draws)``.
    """
    strength = usual_value(error.mean(axis=2) ** 2 / push**2) / MEDIAN_SQUARE
    wrong = strength * push**2
    return wrong / (law**2 + wrong)


def name_share(share: np.ndarray) -> np.ndarray:
    """Apply the fixed rule to the share of the second source."""
    low, high = SHARES
    return np.where(share > high, 1, np.where(share < low, 0, CANNOT_TELL))


def equation_odds(share: np.ndarray) -> np.ndarray:
    """Return the probability that the equations are the larger source here.

    The error of the equations at one moment is a normal variable whose mean
    square is their share. It is larger than the error of the readings with
    this probability.
    """
    return 2 * norm.sf(np.sqrt((1 - share) / share))


def name_odds(odds: np.ndarray) -> np.ndarray:
    """Apply the careful rule to the odds of the second source."""
    return np.where(odds >= ODDS, 1, np.where(odds <= 1 - ODDS, 0, CANNOT_TELL))


def name_amplifier(factors: np.ndarray, law: np.ndarray) -> np.ndarray:
    """Name the factor that makes a predicted error larger than usual.

    ``factors`` has the three factors of the law, ``(launches, states, 3)``.
    """
    usual = np.stack([usual_log(factors[..., k]) for k in range(3)], axis=-1)
    excess = np.log(factors / usual)
    order = np.sort(excess, axis=-1)
    clear = order[..., 2] - order[..., 1] > CLEAR
    names = np.where(clear, excess.argmax(axis=-1), CANNOT_TELL)
    return np.where(law > usual_value(law), names, NOT_LARGE)


def usual_log(values: np.ndarray) -> np.ndarray:
    """Return the exponential of the usual logarithm."""
    return np.exp(usual_value(np.log(values)))


def score_names(
    names: np.ndarray, repaired: np.ndarray, labels: tuple[str, ...]
) -> dict:
    """Count how often the repair of the named cause helps most.

    Parameters
    ----------
    names : np.ndarray
        Number of the named cause, or a negative number for no name.
    repaired : np.ndarray
        Error after the repair of each cause, one more axis than ``names``.
    labels : tuple[str, ...]
        Names of the causes.

    Returns
    -------
    dict
        The share of right names with a 95% interval from resamples of whole
        launches, the share of the best single name, and the counts. The
        shares are None if no moment has a name.
    """
    told, best = names >= 0, repaired.argmin(axis=-1)
    counts = {label: int((names == k).sum()) for k, label in enumerate(labels)}
    counts["cannot tell"] = int((names == CANNOT_TELL).sum())
    if not told.any():
        return {"right": None, "best_single": None, "named": counts}
    right = ((names == best) & told).sum(axis=1)
    total = told.sum(axis=1)
    rng = make_rng(20261225, "pendulum", "cause", "bootstrap")
    draws = rng.integers(0, len(names), (RESAMPLES, len(names)))
    shares = right[draws].sum(axis=1) / np.maximum(total[draws].sum(axis=1), 1)
    return {
        "right": float(right.sum() / total.sum()),
        "interval": np.quantile(shares, [0.025, 0.975]).tolist(),
        "best_single": float(np.bincount(best[told]).max() / told.sum()),
        "moments": int(told.sum()),
        "named": counts,
    }
