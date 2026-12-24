"""Correct p-values when several hypotheses are tested together."""

from __future__ import annotations

import numpy as np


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
