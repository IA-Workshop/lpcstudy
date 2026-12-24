"""Measure how much of the variation of an error a prediction explains."""

from __future__ import annotations

from itertools import permutations

import numpy as np


def explained_share(prediction: np.ndarray, target: np.ndarray) -> float:
    """Return the R^2 of a log prediction with slope 1 and a free offset.

    The value is negative if the prediction is worse than a constant.
    """
    return float(1.0 - np.var(target - prediction) / np.var(target))


def shapley_shares(
    factors: dict[str, np.ndarray], target: np.ndarray
) -> dict[str, float]:
    """Split the R^2 of a linear fit between its factors.

    The Shapley share of a factor is its mean gain in R^2 over all orders in
    which the factors can enter the fit. The shares add up to the R^2 of the
    fit with all factors.
    """

    def fit_r2(names: tuple[str, ...]) -> float:
        """Return the R^2 of the least-squares fit on the named factors."""
        design = np.column_stack(
            [np.ones(len(target)), *(factors[n] for n in names)]
        )
        residual = target - design @ np.linalg.lstsq(design, target)[0]
        return 1.0 - float(np.mean(residual**2) / np.var(target))

    shares = dict.fromkeys(factors, 0.0)
    orders = list(permutations(factors))
    for order in orders:
        before = 0.0
        for k, name in enumerate(order):
            after = fit_r2(order[: k + 1])
            shares[name] += (after - before) / len(orders)
            before = after
    return shares
