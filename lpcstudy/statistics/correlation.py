"""Measure how two series vary together."""

from __future__ import annotations

import numpy as np
from scipy import stats as sps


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
