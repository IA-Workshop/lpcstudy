"""Name the repair that is predicted to lower the forecast error most."""

from __future__ import annotations

import numpy as np

CANNOT_TELL: int = -1
"""Name of a moment at which two repairs help about equally."""


def best_repair(predicted: np.ndarray, margin: float = 1.25) -> np.ndarray:
    """Return the repair with the smallest predicted error of each moment.

    Parameters
    ----------
    predicted : np.ndarray
        Predicted error after each repair, ``(n, k)`` with ``k >= 2``.
    margin : float, optional
        The method gives an answer only if the second smallest error is more
        than ``margin`` times the smallest.

    Returns
    -------
    np.ndarray
        Column of the repair, ``(n,)``, or ``CANNOT_TELL``. A moment with a
        value that is not finite or not positive also gets ``CANNOT_TELL``.

    Raises
    ------
    ValueError
        If there are fewer than two repairs, or if ``margin`` is below 1.
    """
    predicted = np.asarray(predicted, dtype=np.float64)
    if predicted.ndim != 2 or predicted.shape[1] < 2:
        raise ValueError(f"need (n, k >= 2) errors, got {predicted.shape}")
    if not margin >= 1.0:
        raise ValueError(f"margin must be at least 1, got {margin}")
    usable = (np.isfinite(predicted) & (predicted > 0)).all(axis=1)
    ordered = np.sort(predicted, axis=1)
    clear = usable & (ordered[:, 1] > margin * ordered[:, 0])
    return np.where(clear, np.argmin(predicted, axis=1), CANNOT_TELL)
