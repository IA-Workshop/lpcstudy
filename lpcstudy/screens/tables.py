"""Select horizons and usable states from the arrays of a screen.

An array of a screen has one row for each state. A two-dimensional array also
has one column for each horizon.
"""

from __future__ import annotations

import numpy as np


def keep_horizons(
    arrays: dict[str, np.ndarray], horizons: tuple[int, ...]
) -> dict[str, np.ndarray]:
    """Keep the columns of the scored horizons in each two-dimensional array."""
    columns = list(horizons)
    return {k: v[:, columns] if v.ndim == 2 else v for k, v in arrays.items()}


def at_horizon(arrays: dict[str, np.ndarray], j: int) -> dict[str, np.ndarray]:
    """Return one value for each state, at horizon number ``j``."""
    return {k: v[:, j] if v.ndim == 2 else v for k, v in arrays.items()}


def usable_states(columns: list[np.ndarray]) -> np.ndarray:
    """Mark the states whose values are all finite and positive.

    The scores use logarithms. The caller counts the other states as dropped.
    """
    table = np.column_stack(columns)
    return (np.isfinite(table) & (table > 0)).all(axis=1)
