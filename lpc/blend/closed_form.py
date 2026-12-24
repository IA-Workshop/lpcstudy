"""Compute the weight from the four conditions with a formula."""

from __future__ import annotations

import numpy as np


def closed_form_weight(eps_sq: np.ndarray, delta_sq: np.ndarray) -> np.ndarray:
    """Return the closed-form weight on CP (FW Corollary 1).

    The weight is ``w = delta^2 / (eps^2 + delta^2)``, with ``eps`` the
    analog seed and ``delta`` the estimation seed. A smaller ``eps`` gives CP
    more weight. The denominator is floored at ``1e-300``. The arguments
    have any common shape.
    """
    return delta_sq / np.maximum(eps_sq + delta_sq, 1e-300)


def closed_form_floor_count(eps_sq: np.ndarray, delta_sq: np.ndarray) -> int:
    """Count the entries where the ``1e-300`` floor of the weight binds.

    The floor in :func:`closed_form_weight` binds where
    ``eps^2 + delta^2 < 1e-300``. The theory gives ``eps^2 > 0`` (FW
    Lemma 1). Thus a nonzero count on oracle seeds (A4o) or on proxies (A4)
    is a warning sign. A NaN does not count, because ``NaN < x`` is False.
    The NaN goes into the weight.

    Parameters
    ----------
    eps_sq, delta_sq : np.ndarray
        Squared seeds, any common shape.

    Returns
    -------
    int
        Number of entries with ``eps_sq + delta_sq < 1e-300``.
    """
    return int(np.sum(eps_sq + delta_sq < 1e-300))
