"""Estimate the local dimension of the attractor around a state.

The estimate is the maximum-likelihood estimate of Levina and Bickel. It uses
``S = sum_{j<k} ln(T_k / T_j)``, the sum of the log ratios of the distances
``T_j`` from a state to its ``k`` nearest neighbors.
"""

from __future__ import annotations

import numpy as np
from scipy.spatial import cKDTree

from lpc.threads import worker_count


def local_dimension_counted(
    reference: np.ndarray, queries: np.ndarray, n_neighbors: int = 20
) -> tuple[np.ndarray, np.ndarray]:
    """Estimate the local dimension, and flag the floored distances.

    The Levina-Bickel estimate uses the distances from a query to its ``k``
    nearest reference points. Both sets are whitened states, ``(N, m)`` and
    ``(n, m)``. A distance below ``1e-300`` is set to ``1e-300`` before the
    logarithm. It comes from an exact copy of the query in the reference,
    which the contract excludes. The counter is ``local_dim_zero_distance``.

    Returns
    -------
    dims : np.ndarray
        Local dimensions ``(k - 2) / S``, shape ``(n,)``, with ``S`` the sum
        of the log distance ratios (dimensionless).
    floored : np.ndarray
        Boolean, shape ``(n,)``. True if one or more of the ``k`` distances
        is below ``1e-300``.
    """
    dist, _ = cKDTree(reference).query(
        queries, k=n_neighbors, workers=worker_count()
    )
    floored = (dist < 1e-300).any(axis=1)
    dist = np.maximum(dist, 1e-300)
    logs = np.log(dist[:, -1:] / dist[:, :-1])
    return (n_neighbors - 2) / np.sum(logs, axis=1), floored


def inverse_dimension(
    local_dim: np.ndarray, n_neighbors: int = 20
) -> np.ndarray:
    """Return the Levina-Bickel inverse dimension ``S / (k - 1)`` of each state.

    ``local_dim`` is the first output of ``local_dimension_counted`` for the
    same ``k``. NaN stays NaN, and infinity (``S = 0``) gives 0. The caller
    excludes and counts such states.

    This value is the independent reference of hypothesis H1a (v3, section
    2). Its mean is ``1 / d`` exactly if the neighbors are uniform on a flat
    set of dimension ``d``, because then ``S d ~ Gamma(k - 1, 1)`` (Levina
    and Bickel 2005, NIPS 17, section 3.1). The plain inverse of
    ``local_dim`` is too high by ``1 / (k - 2)``, 5.6 % at ``k = 20``.

    Raises
    ------
    ValueError
        If ``n_neighbors < 3``. At ``k = 2`` the estimate is always 0.
    """
    if n_neighbors < 3:
        raise ValueError(f"n_neighbors must be at least 3; got {n_neighbors}")
    return (n_neighbors - 2) / (
        (n_neighbors - 1) * np.asarray(local_dim, dtype=float)
    )
