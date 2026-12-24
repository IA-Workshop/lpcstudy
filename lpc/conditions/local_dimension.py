"""Estimate the local dimension of the attractor around a state."""

from __future__ import annotations

import numpy as np
from scipy.spatial import cKDTree

from lpc.threads import worker_count


def local_dimension_counted(
    reference: np.ndarray, queries: np.ndarray, n_neighbors: int = 20
) -> tuple[np.ndarray, np.ndarray]:
    """Estimate the local dimension, and flag the floored distances.

    The estimate is the Levina-Bickel maximum-likelihood estimate of the
    dimension of the set of the reference points, seen from each query
    point. It uses the ratios of the distances to the ``k`` nearest
    neighbors. A distance below ``1e-300`` is set to ``1e-300`` before the
    logarithm. Such a distance comes from an exact copy of the query in the
    reference, which the contract excludes. The flag marks those states
    (counter ``local_dim_zero_distance``).

    Parameters
    ----------
    reference : np.ndarray
        Reference sample of whitened states, shape ``(N, m)``.
    queries : np.ndarray
        Whitened query states that are not in ``reference``, shape
        ``(n, m)``.
    n_neighbors : int, optional
        Number of neighbors ``k``.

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

    This value is the independent reference of hypothesis H1a, "the analog
    seed shrinks with library size as nearest-neighbor theory predicts" (v3,
    section 2). ``S = sum_{j<k} ln(T_k / T_j)`` is the sum of the ``k - 1``
    log distance ratios of a state. If the neighbors are uniform on a flat
    set of dimension ``d``, then ``S d ~ Gamma(k - 1, 1)``. Thus
    ``E[S / (k - 1)] = 1 / d`` exactly (Levina and Bickel 2005, NIPS 17,
    section 3.1). The inverse of ``(k - 2) / S`` is too high by
    ``1 / (k - 2)``, 5.6 % at ``k = 20``. This function corrects for it, so
    that ``inverse_dimension(local_dimension_counted(r, q, k)[0], k)`` is
    ``S / (k - 1)``.

    Parameters
    ----------
    local_dim : np.ndarray
        First output of ``local_dimension_counted``, shape ``(n,)``. NaN
        stays NaN. Infinity (``S = 0``) gives 0. The caller excludes and
        counts such states.
    n_neighbors : int, optional
        The ``k`` of ``local_dim``, with the same default as
        ``local_dimension_counted``.

    Returns
    -------
    np.ndarray
        ``(k - 2) / ((k - 1) local_dim)``, shape ``(n,)`` (dimensionless).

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
