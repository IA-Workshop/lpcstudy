"""Compute one weight for all states (the simplest rule to beat)."""

from __future__ import annotations

import numpy as np

from lpc.blend.weight import curvature
from lpc.forecast.moments import EnsembleMoments


def _pooled_sums(
    moments: EnsembleMoments, members: np.ndarray | None = None
) -> tuple[np.ndarray, np.ndarray]:
    """Return ``(sum b, sum c)`` per horizon over a pool of states.

    The per-state moments are ``b = E[e_P (e_P - e_C)]`` and the curvature
    ``c = E[(e_C - e_P)^2]`` (squared error units). ``e_C`` and ``e_P`` are
    the CP and PLP forecast errors against the noise-free truth. ``E`` is
    the mean over the noise draws of a state. With ``members=None``, the
    pool is every state. Otherwise it is the listed state indices.
    """
    rows = slice(None) if members is None else np.asarray(members)
    numerator = np.sum((moments.sq_plp - moments.cross)[rows], axis=0)
    denominator = np.sum(curvature(moments)[rows], axis=0)
    return numerator, denominator


def pooled_floor_count(
    moments: EnsembleMoments, members: np.ndarray | None = None
) -> int:
    """Count horizons where a pooled curvature is below the ``1e-300`` floor.

    The count applies to A2 (:func:`global_weight`, all states) and to the
    regime weights (:func:`regime_weight`, the given members). The
    denominator is ``sum_i c_i`` per horizon, as in those functions. The
    pooled weight divides by that sum. A sum below the floor leaves the
    weight undefined at that horizon. No per-state lower bound on ``c_i`` is
    claimed. A bound such as ``c_i >= rho^2 / k`` needs the expectation to
    include the library noise, and that hypothesis is not established. The
    smallest per-state curvature in the DEV-2 prototype data is
    ``0.012 rho^2``. A nonzero count is a warning sign.

    Parameters
    ----------
    moments : EnsembleMoments
        Oracle moments, arrays of shape ``(n, nH)``.
    members : np.ndarray, optional
        State indices of the pool (default: all states).

    Returns
    -------
    int
        Number of horizons with ``sum c < 1e-300``.
    """
    _, denominator = _pooled_sums(moments, members)
    return int(np.sum(denominator < 1e-300))


def pooled_weight(
    moments: EnsembleMoments, members: np.ndarray | None = None
) -> np.ndarray:
    """Return the clipped pooled minimizer ``clip(sum b / sum c, 0, 1)``.

    The denominator is floored at ``1e-300``. ``b`` and ``c`` are as in
    ``_pooled_sums``.
    """
    numerator, denominator = _pooled_sums(moments, members)
    return np.clip(numerator / np.maximum(denominator, 1e-300), 0.0, 1.0)


def global_weight(moments: EnsembleMoments) -> np.ndarray:
    """Return A2, the one weight that minimizes the pooled error, per horizon.

    The result has the shape ``(nH,)``: one weight for all states at each
    horizon (dimensionless).
    """
    return pooled_weight(moments)
