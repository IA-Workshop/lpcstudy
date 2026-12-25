"""Compute the best weight between two forecasts, and the cost of another.

A blend is ``w * analog + (1 - w) * physics``.
"""

from __future__ import annotations

import numpy as np

from lpc.forecast.moments import EnsembleMoments


def oracle_weight(moments: EnsembleMoments, clip: bool = True) -> np.ndarray:
    """Return the weight on CP with the least mean squared error at each state.

    The best weight is ``u = E[e_P (e_P - e_C)] / E[(e_C - e_P)^2]``, clipped
    to [0, 1] if ``clip`` is True (Theorem P1, proposal_and_methods_v3.md).
    ``E`` is the mean over the noise draws of a state. ``u`` is the exact
    minimizer of the mean of ``(w e_C + (1 - w) e_P)^2``. It is Proposition 3
    of Mathematical Framework v2 with sample moments. Thus it includes the
    copied-noise term and the cross-covariance of the seeds. The curvature
    has a floor of ``1e-300`` before the division.

    The weights have the shape ``(n, nH)`` for ``n`` states and ``nH``
    horizons (dimensionless).
    """
    curv = curvature(moments)
    raw = (moments.sq_plp - moments.cross) / np.maximum(curv, 1e-300)
    return np.clip(raw, 0.0, 1.0) if clip else raw


def curvature(moments: EnsembleMoments) -> np.ndarray:
    """Return the curvature ``kappa = E[(e_C - e_P)^2]`` of the error quadratic.

    The expected squared error is a quadratic function of the weight. The
    curvature is its second-order coefficient (Theorem P1, v3), with the
    shape ``(n, nH)`` (squared error units).
    """
    return moments.sq_cp + moments.sq_plp - 2.0 * moments.cross


def hybrid_mse(moments: EnsembleMoments, weight: np.ndarray) -> np.ndarray:
    """Return the expected squared error ``E[(w e_C + (1-w) e_P)^2]``.

    ``weight`` is the weight on CP and broadcasts to ``(n, nH)``. The error is
    against the noise-free truth (squared error units).
    """
    w = np.broadcast_to(weight, moments.sq_cp.shape)
    return (
        w**2 * moments.sq_cp
        + (1 - w) ** 2 * moments.sq_plp
        + 2 * w * (1 - w) * moments.cross
    )


def excess_mse(moments: EnsembleMoments, weight: np.ndarray) -> np.ndarray:
    """Return the exact excess error ``V(w) - V(w*)`` of a weight.

    The excess error is the extra expected squared error of ``weight`` over
    the best admissible weight ``w* = clip(u, 0, 1)``. With the curvature
    ``kappa`` and the unclipped minimizer ``u``, it is
    ``kappa [(w - u)^2 - (w* - u)^2]`` (Theorem P1(a), v3). This is
    ``kappa (w - w*)^2`` only if ``u`` is in [0, 1]. Otherwise that value is
    too small.

    ``weight`` has the shape ``(n, nH)``, or ``(n, E, nH)`` for ``E`` draws.
    The result has the same shape. A curvature that is not positive or not
    finite is not filtered. ``counters.moment_counters`` counts the entries
    with ``kappa < 1e-300`` as ``curvature_floor``.

    Raises
    ------
    ValueError
        If the shape of ``weight`` is not ``(n, nH)`` or ``(n, E, nH)``.
    """
    unclipped = oracle_weight(moments, clip=False)
    curv = curvature(moments)
    if weight.ndim == 2 and weight.shape == curv.shape:
        pass
    elif (
        weight.ndim == 3
        and weight.shape[0] == curv.shape[0]
        and weight.shape[2] == curv.shape[1]
    ):
        unclipped, curv = unclipped[:, None, :], curv[:, None, :]
    else:
        raise ValueError(
            f"weight shape {weight.shape} does not match moments "
            f"{curv.shape}: expected (n, nH) or (n, E, nH)"
        )
    optimum = np.clip(unclipped, 0.0, 1.0)
    # Evaluate the difference of squares from the same u that gives w*.
    # Rounding is monotone and |w - u| >= |w* - u|, so in IEEE arithmetic
    # the result is >= 0, and it is exactly 0.0 at w = w*. The factored
    # form (w - w*)(kappa (w + w*) - 2 b), with b = kappa u, can be
    # negative near w*. A
    # curvature that is not positive makes u infinite or NaN through the
    # floor 1e-300 of oracle_weight.
    return curv * ((weight - unclipped) ** 2 - (optimum - unclipped) ** 2)
