"""Compute the horizon and the trust of a policy."""

from __future__ import annotations

import numpy as np

from lpc.horizon.crossing import realized_horizon
from lpc.horizon.survival import kaplan_meier
from lpcstudy.phase_j import allocation_scores
from lpcstudy.phase_j import horizon_scores

TRUST_LEVEL: float = 0.1
"""Quantile level of the trusted horizon, and the false-trust target.

The level is dimensionless.
"""


def pooled_weight(
    e_c: np.ndarray, e_p: np.ndarray, cross: np.ndarray
) -> np.ndarray:
    """Return the A2 weight of each column.

    The weight is ``clip(sum(E_P - C) / max(sum kappa, 1e-300), 0, 1)``, with
    the sums over the states. The arithmetic is that of
    ``constant.global_weight``.

    Parameters
    ----------
    e_c, e_p, cross : np.ndarray
        Construction moments ``E_C``, ``E_P`` and ``C``, shape ``(n, H)`` for
        ``n`` states and ``H`` horizons (squared error units).

    Returns
    -------
    np.ndarray
        Weight on CP, shape ``(H,)`` (dimensionless).
    """
    num = np.sum(e_p - cross, axis=0)
    den = np.sum(e_c + e_p - 2.0 * cross, axis=0)
    return np.clip(
        num / np.maximum(den, allocation_scores.CURVATURE_FLOOR), 0.0, 1.0
    )


def full_grid_weight(
    weight: np.ndarray, horizons: np.ndarray, h_max: int
) -> np.ndarray:
    """Extend weights at ``horizons`` (the last axis) to ``1..h_max``.

    The weight is linear in ``ln H`` between the given horizons, and constant
    before the first and after the last. This is the rule of ``np.interp``,
    row by row. At the given horizons the result equals the input exactly.

    Parameters
    ----------
    weight : np.ndarray
        Weight on CP, with the horizons on the last axis (dimensionless).
    horizons : np.ndarray
        Increasing horizons of the last axis (steps).
    h_max : int
        Last horizon of the grid (steps).

    Returns
    -------
    np.ndarray
        Weight with a last axis of length ``h_max``.
    """
    grid = np.log(np.arange(1, h_max + 1, dtype=float))
    knots = np.log(np.asarray(horizons, dtype=float))
    upper = np.clip(
        np.searchsorted(knots, grid, side="right"), 1, len(knots) - 1
    )
    lower = upper - 1
    frac = np.clip(
        (grid - knots[lower]) / (knots[upper] - knots[lower]), 0.0, 1.0
    )
    out = weight[..., lower] * (1.0 - frac) + weight[..., upper] * frac
    exact = np.searchsorted(knots, grid)
    hit = (exact < len(knots)) & (
        knots[np.minimum(exact, len(knots) - 1)] == grid
    )
    out[..., hit] = weight[..., exact[hit]]
    return out


def policy_crossing(
    e_c: np.ndarray,
    e_p: np.ndarray,
    cross: np.ndarray,
    weight: np.ndarray,
    noise: float,
    theta: float,
) -> horizon_scores.Crossing:
    """Return the characteristic crossing time of a policy per (state, draw).

    The RMS error curve is ``e_H = sqrt(V_H(w_H) + rho^2)``. Here ``V`` is the
    moment form of the MSE at the weight of the policy. ``ceil(T_c)`` is
    ``characteristic_horizon`` of the same curve.

    Parameters
    ----------
    e_c, e_p, cross : np.ndarray
        Moments ``E_C``, ``E_P`` and ``C``, shape ``(n, H)`` for ``n``
        states and ``H`` horizons (squared error units).
    weight : np.ndarray
        Weight on CP, shape ``(H,)``, ``(n, H)`` or ``(n, r, H)`` for ``r``
        draws (dimensionless).
    noise, theta : float
        Noise level ``rho`` and error tolerance, as fractions of sigma_x.

    Returns
    -------
    cb.Crossing
        Crossing times of shape ``(n, r)``. ``r = 1`` unless ``weight`` has
        three axes.
    """
    w = np.asarray(weight)
    if w.ndim < 3:
        w = np.broadcast_to(w, e_c.shape)[:, None, :]
    mse = allocation_scores.quad_mse(
        w, e_c[:, None, :], e_p[:, None, :], cross[:, None, :]
    )
    return horizon_scores.rms_crossing(np.sqrt(mse + noise**2), theta)


def realized_policy_horizon(
    weight: np.ndarray,
    cp_err: np.ndarray,
    plp_err: np.ndarray,
    verify_noise: np.ndarray,
    theta: float,
) -> tuple[np.ndarray, np.ndarray]:
    """Return the realized first passage per (state, draw), as in the run.

    The passage is ``crossing.realized_horizon`` of
    ``w e_C + (1 - w) e_P - verify_noise``, the error of the blend against
    the noisy truth, as in ``scoring.score_rules``.

    Parameters
    ----------
    weight, cp_err, plp_err, verify_noise : np.ndarray
        Weight on CP (broadcast), CP and PLP errors, and verification noise.
        Shape ``(n, E, H_max)`` for ``n`` states and ``E`` draws.
    theta : float
        Error tolerance, as a fraction of sigma_x.

    Returns
    -------
    tuple[np.ndarray, np.ndarray]
        Durations (steps) and event flags, each of shape ``(n, E)``.
    """
    blend = weight * cp_err + (1.0 - weight) * plp_err
    horizons = np.arange(1, cp_err.shape[-1] + 1)
    return realized_horizon(blend - verify_noise, horizons, theta)


def km_quantile(
    durations: np.ndarray, events: np.ndarray, h_max: int, level: float
) -> float:
    """Return the smallest ``H`` with Kaplan-Meier ``S(H) <= 1 - level``.

    The curve is ``survival.kaplan_meier``. If the curve never falls that
    low, the result is ``h_max``, the cap of the trusted horizon.

    Parameters
    ----------
    durations, events : np.ndarray
        Durations (steps) and event flags.
    h_max : int
        Last horizon of the curve (steps).
    level : float
        Quantile level (dimensionless).

    Returns
    -------
    float
        Quantile (steps).
    """
    curve = kaplan_meier(durations, events, h_max)
    hit = np.nonzero(curve.survival <= 1.0 - level)[0]
    return float(curve.times[hit[0]]) if hit.size else float(h_max)


def leaf_quantiles(
    leaf_cal: np.ndarray,
    durations: np.ndarray,
    events: np.ndarray,
    leaf_test: np.ndarray,
    h_max: int,
    level: float = TRUST_LEVEL,
) -> tuple[np.ndarray, dict]:
    """Return the Kaplan-Meier quantile of its leaf for each test entry.

    The method is that of A5. The calibration pairs ``(n_cal, E)`` give the
    curve of each leaf. A test leaf with no calibration pair takes the
    pooled quantile, and the function counts it.

    Parameters
    ----------
    leaf_cal, durations, events : np.ndarray
        Leaf, duration (steps) and event flag of each calibration pair.
    leaf_test : np.ndarray
        Leaf of each test entry.
    h_max : int
        Last horizon (steps).
    level : float, optional
        Quantile level (dimensionless).

    Returns
    -------
    tuple
        The quantile (steps) per test entry, with the shape of
        ``leaf_test``, and a record of the quantiles and sizes of the leaves
        and the fallback count.
    """
    pooled = km_quantile(durations.ravel(), events.ravel(), h_max, level)
    table: dict[int, float] = {}
    sizes: dict[int, int] = {}
    for leaf in np.unique(leaf_cal):
        rows = leaf_cal == leaf
        table[int(leaf)] = km_quantile(
            durations[rows], events[rows], h_max, level
        )
        sizes[int(leaf)] = int(rows.sum())
    out = np.full(leaf_test.shape, pooled)
    missing = 0
    for leaf in np.unique(leaf_test):
        rows = leaf_test == leaf
        if int(leaf) in table:
            out[rows] = table[int(leaf)]
        else:
            missing += int(rows.sum())
    return out, {
        "quantile_by_leaf": {str(k): v for k, v in table.items()},
        "calibration_pairs_by_leaf": {str(k): v for k, v in sizes.items()},
        "pooled_quantile": pooled,
        "n_test_entries_pooled_fallback": missing,
    }


def false_trust(y: np.ndarray, event: np.ndarray, q: np.ndarray) -> np.ndarray:
    """Return the rate of ``T <= q`` over the draws of each state.

    The comparison is on the log scale, and it is exact. A censored entry
    (``event`` False) never counts, because its ``T`` exceeds
    ``H_max >= q``.

    Parameters
    ----------
    y : np.ndarray
        ``ln min(T, H_max)`` per (state, draw), with ``T`` in steps.
    event : np.ndarray
        True where the passage occurs by ``H_max``.
    q : np.ndarray
        Trusted horizon per (state, draw), capped at ``ln H_max`` (log
        steps).

    Returns
    -------
    np.ndarray
        Rate per state (dimensionless).
    """
    return np.mean(event & (y <= q), axis=1)


def quantile_triplet(
    preds: list[np.ndarray], cap: float
) -> tuple[np.ndarray, int, int]:
    """Sort the three quantile predictions and cap them, with both counts.

    Returns
    -------
    tuple[np.ndarray, int, int]
        The sorted and capped predictions, the count of crossed
        predictions, and the count of predictions above ``cap``.
    """
    ordered, crossed = horizon_scores.rearrange(np.stack(preds, axis=-1))
    return np.minimum(ordered, cap), crossed, int(np.sum(ordered > cap))
