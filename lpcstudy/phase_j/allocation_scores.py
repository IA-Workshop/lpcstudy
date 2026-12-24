"""Score a weight against the best weight of each state."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from scipy.special import expit

CURVATURE_FLOOR: float = 1e-300
"""Floor on the curvature, as in ``weight.oracle_weight`` (squared error
units). A curvature below it is counted.
"""


def kappa_baseline(kappa: np.ndarray, u: np.ndarray) -> float:
    """Return the constant rule ``sum kappa u / sum kappa`` (dimensionless).

    This is rule A2 (one global weight per horizon), refitted and not clipped.
    It is the initial prediction of the kappa-weighted learner.
    """
    return float(np.sum(kappa * u) / np.sum(kappa))


# Allocation: the error quadratic and its scores.
def quad_mse(
    w: np.ndarray, e_c: np.ndarray, e_p: np.ndarray, cross: np.ndarray
) -> np.ndarray:
    """Return the expected squared error ``V(w)`` of the blend.

    ``V(w) = w^2 E_C + (1 - w)^2 E_P + 2 w (1 - w) C`` (Theorem P1,
    proposal_and_methods_v3.md). The arguments broadcast.

    Parameters
    ----------
    w : np.ndarray
        Weight on CP (dimensionless).
    e_c, e_p, cross : np.ndarray
        ``E_C``, ``E_P`` and ``C`` (squared error units).

    Returns
    -------
    np.ndarray
        ``V(w)`` (squared error units).
    """
    return w**2 * e_c + (1 - w) ** 2 * e_p + 2 * w * (1 - w) * cross


def excess_kappa(
    w: np.ndarray, kappa: np.ndarray, u: np.ndarray, w_star: np.ndarray
) -> np.ndarray:
    """Return the excess ``V(w) - V(w*) = kappa [(w - u)^2 - (w* - u)^2]``.

    This is the kappa form of the excess (Theorem P1,
    proposal_and_methods_v3.md). The result is in squared error units.
    """
    return kappa * ((w - u) ** 2 - (w_star - u) ** 2)


def realized_score(
    weight: np.ndarray, e_c: np.ndarray, e_p: np.ndarray
) -> np.ndarray:
    """Return the realized score of each state.

    The score is ``mean_j (w e_C + (1 - w) e_P)^2`` over the draws ``j``.

    See the math spec, section M-8. For a stored rule, the result equals
    ``core/state_mse``.

    Parameters
    ----------
    weight, e_c, e_p : np.ndarray
        Weights on CP (dimensionless) and errors ``e_C``, ``e_P``, each
        ``(n, E)`` for ``n`` states and ``E`` draws.

    Returns
    -------
    np.ndarray
        Score ``(n,)`` (squared error units).
    """
    return np.mean((weight * e_c + (1.0 - weight) * e_p) ** 2, axis=1)


@dataclass
class Allocation:
    """Hold the allocation targets of one horizon on one split.

    Attributes
    ----------
    kappa : np.ndarray
        Curvature of each state (squared error units).
    u : np.ndarray
        Unclipped minimizer of each state (dimensionless).
    w_star : np.ndarray
        Best weight ``clip(u, 0, 1)`` of each state (dimensionless).
    v_star : np.ndarray
        ``V(w*)`` of each state (squared error units).
    n_floor : int
        Number of curvatures below ``CURVATURE_FLOOR``.
    """

    kappa: np.ndarray
    u: np.ndarray
    w_star: np.ndarray
    v_star: np.ndarray
    n_floor: int


def allocation_targets(
    e_c: np.ndarray, e_p: np.ndarray, cross: np.ndarray
) -> Allocation:
    """Compute the curvature, ``u``, ``w*`` and ``V(w*)`` of each state.

    The arithmetic is that of ``weight.curvature`` and ``oracle_weight``
    (Theorem P1, proposal_and_methods_v3.md).

    Parameters
    ----------
    e_c, e_p, cross : np.ndarray
        ``E_C``, ``E_P`` and ``C`` of each state (squared error units).

    Returns
    -------
    Allocation
        The targets.
    """
    kappa = e_c + e_p - 2.0 * cross
    u = (e_p - cross) / np.maximum(kappa, CURVATURE_FLOOR)
    w_star = np.clip(u, 0.0, 1.0)
    return Allocation(
        kappa,
        u,
        w_star,
        quad_mse(w_star, e_c, e_p, cross),
        int(np.sum(kappa < CURVATURE_FLOOR)),
    )


def kish_size(values: np.ndarray) -> float:
    """Return the Kish effective size ``(sum x)^2 / sum x^2`` of ``values``.

    The result is NaN if ``sum x^2`` is 0.
    """
    square = float(np.sum(values**2))
    return float(np.sum(values) ** 2 / square) if square > 0 else float("nan")


@dataclass
class AllocScore:
    """Hold the scores of one allocation rule on each test state.

    Attributes
    ----------
    mse : np.ndarray
        MSE of each state: the moment form for the oracle profile, the
        realized score for the deployable profile (squared error units).
    excess : np.ndarray
        ``mse - V(w*)`` (squared error units).
    excess_w : np.ndarray
        Excess with ``kappa = 1``, for ``L_w`` (dimensionless).
    subst : np.ndarray
        MSE with ``V`` substituted, for deployable rows. It equals ``mse`` for
        oracle rows (squared error units).
    weight : np.ndarray
        Clipped weights ``(n, r)`` (dimensionless).
    n_clipped : int
        Number of predictions outside ``[0, 1]``.
    """

    mse: np.ndarray
    excess: np.ndarray
    excess_w: np.ndarray
    subst: np.ndarray
    weight: np.ndarray
    n_clipped: int


def score_allocation(
    pred: np.ndarray,
    target: Allocation,
    moments: tuple[np.ndarray, np.ndarray, np.ndarray],
    errors: tuple[np.ndarray, np.ndarray] | None,
) -> AllocScore:
    """Clip the weights to ``[0, 1]``, count the clips, and score them.

    Parameters
    ----------
    pred : np.ndarray
        Predicted weights ``(n, r)`` (dimensionless).
    target : Allocation
        Targets of the test states.
    moments : tuple of np.ndarray
        ``E_C``, ``E_P`` and ``C`` of each state (squared error units).
    errors : tuple of np.ndarray or None
        ``e_C`` and ``e_P``, each ``(n, E)``, for deployable rows. With them,
        the MSE is the realized score. Without them, it is the moment form.

    Returns
    -------
    AllocScore
        The scores.
    """
    n_clipped = int(np.sum((pred < 0.0) | (pred > 1.0)))
    g = np.clip(pred, 0.0, 1.0)
    u, ws = target.u[:, None], target.w_star[:, None]
    excess_w = np.mean((g - u) ** 2 - (ws - u) ** 2, axis=1)
    e_c, e_p, cross = (m[:, None] for m in moments)
    subst = np.mean(quad_mse(g, e_c, e_p, cross), axis=1)
    if errors is None:
        excess = np.mean(excess_kappa(g, target.kappa[:, None], u, ws), axis=1)
        mse = target.v_star + excess
        subst = mse
    else:
        mse = realized_score(g, *errors)
        excess = mse - target.v_star
    return AllocScore(mse, excess, excess_w, subst, g, n_clipped)


def separation_weight(profile: np.ndarray) -> np.ndarray:
    """Return the weight ``1 / (1 + e^{2(R - O)})`` of the separation formula.

    The formula has zero fitted parameters. ``R`` and ``O`` are the first two
    coordinates of ``profile`` ``(..., 4)``. The result has the leading shape
    of ``profile`` (dimensionless).
    """
    return expit(2.0 * (profile[..., 1] - profile[..., 0]))
