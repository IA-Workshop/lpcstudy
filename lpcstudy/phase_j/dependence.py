"""Estimate the bias from a weight that depends on the noise."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from lpcstudy.phase_j.allocation_scores import quad_mse, realized_score
from lpcstudy.phase_j.estimates import estimate_row


def dependence_terms(
    weight: np.ndarray,
    e_c: np.ndarray,
    e_p: np.ndarray,
    moments: tuple[np.ndarray, np.ndarray, np.ndarray],
) -> dict[str, np.ndarray]:
    """Split the paired difference of the bias check into three terms.

    Over the draws of a state, write ``w = wbar + d``, ``Delta = e_C - e_P``,
    ``a = e_P Delta - (C - E_P)`` and ``b = Delta^2 - kappa``. Then the paired
    difference ``(S_i - S_i(A1)) - (Q_i - Q_i(A1))`` is exactly ``t0 + t1 +
    t2``. Here ``Q`` is the score with ``V`` substituted and A1 is PLP alone:

    * ``t0 = mean_j (2 wbar a + wbar^2 b)``, the realized noise at the mean
      weight of the draws.
    * ``t1 = mean_j 2 d (a + wbar b)``, the ``2 Cov(d, h)`` part.
    * ``t2 = mean_j d^2 b``, the ``Cov(d^2, Delta^2)`` part.

    See the math spec, addendum R3. Inputs are ``(n, E)``, and the moments are
    ``(n,)``. The result has the three terms and ``total``, the paired
    difference computed directly. Each is ``(n,)`` (squared error units).
    """
    e_cc, e_pp, cross = (m[:, None] for m in moments)
    delta = e_c - e_p
    a = e_p * delta - (cross - e_pp)
    b = delta**2 - (e_cc + e_pp - 2.0 * cross)
    wbar = weight.mean(axis=1, keepdims=True)
    d = weight - wbar
    realized = realized_score(weight, e_c, e_p) - np.mean(e_p**2, axis=1)
    substituted = (
        np.mean(quad_mse(weight, e_cc, e_pp, cross), axis=1) - e_pp[:, 0]
    )
    return {
        "t0": np.mean(2.0 * wbar * a + wbar**2 * b, axis=1),
        "t1": np.mean(2.0 * d * (a + wbar * b), axis=1),
        "t2": np.mean(d**2 * b, axis=1),
        "total": realized - substituted,
    }


Z_OUTLIER: float = 4.0
"""Above this ``|z|``, a dependence-bias row is examined (dimensionless).

The value ``z`` uses the half-draw standard error. The limit comes from
the earlier V(w) substitution check (math spec, addendum R3).
"""


def dependence_bias(
    weight: np.ndarray,
    errors: tuple[np.ndarray, np.ndarray],
    full: tuple[np.ndarray, np.ndarray, np.ndarray],
    halves: tuple[tuple, tuple],
    half_sizes: tuple[int, int],
    index: np.ndarray,
) -> dict:
    """Estimate the dependence bias of the V substitution for one rule.

    The bias does not gate a result (math spec, section M-8 and addendum R3).
    Its sign is not known in advance.

    Returns
    -------
    dict
        ``dependence`` is the bias with its interval. ``reading`` gives its
        words. ``direct`` and ``paired`` are the secondary columns, from the
        earlier V(w) substitution check.
    """
    moments = _DrawMoments(full, halves, half_sizes)
    terms = dependence_terms(weight, *errors, full)
    scale = float(np.mean(quad_mse(weight, *(m[:, None] for m in full))))
    paired = _substitution_row(weight, errors, moments, paired=True)
    direct = _substitution_row(weight, errors, moments, paired=False)
    for row in (direct, paired):
        row["rel"] = row["mean_d"] / scale if scale > 0 else float("nan")
    part = estimate_row(terms["t1"] + terms["t2"], index)
    part["rel"] = part["estimate"] / scale if scale > 0 else float("nan")
    part["t0_rel"] = float(terms["t0"].mean() / scale) if scale > 0 else None
    return {
        "direct": direct,
        "paired": paired,
        "dependence": part,
        "reading": _bias_reading(paired["z"], part["ci"]),
    }


@dataclass(frozen=True)
class _DrawMoments:
    """Hold the moments ``(E_C, E_P, C)`` of all oracle draws and of two halves.

    ``sizes`` is the number of draws in each half.
    """

    full: tuple[np.ndarray, np.ndarray, np.ndarray]
    halves: tuple[tuple, tuple]
    sizes: tuple[int, int]


def _substitution_row(
    weight: np.ndarray,
    errors: tuple[np.ndarray, np.ndarray],
    moments: _DrawMoments,
    *,
    paired: bool,
) -> dict:
    """Return the mean of ``D_i = S_i - Q_i``, its standard error and ``z``.

    ``S`` is the realized score, and ``Q`` the score with ``V`` substituted.
    With ``paired``, the score of A1 (PLP alone) is subtracted from both.
    """

    def substituted(mom: tuple) -> np.ndarray:
        """Return ``V(w)`` of ``mom``, less ``V(0)`` if paired."""
        columns = [m[:, None] for m in mom]
        value = quad_mse(weight, *columns)
        if not paired:
            return value
        return value - quad_mse(np.zeros_like(weight), *columns)

    realized = realized_score(weight, *errors)
    if paired:
        realized = realized - np.mean(errors[1] ** 2, axis=1)
    halves = [substituted(half) for half in moments.halves]
    se = _half_draw_error(*halves, moments.sizes)
    mean_d = float(np.mean(realized - substituted(moments.full).mean(axis=1)))
    return {
        "mean_d": mean_d,
        "se": se,
        "z": mean_d / se if se > 0 else float("nan"),
    }


def _half_draw_error(
    q_a: np.ndarray, q_b: np.ndarray, sizes: tuple[int, int]
) -> float:
    """Return the standard error of a mean score from two halves of the draws.

    ``q_a`` and ``q_b`` are the scores ``(n, E)`` with the moments of each half.
    """
    n_states, n_draws = q_a.shape
    inv = 1.0 / sizes[0] + 1.0 / sizes[1]
    var = ((q_a - q_b) ** 2 / inv).sum(axis=1) / n_draws**2 + (
        q_a.mean(axis=1) - q_b.mean(axis=1)
    ) ** 2 / inv / (sizes[0] + sizes[1])
    return float(np.sqrt(var.sum()) / n_states)


def _bias_reading(z: float, interval: list[float | None]) -> str:
    """Return the words for a dependence bias.

    ``z`` is the paired value of the earlier check, and ``interval`` is the
    interval of the bias.
    """
    lower, upper = interval
    covers = lower is None or upper is None or lower <= 0.0 <= upper
    if not covers:
        return "dependence bias detectable (interval excludes 0)"
    if np.isfinite(z) and abs(z) > Z_OUTLIER:
        return "realized-noise outlier, no detectable dependence bias"
    return "no detectable dependence bias"
