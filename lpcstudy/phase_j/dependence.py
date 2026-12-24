"""Estimate the bias from a weight that depends on the noise."""

from __future__ import annotations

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

    See the math spec, addendum R3, and its script ``rulings_0045b.py``.
    Inputs are ``(n, E)``, and the moments are ``(n,)``.

    Returns
    -------
    dict
        ``t0``, ``t1``, ``t2``, and ``total``, the paired difference computed
        directly. Each is ``(n,)`` (squared error units).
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

    The bias is reported. It does not gate a result (math spec, section M-8
    and addendum R3). The estimate is ``mean_i (t1 + t2)`` of
    :func:`dependence_terms`: the dependence part of the paired difference
    between the realized score and the score with ``V`` substituted. Its
    interval is a paired moving-block interval over the test states, at 95%,
    with the shared index sets. Its sign is not known in advance. Secondary
    columns give ``D_i = S_i - Q_i`` of the earlier V(w) substitution check,
    directly and paired with A1, with its half-draw standard error and ``z``.
    A row with ``|z| > 4`` and a ``t1 + t2`` interval that contains 0 reads
    "realized-noise outlier, no detectable dependence bias".

    Returns
    -------
    dict
        ``dependence`` (``estimate``, ``rel`` to the mean V of the rule,
        ``ci``, ``t0_rel``), ``reading``, and ``direct`` and ``paired``
        (``mean_d``, ``se``, ``z``, ``rel``).
    """
    e_c, e_p = errors
    realized = realized_score(weight, e_c, e_p)
    a1_realized = np.mean(e_p**2, axis=1)
    m_a, m_b = half_sizes
    inv = 1.0 / m_a + 1.0 / m_b
    n_draws = weight.shape[1]
    zero = np.zeros_like(weight)
    scale = float(np.mean(quad_mse(weight, *(m[:, None] for m in full))))
    out: dict = {}
    for name, paired in (("direct", False), ("paired", True)):

        def q(mom: tuple) -> np.ndarray:
            """Return ``V(w)`` of ``mom``, less ``V(0)`` if paired."""
            e_cc, e_pp, cross = (m[:, None] for m in mom)
            value = quad_mse(weight, e_cc, e_pp, cross)
            return (
                value - quad_mse(zero, e_cc, e_pp, cross) if paired else value
            )

        q_a, q_b = q(halves[0]), q(halves[1])
        var = ((q_a - q_b) ** 2 / inv).sum(axis=1) / n_draws**2 + (
            q_a.mean(axis=1) - q_b.mean(axis=1)
        ) ** 2 / inv / (m_a + m_b)
        se = float(np.sqrt(var.sum()) / len(weight))
        s = realized - a1_realized if paired else realized
        mean_d = float(np.mean(s - q(full).mean(axis=1)))
        out[name] = {
            "mean_d": mean_d,
            "se": se,
            "z": mean_d / se if se > 0 else float("nan"),
            "rel": mean_d / scale if scale > 0 else float("nan"),
        }
    terms = dependence_terms(weight, e_c, e_p, full)
    part = estimate_row(terms["t1"] + terms["t2"], index)
    lower, upper = part["ci"]
    covers = lower is None or upper is None or lower <= 0.0 <= upper
    part["rel"] = part["estimate"] / scale if scale > 0 else float("nan")
    part["t0_rel"] = float(terms["t0"].mean() / scale) if scale > 0 else None
    out["dependence"] = part
    z = out["paired"]["z"]
    if np.isfinite(z) and abs(z) > Z_OUTLIER and covers:
        out["reading"] = "realized-noise outlier, no detectable dependence bias"
    elif covers:
        out["reading"] = "no detectable dependence bias"
    else:
        out["reading"] = "dependence bias detectable (interval excludes 0)"
    return out
