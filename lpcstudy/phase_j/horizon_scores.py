"""Score a predicted horizon against the horizon that occurred."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from lpcstudy.phase_j.allocation_scores import allocation_targets
from lpcstudy.phase_j.learner import state_loss

LATENT_DIM: int = 3
"""Dimension ``m`` of the Lyapunov horizon form.

The three core systems are 3-dimensional.
"""


# Horizon: crossing times, coverage and concordance.
@dataclass
class Crossing:
    """Hold the horizon of each state, or of each entry of a policy.

    Attributes
    ----------
    T : np.ndarray
        First step with an error above ``theta``, or ``H_max`` if the state is
        censored (integer, steps).
    event : np.ndarray
        True if the error exceeds ``theta`` before the cutoff.
    T_c : np.ndarray
        Interpolated crossing time (steps). Infinite if censored.
    y : np.ndarray
        ``ln min(T_c, H_max)``.
    n_first_step : int
        Number of entries with ``T = 1``. These get ``T_c = 1``.
    n_exact_theta : int
        Number of entries with ``e_{T-1} = theta``. These get ``T_c = T - 1``.
    exact : np.ndarray
        True for the entries that ``n_exact_theta`` counts.
    """

    T: np.ndarray
    event: np.ndarray
    T_c: np.ndarray
    y: np.ndarray
    n_first_step: int
    n_exact_theta: int
    exact: np.ndarray


def crossing_time(
    e_c: np.ndarray,
    e_p: np.ndarray,
    cross: np.ndarray,
    noise: float,
    theta: float,
) -> Crossing:
    """Compute the crossing time of the oracle hybrid from full-grid moments.

    The RMS error is ``e_H = sqrt(V_H(w*_H) + rho^2)``, as in
    ``crossing.characteristic_horizon``. Then ``T_c = T - 1 + (ln theta - ln
    e_{T-1}) / (ln e_T - ln e_{T-1})`` (math spec, section M-4).

    Parameters
    ----------
    e_c, e_p, cross : np.ndarray
        ``E_C``, ``E_P`` and ``C``, each ``(n, H_max)`` (squared error units).
    noise : float
        Noise level ``rho`` (fraction of sigma_x).
    theta : float
        Tolerance (fraction of sigma_x).

    Returns
    -------
    Crossing
        The horizon of each state.
    """
    target = allocation_targets(e_c, e_p, cross)
    return rms_crossing(np.sqrt(target.v_star + noise**2), theta)


def rms_crossing(rms: np.ndarray, theta: float) -> Crossing:
    """Compute the crossing time of RMS error curves ``(..., H_max)``.

    The steps are ``1..H_max``. ``T`` is the first step with ``e_H > theta``,
    as in ``crossing.characteristic_horizon``. If no step exceeds ``theta``,
    ``T`` is ``H_max``, ``event`` is False and ``T_c`` is infinite. For ``T >
    1``, ``T_c = T - 1 + (ln theta - ln e_{T-1}) / (ln e_T - ln e_{T-1})``.
    For ``T = 1``, ``T_c = 1``, and these entries are counted. An exact
    ``e_{T-1} = theta`` gives ``T_c = T - 1``, counted in ``n_exact_theta``.
    Each array of the result has the leading shape of ``rms``.

    Parameters
    ----------
    rms : np.ndarray
        RMS errors (fraction of sigma_x).
    theta : float
        Tolerance (fraction of sigma_x).
    """
    shape = rms.shape[:-1]
    flat = rms.reshape(-1, rms.shape[-1])
    exceed = flat > theta
    event = exceed.any(axis=1)
    h_max = flat.shape[1]
    first = np.where(event, exceed.argmax(axis=1) + 1, h_max)
    t_c = np.full(len(first), np.inf)
    first_step = event & (first == 1)
    t_c[first_step] = 1.0
    inner = event & (first > 1)
    rows = np.flatnonzero(inner)
    after = np.log(flat[rows, first[rows] - 1])
    before = np.log(flat[rows, first[rows] - 2])
    t_c[rows] = first[rows] - 1 + (np.log(theta) - before) / (after - before)
    exact = np.zeros(len(first), bool)
    exact[rows] = flat[rows, first[rows] - 2] == theta
    y = np.log(np.minimum(t_c, h_max))
    return Crossing(
        first.reshape(shape),
        event.reshape(shape),
        t_c.reshape(shape),
        y.reshape(shape),
        int(first_step.sum()),
        int(exact.sum()),
        exact.reshape(shape),
    )


def rearrange(q: np.ndarray) -> tuple[np.ndarray, int]:
    """Sort the quantile predictions ``(..., 3)`` and count the crossed entries.

    An entry is crossed if the sort changes its order.
    """
    ordered = np.sort(q, axis=-1)
    crossed = int(np.sum(np.any(ordered != q, axis=-1)))
    return ordered, crossed


def coverage(
    y: np.ndarray, event: np.ndarray, q: np.ndarray, cap: float
) -> dict:
    """Compute the coverage ``P(Y <= q)`` of predictions ``q`` ``(n, r)``.

    See the math spec, section M-4. The coverage is exact for each entry with
    ``q < cap``. At the cap, the indicator is 1 for an event and unknown for a
    censored state. The bracket over all entries sets the unknowns to 0 and
    to 1. ``y`` and ``event`` are ``(n,)`` for each state or ``(n, r)`` for
    each entry.

    Returns
    -------
    dict
        See :func:`_coverage_record`.
    """
    yy = y if y.ndim == 2 else y[:, None]
    ev = np.broadcast_to(event if event.ndim == 2 else event[:, None], q.shape)
    below = q < cap
    hit = yy <= q
    unknown = ~below & ~ev
    return _coverage_record(hit, below, unknown)


def interval_coverage(
    y: np.ndarray,
    event: np.ndarray,
    lower: np.ndarray,
    upper: np.ndarray,
    cap: float,
) -> dict:
    """Compute the coverage ``P(q_lo < Y <= q_hi)`` with the same cap rule.

    The cap rule of :func:`coverage` applies to the upper end ``q_hi``.
    ``y`` and ``event`` are ``(n,)``. ``lower`` and ``upper`` are ``(n, r)``.
    """
    yy, ev = y[:, None], np.broadcast_to(event[:, None], upper.shape)
    below = upper < cap
    hit = (lower < yy) & (yy <= upper)
    unknown = ~below & ~ev
    return _coverage_record(hit, below, unknown)


def _coverage_record(
    hit: np.ndarray, below: np.ndarray, unknown: np.ndarray
) -> dict:
    """Return the coverage record of the hit, below-cap and unknown masks.

    Returns
    -------
    dict
        ``coverage_below_cap`` (NaN if no entry is below the cap),
        ``n_below_cap``, ``n_at_cap``, ``n_unknown``, and ``bracket``, the
        coverage with the unknowns set to 0 and to 1.
    """
    n_below = int(below.sum())
    known = hit & ~unknown
    return {
        "coverage_below_cap": (
            float(hit[below].mean()) if n_below else float("nan")
        ),
        "n_below_cap": n_below,
        "n_at_cap": int((~below).sum()),
        "n_unknown": int(unknown.sum()),
        "bracket": [
            float(known.mean()),
            float((known | unknown).mean()),
        ],
    }


def pinball(y: np.ndarray, q: np.ndarray, tau: float) -> np.ndarray:
    """Return the pinball loss of each state, as the mean over its rows.

    ``q`` is ``(n, r)``, and ``tau`` is the quantile level (dimensionless).
    """
    return state_loss("pinball", q, {"y": y}, tau)


def comparable_pairs(time: np.ndarray, event: np.ndarray) -> np.ndarray:
    """Return the matrix ``P[i, j]``: True if the pair is comparable.

    The rules are those of the math spec, section M-4, with ``i`` the shorter
    time. A pair is comparable if ``i`` is an event with ``t_i < t_j``, or if
    ``t_i = t_j`` with ``i`` an event and ``j`` censored. Tied event times and
    censored pairs are excluded.
    """
    ti, tj = time[:, None], time[None, :]
    ei, ej = event[:, None], event[None, :]
    return ei & ((ti < tj) | ((ti == tj) & ~ej))


def concordance_matrix(score: np.ndarray) -> np.ndarray:
    """Return ``K[i, j]``: 1 if ``s_i < s_j``, 1/2 if tied, else 0.

    For scores ``(n, r)``, the result is the mean over the ``r`` columns.
    """
    s = score if score.ndim == 2 else score[:, None]
    out = np.zeros((len(s), len(s)))
    for col in s.T:
        si, sj = col[:, None], col[None, :]
        out += np.where(si < sj, 1.0, np.where(si == sj, 0.5, 0.0))
    return out / s.shape[1]


def harrell_c(
    time: np.ndarray, event: np.ndarray, score: np.ndarray
) -> tuple[float, int, int]:
    """Compute Harrell's C with the rules of the math spec, section M-4.

    A higher score means a longer horizon.

    Returns
    -------
    tuple[float, int, int]
        C (NaN if no pair is comparable), the number of comparable pairs, and
        the number of excluded pairs with tied event times.
    """
    comp = comparable_pairs(time, event)
    n_comp = int(comp.sum())
    tied = np.triu(
        event[:, None] & event[None, :] & (time[:, None] == time[None, :]), 1
    )
    if n_comp == 0:
        return float("nan"), 0, int(tied.sum())
    c = float(np.sum(concordance_matrix(score)[comp]) / n_comp)
    return c, n_comp, int(tied.sum())


def lyapunov_horizon(
    profile: np.ndarray, noise: float, theta: float, steps_per_lt: int
) -> tuple[np.ndarray, np.ndarray]:
    """Compute the zero-parameter Lyapunov form ``T0`` of the horizon.

    See the math spec, section M-5. ``T0 = (steps_per_lt / I) (ln(theta
    sqrt(m) / rho) - s)``, with ``s = softmin(R, O) = -ln(e^{-2R} + e^{-2O}) /
    2``. ``R``, ``O`` and ``I`` are profile coordinates 0, 1 and 2, ``rho`` is
    ``noise`` and ``m`` is ``LATENT_DIM``. The form is undefined, with ``T0``
    infinite, where ``I <= 0`` or the log term is ``<= 0``.

    Parameters
    ----------
    profile : np.ndarray
        Profiles ``(..., 4)``.
    noise, theta : float
        Noise level and tolerance (fraction of sigma_x).
    steps_per_lt : int
        Steps in one Lyapunov time.

    Returns
    -------
    tuple[np.ndarray, np.ndarray]
        ``T0`` (steps) and the mask of the defined entries.
    """
    soft = -0.5 * np.logaddexp(-2.0 * profile[..., 0], -2.0 * profile[..., 1])
    head = np.log(theta * np.sqrt(LATENT_DIM) / noise) - soft
    rate = profile[..., 2]
    defined = (rate > 0.0) & (head > 0.0)
    t0 = np.full(rate.shape, np.inf)
    t0[defined] = steps_per_lt * head[defined] / rate[defined]
    return t0, defined
