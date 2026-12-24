"""Gain bound: the horizon gain of the oracle blend against Theorem P1.

``gain_horizon_bound`` compares the gain with ``ln 2 / (2 Lambda_bar)``. The
result has no bar and no verdict (v3, section 2). ``p1d_prime_check`` checks
the exact form of the bound, P1(d'), as a verification of the code. See
DEC-0040 (gain screen, option C) in docs/agent/records/decisions.md.
"""

from __future__ import annotations

import numpy as np

from lpc.blend.weight import hybrid_mse, oracle_weight
from lpc.horizon.crossing import characteristic_horizon
from lpcstudy.config import StudyConfig
from lpcstudy.records import Cell


def gain_horizon_bound(cell: Cell, config: StudyConfig) -> dict:
    """Compare the horizon gain of the blend with ``ln 2 / (2 Lambda_bar)``.

    The gain is the number of steps that the oracle blend stays accurate past
    the better of the two single forecasters. The result compares it with the
    bound of Theorem P1, with no pass or fail bar (v3, section 2). Thus it has
    no ``pass`` and no ``threshold``. The states must have positive growth,
    uncensored single-forecaster horizons (the error crossed the tolerance)
    and a nonnegative error covariance at the crossing of the better
    forecaster. A *censored* run is still accurate at the cutoff.
    ``n_screened_out`` gives the number of states that each screen excludes.
    The screens overlap, so each count is over all ``n_total_states``, and a
    state can be in more than one. These numbers are those of v1.

    Theorem P1(d) uses other conditions, so two groups are beside them. Both
    measure the gain from the horizon of the *envelope*, the smaller of the
    two expected squared errors at each step. ``envelope`` holds the states
    with positive growth and an uncensored envelope. ``p1_subset`` holds
    those of them with a raw cross moment ``C = E[e_C e_P] >= 0`` at each
    horizon. The bound can fail outside this subset.

    Parameters
    ----------
    cell : Cell
        Core cell.
    config : StudyConfig
        Study configuration.

    Returns
    -------
    dict
        ``fraction_within_bound`` (fraction of states in the bound, with a
        tolerance of +1 step for the discretization), ``n_states`` (the states
        that pass each screen), ``n_total_states``, ``n_screened_out``
        (``growth_nonpositive``, ``censored_single_forecaster``,
        ``negative_covariance``, where a NaN covariance counts as negative),
        and the median and maximum gain in Lyapunov times. ``envelope`` and
        ``p1_subset`` each have ``fraction_within_bound`` and ``n_states``.
        ``envelope`` also has its ``n_screened_out``. ``p1_subset`` has
        ``n_raw_cross_negative``: of all states, those with a negative or NaN
        raw cross moment at one horizon or more.
    """
    m = cell.splits["test"].moments
    growth = cell.oracles["test"].growth
    theta = config.primary_threshold
    t_cp, ev_cp = characteristic_horizon(m.sq_cp, m.horizons, cell.noise, theta)
    t_plp, ev_plp = characteristic_horizon(
        m.sq_plp, m.horizons, cell.noise, theta
    )
    t_hyb, _ = characteristic_horizon(
        hybrid_mse(m, oracle_weight(m)), m.horizons, cell.noise, theta
    )
    better = np.maximum(t_cp, t_plp)
    col = np.clip(better - 1, 0, len(m.horizons) - 1)
    rows = np.arange(len(better))
    cov = m.cross[rows, col] - m.mean_cp[rows, col] * m.mean_plp[rows, col]
    ok = (growth > 0) & ev_cp & ev_plp & (cov >= 0)
    gain = (t_hyb - better)[ok]
    t_env, ev_env = characteristic_horizon(
        np.minimum(m.sq_cp, m.sq_plp), m.horizons, cell.noise, theta
    )
    growing = (growth > 0) & ev_env
    raw_nonnegative = (m.cross >= 0).all(axis=1)
    return {
        **_within_bound(t_hyb - better, growth, ok),
        "n_total_states": int(len(growth)),
        "n_screened_out": {
            "growth_nonpositive": int((~(growth > 0)).sum()),
            "censored_single_forecaster": int((~(ev_cp & ev_plp)).sum()),
            "negative_covariance": int((~(cov >= 0)).sum()),
        },
        "median_gain_lyapunov": (
            float(np.median(gain)) / config.steps_per_lyapunov
            if gain.size
            else float("nan")
        ),
        "max_gain_lyapunov": (
            float(np.max(gain)) / config.steps_per_lyapunov
            if gain.size
            else float("nan")
        ),
        "envelope": {
            **_within_bound(t_hyb - t_env, growth, growing),
            "n_screened_out": {
                "growth_nonpositive": int((~(growth > 0)).sum()),
                "censored_envelope": int((~ev_env).sum()),
            },
        },
        "p1_subset": {
            **_within_bound(t_hyb - t_env, growth, growing & raw_nonnegative),
            "n_raw_cross_negative": int((~raw_nonnegative).sum()),
        },
    }


def _within_bound(
    gain: np.ndarray, growth: np.ndarray, group: np.ndarray
) -> dict:
    """Return the fraction of a group of states in the bound, and its size.

    Parameters
    ----------
    gain : np.ndarray
        Horizon gain of each state (steps).
    growth : np.ndarray
        Growth rate of each state (per step), positive on the group.
    group : np.ndarray
        Boolean mask of the states to count.

    Returns
    -------
    dict
        ``fraction_within_bound`` (NaN for an empty group, with a tolerance
        of +1 step for the discretization) and ``n_states``.
    """
    bound = np.log(2.0) / (2.0 * growth[group])
    within = gain[group] <= bound + 1.0
    return {
        "fraction_within_bound": (
            float(within.mean()) if within.size else float("nan")
        ),
        "n_states": int(group.sum()),
    }


def p1d_prime_check(cell: Cell, config: StudyConfig) -> dict:
    """Check Theorem P1(d') on the oracle blend of each core test state.

    The theorem is L7(ii') in docs/study/theorem_program_lpc_v1.md. It needs
    no growth rate. Let ``T_m`` be the horizon of the envelope, and ``H1``
    the horizon at which the envelope reaches twice the tolerated squared
    error. With the verification noise ``rho`` in quadrature, this is the
    tolerance ``sqrt(2 theta^2 - rho^2)``. If ``C = E[e_C e_P] >= 0`` at the
    step ``H1``, the horizon of the blend is from ``T_m`` to ``H1``. The
    theorem holds exactly in integer steps, so a violation is a defect of the
    code, never a reason to add a tolerance. The check has no verdict and is
    not in the validation gate.

    Parameters
    ----------
    cell : Cell
        Core cell.
    config : StudyConfig
        Study configuration.

    Returns
    -------
    dict
        ``n_total_states``, ``n_checked``, ``n_violations``, the count of each
        screen over all states in ``n_screened_out`` (the screens overlap),
        and the median and the maximum of the gain and of the bound in steps,
        over the checked states (None if there are none).
    """
    m = cell.splits["test"].moments
    theta = config.primary_threshold
    envelope = np.minimum(m.sq_cp, m.sq_plp)
    looser = float(np.sqrt(2.0 * theta**2 - cell.noise**2))
    t_env, ev_env = characteristic_horizon(
        envelope, m.horizons, cell.noise, theta
    )
    t_loose, ev_loose = characteristic_horizon(
        envelope, m.horizons, cell.noise, looser
    )
    t_hyb, _ = characteristic_horizon(
        hybrid_mse(m, oracle_weight(m)), m.horizons, cell.noise, theta
    )
    raw_cross = m.cross[np.arange(len(t_loose)), t_loose - 1]
    checked = ev_env & ev_loose & (raw_cross >= 0)
    gain = (t_hyb - t_env)[checked]
    bound = (t_loose - t_env)[checked]
    return {
        "n_total_states": int(len(checked)),
        "n_checked": int(checked.sum()),
        "n_violations": int(((gain < 0) | (gain > bound)).sum()),
        "n_screened_out": {
            "censored_envelope": int((~ev_env).sum()),
            "censored_at_twice_the_error": int((~ev_loose).sum()),
            "negative_raw_cross": int((~(raw_cross >= 0)).sum()),
        },
        "gain_steps": _median_and_max(gain),
        "bound_steps": _median_and_max(bound),
    }


def _median_and_max(steps: np.ndarray) -> dict:
    """Return the median and the maximum of a set of step counts.

    Parameters
    ----------
    steps : np.ndarray
        Step counts, possibly empty.

    Returns
    -------
    dict
        ``median`` and ``max`` (steps), both None for an empty set.
    """
    if not steps.size:
        return {"median": None, "max": None}
    return {"median": float(np.median(steps)), "max": int(steps.max())}
