"""Gain bound: the horizon gain of the oracle blend against Theorem P1.

The *horizon* of a forecast is the number of steps that it stays accurate. The
*envelope* is the smaller of the two expected squared errors at each step. A
*censored* run is still accurate at the last step.

:func:`gain_horizon_bound` compares the gain with ``ln 2 / (2 Lambda_bar)``,
where ``Lambda_bar`` is the growth rate (per step). It has no bar and no
verdict (v3, section 2). :func:`p1d_prime_check` checks the exact form of the
bound, P1(d'), as a verification of the code. See DEC-0040 (gain screen,
option C) in docs/agent/records/decisions.md.
"""

from __future__ import annotations

import numpy as np

from lpc.blend.weight import hybrid_mse, oracle_weight
from lpc.horizon.crossing import characteristic_horizon
from lpcstudy.config import StudyConfig
from lpcstudy.records import Cell


def gain_horizon_bound(cell: Cell, config: StudyConfig) -> dict:
    """Compare the horizon gain of the blend with ``ln 2 / (2 Lambda_bar)``.

    The top level measures the gain past the better single forecaster, with
    the screens and the numbers of v1. Theorem P1(d) uses other conditions, so
    ``envelope`` and ``p1_subset`` measure the gain past the envelope.

    Parameters
    ----------
    cell : Cell
        Core cell.
    config : StudyConfig
        Study configuration.

    Returns
    -------
    dict
        The keys of :func:`_gain_over_best` and :func:`_gain_over_envelope`.
    """
    t_hyb = _blend_horizon(cell, config)
    return {
        **_gain_over_best(cell, config, t_hyb),
        **_gain_over_envelope(cell, config, t_hyb),
    }


def _horizon(
    cell: Cell, mse: np.ndarray, theta: float
) -> tuple[np.ndarray, np.ndarray]:
    """Return the horizon of each test state (steps), and if it is observed.

    ``mse`` is an expected squared error for each state and step, and
    ``theta`` is the tolerance. The second array is False for a censored run.
    """
    horizons = cell.splits["test"].moments.horizons
    return characteristic_horizon(mse, horizons, cell.noise, theta)


def _blend_horizon(cell: Cell, config: StudyConfig) -> np.ndarray:
    """Return the horizon of the oracle blend for each test state (steps)."""
    m = cell.splits["test"].moments
    return _horizon(
        cell, hybrid_mse(m, oracle_weight(m)), config.primary_threshold
    )[0]


def _gain_over_best(cell: Cell, config: StudyConfig, t_hyb: np.ndarray) -> dict:
    """Return the gain of the blend past the better single forecaster.

    The states must have positive growth, two horizons that are not censored,
    and a nonnegative error covariance at the crossing of the better
    forecaster. ``n_screened_out`` counts the states that each screen
    excludes, over all states, so a state can be in more than one count. A NaN
    covariance counts as negative.
    """
    m, growth = cell.splits["test"].moments, cell.oracles["test"].growth
    t_cp, ev_cp = _horizon(cell, m.sq_cp, config.primary_threshold)
    t_plp, ev_plp = _horizon(cell, m.sq_plp, config.primary_threshold)
    better = np.maximum(t_cp, t_plp)
    cov = _error_covariance(m, better)
    group = (growth > 0) & ev_cp & ev_plp & (cov >= 0)
    gain = t_hyb - better
    return {
        **_within_bound(gain, growth, group),
        "n_total_states": int(len(growth)),
        "n_screened_out": {
            "growth_nonpositive": int((~(growth > 0)).sum()),
            "censored_single_forecaster": int((~(ev_cp & ev_plp)).sum()),
            "negative_covariance": int((~(cov >= 0)).sum()),
        },
        "median_gain_lyapunov": _gain_lyapunov(np.median, gain[group], config),
        "max_gain_lyapunov": _gain_lyapunov(np.max, gain[group], config),
    }


def _error_covariance(m, steps: np.ndarray) -> np.ndarray:
    """Return the covariance of the two errors of each state at ``steps``.

    ``m`` holds the error moments. A step past the last one uses the last.
    """
    col = np.clip(steps - 1, 0, len(m.horizons) - 1)
    rows = np.arange(len(steps))
    return m.cross[rows, col] - m.mean_cp[rows, col] * m.mean_plp[rows, col]


def _gain_lyapunov(center, gain: np.ndarray, config: StudyConfig) -> float:
    """Return ``center`` of the gains in Lyapunov times, or NaN."""
    if not gain.size:
        return float("nan")
    return float(center(gain)) / config.steps_per_lyapunov


def _gain_over_envelope(
    cell: Cell, config: StudyConfig, t_hyb: np.ndarray
) -> dict:
    """Return the gain of the blend past the envelope, for two groups.

    ``envelope`` holds the states with positive growth and an envelope that is
    not censored. ``p1_subset`` holds those of them with a raw cross moment
    ``C = E[e_C e_P] >= 0`` at each horizon. The bound can fail outside this
    subset. ``n_raw_cross_negative`` counts, over all states, those with a
    negative or NaN cross moment at one horizon or more.
    """
    m, growth = cell.splits["test"].moments, cell.oracles["test"].growth
    t_env, ev_env = _horizon(
        cell, np.minimum(m.sq_cp, m.sq_plp), config.primary_threshold
    )
    gain = t_hyb - t_env
    growing = (growth > 0) & ev_env
    raw_nonnegative = (m.cross >= 0).all(axis=1)
    return {
        "envelope": {
            **_within_bound(gain, growth, growing),
            "n_screened_out": {
                "growth_nonpositive": int((~(growth > 0)).sum()),
                "censored_envelope": int((~ev_env).sum()),
            },
        },
        "p1_subset": {
            **_within_bound(gain, growth, growing & raw_nonnegative),
            "n_raw_cross_negative": int((~raw_nonnegative).sum()),
        },
    }


def _within_bound(
    gain: np.ndarray, growth: np.ndarray, group: np.ndarray
) -> dict:
    """Return the fraction of a group of states in the bound, and its size.

    The fraction has a tolerance of +1 step for the discretization. It is NaN
    for an empty group.

    Parameters
    ----------
    gain : np.ndarray
        Horizon gain of each state (steps).
    growth : np.ndarray
        Growth rate of each state (per step), positive on the group.
    group : np.ndarray
        Boolean mask of the states to count.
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

    The theorem is L7(ii') in docs/study/theorem_program_lpc_v1.md, and it
    needs no growth rate. Let ``T_m`` be the horizon of the envelope, and
    ``H1`` the step at which the envelope reaches twice the tolerated squared
    error. If ``C = E[e_C e_P] >= 0`` at ``H1``, the horizon of the blend is
    from ``T_m`` to ``H1``. The theorem holds exactly in integer steps, so a
    violation is a defect of the code, never a reason to add a tolerance. The
    check has no verdict and is not in the validation gate.

    Returns
    -------
    dict
        Counts of states, checks and violations, the count of each screen over
        all states (the screens overlap), and the gain and the bound of the
        checked states (steps).
    """
    m = cell.splits["test"].moments
    theta = config.primary_threshold
    envelope = np.minimum(m.sq_cp, m.sq_plp)
    # The verification noise adds in quadrature to the error.
    looser = float(np.sqrt(2.0 * theta**2 - cell.noise**2))
    t_env, ev_env = _horizon(cell, envelope, theta)
    t_loose, ev_loose = _horizon(cell, envelope, looser)
    raw_cross = m.cross[np.arange(len(t_loose)), t_loose - 1]
    checked = ev_env & ev_loose & (raw_cross >= 0)
    gain = (_blend_horizon(cell, config) - t_env)[checked]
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
    """Return the median and maximum of step counts, None for an empty set."""
    if not steps.size:
        return {"median": None, "max": None}
    return {"median": float(np.median(steps)), "max": int(steps.max())}
