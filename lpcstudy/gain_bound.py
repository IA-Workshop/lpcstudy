"""Gain bound: the hybrid's horizon gain against its P1 limit.

The bound is reported with no pass/fail bar (v3 section 2), so its result has
no verdict.
"""

from __future__ import annotations

import numpy as np

from .config import StudyConfig
from .oracle import characteristic_horizon, hybrid_mse, oracle_weight
from .records import Cell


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
    state can be in more than one. The screen is that of v1: the covariance
    screen is centered and at one horizon. The code does not compute the
    subset that satisfies the hypotheses of Theorem P1 at each horizon, and
    the report row stays marked pending.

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
        and the median and maximum gain in Lyapunov times.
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
    bound = np.log(2.0) / (2.0 * growth[ok])
    within = gain <= bound + 1.0
    frac = float(within.mean()) if within.size else float("nan")
    return {
        "fraction_within_bound": frac,
        "n_states": int(ok.sum()),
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
    }
