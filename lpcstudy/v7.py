"""Estimator check V7: efficiency and noise scaling of the state estimator.

:func:`v7_noise_scaling` reads the noise sweep of a system and calls
:func:`v7_efficiency`. The result is part of the validation gate.
"""

from __future__ import annotations

import numpy as np

from .config import StudyConfig
from .criteria import _boot
from .data import make_rng
from .records import Cell


# Research question 1 (RQ1, "mechanism", v3, section 2): do the four
# conditions predict the error of each forecaster with the forms of the
# theory?
def v7_efficiency(
    levels: np.ndarray,
    deltas: np.ndarray,
    nu: np.ndarray,
    config: StudyConfig,
    system: str,
) -> dict:
    """Check that the estimator reaches the Cramer-Rao scaling (check V7).

    The Cramer-Rao bound is the smallest error of an unbiased estimator of
    the state. Here, the estimation error ``delta`` must grow in proportion
    to the noise level ``rho``, with the factor ``nu`` of each state. V7 is
    a check of the validation gate (v3, section 6, E0), and it is decided as
    check V2 is. It has two parts, each on medians over the sweep states:

    * The median over states of the least-squares slope of ``ln delta_i``
      on ``ln rho`` is in [0.9, 1.1] (v3, section 6).
    * At each ``rho``, the median over states of ``delta_i / (rho nu_i)``
      is in [0.9, 1.1], with the oracle ``nu_i`` of each state (Methods v2,
      section M10).

    The intervals are only reported. They do not enter the two flags. A
    state with a non-finite or non-positive ``delta`` at a level, or a
    non-finite or non-positive ``nu_i``, is counted in ``n_nonfinite`` and
    kept. Its statistics are NaN, so the median is NaN and ``pass`` is
    False.

    Parameters
    ----------
    levels : np.ndarray
        Noise levels ``rho``, shape ``(L,)`` for ``L`` levels, as fractions
        of sigma_x. At least two distinct positive values.
    deltas : np.ndarray
        Root-mean-square whitened estimation error ``delta_i(rho)``, shape
        ``(n, L)`` for ``n`` states (dimensionless: the states are
        whitened).
    nu : np.ndarray
        Oracle ``nu_i`` of each state, shape ``(n,)``. It is noise-free, and
        the states are the same at each level (dimensionless).
    config : StudyConfig
        Study configuration: the bootstrap settings.
    system : str
        System name. The bootstrap generators are ``make_rng(config.seed,
        system, "bootstrap", "V7", "slope")`` and ``(..., "V7",
        f"efficiency-{rho:g}")``.

    Returns
    -------
    dict
        ``median_slope``, its reported interval ``ci``, ``threshold`` and
        ``slope_pass``. For each level: ``efficiency_median_by_noise``, its
        reported interval ``efficiency_ci_by_noise`` and
        ``efficiency_pass_by_noise``. Also ``n_states``, ``n_nonfinite``
        and ``n_dropped_resamples``: the NaN resamples that the intervals
        ``slope`` and ``efficiency[rho]`` dropped. ``pass`` is True if the
        slope and each level pass. The bands are closed.

    Raises
    ------
    ValueError
        If the shapes disagree or the levels are not at least two distinct
        positive values.
    """
    levels = np.asarray(levels, dtype=float)
    deltas = np.asarray(deltas, dtype=float)
    nu = np.asarray(nu, dtype=float)
    if (
        levels.ndim != 1
        or deltas.ndim != 2
        or deltas.shape[1] != len(levels)
        or nu.shape != (deltas.shape[0],)
    ):
        raise ValueError(
            f"V7 needs levels (L,), deltas (n, L), nu (n,); got "
            f"{levels.shape}, {deltas.shape}, {nu.shape}"
        )
    if len(np.unique(levels)) < 2 or not np.all(levels > 0):
        raise ValueError(
            f"V7 needs at least two distinct positive levels; got {levels}"
        )
    low, high = 0.9, 1.1
    bad = ~np.all(np.isfinite(deltas) & (deltas > 0), axis=1) | ~(
        np.isfinite(nu) & (nu > 0)
    )
    n_bad = int(bad.sum())
    safe_deltas = np.where(
        bad[:, None], np.nan, deltas
    )  # counted in n_nonfinite, fails pass
    safe_nu = np.where(bad, np.nan, nu)
    log_delta = np.log(safe_deltas)
    centered = np.log(levels) - np.log(levels).mean()
    slopes = (
        (log_delta - log_delta.mean(axis=1, keepdims=True))
        @ centered
        / np.sum(centered**2)
    )
    efficiency = safe_deltas / (levels[None, :] * safe_nu[:, None])
    nan_ci = (
        float("nan"),
        float("nan"),
    )  # no bootstrap on NaN statistics (all-NaN quantile)
    dropped_slope = (
        0  # no bootstrap runs when a state is bad, so nothing is dropped
    )
    if n_bad:
        est, lo, hi = float(np.median(slopes)), *nan_ci
    else:
        est, lo, hi, dropped_slope = _boot(
            config,
            lambda idx: float(np.median(slopes[idx])),
            len(slopes),
            make_rng(config.seed, system, "bootstrap", "V7", "slope"),
        )
    out_eff, out_ci, out_pass, out_dropped = {}, {}, {}, {}
    for i, rho in enumerate(levels):
        key = f"{rho:g}"
        out_eff[key] = float(np.median(efficiency[:, i]))
        out_dropped[key] = 0
        if n_bad:
            out_ci[key] = list(nan_ci)
        else:
            _, boot_lo, boot_hi, dropped = _boot(
                config,
                lambda idx: float(np.median(efficiency[idx, i])),
                len(efficiency),
                make_rng(
                    config.seed,
                    system,
                    "bootstrap",
                    "V7",
                    f"efficiency-{rho:g}",
                ),
            )
            out_ci[key], out_dropped[key] = [boot_lo, boot_hi], int(dropped)
        out_pass[key] = bool(low <= out_eff[key] <= high)
    slope_pass = bool(low <= est <= high)
    return {
        "median_slope": est,
        "ci": [lo, hi],
        "threshold": [low, high],
        "slope_pass": slope_pass,
        "efficiency_median_by_noise": out_eff,
        "efficiency_ci_by_noise": out_ci,
        "efficiency_pass_by_noise": out_pass,
        "n_states": int(len(nu)),
        "n_nonfinite": n_bad,
        "n_dropped_resamples": {
            "slope": int(dropped_slope),
            "efficiency": out_dropped,
        },
        "pass": bool(slope_pass and all(out_pass.values()) and n_bad == 0),
    }


def v7_noise_scaling(
    noise_cells: dict[float, Cell], config: StudyConfig
) -> dict:
    """Run check V7 on the cells of the noise sweep.

    Parameters
    ----------
    noise_cells : dict[float, Cell]
        Cells of the noise sweep, keyed by noise level (fraction of sigma_x).
        The cells hold the same test-sweep states at each level.
    config : StudyConfig
        Study configuration.

    Returns
    -------
    dict
        The result of :func:`v7_efficiency`, with the levels in ascending
        order.
    """
    levels = sorted(noise_cells)
    deltas = np.column_stack(
        [noise_cells[r].splits["test"].moments.est_seed for r in levels]
    )
    nu = noise_cells[levels[0]].oracles["test"].nu
    return v7_efficiency(
        np.array(levels), deltas, nu, config, noise_cells[levels[0]].system
    )
