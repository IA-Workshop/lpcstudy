"""Test H1b: the physics error is the starting error times the gain.

At the reference horizon ``H_ref``, the regression of ``log rms(e_H)`` on
``log(g_H seed / sqrt(m))`` must have the slope 1. Here ``g_H`` is the error
gain, ``seed`` the initial error and ``m`` the dimension.

Only the regression of the physics-based forecaster (PLP) decides. The slope
of the analog forecaster (CP) is a diagnostic with no verdict, because the
copied observation noise contaminates it.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from lpc.randomness import make_rng
from lpcstudy.config import StudyConfig
from lpcstudy.hypotheses.criteria import (
    bootstrap_statistic,
    counted_interval,
    criterion_decision,
)
from lpcstudy.records import Cell
from lpcstudy.statistics.correlation import ols_slope
from lpcstudy.statistics.verdicts import criterion_verdict

# H1b band on the slope, closed (dimensionless).
H1B_BAND = (0.8, 1.2)

# Smallest squared error that enters the logarithm (squared error units).
SMALLEST_SQUARE = 1e-12


def h1b_seed_amplifier(cell: Cell, config: StudyConfig) -> dict:
    """Test H1b, "PLP error = seed x amplifier" (v3, section 2).

    The 95 % interval of the PLP slope passes in the closed band [0.8, 1.2],
    fails if it misses the band, and else is inconclusive. The minimum is 50
    states. See DEC-0008 A1 (boundary convention) in
    docs/agent/records/decisions.md.

    The two regressions use equal new generators, so their resamples are
    paired if they keep the same number of states.

    Returns
    -------
    dict
        ``CP`` and ``PLP`` (slope, interval and counts), ``threshold``,
        ``n_states`` and ``n_excluded_nonfinite`` of PLP, ``verdict``,
        ``reason`` and ``pass``.
    """
    m = cell.splits["test"].moments
    col = m.at(config.reference_horizon)
    # The copied noise variance is the floor of the CP error. PLP has none.
    copied = cell.noise**2 / cell.setup.n_analogs
    analog = _regression(
        _predicted_error(cell, config, m.analog_seed), m.sq_cp[:, col] - copied
    )
    physics = _regression(
        _predicted_error(cell, config, m.est_seed), m.sq_plp[:, col]
    )
    rng_cp = make_rng(config.seed, cell.system, "bootstrap", "H1b")
    rng_plp = make_rng(config.seed, cell.system, "bootstrap", "H1b")
    plp = _physics_slope(physics, config, rng_plp)
    n_states = len(physics.x)
    return {
        "CP": _analog_slope(analog, config, rng_cp),
        "PLP": plp,
        "threshold": list(H1B_BAND),
        "n_states": n_states,
        "n_excluded_nonfinite": physics.n_excluded,
        **criterion_decision(
            *criterion_verdict(
                plp["slope"], *plp["ci"], H1B_BAND, n_states=n_states
            )
        ),
    }


@dataclass(frozen=True)
class _Regression:
    """Hold the finite pairs of one log-log regression.

    Attributes
    ----------
    x, y : np.ndarray
        Logs of the predicted and of the measured error.
    n_excluded : int
        States with a non-finite pair, which are not in ``x`` and ``y``.
    n_floored : int
        Kept states with a square below ``SMALLEST_SQUARE``. Their ``y`` is
        -13.8, an outlier with high leverage. For PLP the count must read 0.
    """

    x: np.ndarray
    y: np.ndarray
    n_excluded: int
    n_floored: int

    @property
    def counts(self) -> dict:
        """Return the two counts under their result keys."""
        return {
            "n_excluded_nonfinite": self.n_excluded,
            "n_floored": self.n_floored,
        }

    def slope(self, idx: np.ndarray) -> float:
        """Return the least-squares slope of the pairs ``idx``."""
        return ols_slope(self.x[idx], self.y[idx])


def _predicted_error(
    cell: Cell, config: StudyConfig, seed_error: np.ndarray
) -> np.ndarray:
    """Return ``g_H seed / sqrt(m)`` of each state at ``H_ref``."""
    gain = cell.oracles["test"].gains[:, config.reference_horizon - 1]
    return gain * seed_error / np.sqrt(cell.ctx.spec.dim)


def _regression(predicted: np.ndarray, square: np.ndarray) -> _Regression:
    """Return the log pairs of a predicted error and a measured square."""
    x = np.log(predicted)
    y = 0.5 * np.log(np.maximum(square, SMALLEST_SQUARE))
    keep = np.isfinite(x) & np.isfinite(y)
    return _Regression(
        x=x[keep],
        y=y[keep],
        n_excluded=int(len(x) - keep.sum()),
        n_floored=int((square < SMALLEST_SQUARE)[keep].sum()),
    )


def _analog_slope(
    data: _Regression, config: StudyConfig, rng: np.random.Generator
) -> dict:
    """Return the CP slope. Its interval drops and counts NaN resamples."""
    estimate = lower = upper = float("nan")
    n_dropped = 0
    if len(data.x):
        estimate, lower, upper, n_dropped = bootstrap_statistic(
            config, data.slope, len(data.x), rng
        )
    return {
        "slope": estimate,
        "ci": [lower, upper],
        **data.counts,
        "n_dropped_resamples": int(n_dropped),
    }


def _physics_slope(
    data: _Regression, config: StudyConfig, rng: np.random.Generator
) -> dict:
    """Return the PLP slope. Its interval applies the failure rule."""
    estimate = lower = upper = float("nan")
    n_failed = 0
    if len(data.x):
        boot = counted_interval(config, data.slope, len(data.x), rng)
        estimate, lower, upper = boot.estimate, boot.lower, boot.upper
        n_failed = boot.n_failed
    return {
        "slope": estimate,
        "ci": [lower, upper],
        **data.counts,
        "n_failed_resamples": int(n_failed),
    }
