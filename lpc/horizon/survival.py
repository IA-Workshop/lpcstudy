"""Estimate the share of forecasts that are still good after each time."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np


@dataclass
class SurvivalCurve:
    """Hold a Kaplan-Meier survival curve on the integer horizons 1 to H_max.

    Attributes
    ----------
    times : np.ndarray
        The horizons ``1..H_max`` (steps).
    survival : np.ndarray
        ``S(H) = Pr(T > H)``, with ``T`` the horizon of a run: the fraction
        of runs still accurate after ``H`` steps (dimensionless).
    """

    times: np.ndarray
    survival: np.ndarray

    def median(self) -> float:
        """Return the median horizon: the smallest ``H`` with ``S(H) <= 0.5``.

        The result is in steps. It is NaN if the curve stays above 0.5.
        """
        hit = np.nonzero(self.survival <= 0.5)[0]
        return float(self.times[hit[0]]) if hit.size else float("nan")

    def restricted_mean(self) -> float:
        """Return the restricted mean horizon, cut off at ``H_max`` (steps).

        The value is ``1 + sum_{H < H_max} S(H)``. It is finite also when
        more than half of the runs are still accurate at ``H_max``.
        """
        return float(1.0 + np.sum(self.survival[:-1]))


def kaplan_meier(
    durations: np.ndarray, events: np.ndarray, horizon_max: int
) -> SurvivalCurve:
    """Estimate a survival curve for discrete first-passage times.

    Each run has a duration. For a run with an *event*, it is the step at
    which the error first exceeded the tolerance. A *censored* run never
    exceeded it, and its duration is the cutoff ``horizon_max``. At each
    horizon, the *hazard* is the fraction of the runs still at risk that
    have an event there. The estimate is the product of ``1 - hazard``.

    Where no run is at risk, the hazard is 0, so S carries forward. For
    the callers, this convention changes no value (see the comment in the
    code). ``numerics.check_kaplan_meier`` censors at random times, so
    there the convention is the usual carry-forward. It does not occur at
    the n = 20000 of that check. An empty set (n = 0, which no caller
    passes) gives S = 1 at every horizon, a NaN median and a restricted
    mean of ``H_max``. Then ``durations`` must have an integer dtype,
    because ``np.bincount`` rejects floats.

    Parameters
    ----------
    durations : np.ndarray
        Observed horizons (event or censoring time), integers in ``1..H_max``.
    events : np.ndarray
        True if the tolerance was exceeded at ``durations``.
    horizon_max : int
        Censoring horizon (steps).

    Returns
    -------
    SurvivalCurve
        The estimated curve.
    """
    durations = np.asarray(durations).ravel()
    events = np.asarray(events, dtype=bool).ravel()
    times = np.arange(1, horizon_max + 1)
    deaths = np.bincount(durations[events], minlength=horizon_max + 1)[1:]
    exits = np.bincount(durations, minlength=horizon_max + 1)[1:]
    at_risk = len(durations) - np.concatenate([[0], np.cumsum(exits)[:-1]])
    # Hazard 0 where no run is at risk. This replaces no value. Deaths never
    # outnumber the runs at risk, so at_risk = 0 already gives deaths = 0.
    # Also, the callers that use realized_horizon or characteristic_horizon
    # censor only at H_max. With n >= 1, at_risk = 0 before H_max then means
    # that every run had an event. At the last event time t_L, the risk set
    # is exactly the d(t_L) runs that fail. The hazard is d / d = 1 in IEEE
    # arithmetic, and S(t_L) = 0 exactly. So the case occurs only where S = 0.
    hazard = np.where(at_risk > 0, deaths / np.maximum(at_risk, 1), 0.0)
    return SurvivalCurve(times=times, survival=np.cumprod(1.0 - hazard))
