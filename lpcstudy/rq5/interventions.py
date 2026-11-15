"""Intervention data for T5b: failure, gains and response categories (AM-4).

An origin is a (test state, noise draw) pair. The baseline hybrid keeps its
weight in every condition. Condition 0 is the baseline, condition 1 gives CP a
library ten times larger, and condition 2 gives PLP a stronger estimator. Gains
are relative reductions of the window loss against the noise-free truth.
Categories follow the owner's table: A is analog-responsive, B is
reconstruction-responsive, C is both and D is neither. Histories come from
``lpcstudy.rq5.origins``; this module builds none.
"""

from __future__ import annotations

from dataclasses import dataclass, field, replace
from typing import TYPE_CHECKING

import jax.numpy as jnp
import numpy as np

from lpcstudy.ensemble import AnalogLibrary, clip_errors
from lpcstudy.estimation import LMDiagnostics, StateEstimator
from lpcstudy.joint_decisions import realized_policy_horizon
from lpcstudy.systems import F2_STARTS

if TYPE_CHECKING:
    from lpcstudy.data import SystemContext
    from lpcstudy.ensemble import ForecastSetup

WINDOW = 30
STABILITY_WINDOWS = (24, 36)
GAIN_THRESHOLD = 0.05
MARGIN_BAND = 0.01
CATEGORIES = ("A", "B", "C", "D")
PLP_CANDIDATES = (("F2-30", F2_STARTS, 30), ("F2-60", F2_STARTS, 60))
STATUSES = ("stable", "borderline", "unstable")
BAND_DIGITS = 12
"""Gain differences are rounded here before the band test, so that 0.06 - 0.05
is not read as inside a 0.01 band through floating-point noise."""


def failed_origins(
    weight: np.ndarray,
    cp_err: np.ndarray,
    plp_err: np.ndarray,
    verify_noise: np.ndarray,
    theta: float,
    window: int = WINDOW,
) -> np.ndarray:
    """Return the origins whose blend fails within the window.

    The blend error is measured against the noisy observation, as in the run's
    horizon convention.

    Parameters
    ----------
    weight : np.ndarray
        CP weight, broadcastable to the errors.
    cp_err, plp_err : np.ndarray
        Errors, ``(n, E, H)``.
    verify_noise : np.ndarray
        Verification noise, ``(n, E, H)``.
    theta : float
        Tolerance in units of ``sigma_x``.
    window : int, optional
        Last horizon counted.

    Returns
    -------
    np.ndarray
        Boolean ``(n, E)``: first passage above ``theta`` at a step of at most
        ``window``.
    """
    duration, event = realized_policy_horizon(
        weight, cp_err, plp_err, verify_noise, theta
    )
    return event & (duration <= window)


def window_loss(
    weight: np.ndarray,
    cp_err: np.ndarray,
    plp_err: np.ndarray,
    window: int = WINDOW,
) -> np.ndarray:
    """Return the mean squared blend error over steps 1 to ``window``.

    Parameters
    ----------
    weight : np.ndarray
        CP weight, broadcastable to the errors.
    cp_err, plp_err : np.ndarray
        Errors against the noise-free truth, ``(n, E, H)``, in ``sigma_x``.
    window : int, optional
        Number of steps averaged.

    Returns
    -------
    np.ndarray
        Normalized squared error, ``(n, E)``.
    """
    weight = np.broadcast_to(weight, cp_err.shape)[..., :window]
    cp_part = cp_err[..., :window]
    blend = weight * cp_part + (1.0 - weight) * plp_err[..., :window]
    return np.mean(blend**2, axis=-1)


def relative_gain(loss_base: np.ndarray, loss_new: np.ndarray) -> np.ndarray:
    """Return ``(L0 - L) / L0``.

    Raises
    ------
    ValueError
        If a baseline loss is not positive, or a loss is not finite. The
        message gives the counts.
    """
    bad_base = ~np.isfinite(loss_base) | (loss_base <= 0.0)
    bad_new = ~np.isfinite(loss_new)
    if bad_base.any() or bad_new.any():
        raise ValueError(
            f"{int(bad_base.sum())} baseline losses not positive and finite, "
            f"{int(bad_new.sum())} new losses not finite"
        )
    return (loss_base - loss_new) / loss_base


def cp_forecast(
    library: AnalogLibrary,
    noisy: np.ndarray,
    horizons: np.ndarray,
    n_analogs: int,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Return the CP half of ``ensemble.forecast_draws``.

    Parameters
    ----------
    library : AnalogLibrary
        Analog library.
    noisy : np.ndarray
        Noisy normalized delay vectors, ``(n, E, D)``.
    horizons : np.ndarray
        Horizons in steps, ``>= 1``.
    n_analogs : int
        Analogs averaged.

    Returns
    -------
    pred : np.ndarray
        Forecast, ``(n, E, nH)``.
    distance : np.ndarray
        Distance to the nearest analog, ``(n, E)``.
    lib_idx : np.ndarray
        Analog library indices, ``(n E, n_analogs)``.
    """
    n_states, n_draws, dim = noisy.shape
    lib_idx, dist = library.query(noisy.reshape(-1, dim), n_analogs)
    futures = library.noisy_series[lib_idx[:, :, None] + horizons[None, None, :]]
    pred = futures.mean(axis=1).reshape(n_states, n_draws, -1)
    return pred, dist[:, 0].reshape(n_states, n_draws), lib_idx


def plp_forecast(
    setup: ForecastSetup,
    estimator: StateEstimator,
    noisy: np.ndarray,
    horizons: np.ndarray,
) -> tuple[np.ndarray, np.ndarray, LMDiagnostics, int]:
    """Return the PLP half of ``ensemble.forecast_draws``.

    Parameters
    ----------
    setup : ForecastSetup
        Supplies the compiled observation paths.
    estimator : StateEstimator
        State estimator, possibly from ``enhanced_estimator``.
    noisy : np.ndarray
        Noisy normalized delay vectors, ``(n, E, D)``.
    horizons : np.ndarray
        Horizons in steps, ``>= 1``.

    Returns
    -------
    pred : np.ndarray
        Forecast, ``(n, E, nH)``.
    est_phys : np.ndarray
        Physical state estimates, ``(n E, m)``.
    lm : LMDiagnostics
        Refinement diagnostics.
    replaced : int
        Estimates with a non-finite coordinate replaced (counted, PRIME.4).
    """
    n_states, n_draws, dim = noisy.shape
    est_phys, _, state_bad, _, lm = estimator.estimate_counted(
        noisy.reshape(-1, dim)
    )
    path = np.asarray(setup.paths(int(horizons[-1]))(jnp.asarray(est_phys)))
    pred = path[:, horizons - 1].reshape(n_states, n_draws, -1)
    return pred, est_phys, lm, int(state_bad.sum())


def condition_errors(
    cp_pred: np.ndarray, plp_pred: np.ndarray, truth: np.ndarray
) -> tuple[np.ndarray, np.ndarray, dict[str, int]]:
    """Return clipped errors and the clip counts of one condition.

    Parameters
    ----------
    cp_pred, plp_pred : np.ndarray
        Forecasts, ``(n, E, nH)``.
    truth : np.ndarray
        Noise-free truth, ``(n, nH)``.

    Returns
    -------
    cp_err, plp_err : np.ndarray
        Errors through ``ensemble.clip_errors``.
    counts : dict
        ``ClipMasks.counts`` of the clips.
    """
    cp_err, plp_err, masks = clip_errors(cp_pred, plp_pred, truth[:, None, :])
    return cp_err, plp_err, masks.counts()


def analog_seed_sq(
    ctx: SystemContext, lib_idx: np.ndarray, times: np.ndarray, n_draws: int
) -> np.ndarray:
    """Return the squared whitened error of the mean analog state, oracle only.

    Parameters
    ----------
    ctx : SystemContext
        System context.
    lib_idx : np.ndarray
        Analog indices from ``cp_forecast``, ``(n E, k)``.
    times : np.ndarray
        Origin indices, ``(n,)``.
    n_draws : int
        Draws ``E`` per origin.

    Returns
    -------
    np.ndarray
        ``(n, E)``.
    """
    truth = ctx.whiten_states(ctx.eval_states[times])
    analog = ctx.whiten_states(ctx.library_states[lib_idx].mean(axis=1))
    analog = analog.reshape(len(times), n_draws, -1)
    return np.sum((analog - truth[:, None, :]) ** 2, axis=-1)


def estimate_seed_sq(
    ctx: SystemContext, est_phys: np.ndarray, times: np.ndarray, n_draws: int
) -> np.ndarray:
    """Return the squared whitened error of the state estimate, oracle only.

    Parameters
    ----------
    ctx : SystemContext
        System context.
    est_phys : np.ndarray
        Estimates from ``plp_forecast``, ``(n E, m)``.
    times : np.ndarray
        Origin indices, ``(n,)``.
    n_draws : int
        Draws ``E`` per origin.

    Returns
    -------
    np.ndarray
        ``(n, E)``.
    """
    truth = ctx.whiten_states(ctx.eval_states[times])
    est = ctx.whiten_states(est_phys).reshape(len(times), n_draws, -1)
    return np.sum((est - truth[:, None, :]) ** 2, axis=-1)


def enhanced_estimator(
    estimator: StateEstimator, starts: tuple[str, ...], refine_steps: int
) -> StateEstimator:
    """Return a copy with other starts and iterations and its own function.

    ``_fn`` is reset, so the copy never reuses the compiled baseline.
    """
    return replace(
        estimator, starts=starts, refine_steps=refine_steps, _fn=None
    )


def response_category(
    gain_cp: np.ndarray,
    gain_plp: np.ndarray,
    threshold: float = GAIN_THRESHOLD,
) -> np.ndarray:
    """Return A, B, C or D per origin; a gain of at least ``threshold`` responds.

    Parameters
    ----------
    gain_cp, gain_plp : np.ndarray
        Relative gains of the CP and PLP interventions.
    threshold : float, optional
        Response threshold.

    Returns
    -------
    np.ndarray
        Strings of the shape of the gains.
    """
    cp_on = gain_cp >= threshold
    plp_on = gain_plp >= threshold
    return np.select(
        [cp_on & ~plp_on, ~cp_on & plp_on, cp_on & plp_on],
        ["A", "B", "C"],
        default="D",
    )


def stable_labels(
    gains: dict[int, tuple[np.ndarray, np.ndarray]],
    threshold: float = GAIN_THRESHOLD,
    band: float = MARGIN_BAND,
) -> tuple[np.ndarray, np.ndarray]:
    """Return the category at the main window and its stability status.

    An origin is ``borderline`` if either gain at ``WINDOW`` lies in
    ``[threshold - band, threshold + band)``; else ``unstable`` if its category
    at a window of ``STABILITY_WINDOWS`` differs from the one at ``WINDOW``;
    else ``stable``. A borderline origin is not also reported as unstable.

    Parameters
    ----------
    gains : dict
        Window to ``(gain_cp, gain_plp)``; must hold ``WINDOW`` and
        ``STABILITY_WINDOWS``.
    threshold : float, optional
        Response threshold.
    band : float, optional
        Half-width of the borderline band.

    Returns
    -------
    label : np.ndarray
        Category at ``WINDOW``.
    status : np.ndarray
        One of ``STATUSES``.
    """
    g_cp, g_plp = gains[WINDOW]
    label = response_category(g_cp, g_plp, threshold)

    def inside(gain: np.ndarray) -> np.ndarray:
        offset = np.round(gain - threshold, BAND_DIGITS)
        return (offset >= -band) & (offset < band)

    borderline = inside(g_cp) | inside(g_plp)
    flipped = np.zeros(label.shape, dtype=bool)
    for window in STABILITY_WINDOWS:
        flipped |= response_category(*gains[window], threshold) != label
    status = np.select(
        [borderline, flipped], ["borderline", "unstable"], default="stable"
    )
    return label, status


@dataclass
class ConditionRecord:
    """Per-origin arrays of the three conditions of one system and seed.

    Arrays have shape ``(n, E, 36)`` on steps 1 to 36 unless noted. The
    ``oracle`` group is stored apart (AM-34) and is never a model input.

    Attributes
    ----------
    weight : np.ndarray
        Baseline CP weight.
    cp_err0, plp_err0, cp_err1, plp_err2 : np.ndarray
        Errors of condition 0 (both), 1 (CP) and 2 (PLP).
    verify_noise : np.ndarray
        Verification noise.
    loss0, loss1, loss2 : dict
        Window (24, 30, 36) to ``(n, E)`` losses; ``loss1`` is the CP
        condition and ``loss2`` the PLP condition.
    distance0, distance1 : np.ndarray
        Nearest-analog distance, ``(n, E)``.
    lm_residual0, lm_residual2 : np.ndarray
        Final LM cost, ``(n, E)``.
    profile : np.ndarray
        Deployable profile, ``(n, E, 4)``.
    history : np.ndarray
        Noisy history, ``(n, E, W)``.
    clip_counts : dict
        Condition name to clip and replacement counts.
    wall_seconds : dict
        Condition name to seconds.
    oracle : dict
        ``analog_seed_sq`` and ``est_seed_sq`` per condition, ``(n, E)``.
    """

    weight: np.ndarray
    cp_err0: np.ndarray
    plp_err0: np.ndarray
    cp_err1: np.ndarray
    plp_err2: np.ndarray
    verify_noise: np.ndarray
    loss0: dict[int, np.ndarray]
    loss1: dict[int, np.ndarray]
    loss2: dict[int, np.ndarray]
    distance0: np.ndarray
    distance1: np.ndarray
    lm_residual0: np.ndarray
    lm_residual2: np.ndarray
    profile: np.ndarray
    history: np.ndarray
    clip_counts: dict[str, dict[str, int]] = field(default_factory=dict)
    wall_seconds: dict[str, float] = field(default_factory=dict)
    oracle: dict[str, np.ndarray] = field(default_factory=dict)
