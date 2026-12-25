"""Compute the intervention data of T5b: failures, gains and categories.

The study design is docs/study/proposal_and_methods_v3.md (v3). See test
T5b in docs/agent/notes/rq5/plan-t5bde.md, section 2.3. The analog
forecaster *CP* (context parroting) copies the future of the nearest past
delay vector. The physics-based forecaster *PLP* (latent-state propagation)
estimates the hidden state, then integrates the known equations. An
*origin* is a pair (test state, noise draw). The baseline hybrid blends CP
and PLP with the same weight in all three *intervention conditions*:

* condition 0 is the baseline
* condition 1 gives CP a library ten times larger
* condition 2 gives PLP a stronger state estimator.

The *window loss* is the mean squared blend error over the first steps,
against the noise-free truth. The *gain* of an intervention is the relative
reduction of the window loss. The *response category* of an origin follows
from the two gains: A responds to CP only (analog-responsive), B to PLP only
(reconstruction-responsive), C to both and D to neither. The histories come
from ``lpcstudy.rq5.origins``. This module makes none.
"""

from __future__ import annotations

from dataclasses import dataclass, field, replace
from typing import TYPE_CHECKING

import jax
import jax.numpy as jnp
import numpy as np

from lpc.forecast.analog import AnalogLibrary
from lpcstudy.evaluation.clipping import clip_errors
from lpc.state.estimator import StateEstimator
from lpc.state.fit_quality import LMDiagnostics
from lpcstudy.systems.starts import F2_STARTS
from lpcstudy.phase_j.joint.policies import realized_policy_horizon

if TYPE_CHECKING:
    from lpcstudy.data.context import SystemContext
    from lpc.forecast.setup import ForecastSetup

WINDOW = 30
"""Window of the loss and the failure test: 30 steps = 1 Lyapunov time."""
STABILITY_WINDOWS = (24, 36)
"""Other windows of the stability test of a category (steps)."""
GAIN_THRESHOLD = 0.05
"""Smallest gain that counts as a response (dimensionless)."""
MARGIN_BAND = 0.01
"""Half-width of the borderline band around the threshold (dimensionless)."""
CATEGORIES = ("A", "B", "C", "D")
"""The four response categories."""
PLP_CANDIDATES = (("F2-30", F2_STARTS, 30), ("F2-60", F2_STARTS, 60))
"""The first PLP candidates: name, starts and LM iterations of each.

LM is the Levenberg-Marquardt fit of the window. Both candidates use the
three starts of ``starts.F2_STARTS``.
"""
MULTISTART = {"G1": 30, "G2": 30, "G3": 60}
"""The multi-start PLP candidates: name to LM iterations for each start.

See ``candidate_starts`` for the starts of each candidate.
"""
PERTURBED_COUNT = 16
"""Number of perturbed starts of candidate G1."""
NEIGHBOUR_COUNT = 8
"""Number of library-neighbor starts of candidate G2."""
START_CHUNK = 250
"""Number of origins in one compiled refinement call."""
STATUSES = ("stable", "borderline", "unstable")
"""The three stability statuses of a category."""
BAND_DIGITS = 12
"""Decimal digits of a gain difference before the band test.

Without the rounding, floating-point noise can put ``0.06 - 0.05`` inside
a band of half-width 0.01.
"""


def failed_origins(
    weight: np.ndarray,
    cp_err: np.ndarray,
    plp_err: np.ndarray,
    verify_noise: np.ndarray,
    theta: float,
    window: int = WINDOW,
) -> np.ndarray:
    """Return the origins whose blend fails within the window.

    An origin *fails* if the blend error first exceeds ``theta`` at a step
    of at most ``window``. As for every horizon of the study, the error is
    against the noisy observation.

    Parameters
    ----------
    weight : np.ndarray
        CP weight, broadcastable to the errors (dimensionless).
    cp_err, plp_err : np.ndarray
        Errors against the noise-free truth, ``(n, E, H)``: ``n`` states,
        ``E`` draws, ``H`` steps.
    verify_noise : np.ndarray
        Noise of the observation that the forecast is checked against,
        ``(n, E, H)``.
    theta : float
        Tolerance (units of ``sigma_x``).
    window : int, optional
        Last step counted (steps).

    Returns
    -------
    np.ndarray
        True for a failed origin, shape ``(n, E)``.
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
        CP weight, broadcastable to the errors (dimensionless).
    cp_err, plp_err : np.ndarray
        Errors against the noise-free truth, ``(n, E, H)`` for ``n`` states,
        ``E`` draws and ``H`` steps (units of ``sigma_x``).
    window : int, optional
        Number of steps in the mean.

    Returns
    -------
    np.ndarray
        Squared error, shape ``(n, E)`` (units of ``sigma_x`` squared).
    """
    weight = np.broadcast_to(weight, cp_err.shape)[..., :window]
    cp_part = cp_err[..., :window]
    blend = weight * cp_part + (1.0 - weight) * plp_err[..., :window]
    return np.mean(blend**2, axis=-1)


def relative_gain(loss_base: np.ndarray, loss_new: np.ndarray) -> np.ndarray:
    """Return the relative gain ``(L0 - L) / L0`` (dimensionless).

    ``L0`` is the baseline loss ``loss_base`` and ``L`` the new loss.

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
    """Return the CP part of ``draws.forecast_draws``.

    The forecast is the mean of the noisy futures of the ``n_analogs``
    nearest library vectors.

    Parameters
    ----------
    library : AnalogLibrary
        Analog library.
    noisy : np.ndarray
        Noisy normalized delay vectors, ``(n, E, D)``: ``n`` states, ``E``
        draws, delay dimension ``D``.
    horizons : np.ndarray
        Forecast horizons, each at least 1 (steps).
    n_analogs : int
        Number of analogs in the mean.

    Returns
    -------
    pred : np.ndarray
        Forecast, ``(n, E, nH)`` for ``nH`` horizons.
    distance : np.ndarray
        Distance to the nearest analog, ``(n, E)``.
    lib_idx : np.ndarray
        Library indices of the analogs, ``(n E, n_analogs)``.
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
    """Return the PLP part of ``draws.forecast_draws``.

    Parameters
    ----------
    setup : ForecastSetup
        Holds the compiled observation paths.
    estimator : StateEstimator
        State estimator. It can come from ``enhanced_estimator``.
    noisy : np.ndarray
        Noisy normalized delay vectors, ``(n, E, D)``: ``n`` states, ``E``
        draws, delay dimension ``D``.
    horizons : np.ndarray
        Forecast horizons, each at least 1 (steps).

    Returns
    -------
    pred : np.ndarray
        Forecast, ``(n, E, nH)`` for ``nH`` horizons.
    est_phys : np.ndarray
        State estimates in physical units, ``(n E, m)``, ``m`` state
        coordinates.
    lm : LMDiagnostics
        Diagnostics of the Levenberg-Marquardt (LM) refinement.
    replaced : int
        Number of estimates with a non-finite coordinate that the estimator
        replaced. The count is reported, never hidden.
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
    """Return the clipped errors and the clip counts of one condition.

    Parameters
    ----------
    cp_pred, plp_pred : np.ndarray
        Forecasts, ``(n, E, nH)``: ``n`` states, ``E`` draws, ``nH``
        horizons.
    truth : np.ndarray
        Noise-free truth, ``(n, nH)``.

    Returns
    -------
    cp_err, plp_err : np.ndarray
        Errors after ``clipping.clip_errors``.
    counts : dict
        Clip counts, from ``ClipMasks.counts``.
    """
    cp_err, plp_err, masks = clip_errors(cp_pred, plp_pred, truth[:, None, :])
    return cp_err, plp_err, masks.counts()


def analog_seed_sq(
    ctx: SystemContext, lib_idx: np.ndarray, times: np.ndarray, n_draws: int
) -> np.ndarray:
    """Return the squared whitened error of the mean analog state.

    The error is against the true state, so the value is an oracle value.
    It never enters a model.

    Parameters
    ----------
    ctx : SystemContext
        System context.
    lib_idx : np.ndarray
        Analog indices from ``cp_forecast``, ``(n E, k)``: ``k`` analogs.
    times : np.ndarray
        Time indices of the ``n`` test states, ``(n,)``.
    n_draws : int
        Number of draws ``E`` for each state.

    Returns
    -------
    np.ndarray
        Squared error, ``(n, E)`` (whitened units squared).
    """
    truth = ctx.whiten_states(ctx.eval_states[times])
    analog = ctx.whiten_states(ctx.library_states[lib_idx].mean(axis=1))
    analog = analog.reshape(len(times), n_draws, -1)
    return np.sum((analog - truth[:, None, :]) ** 2, axis=-1)


def estimate_seed_sq(
    ctx: SystemContext, est_phys: np.ndarray, times: np.ndarray, n_draws: int
) -> np.ndarray:
    """Return the squared whitened error of the state estimate.

    The error is against the true state, so the value is an oracle value.
    It never enters a model.

    Parameters
    ----------
    ctx : SystemContext
        System context.
    est_phys : np.ndarray
        Estimates from ``plp_forecast``, ``(n E, m)``: ``m`` coordinates.
    times : np.ndarray
        Time indices of the ``n`` test states, ``(n,)``.
    n_draws : int
        Number of draws ``E`` for each state.

    Returns
    -------
    np.ndarray
        Squared error, ``(n, E)`` (whitened units squared).
    """
    truth = ctx.whiten_states(ctx.eval_states[times])
    est = ctx.whiten_states(est_phys).reshape(len(times), n_draws, -1)
    return np.sum((est - truth[:, None, :]) ** 2, axis=-1)


def enhanced_estimator(
    estimator: StateEstimator, starts: tuple[str, ...], refine_steps: int
) -> StateEstimator:
    """Return a copy of the estimator with other starts and LM iterations.

    The copy has ``_fn`` set to None, so it compiles its own function and
    never reuses the compiled baseline.
    """
    return replace(
        estimator, starts=starts, refine_steps=refine_steps, _fn=None
    )


def perturbed_starts(
    base: np.ndarray, scale: float, count: int, rng: np.random.Generator
) -> np.ndarray:
    """Return Gaussian starts around the network estimates (candidate G1).

    Parameters
    ----------
    base : np.ndarray
        Network estimates, ``(n, m)`` for ``n`` origins and ``m``
        coordinates (whitened latent units).
    scale : float
        Standard deviation of each whitened coordinate. The callers use the
        validation error of the network, ``network_scale``.
    count : int
        Number of starts for each origin.
    rng : np.random.Generator
        Source of the draws, from ``make_rng``.

    Returns
    -------
    np.ndarray
        Starts, ``(n, count, m)``.

    Raises
    ------
    ValueError
        If ``scale`` is not positive or ``count`` is less than 1.
    """
    if scale <= 0.0 or count < 1:
        raise ValueError(f"need scale > 0 and count >= 1, got {scale}, {count}")
    base = np.asarray(base, dtype=np.float64)
    noise = rng.standard_normal((base.shape[0], count, base.shape[1]))
    return base[:, None, :] + scale * noise


def network_scale(estimator: StateEstimator) -> float:
    """Return the validation error of the network per whitened coordinate.

    The value is ``sqrt(val_loss / m)`` for ``m`` coordinates (whitened
    latent units).
    """
    dim = estimator.ctx.estimator_targets.shape[1]
    return float(np.sqrt(estimator.network.val_loss / dim))


def neighbour_starts(ctx: SystemContext, lib_idx: np.ndarray) -> np.ndarray:
    """Return the whitened window-start states of library neighbors (G2).

    Parameters
    ----------
    ctx : SystemContext
        System context. Its ``library_states`` is the library trajectory.
    lib_idx : np.ndarray
        Library time indices of the ``k`` neighbors of each of ``n``
        origins, ``(n, k)``. Each index is the end of a window.

    Returns
    -------
    np.ndarray
        For each index, the state ``ctx.history`` steps earlier,
        ``(n, k, m)``. The whitening is that of the estimator targets.

    Raises
    ------
    ValueError
        If an index is less than one window length.
    """
    lib_idx = np.asarray(lib_idx)
    if lib_idx.min() < ctx.history:
        raise ValueError("a neighbour index precedes one window length")
    states = ctx.library_states[lib_idx - ctx.history]
    return (states - ctx.state_mean) @ ctx.whiten.T


def multistart_estimate(
    estimator: StateEstimator,
    inputs: np.ndarray,
    extra: np.ndarray,
    iterations: int,
) -> tuple[np.ndarray, np.ndarray, dict[str, int]]:
    """Refine the network start and the extra starts, and keep the best.

    The best start has the lowest final window cost. The network start is
    always the first start, and a tie goes to it, as in ``StateEstimator``.
    Each start runs ``iterations`` LM iterations of the loop of the
    estimator. The fit uses only ``inputs``, the network and ``extra``.

    Parameters
    ----------
    estimator : StateEstimator
        Holds the loop, the network and the flow.
    inputs : np.ndarray
        Noisy normalized delay vectors, ``(n, D)``.
    extra : np.ndarray
        Extra starts, ``(n, S, m)`` (whitened latent units).
    iterations : int
        LM iterations for each start, at least 1.

    Returns
    -------
    est_phys : np.ndarray
        State estimates at the window end, ``(n, m)`` (physical units). The
        invariant mean replaces each non-finite coordinate, and the count
        ``replaced`` records it.
    residual : np.ndarray
        Final window cost of the kept start, ``(n,)``.
    counts : dict
        ``replaced`` estimates, starts with a ``nonfinite_cost`` or a
        ``nonfinite_jacobian``, and ``extra_selected``: the origins whose
        kept start is not the network start.

    Raises
    ------
    ValueError
        If ``iterations`` is less than 1, or ``extra`` is not ``(n, S, m)``.
    """
    inputs = np.asarray(inputs, dtype=np.float64)
    if iterations < 1:
        raise ValueError(f"iterations must be >= 1, got {iterations}")
    if extra.ndim != 3 or extra.shape[0] != inputs.shape[0]:
        raise ValueError(f"extra must be (n, S, m), got {extra.shape}")
    ctx = estimator.ctx
    fixed = replace(estimator, refine_steps=iterations, _fn=None)
    parts = fixed.refinement()
    step = estimator.model_step

    def advance(s_old: jnp.ndarray) -> jnp.ndarray:
        """Return the state one window length after ``s_old``."""
        return jax.lax.fori_loop(0, ctx.history, lambda _, s: step(s), s_old)

    run = jax.jit(
        jax.vmap(jax.vmap(parts.refine, in_axes=(0, None)), in_axes=(0, 0))
    )
    start_net = np.asarray(estimator.network.predict(jnp.asarray(inputs)))
    starts = np.concatenate([start_net[:, None, :], extra], axis=1)
    finals, residuals, bad_cost, bad_jac = [], [], 0, 0
    for low in range(0, inputs.shape[0], START_CHUNK):
        rows = slice(low, low + START_CHUNK)
        u_end, diag = run(jnp.asarray(starts[rows]), jnp.asarray(inputs[rows]))
        finals.append(np.asarray(u_end))
        residuals.append(np.asarray(diag[0]))
        bad_cost += int(np.asarray(diag[2]).sum())
        bad_jac += int(np.asarray(diag[3]).sum())
    finals = np.concatenate(finals)
    residuals = np.concatenate(residuals)
    pick = np.argmin(residuals, axis=1)
    rows = np.arange(inputs.shape[0])
    s_old = ctx.state_mean + finals[rows, pick] @ ctx.unwhiten.T
    est = np.asarray(jax.jit(jax.vmap(advance))(jnp.asarray(s_old)))
    finite = np.isfinite(est)
    est = np.where(finite, est, ctx.state_mean)
    counts = {
        "replaced": int((~finite.all(axis=1)).sum()),
        "nonfinite_cost": bad_cost,
        "nonfinite_jacobian": bad_jac,
        "extra_selected": int((pick > 0).sum()),
    }
    return est, residuals[rows, pick], counts


def multistart_forecast(
    setup: ForecastSetup,
    estimator: StateEstimator,
    noisy: np.ndarray,
    horizons: np.ndarray,
    extra: np.ndarray,
    iterations: int,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, dict[str, int]]:
    """Return the PLP forecast from the states of ``multistart_estimate``.

    Parameters
    ----------
    setup : ForecastSetup
        Holds the compiled observation paths.
    estimator : StateEstimator
        State estimator.
    noisy : np.ndarray
        Noisy normalized delay vectors, ``(n, E, D)``.
    horizons : np.ndarray
        Forecast horizons, each at least 1 (steps).
    extra : np.ndarray
        Extra starts, ``(n E, S, m)``, in the row order of ``noisy``.
    iterations : int
        LM iterations for each start.

    Returns
    -------
    pred : np.ndarray
        Forecast, ``(n, E, nH)``.
    est_phys : np.ndarray
        State estimates, ``(n E, m)``.
    residual : np.ndarray
        Final window cost, ``(n E,)``.
    counts : dict
        Counts of ``multistart_estimate``.
    """
    n_states, n_draws, dim = noisy.shape
    est, residual, counts = multistart_estimate(
        estimator, noisy.reshape(-1, dim), extra, iterations
    )
    path = np.asarray(setup.paths(int(horizons[-1]))(jnp.asarray(est)))
    pred = path[:, horizons - 1].reshape(n_states, n_draws, -1)
    return pred, est, residual, counts


def candidate_starts(
    name: str,
    estimator: StateEstimator,
    library: AnalogLibrary,
    inputs: np.ndarray,
    rng: np.random.Generator,
) -> np.ndarray:
    """Return the extra starts of the multi-start candidate G1, G2 or G3.

    Parameters
    ----------
    name : str
        ``"G1"`` (16 perturbed starts), ``"G2"`` (the states of 8 library
        neighbors) or ``"G3"`` (the starts of G1 and G2 together).
    estimator : StateEstimator
        Holds the network and the context.
    library : AnalogLibrary
        Analog library of the study, with the library size of the cell.
    inputs : np.ndarray
        Noisy normalized delay vectors, ``(n, D)``.
    rng : np.random.Generator
        Source of the G1 draws.

    Returns
    -------
    np.ndarray
        Starts, ``(n, S, m)`` for ``S`` starts (whitened latent units).

    Raises
    ------
    ValueError
        If ``name`` is not a key of ``MULTISTART``.
    """
    if name not in MULTISTART:
        raise ValueError(f"unknown candidate {name!r}")
    parts = []
    if name in ("G1", "G3"):
        base = np.asarray(estimator.network.predict(jnp.asarray(inputs)))
        parts.append(
            perturbed_starts(base, network_scale(estimator), PERTURBED_COUNT, rng)
        )
    if name in ("G2", "G3"):
        lib_idx, _ = library.query(inputs, NEIGHBOUR_COUNT)
        parts.append(neighbour_starts(estimator.ctx, lib_idx))
    return np.concatenate(parts, axis=1)


def response_category(
    gain_cp: np.ndarray,
    gain_plp: np.ndarray,
    threshold: float = GAIN_THRESHOLD,
) -> np.ndarray:
    """Return the response category A, B, C or D of each origin.

    An intervention gets a response if its gain is at least ``threshold``.

    Parameters
    ----------
    gain_cp, gain_plp : np.ndarray
        Relative gains of the CP and PLP interventions (dimensionless).
    threshold : float, optional
        Response threshold (dimensionless).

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

    The status of an origin is the first that applies:

    * ``borderline``: a gain at ``WINDOW`` is in
      ``[threshold - band, threshold + band)``
    * ``unstable``: the category at a window of ``STABILITY_WINDOWS``
      differs from that at ``WINDOW``
    * ``stable``: else.

    Parameters
    ----------
    gains : dict
        Window to ``(gain_cp, gain_plp)``. The keys include ``WINDOW`` and
        ``STABILITY_WINDOWS``.
    threshold : float, optional
        Response threshold (dimensionless).
    band : float, optional
        Half-width of the borderline band (dimensionless).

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
        """Return True where ``gain`` is in the borderline band."""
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
    """Hold the arrays of each origin in the three conditions of one cell.

    The cell is one system and one seed. Each array has the shape
    ``(n, E, 36)`` on steps 1 to 36, unless stated: ``n`` states and ``E``
    draws. The ``oracle`` group is stored apart and is never a model input.

    Attributes
    ----------
    weight : np.ndarray
        Baseline CP weight (dimensionless).
    cp_err0, plp_err0, cp_err1, plp_err2 : np.ndarray
        Errors of condition 0 (both), 1 (CP) and 2 (PLP).
    verify_noise : np.ndarray
        Noise of the observation that the forecast is checked against.
    loss0, loss1, loss2 : dict
        Window (24, 30, 36) to the ``(n, E)`` window losses of condition 0,
        1 (CP) and 2 (PLP).
    distance0, distance1 : np.ndarray
        Distance to the nearest analog, ``(n, E)``.
    lm_residual0, lm_residual2 : np.ndarray
        Final LM cost, ``(n, E)``.
    profile, history : np.ndarray
        Deployable profile ``(n, E, 4)`` and noisy history ``(n, E, W)``,
        with ``W`` samples of history.
    clip_counts, wall_seconds : dict
        Condition name to clip and replacement counts, and to seconds.
    oracle : dict
        ``analog_seed_sq`` and ``est_seed_sq`` of each condition, ``(n, E)``.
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
