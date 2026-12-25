"""Check the derivatives, the integrator and the survival estimate."""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import replace

import jax
import jax.numpy as jnp
import numpy as np

from lpc.conditions.instability import make_amplification
from lpc.conditions.observability import delay_map_forward
from lpc.horizon.survival import kaplan_meier
from lpc.systems.orbits import make_flow_step, simulate_trajectory
from lpcstudy.data.context import SystemContext


def check_jacobians(
    ctx: SystemContext, n_states: int = 10, horizon: int = 30
) -> dict[str, float]:
    """Compare the automatic Jacobians with central finite differences (V1).

    A finite difference is slow, but independent of the automatic
    differentiation. Thus agreement is good evidence that the Jacobians are
    correct.

    Parameters
    ----------
    n_states : int, optional
        Number of test states to check, from the first one.
    horizon : int, optional
        Horizon of the error gain ``g_H`` (steps).

    Returns
    -------
    dict[str, float]
        Largest relative errors of the delay-map Jacobian and of ``g_H``
        (dimensionless).
    """
    times = ctx.split_indices["test"][:n_states]
    return {
        "delay_jacobian_rel_err": _delay_map_error(ctx, times),
        "gain_rel_err": _gain_error(ctx, times, horizon),
    }


def _delay_map_error(ctx: SystemContext, times: np.ndarray) -> float:
    """Return the largest relative error of the delay-map Jacobian.

    It is the largest absolute entry error over the largest absolute entry.
    """
    forward = delay_map_forward(
        make_flow_step(ctx.spec, ctx.spec.params, ctx.interval),
        ctx.spec.observed_index,
        ctx.obs_mean,
        ctx.obs_scale,
        ctx.delay,
        ctx.embed_dim,
    )
    delay_map = lambda s: np.asarray(forward(jnp.asarray(s)))
    scale = np.sqrt(np.diag(ctx.unwhiten @ ctx.unwhiten.T))
    axes = np.eye(len(scale))
    worst = 0.0
    for state in ctx.eval_states[times - ctx.history]:
        auto = np.asarray(jax.jacfwd(forward)(jnp.asarray(state)))
        differences = np.column_stack(
            [
                _central_difference(delay_map, state, axis, 1e-6 * s)
                for axis, s in zip(axes, scale)
            ]
        )
        error = np.max(np.abs(auto - differences)) / np.max(np.abs(auto))
        worst = max(worst, float(error))
    return worst


def _gain_error(ctx: SystemContext, times: np.ndarray, horizon: int) -> float:
    """Return the largest relative error of the error gain ``g_H``.

    ``g_H`` is the length of the gradient of the observable after ``horizon``
    steps, in whitened coordinates.
    """
    step = make_flow_step(ctx.spec, ctx.spec.params, ctx.interval)
    amplification = make_amplification(
        step, ctx.spec.observed_index, ctx.obs_scale, ctx.unwhiten, horizon
    )
    states = ctx.eval_states[times]
    gains = np.asarray(amplification(jnp.asarray(states)))[:, -1]

    def observable(s: np.ndarray) -> float:
        """Return the observable after ``horizon`` steps (units of sigma_x)."""
        path = simulate_trajectory(step, jnp.asarray(s), horizon + 1)
        return float(path[-1, ctx.spec.observed_index]) / ctx.obs_scale

    worst = 0.0
    for state, gain in zip(states, gains):
        gradient = [
            _central_difference(observable, state, direction, 1e-6)
            for direction in ctx.unwhiten.T
        ]
        worst = max(worst, abs(np.linalg.norm(gradient) - gain) / gain)
    return worst


def _central_difference(
    function: Callable, x: np.ndarray, direction: np.ndarray, size: float
) -> np.ndarray | float:
    """Return ``(f(x + h d) - f(x - h d)) / (2 h)`` for the step size ``h``."""
    move = size * direction
    return (function(x + move) - function(x - move)) / (2 * size)


def check_kaplan_meier(
    seed: int = 0, n_samples: int = 20_000, horizon_max: int = 60
) -> dict[str, float]:
    """Compare Kaplan-Meier with the exact survival of geometric times (V5).

    The event times have a constant *hazard* of 0.05: the chance of failure in
    each step. Thus the exact survival curve is ``(1 - hazard)^t``. Uniform
    random times and the horizon censor them.

    Parameters
    ----------
    seed : int, optional
        Seed of the draws. It is the fixed literal 0 on purpose: the comparison
        must not move with the study seed, so it is outside ``make_rng``.
    n_samples, horizon_max : int, optional
        Sample size, and censoring horizon (steps).

    Returns
    -------
    dict[str, float]
        Largest absolute deviation from the true survival (dimensionless).
    """
    rng = np.random.default_rng(seed)
    hazard = 0.05
    event_times = rng.geometric(hazard, n_samples)
    censor_times = rng.integers(1, horizon_max + 1, n_samples)
    durations = np.minimum(np.minimum(event_times, censor_times), horizon_max)
    events = (event_times <= censor_times) & (event_times <= horizon_max)
    curve = kaplan_meier(durations, events, horizon_max)
    truth = (1 - hazard) ** curve.times
    return {"km_max_abs_dev": float(np.max(np.abs(curve.survival - truth)))}


def check_integrator(
    ctx: SystemContext, n_states: int = 20, horizon: int = 30
) -> dict[str, float]:
    """Check the RK4 flow map with a halved step over one Lyapunov time (V6).

    For a fourth-order method, the results with the normal largest step and
    with half of it agree closely if the step is small enough.

    Parameters
    ----------
    n_states : int, optional
        Number of test states to check.
    horizon : int, optional
        Number of steps to integrate. One Lyapunov time is 30 steps.

    Returns
    -------
    dict[str, float]
        Largest difference of the observable (units of ``sigma_x``).
    """
    half_step = replace(ctx.spec, max_dt=ctx.spec.max_dt / 2)
    coarse, fine = (
        make_flow_step(spec, ctx.spec.params, ctx.interval)
        for spec in (ctx.spec, half_step)
    )
    worst = 0.0
    for t in ctx.split_indices["test"][:n_states]:
        a, b = (
            simulate_trajectory(
                step, jnp.asarray(ctx.eval_states[t]), horizon + 1
            )[:, ctx.spec.observed_index]
            for step in (coarse, fine)
        )
        worst = max(worst, float(np.max(np.abs(a - b))))
    return {"integrator_max_dev_sigma": worst / ctx.obs_scale}
