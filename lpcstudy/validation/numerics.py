"""Check the derivatives, the integrator and the survival estimate."""

from __future__ import annotations

import jax
import jax.numpy as jnp
import numpy as np

from lpc.conditions.instability import make_amplification
from lpc.conditions.observability import delay_map_forward
from lpc.horizon.survival import kaplan_meier
from lpc.signal.context import SystemContext
from lpc.systems.orbits import make_flow_step, simulate_trajectory


def check_jacobians(
    ctx: SystemContext, n_states: int = 10, horizon: int = 30
) -> dict[str, float]:
    """Compare the automatic Jacobians with central finite differences (V1).

    A central finite difference estimates a derivative as
    ``(f(s + h) - f(s - h)) / (2h)``. It is slow, but independent of the
    automatic differentiation, so agreement is good evidence that the
    Jacobians are correct. The check uses the first ``n_states`` test
    states.

    Parameters
    ----------
    ctx : SystemContext
        System context.
    n_states : int, optional
        Number of states to check.
    horizon : int, optional
        Horizon of ``Gamma_H`` and of the gain ``g_H`` (steps).

    Returns
    -------
    dict[str, float]
        Largest relative errors of the delay-map Jacobian ``A`` (largest
        absolute entry error over the largest absolute entry) and of
        ``g_H`` (dimensionless).
    """
    step = make_flow_step(ctx.spec, ctx.spec.params, ctx.interval)
    fwd = delay_map_forward(
        step,
        ctx.spec.observed_index,
        ctx.obs_mean,
        ctx.obs_scale,
        ctx.delay,
        ctx.embed_dim,
    )
    times = ctx.split_indices["test"][:n_states]
    olds = ctx.eval_states[times - ctx.history]
    scale = np.sqrt(np.diag(ctx.unwhiten @ ctx.unwhiten.T))
    worst_a = 0.0
    for s_old in olds:
        auto = np.asarray(jax.jacfwd(fwd)(jnp.asarray(s_old)))
        fd = np.zeros_like(auto)
        for j in range(len(s_old)):
            h = 1e-6 * scale[j]
            e = np.zeros_like(s_old)
            e[j] = h
            fd[:, j] = (
                np.asarray(fwd(jnp.asarray(s_old + e)))
                - np.asarray(fwd(jnp.asarray(s_old - e)))
            ) / (2 * h)
        worst_a = max(
            worst_a, float(np.max(np.abs(auto - fd)) / np.max(np.abs(auto)))
        )

    amp = make_amplification(
        step, ctx.spec.observed_index, ctx.obs_scale, ctx.unwhiten, horizon
    )
    states = ctx.eval_states[times]
    gains = np.asarray(amp(jnp.asarray(states)))[:, -1]

    def obs_after(s: np.ndarray) -> float:
        """Return the observable after ``horizon`` steps (units of sigma_x)."""
        traj = simulate_trajectory(step, jnp.asarray(s), horizon + 1)
        return float(traj[-1, ctx.spec.observed_index]) / ctx.obs_scale

    worst_g = 0.0
    for state, gain in zip(states, gains):
        row = np.zeros(len(state))
        for j in range(len(state)):
            direction = ctx.unwhiten[:, j]
            h = 1e-6
            row[j] = (
                obs_after(state + h * direction)
                - obs_after(state - h * direction)
            ) / (2 * h)
        worst_g = max(worst_g, abs(np.linalg.norm(row) - gain) / gain)
    return {"delay_jacobian_rel_err": worst_a, "gain_rel_err": worst_g}


def check_kaplan_meier(
    seed: int = 0, n_samples: int = 20_000, horizon_max: int = 60
) -> dict[str, float]:
    """Compare Kaplan-Meier with the exact survival of geometric times (V5).

    The event times are geometric, with a constant *hazard* of 0.05: the
    chance of failure in each step. Uniform random times in
    ``1..horizon_max`` censor them, and so does the horizon
    ``horizon_max``. The exact survival curve is ``(1 - hazard)^t``, so the
    check compares the estimator with a known answer.

    Parameters
    ----------
    seed : int, optional
        Seed of the draws.
    n_samples : int, optional
        Sample size.
    horizon_max : int, optional
        Administrative censoring horizon (steps).

    Returns
    -------
    dict[str, float]
        Largest absolute deviation from the true survival function
        (dimensionless).

    Notes
    -----
    The default seed is the fixed literal 0 on purpose. V5 is a
    verification fixture, and its comparison with the exact survival must
    not move with the study seed. Thus it stays outside the ``make_rng``
    convention.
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

    The check runs the flow map with the normal largest step and with half
    of it. For a fourth-order method, the two results agree closely if the
    step is small enough. The default horizon of 30 steps is one Lyapunov
    time.

    Parameters
    ----------
    ctx : SystemContext
        System context.
    n_states : int, optional
        Number of test states to check.
    horizon : int, optional
        Number of steps to integrate.

    Returns
    -------
    dict[str, float]
        Largest difference of the observable (units of ``sigma_x``).
    """
    # Import here: only this check uses ``replace``.
    from dataclasses import replace

    coarse = make_flow_step(ctx.spec, ctx.spec.params, ctx.interval)
    fine = make_flow_step(
        replace(ctx.spec, max_dt=ctx.spec.max_dt / 2),
        ctx.spec.params,
        ctx.interval,
    )
    worst = 0.0
    for t in ctx.split_indices["test"][:n_states]:
        a = simulate_trajectory(
            coarse, jnp.asarray(ctx.eval_states[t]), horizon + 1
        )
        b = simulate_trajectory(
            fine, jnp.asarray(ctx.eval_states[t]), horizon + 1
        )
        worst = max(
            worst,
            float(
                np.max(
                    np.abs(
                        a[:, ctx.spec.observed_index]
                        - b[:, ctx.spec.observed_index]
                    )
                )
            ),
        )
    return {"integrator_max_dev_sigma": worst / ctx.obs_scale}
