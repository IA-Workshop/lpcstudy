"""Integrate the equations from a start state and read the observation."""

from __future__ import annotations

from collections.abc import Callable

import jax
import jax.numpy as jnp

from lpc.conditions.instability import StepFn


def make_observation_paths(
    step_fn: StepFn,
    observed_index: int,
    obs_mean: float,
    obs_scale: float,
    n_steps: int,
) -> Callable[[jnp.ndarray], jnp.ndarray]:
    """Build a batched function that gives the normalized forecast observations.

    Parameters
    ----------
    step_fn : StepFn
        Flow map over one observation interval (the forecast model).
    observed_index : int
        Index of the observed coordinate.
    obs_mean, obs_scale : float
        Mean and scale that normalize the observation (observation units).
    n_steps : int
        Number of steps to propagate (``H = 1..n_steps``).

    Returns
    -------
    Callable[[jnp.ndarray], jnp.ndarray]
        A function from states ``(n, m)`` to observations ``(n, n_steps)``,
        for ``n`` states of dimension ``m``. Entry ``H-1`` is
        ``h(Phi^H(s))``, where ``h`` is the normalized observation and
        ``Phi^H`` is ``H`` steps of the flow map. A non-finite value (an
        orbit that leaves the attractor) becomes ``+inf``. The caller
        handles it.
    """

    def single(state: jnp.ndarray) -> jnp.ndarray:
        """Return the normalized observation path of one state."""

        def body(s, _):
            """Do one step, and return the normalized observation."""
            nxt = step_fn(s)
            return nxt, (nxt[observed_index] - obs_mean) / obs_scale

        _, path = jax.lax.scan(body, state, None, length=n_steps)
        return jnp.where(jnp.isfinite(path), path, jnp.inf)

    return jax.jit(jax.vmap(single))
