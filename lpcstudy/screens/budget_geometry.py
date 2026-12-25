"""Predict the start part and the model part of the error of each state.

``docs/screens.md`` gives the equations and defines each quantity.
"""

from __future__ import annotations

from collections.abc import Callable

import jax
import jax.numpy as jnp
import numpy as np

from lpc.alignment.kernels import factor_columns
from lpc.systems.orbits import make_flow_step
from lpc.systems.spec import SystemSpec
from lpcstudy.data.context import SystemContext


def make_budget(
    ctx: SystemContext, models: list[SystemSpec], last: int
) -> Callable[[jnp.ndarray], dict[str, jnp.ndarray]]:
    """Compile the first-order budget of ``M`` believed systems.

    ``ctx`` is the true system and ``last`` the largest horizon (steps).

    Returns
    -------
    Callable
        A function of the window-start states ``(n, m)``. It returns
        ``start``, the start size for unit noise ``(n, last + 1)``; ``model``,
        the signed model part ``(n, M, last + 1)``; and ``visible``, the root
        mean square that the fit leaves in the readings, over that of unit
        noise, ``(n, M)``. All are in units of ``sigma_x``.
    """
    follow = _make_follower(ctx, models, ctx.history + last)

    def single(state: jnp.ndarray) -> dict[str, jnp.ndarray]:
        """Return the budget of one window-start state."""
        return _split_error(ctx, *follow(state))

    return jax.jit(jax.vmap(single))


def _make_follower(
    ctx: SystemContext, models: list[SystemSpec], length: int
) -> Callable[[jnp.ndarray], tuple[jnp.ndarray, jnp.ndarray]]:
    """Return a function that follows one orbit for ``length`` steps.

    It returns the sensitivity of the observation to the whitened start state,
    ``(length + 1, m)``, and the first-order difference of the observation
    between each believed system and the true one, ``(length + 1, M)``.
    """
    spec, index = ctx.spec, ctx.spec.observed_index
    true_step = make_flow_step(spec, spec.params, ctx.interval)
    steps = [make_flow_step(m, m.params, ctx.interval) for m in models]
    jac = jax.jacfwd(true_step)
    unwhiten = jnp.asarray(ctx.unwhiten)

    def body(carry, _):
        """Move the orbit, its tangent and the model differences."""
        s, tangent, drift = carry
        ahead = true_step(s)
        force = jnp.stack([step(s) - ahead for step in steps])
        matrix = jac(s)
        tangent = matrix @ tangent
        drift = drift @ matrix.T + force
        return (ahead, tangent, drift), (tangent[index], drift[:, index])

    def follow(state: jnp.ndarray) -> tuple[jnp.ndarray, jnp.ndarray]:
        """Follow one orbit and add the values at step 0."""
        first = jnp.zeros((len(steps), spec.dim))
        _, (rows, drifts) = jax.lax.scan(
            body, (state, unwhiten, first), None, length=length
        )
        rows = jnp.concatenate([unwhiten[index][None], rows])
        drifts = jnp.concatenate([first[:, index][None], drifts])
        return rows / ctx.obs_scale, drifts / ctx.obs_scale

    return follow


def _split_error(
    ctx: SystemContext, rows: jnp.ndarray, drifts: jnp.ndarray
) -> dict[str, jnp.ndarray]:
    """Remove from the model differences what the fit of the start hides.

    ``rows`` and ``drifts`` are the results of ``follow`` in
    ``_make_follower``. The fit sees them at the reading times only.
    """
    span, size = ctx.history, ctx.embed_dim
    readings = span - ctx.delay * np.arange(size)
    design, seen = rows[readings], drifts[readings]
    solve = jax.vmap(lambda y: factor_columns(design, y)[1], 1, 1)
    hidden = solve(seen)
    root, _ = factor_columns(design, seen[:, 0])
    left = seen - design @ hidden
    freedom = size - ctx.spec.dim
    return {
        "start": jnp.linalg.norm(rows[span:] @ root, axis=1),
        "model": (drifts[span:] - rows[span:] @ hidden).T,
        "visible": jnp.sqrt(jnp.sum(left**2, axis=0) / freedom),
    }
