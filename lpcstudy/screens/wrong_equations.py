"""Make believed equations that are wrong by a known amount.

The error-budget screen uses three cases: exact equations, wrong parameters,
and a false term in the first equation.
"""

from __future__ import annotations

from dataclasses import replace

import jax
import jax.numpy as jnp
import numpy as np

from lpc.signal.context import SystemContext
from lpc.systems.catalog import SystemSpec

WRONG_SHARE: float = 0.05
"""Relative size of each parameter error, and of the false term, in the test."""


def shift_parameters(spec: SystemSpec, changes: dict[str, float]) -> SystemSpec:
    """Return the system with relative changes of some parameters."""
    params = {
        k: v * (1.0 + changes.get(k, 0.0)) for k, v in spec.params.items()
    }
    return replace(spec, params=params)


def add_term(ctx: SystemContext, share: float = WRONG_SHARE) -> SystemSpec:
    """Return the system with the false term ``c sin(3 u)``.

    ``c`` is ``share sqrt(2)`` times the root mean square of the first equation
    over every 50th library state. The long-window method uses the same term.
    """
    spec = ctx.spec
    mean, scale = ctx.obs_mean, ctx.obs_scale

    def shape(state: jnp.ndarray) -> jnp.ndarray:
        """Return ``sin(3 u)`` of one state."""
        return jnp.sin(3.0 * (state[spec.observed_index] - mean) / scale)

    states = jnp.asarray(ctx.library_states[::50])
    slope = jax.vmap(lambda s: spec.field_fn(s, spec.params)[0])(states)
    amplitude = float(share * jnp.sqrt(2.0 * jnp.mean(slope**2)))

    def field(state: jnp.ndarray, params: dict[str, float]) -> jnp.ndarray:
        """Evaluate the vector field with the false term."""
        return spec.field_fn(state, params).at[0].add(amplitude * shape(state))

    return replace(spec, field_fn=field)


def believed_systems(
    ctx: SystemContext, signs: np.ndarray, share: float = WRONG_SHARE
) -> dict[str, SystemSpec]:
    """Return the believed equations of the three cases.

    ``signs`` has -1 or +1 for each parameter, in the order of the system.
    """
    names = list(ctx.spec.params)
    changes = {k: share * float(s) for k, s in zip(names, signs)}
    return {
        "exact": ctx.spec,
        "parameters": shift_parameters(ctx.spec, changes),
        "term": add_term(ctx, share),
    }
