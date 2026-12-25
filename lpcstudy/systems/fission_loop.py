"""Define an exploratory system: a coolant loop that fission heats.

A reactor core heats the bottom of a vertical ring of fluid. Warm fluid rises,
so it turns the ring without a pump. The flow reverses at irregular times.
``docs/fission_loop.md`` derives the equations and lists the assumptions.

* ``fission_loop_field``: write the equations.
* ``fission_power``: compute the power from the temperatures.
* ``FISSION_LOOP``: hold the parameters, the start and the step.

The system is not in ``lpcstudy.systems.catalog``, so no study run can select
it.
"""

from __future__ import annotations

import jax.numpy as jnp

from lpc.systems.spec import SystemSpec


def fission_power(state: jnp.ndarray, params: dict[str, float]) -> jnp.ndarray:
    """Compute the fission power in the prompt-jump approximation.

    The prompt neutrons follow the precursors at once. The core temperature
    ``h + c / 2`` is the mean of the fluid temperature with the shape of the
    heat source as weight. Steady flow has the core temperature ``r + 1 / 2``.

    Parameters
    ----------
    state : jnp.ndarray
        State ``(x, y, c, h, d)``, dimensionless.
    params : dict[str, float]
        Keys ``heating`` (``r``) and ``feedback`` (dollars per unit of
        temperature). A positive ``feedback`` lowers the power of a hot core.

    Returns
    -------
    jnp.ndarray
        Power as a fraction of the steady power (dimensionless).
    """
    core_excess = state[3] + 0.5 * state[2] - (params["heating"] + 0.5)
    return state[4] / (1.0 + params["feedback"] * core_excess)


def fission_loop_field(
    state: jnp.ndarray, params: dict[str, float]
) -> jnp.ndarray:
    """Evaluate the vector field of the fission-heated loop.

    With power ``P``, the equations are ``x' = sigma (y - x)``,
    ``y' = x c - y``, ``c' = r P - c - x y``, ``h' = r P - h`` and
    ``d' = decay (P - d)``. Time is in units of the heat-loss time.

    Parameters
    ----------
    state : jnp.ndarray
        Flow speed ``x``, sideways temperature ``y``, vertical temperature
        ``c``, mean temperature ``h`` and precursors ``d`` (dimensionless).
    params : dict[str, float]
        Keys ``sigma``, ``heating`` (``r``), ``decay`` and ``feedback``.

    Returns
    -------
    jnp.ndarray
        Time derivative of the state.
    """
    x, y, c, h, d = state[0], state[1], state[2], state[3], state[4]
    power = fission_power(state, params)
    heat = params["heating"] * power
    return jnp.stack(
        [
            params["sigma"] * (y - x),
            x * c - y,
            heat - c - x * y,
            heat - h,
            params["decay"] * (power - d),
        ]
    )


# decay = 4.8 is a precursor decay constant of 0.08 per second times a
# heat-loss time of 60 s. The feedback from a cold to a steady core is
# 0.02 * 28.5 = 0.57 dollars.
FISSION_LOOP = SystemSpec(
    name="fission_loop",
    field_fn=fission_loop_field,
    params={"sigma": 10.0, "heating": 28.0, "decay": 4.8, "feedback": 0.02},
    dim=5,
    observed_index=0,
    initial_state=(5.0, 6.0, 1.0, 28.0, 1.0),
    max_dt=0.005,
    orbit_bound=25.0,
    lyapunov_steps=1_000_000,
    estimator_starts=("network", "pair"),
)
