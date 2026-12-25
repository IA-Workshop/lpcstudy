"""Integrate stiff equations in time with an implicit method.

A system is *stiff* if one part of it relaxes much faster than the motion
of interest. The RK4 method of ``orbits`` then needs very small steps to stay
stable. The method here stays stable with larger steps.
"""

from __future__ import annotations

import math
from collections.abc import Callable

import jax
import jax.numpy as jnp

from lpc.systems.catalog import SystemSpec


def make_stiff_step(
    spec: SystemSpec, params: dict[str, float], interval: float
) -> Callable[[jnp.ndarray], jnp.ndarray]:
    """Build the flow map over one observation interval.

    The method is RODAS3 (Sandu et al. 1997, Atmos. Environ. 31, 3459): a
    Rosenbrock method of order 3 with 4 stages. It is L-stable, so it damps
    a fast decay for any step length. Each step solves linear systems with
    the Jacobian of the field and needs no iteration. The elimination does
    not exchange rows, so a step that is far too long can give a wrong or
    infinite result: check the step with a shorter one.

    Parameters
    ----------
    spec : SystemSpec
        The system. No step is longer than ``spec.max_dt``.
    params : dict[str, float]
        Parameters of the field.
    interval : float
        Observation interval (natural time units).
    """
    count = max(1, math.ceil(interval / spec.max_dt * (1 - 1e-12)))
    dt = interval / count

    def field(state: jnp.ndarray) -> jnp.ndarray:
        """Return the time derivative of the state."""
        return spec.field_fn(state, params)

    def rodas3(state: jnp.ndarray, _: None) -> tuple[jnp.ndarray, None]:
        """Take one step of length ``dt``."""
        shifted = 2.0 / dt * jnp.eye(spec.dim) - jax.jacfwd(field)(state)
        factors = _factor(shifted)
        rate = field(state)
        k1 = _solve(factors, rate)
        k2 = _solve(factors, rate + 4.0 * k1 / dt)
        k3 = _solve(factors, field(state + 2.0 * k1) + (k1 - k2) / dt)
        k4 = _solve(
            factors,
            field(state + 2.0 * k1 + k3) + (k1 - k2 - 8.0 / 3.0 * k3) / dt,
        )
        return state + 2.0 * k1 + k3 + k4, None

    def stiff_step(state: jnp.ndarray) -> jnp.ndarray:
        """Take all steps of one observation interval."""
        return jax.lax.scan(rodas3, state, None, length=count)[0]

    return stiff_step


def _factor(matrix: jnp.ndarray) -> list[list[jnp.ndarray]]:
    """Return the LU factors of a small matrix, without row exchanges.

    The loops run while JAX traces the function. A batch of matrices then
    becomes plain array arithmetic, which is much faster than LAPACK calls.
    """
    size = len(matrix)
    rows = [[matrix[i, j] for j in range(size)] for i in range(size)]
    for k in range(size):
        for i in range(k + 1, size):
            rows[i][k] = rows[i][k] / rows[k][k]
            for j in range(k + 1, size):
                rows[i][j] = rows[i][j] - rows[i][k] * rows[k][j]
    return rows


def _solve(rows: list[list[jnp.ndarray]], right: jnp.ndarray) -> jnp.ndarray:
    """Solve a linear system with the factors of ``_factor``."""
    x = list(right)
    for i in range(len(x)):
        for j in range(i):
            x[i] = x[i] - rows[i][j] * x[j]
    for i in reversed(range(len(x))):
        for j in range(i + 1, len(x)):
            x[i] = x[i] - rows[i][j] * x[j]
        x[i] = x[i] / rows[i][i]
    return jnp.stack(x)
