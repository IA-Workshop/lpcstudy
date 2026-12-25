"""Integrate many states at once in the chosen arithmetic."""

from __future__ import annotations

import math
from collections.abc import Callable
from dataclasses import dataclass
from typing import NamedTuple

import jax
import jax.numpy as jnp
import numpy as np

from lpc.systems.spec import SystemSpec

PRECISIONS: tuple[str, ...] = ("double", "single", "paired")
"""The arithmetic modes of a screen (see the module docstring)."""


@dataclass(frozen=True)
class ScreenSettings:
    """Hold the size of a screen.

    Attributes
    ----------
    noise : float
        Noise level ``rho`` (fraction of ``sigma_x``).
    library : int
        Number of analogs in the library.
    draws : int
        Noise draws for each state.
    starts : int
        Number of nearest analogs whose states start the fit.
    horizons : tuple[int, ...]
        Forecast horizons (steps), in increasing order.
    precision : str
        One of ``PRECISIONS``.
    window : int
        Steps of the fit of the growth rate (30 steps = 1 Lyapunov time). If
        the last horizon is shorter, the fit uses the last horizon.
    fit_steps : int
        Number of Levenberg-Marquardt iterations of the state fit.
    """

    noise: float = 0.01
    library: int = 10_000
    draws: int = 16
    starts: int = 3
    horizons: tuple[int, ...] = (8, 15, 30, 60)
    precision: str = "paired"
    window: int = 30
    fit_steps: int = 20

    def __post_init__(self) -> None:
        """Refuse an unknown precision and an invalid size."""
        real_type(self.precision)
        if self.noise <= 0 or min(self.library, self.draws, self.starts) < 1:
            raise ValueError(
                "noise, library, draws and starts must be positive"
            )
        if not self.horizons or list(self.horizons) != sorted(
            set(self.horizons)
        ):
            raise ValueError("horizons must increase and not repeat")
        if self.horizons[0] < 1:
            raise ValueError("a horizon must be at least one step")


def real_type(precision: str) -> jnp.dtype:
    """Return the working type of one precision mode.

    Raises
    ------
    ValueError
        If ``precision`` is not in ``PRECISIONS``.
    """
    if precision not in PRECISIONS:
        raise ValueError(f"precision {precision!r} is not one of {PRECISIONS}")
    return jnp.float64 if precision == "double" else jnp.float32


def two_sum(a: jnp.ndarray, b: jnp.ndarray) -> tuple[jnp.ndarray, jnp.ndarray]:
    """Return the rounded sum of ``a`` and ``b``, and its exact error.

    The identity ``total + error == a + b`` is exact if the compiler keeps
    the order of the operations. ``check_device`` tests that on the device.
    """
    total = a + b
    part = total - a
    return total, (a - (total - part)) + (b - part)


class Stepper(NamedTuple):
    """Hold the arithmetic of one orbit step.

    Attributes
    ----------
    lift : Callable
        Makes the stored state from a state ``(m,)``.
    step : Callable
        Moves a stored state forward by one observation interval.
    read : Callable
        Returns the leading part of a stored state, shape ``(m,)``.
    plain : Callable
        The same flow map on a bare state, for derivatives.
    """

    lift: Callable
    step: Callable
    read: Callable
    plain: Callable


def make_stepper(spec: SystemSpec, interval: float, precision: str) -> Stepper:
    """Build the flow map over one observation interval in one arithmetic.

    The scheme is the fixed-step RK4 of ``orbits.make_flow_step``, with the
    same substeps. In ``double`` the values are those of that function.
    """
    real = real_type(precision)
    substeps = max(1, math.ceil(interval / spec.max_dt))
    increment = _make_increment(spec, interval / substeps)

    def repeat(substep: Callable) -> Callable:
        """Return ``substeps`` applications of ``substep``."""
        return lambda s: jax.lax.fori_loop(
            0, substeps, lambda _, c: substep(c), s
        )

    plain = repeat(lambda s: s + increment(s))
    if precision != "paired":
        return Stepper(lambda s: s.astype(real), plain, lambda s: s, plain)

    def lift(state: jnp.ndarray) -> tuple[jnp.ndarray, jnp.ndarray]:
        """Split a state into a pair. A float32 state has a zero low part."""
        high = state.astype(real)
        return high, (state - high.astype(state.dtype)).astype(real)

    step = repeat(lambda pair: _add_to_pair(pair, increment(pair[0])))
    return Stepper(lift, step, lambda pair: pair[0], plain)


def _make_increment(
    spec: SystemSpec, dt: float
) -> Callable[[jnp.ndarray], jnp.ndarray]:
    """Build the function that gives the RK4 increment of one substep."""

    def increment(state: jnp.ndarray) -> jnp.ndarray:
        """Return the change of the state in the time ``dt``."""
        k1 = spec.field_fn(state, spec.params)
        k2 = spec.field_fn(state + 0.5 * dt * k1, spec.params)
        k3 = spec.field_fn(state + 0.5 * dt * k2, spec.params)
        k4 = spec.field_fn(state + dt * k3, spec.params)
        return dt / 6.0 * (k1 + 2.0 * k2 + 2.0 * k3 + k4)

    return increment


def _add_to_pair(
    pair: tuple[jnp.ndarray, jnp.ndarray], change: jnp.ndarray
) -> tuple[jnp.ndarray, jnp.ndarray]:
    """Add a change to a pair and make the pair normal again."""
    high, low = pair
    total, error = two_sum(high, change)
    error = error + low
    new_high = total + error
    return new_high, error - (new_high - total)


def to_host(values: dict[str, jnp.ndarray]) -> dict[str, np.ndarray]:
    """Copy device arrays to float64 arrays on the host."""
    return {k: np.asarray(v, np.float64) for k, v in values.items()}
