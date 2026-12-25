"""Describe a dynamical system: its equations and how to simulate it."""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass

import jax.numpy as jnp

from lpc.systems.starts import SINGLE_START, check_starts

VectorField = Callable[[jnp.ndarray, dict[str, float]], jnp.ndarray]
"""A vector field ``f(state, params)`` that returns ``ds/dt``."""


@dataclass(frozen=True)
class SystemSpec:
    """Describe one dynamical system: its equations and how to simulate it.

    The caller of the package writes one for each model. ``orbits`` and
    ``lyapunov`` use all fields. The conditions and the forecasts need only
    the equations, ``dim`` and ``observed_index``.
    """

    name: str
    """Identifier, for the labels of random streams and for messages."""

    field_fn: VectorField
    """Vector field ``f(state, params)``."""

    params: dict[str, float]
    """Nominal parameters of the equations."""

    dim: int
    """State dimension ``m``."""

    observed_index: int
    """Index of the observed coordinate: ``h(s) = s[observed_index]``."""

    initial_state: tuple[float, ...]
    """Initial condition before the *burn-in*.

    The burn-in is the start of the orbit that is discarded, so that the
    state settles onto the attractor."""

    max_dt: float
    """Largest permitted RK4 step (natural time units)."""

    orbit_bound: float | None = None
    """Bound ``B`` on ``|s[0]|`` for every simulated orbit.

    The guards refuse an orbit with a non-finite coordinate or with
    ``|s[0]| > B``. Every guard refuses None with ``ValueError``, so a spec
    without a bound is never unguarded. The bound is on the first coordinate
    only. Choose it a little above the largest ``|s[0]|`` of the attractor."""

    lyapunov_steps: int = 100_000
    """Averaging steps of the estimate of the largest Lyapunov exponent.

    A system whose growth rate varies slowly needs more steps than the
    default for a standard error of about 1 %."""

    estimator_starts: tuple[str, ...] = SINGLE_START
    """Starts of the state fit, from ``starts.ESTIMATOR_STARTS``.

    The fit runs from each start and keeps the lowest final cost. A tie goes
    to the earlier start. Give more starts if the cost has several minima."""

    def __post_init__(self) -> None:
        """Refuse an invalid ``estimator_starts``.

        Raises
        ------
        ValueError
            If ``check_starts`` refuses ``estimator_starts``.
        """
        check_starts(self.estimator_starts)
