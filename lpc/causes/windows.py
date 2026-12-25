"""Fit a state to a window of readings, and predict the forecast error."""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass
from functools import partial
from typing import NamedTuple

import jax
import jax.numpy as jnp
import numpy as np

from lpc.alignment.kernels import factor_columns
from lpc.signal.model import SignalModel

StepFn = Callable[[jnp.ndarray], jnp.ndarray]


@dataclass(frozen=True)
class Readings:
    """Say which readings a window holds.

    The order of the readings is sensor by sensor, and newest first.
    """

    span: int
    """Length of the window (steps)."""

    offsets: tuple[int, ...]
    """Steps of the readings after the window start, newest first."""

    sensors: tuple[int, ...]
    """Index of each measured state variable."""

    means: tuple[float, ...]
    """Mean of each sensor (its own units)."""

    scales: tuple[float, ...]
    """Standard deviation of each sensor (its own units)."""


def window_readings(
    model: SignalModel,
    windows: int = 1,
    second: tuple[int, float, float] | None = None,
) -> Readings:
    """Return the readings of some delay windows in a row.

    Parameters
    ----------
    model : SignalModel
        The signal and its equations.
    windows : int, optional
        Number of delay windows. ``windows`` windows of ``D`` readings share
        their end readings, so they hold ``windows * (D - 1) + 1`` readings.
    second : tuple[int, float, float], optional
        A second sensor: its state variable, mean and standard deviation.
    """
    span = windows * model.history
    count = windows * (model.embed_dim - 1) + 1
    sensors = [(model.spec.observed_index, model.obs_mean, model.obs_scale)]
    if second is not None:
        sensors.append(second)
    index, means, scales = zip(*sensors)
    return Readings(
        span=span,
        offsets=tuple(span - model.delay * k for k in range(count)),
        sensors=tuple(int(i) for i in index),
        means=tuple(float(v) for v in means),
        scales=tuple(float(v) for v in scales),
    )


class WindowKernels(NamedTuple):
    """Hold the compiled batch functions of one window.

    All states are whitened. ``n`` counts the moments, ``R`` the readings and
    ``m`` the state variables.
    """

    fit: Callable
    """Readings ``(n, R)`` and first guesses ``(n, m)`` to the fitted
    window-start states ``(n, m)`` and their costs ``(n,)``."""

    readings: Callable
    """Window-start states ``(n, m)`` to noise-free readings ``(n, R)``."""

    advance: Callable
    """Window-start states ``(n, m)`` to the states at the window end."""

    error: Callable
    """Window-start states ``(n, m)`` to the error ``(n, m, m)`` of the state
    at the window end for unit reading noise. Its columns are independent."""


def make_window_kernels(
    model: SignalModel, step: StepFn, plan: Readings, fit_steps: int = 10
) -> WindowKernels:
    """Compile the functions of one window.

    ``step`` is the flow map over one observation interval, for a state in
    physical units. ``fit_steps`` is the number of Levenberg-Marquardt
    iterations of a fit.
    """
    read = partial(_read_window, model, step, plan)
    end = partial(move_state, model, step, plan.span)
    return WindowKernels(
        fit=jax.jit(jax.vmap(partial(_fit_window, read, fit_steps))),
        readings=jax.jit(jax.vmap(read)),
        advance=jax.jit(jax.vmap(end)),
        error=jax.jit(jax.vmap(partial(_end_error, read, end))),
    )


def make_lead(
    model: SignalModel, step: StepFn, horizon: int
) -> tuple[Callable, Callable]:
    """Compile the forecast at one horizon and its sensitivity.

    Returns
    -------
    tuple[Callable, Callable]
        Two functions of whitened states ``(n, m)``: the normalized
        observation after ``horizon`` steps, ``(n,)``, and its gradient,
        ``(n, m)``. The norm of the gradient is the gain.
    """
    index = model.spec.observed_index

    def lead(state: jnp.ndarray) -> jnp.ndarray:
        """Return the forecast of one state."""
        ahead = _integrate(step, _physical(model, state), horizon)
        return (ahead[index] - model.obs_mean) / model.obs_scale

    return jax.jit(jax.vmap(lead)), jax.jit(jax.vmap(jax.grad(lead)))


def physics_error(
    gradient: np.ndarray, error: np.ndarray, directed: bool = True
) -> np.ndarray:
    """Return the first-order forecast error for unit reading noise, ``(n,)``.

    Parameters
    ----------
    gradient : np.ndarray
        Sensitivity of the forecast to the present state, ``(n, m)``.
    error : np.ndarray
        Error of the present state for unit noise, ``(n, m, m)``.
    directed : bool, optional
        False gives the control: an error of the same size with a random
        direction.
    """
    if directed:
        parts = np.einsum("ni,nij->nj", gradient, error)
        return np.sqrt(np.sum(parts**2, axis=1))
    size = np.sqrt(np.sum(error**2, axis=(1, 2)) / error.shape[1])
    return size * np.linalg.norm(gradient, axis=1)


def move_state(
    model: SignalModel, step: StepFn, steps: int, state: jnp.ndarray
) -> jnp.ndarray:
    """Return one whitened state after some steps."""
    ahead = _integrate(step, _physical(model, state), steps)
    return jnp.asarray(model.whiten) @ (ahead - jnp.asarray(model.state_mean))


def _physical(model: SignalModel, state: jnp.ndarray) -> jnp.ndarray:
    """Return a whitened state in physical units."""
    return jnp.asarray(model.state_mean) + jnp.asarray(model.unwhiten) @ state


def _integrate(step: StepFn, state: jnp.ndarray, steps: int) -> jnp.ndarray:
    """Return the state after ``steps`` steps."""
    return jax.lax.scan(lambda s, _: (step(s), None), state, None, steps)[0]


def _read_window(
    model: SignalModel, step: StepFn, plan: Readings, state: jnp.ndarray
) -> jnp.ndarray:
    """Return the noise-free readings of one window-start state."""
    first = _physical(model, state)

    def body(now: jnp.ndarray, _) -> tuple[jnp.ndarray, jnp.ndarray]:
        """Take one step and store the state."""
        after = step(now)
        return after, after

    _, path = jax.lax.scan(body, first, None, plan.span)
    path = jnp.concatenate([first[None], path])
    seen = path[jnp.asarray(plan.offsets)][:, jnp.asarray(plan.sensors)]
    normal = (seen - jnp.asarray(plan.means)) / jnp.asarray(plan.scales)
    return normal.T.ravel()


def _fit_window(
    read: Callable, fit_steps: int, target: jnp.ndarray, guess: jnp.ndarray
) -> tuple[jnp.ndarray, jnp.ndarray]:
    """Fit one state by damped least squares (Levenberg-Marquardt).

    The fit tries ``fit_steps`` steps. A step that does not lower the cost is
    refused, so a step with a value that is not finite never changes the state.
    """
    size = guess.shape[0]

    def price(state: jnp.ndarray) -> jnp.ndarray:
        """Return the squared residual, or infinity if it is not finite."""
        value = jnp.sum((target - read(state)) ** 2)
        return jnp.where(jnp.isfinite(value), value, jnp.inf)

    def body(carry: tuple, _) -> tuple[tuple, None]:
        """Try one step."""
        state, cost, damping = carry
        slope = jax.jacfwd(read)(state)
        weight = jnp.sqrt(damping * jnp.sum(slope**2) / size)
        _, change = factor_columns(
            jnp.concatenate([slope, weight * jnp.eye(size)]),
            jnp.concatenate([target - read(state), jnp.zeros(size)]),
        )
        new_cost = price(state + change)
        better = new_cost < cost
        return (
            jnp.where(better, state + change, state),
            jnp.where(better, new_cost, cost),
            jnp.where(better, damping / 3.0, damping * 4.0),
        ), None

    first = (guess, price(guess), jnp.asarray(1e-3))
    (state, cost, _), _ = jax.lax.scan(body, first, None, fit_steps)
    return state, cost


def _end_error(
    read: Callable, end: Callable, state: jnp.ndarray
) -> jnp.ndarray:
    """Return the error at the window end of a least-squares fit."""
    slope = jax.jacfwd(read)(state)
    root, _ = factor_columns(slope, jnp.zeros(slope.shape[0]))
    return jax.jacfwd(end)(state) @ root
