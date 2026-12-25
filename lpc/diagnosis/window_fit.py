"""Fit the state to every sample of a long window, and test the equations.

This module and ``correction`` are the *long-window method*. It is not the
study method, and no module of the study method imports it:

* The *study method* fits the state to 7 delay samples (``lpc.state``) and
  blends the finished forecasts of data and physics (``lpc.blend``). Its
  question is how much each forecast should count.
* The *long-window method* fits the state to every sample of several Lyapunov
  times, asks if the equations explain them, and corrects the parameters of
  the equations from the stored data if they do not. Its question is whether
  the equations are adequate.

``docs/agent/notes/2026-12-24-long-window-method.md`` defines the method and
its pass criteria. Its numbers are exploratory, never study results.

The fit is a least-squares fit of the state at the start of the window. In a
chaotic system the cost of a long window has many local minima. Thus the
window grows in stages, and each stage starts from the fit before it
(quasi-static assimilation: Pires, Vautard and Talagrand 1996).

Conventions: states are whitened in the fit, observations are in units of
``sigma_x``, and time is in steps (30 steps = 1 Lyapunov time). Windows hold
the oldest sample first.
"""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass

import jax
import jax.numpy as jnp
import numpy as np
from scipy import stats
from scipy.spatial import cKDTree

from lpc.signal.context import SystemContext
from lpc.systems.orbits import make_flow_step, simulate_trajectory

MISFIT_LIMIT: float = 1.05
"""Largest misfit ratio of adequate equations (``misfit_ratio``)."""

SEARCH_STRIDE: int = 3
"""The search for start states compares every third sample."""

FIT_BATCH: int = 2000
"""Number of fits in one compiled call."""


@dataclass(frozen=True)
class WindowFit:
    """Hold the best fit of each window.

    Attributes
    ----------
    states : np.ndarray
        Physical states at the start of the windows, shape ``(n, m)``.
    cost : np.ndarray
        Sum of the squared residuals, shape ``(n,)`` (units of
        ``sigma_x^2``). It is ``inf`` if no start gave a finite cost.
    length : int
        Number of samples in a window.
    """

    states: np.ndarray
    cost: np.ndarray
    length: int

    def misfit(self, noise: float) -> np.ndarray:
        """Return the cost per degree of freedom in noise units.

        If only noise is left, the value has mean 1. The degrees of freedom
        are the samples minus the state components.
        """
        free = self.length - self.states.shape[1]
        return self.cost / (noise**2 * free)


def misfit_ratio(fit: WindowFit, noise: float) -> float:
    """Return the median misfit over the median that noise alone gives.

    With exact equations and Gaussian noise, ``cost / noise^2`` has, to first
    order, a chi-square distribution. The median resists the few windows in
    which the search ends in a wrong minimum.
    """
    free = fit.length - fit.states.shape[1]
    expected = stats.chi2.median(free) / free
    return float(np.median(fit.misfit(noise)) / expected)


def window_stages(
    length: int, first: int = 31, growth: int = 15
) -> tuple[tuple[int, int], ...]:
    """Return the stages ``(samples, iterations)`` of a growing window.

    The first stage has 12 iterations, each later one 4, and the last one 8.
    A window of at most ``first`` samples has one stage of 18.
    """
    if length <= first:
        return ((length, 18),)
    sizes = [*range(first, length, growth), length]
    counts = [12, *[4] * (len(sizes) - 2), 8]
    return tuple(zip(sizes, counts, strict=True))


def take_windows(
    series: np.ndarray, ends: np.ndarray, length: int
) -> np.ndarray:
    """Return the ``length`` samples up to each time of ``ends``.

    Raises
    ------
    ValueError
        If a window starts before the series.
    """
    offsets = np.arange(1 - length, 1)
    if np.min(ends) + offsets[0] < 0:
        raise ValueError("window requested without full history")
    return series[np.asarray(ends)[:, None] + offsets]


def parameter_values(ctx: SystemContext, params: dict[str, float]):
    """Return the parameters as an array, in the order of the system."""
    return jnp.asarray([params[name] for name in ctx.spec.params])


def make_trace(
    ctx: SystemContext, length: int, make_step: Callable = make_flow_step
) -> Callable:
    """Build the observed window of one state, with its sensitivities.

    ``make_step`` builds the flow map, with the arguments of
    ``orbits.make_flow_step``.

    Returns
    -------
    Callable
        ``trace(state, d_state, values, d_values) -> (x, d_x)``. ``state``
        ``(m,)`` is physical and ``values`` ``(p,)`` holds the parameters.
        ``d_state`` ``(m, k)`` and ``d_values`` ``(p, k)`` are ``k``
        directions of change. ``x`` ``(length,)`` is the normalized
        observation and ``d_x`` ``(length, k)`` its change along them.
    """
    names, index = tuple(ctx.spec.params), ctx.spec.observed_index
    mean, scale = ctx.obs_mean, ctx.obs_scale

    def step(state: jnp.ndarray, values: jnp.ndarray) -> jnp.ndarray:
        """Move a state by one step with the given parameters."""
        params = {name: values[i] for i, name in enumerate(names)}
        return make_step(ctx.spec, params, ctx.interval)(state)

    def trace(state, d_state, values, d_values):
        """Integrate the state and its tangents over the window."""

        def body(carry, _):
            """Read the observation, then take one step."""
            s, tangent = carry
            moved, push = jax.linearize(step, s, values)
            new = jax.vmap(push, (1, 1), 1)(tangent, d_values)
            return (moved, new), ((s[index] - mean) / scale, tangent[index])

        _, (x, d_x) = jax.lax.scan(body, (state, d_state), None, length=length)
        return x, d_x / scale

    return trace


def make_window_fit(
    ctx: SystemContext, length: int, make_step: Callable = make_flow_step
) -> Callable:
    """Compile the fit of a batch of windows, one start each.

    The method is Levenberg-Marquardt with the damping scaled by the diagonal
    of the normal matrix. A step is kept only if it lowers the cost. A cost
    that is not finite counts as ``inf``, so such a step is refused.

    Returns
    -------
    Callable
        ``fit(starts, windows, values) -> (states, cost)`` for physical start
        states ``(n, m)`` and windows ``(n, length)``.
    """
    trace = make_trace(ctx, length, make_step)
    root, center = jnp.asarray(ctx.unwhiten), jnp.asarray(ctx.state_mean)
    whiten, dim = jnp.asarray(ctx.whiten), ctx.spec.dim
    stages = window_stages(length)
    still = jnp.zeros((len(ctx.spec.params), dim))

    def evaluate(u, window, values, size):
        """Return the cost, normal matrix and gradient of ``size`` samples."""
        x, d_x = trace(center + root @ u, root, values, still)
        used = jnp.arange(length) < size
        resid = jnp.where(used, window - x, 0.0)
        design = jnp.where(used[:, None], d_x, 0.0)
        cost = jnp.sum(resid**2)
        cost = jnp.where(jnp.isfinite(cost), cost, jnp.inf)
        return cost, design.T @ design, design.T @ resid

    def fit_one(start, window, values):
        """Fit one window from one start through all stages."""
        u, damping = whiten @ (start - center), 1e-3
        for size, iterations in stages:

            def body(carry, _, size=size):
                """Try one damped step."""
                u, (cost, normal, gradient), damping = carry
                scale = jnp.diag(normal) + 1e-9 * jnp.trace(normal) + 1e-12
                change = jnp.linalg.solve(
                    normal + damping * jnp.diag(scale), gradient
                )
                # A step longer than 1.5 whitened units crosses the attractor.
                norm = jnp.linalg.norm(change)
                change = change * jnp.minimum(1.0, 1.5 / (norm + 1e-30))
                trial = evaluate(u + change, window, values, size)
                better = trial[0] < cost
                kept = jax.tree.map(
                    lambda new, old: jnp.where(better, new, old),
                    (u + change, trial),
                    (u, (cost, normal, gradient)),
                )
                return (
                    *kept,
                    jnp.where(better, damping / 4.0, damping * 5.0),
                ), None

            first = (u, evaluate(u, window, values, size), damping)
            (u, (cost, _, _), damping), _ = jax.lax.scan(
                body, first, None, length=iterations
            )
            damping = jnp.minimum(damping, 1e-2)
        return center + root @ u, cost

    return jax.jit(jax.vmap(fit_one, (0, 0, None)))


def model_orbit(
    ctx: SystemContext,
    params: dict[str, float],
    count: int = 30_000,
    make_step: Callable = make_flow_step,
) -> np.ndarray:
    """Return an orbit of the believed equations, without its transient.

    The orbit gives the start states of the fits. It uses the equations only,
    never a true state. An orbit that leaves the bound of the system is cut
    there.

    Raises
    ------
    ValueError
        If fewer than 1000 states are left.
    """
    burn = 3000
    step = make_step(ctx.spec, params, ctx.interval)
    start = jnp.asarray(ctx.spec.initial_state)
    orbit = simulate_trajectory(step, start, burn + count)
    bad = ~np.isfinite(orbit).all(axis=1)
    if ctx.spec.orbit_bound is not None:
        bad |= ~(np.abs(orbit[:, 0]) <= ctx.spec.orbit_bound)
    end = int(np.argmax(bad)) if bad.any() else len(orbit)
    if end - burn < 1000:
        raise ValueError("the believed equations have no bounded orbit")
    return orbit[burn:end]


def nearest_starts(
    ctx: SystemContext, orbit: np.ndarray, heads: np.ndarray, count: int
) -> np.ndarray:
    """Return the start states of the orbit pieces most like each window.

    Parameters
    ----------
    ctx : SystemContext
        The system.
    orbit : np.ndarray
        States of the believed equations, shape ``(T, m)``.
    heads : np.ndarray
        The first samples of each window, shape ``(n, k)``.
    count : int
        Number of start states for each window.

    Returns
    -------
    np.ndarray
        Physical states, shape ``(n, count, m)``, the best match first.
    """
    size = heads.shape[1]
    signal = (orbit[:, ctx.spec.observed_index] - ctx.obs_mean) / ctx.obs_scale
    ends = np.arange(size - 1, len(orbit), 2)
    tree = cKDTree(take_windows(signal, ends, size)[:, ::SEARCH_STRIDE])
    _, found = tree.query(heads[:, ::SEARCH_STRIDE], count)
    return orbit[ends[found.reshape(len(heads), count)] - size + 1]


def fit_windows(
    ctx: SystemContext,
    params: dict[str, float],
    windows: np.ndarray,
    orbit: np.ndarray,
    starts: int = 10,
    fit: Callable | None = None,
) -> WindowFit:
    """Fit each window from several starts and keep the lowest cost.

    Parameters
    ----------
    ctx : SystemContext
        The system. ``ctx.spec`` holds the believed vector field.
    params : dict[str, float]
        The believed parameters.
    windows : np.ndarray
        Noisy normalized samples, shape ``(n, length)``.
    orbit : np.ndarray
        The output of ``model_orbit`` for the same equations.
    starts : int, optional
        Number of start states.
    fit : Callable, optional
        The output of ``make_window_fit`` for this system and length, to use
        it again without a new compilation.
    """
    count, length = windows.shape
    head = window_stages(length)[0][0]
    fit = fit or make_window_fit(ctx, length)
    first = nearest_starts(ctx, orbit, windows[:, :head], starts)
    first = first.reshape(count * starts, -1)
    repeated = np.repeat(windows, starts, axis=0)
    values = parameter_values(ctx, params)
    parts = [
        fit(first[i : i + FIT_BATCH], repeated[i : i + FIT_BATCH], values)
        for i in range(0, len(first), FIT_BATCH)
    ]
    states = np.concatenate([np.asarray(p[0]) for p in parts])
    cost = np.concatenate([np.asarray(p[1]) for p in parts])
    states, cost = states.reshape(count, starts, -1), cost.reshape(count, -1)
    best = np.argmin(cost, axis=1)
    rows = np.arange(count)
    return WindowFit(states[rows, best], cost[rows, best], length)
