"""Fit the state to every sample of a long window, and test the equations.

The *long-window method* is separate from the *blend method*, which does not
import it:

* The *blend method* fits the state to 7 delay samples (``lpc.state``) and
  blends the finished forecasts (``lpc.blend``). Its question is how much each
  forecast should count.
* The *long-window method* fits the state to every sample of several Lyapunov
  times. Its question is whether the equations are adequate.

In a chaotic system the cost of a long window has many local minima. Thus the
window grows in stages, and each stage starts from the fit before it
(quasi-static assimilation: Pires, Vautard and Talagrand 1996).

States are whitened in the fit, observations are in units of ``sigma_x``, and
time is in steps. Windows hold the oldest sample first.
"""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass
from functools import partial

import jax
import jax.numpy as jnp
import numpy as np
from scipy import stats
from scipy.spatial import cKDTree

from lpc.diagnosis.settings import DiagnosisSettings
from lpc.signal.model import SignalModel
from lpc.systems.orbits import make_flow_step, simulate_trajectory


@dataclass(frozen=True)
class WindowFit:
    """Hold the best fit of each window."""

    states: np.ndarray
    """Physical states at the start of the windows, ``(n, m)``."""

    cost: np.ndarray
    """Sum of the squared residuals, ``(n,)`` (units of ``sigma_x^2``).

    It is ``inf`` if no start gave a finite cost."""

    length: int
    """Number of samples in a window."""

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


def parameter_values(ctx: SignalModel, params: dict[str, float]):
    """Return the parameters as an array, in the order of the system."""
    return jnp.asarray([params[name] for name in ctx.spec.params])


def make_trace(ctx: SignalModel, length: int) -> Callable:
    """Build the observed window of one state, with its sensitivities.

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
        return make_flow_step(ctx.spec, params, ctx.interval)(state)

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


def tangent_directions(
    ctx: SignalModel, values: jnp.ndarray
) -> tuple[jnp.ndarray, jnp.ndarray]:
    """Return the directions of change of the state and of the parameters.

    The first ``m`` directions change one whitened state component. The other
    ``p`` change one parameter relative to ``values``. The result has the
    parts of the physical state ``(m, m + p)`` and of the parameters
    ``(p, m + p)``, for ``make_trace``.
    """
    dim, count = ctx.spec.dim, len(ctx.spec.params)
    d_state = jnp.concatenate(
        [jnp.asarray(ctx.unwhiten), jnp.zeros((dim, count))], axis=1
    )
    d_values = jnp.concatenate(
        [jnp.zeros((count, dim)), jnp.diag(values)], axis=1
    )
    return d_state, d_values


def make_window_fit(ctx: SignalModel, length: int) -> Callable:
    """Compile the fit of a batch of windows, one start each.

    The method is Levenberg-Marquardt with the damping scaled by the diagonal
    of the normal matrix.

    Returns
    -------
    Callable
        ``fit(starts, windows, values) -> (states, cost)`` for physical start
        states ``(n, m)`` and windows ``(n, length)``.
    """
    root, center = jnp.asarray(ctx.unwhiten), jnp.asarray(ctx.state_mean)
    whiten = jnp.asarray(ctx.whiten)
    evaluate, stages = _make_evaluate(ctx, length), window_stages(length)

    def fit_one(start, window, values):
        """Fit one window from one start through all stages."""
        u, damping = whiten @ (start - center), 1e-3
        for size, iterations in stages:
            price = partial(evaluate, window=window, values=values, size=size)
            (u, (cost, _, _), damping), _ = jax.lax.scan(
                partial(_damped_step, price),
                (u, price(u), damping),
                None,
                length=iterations,
            )
            damping = jnp.minimum(damping, 1e-2)
        return center + root @ u, cost

    return jax.jit(jax.vmap(fit_one, (0, 0, None)))


def _make_evaluate(ctx: SignalModel, length: int) -> Callable:
    """Build the cost of a whitened state, with its normal equations."""
    trace = make_trace(ctx, length)
    root, center = jnp.asarray(ctx.unwhiten), jnp.asarray(ctx.state_mean)
    still = jnp.zeros((len(ctx.spec.params), ctx.spec.dim))

    def evaluate(u, window, values, size):
        """Return the cost, normal matrix and gradient of ``size`` samples.

        A cost that is not finite counts as ``inf``.
        """
        x, d_x = trace(center + root @ u, root, values, still)
        used = jnp.arange(length) < size
        resid = jnp.where(used, window - x, 0.0)
        design = jnp.where(used[:, None], d_x, 0.0)
        cost = jnp.sum(resid**2)
        cost = jnp.where(jnp.isfinite(cost), cost, jnp.inf)
        return cost, design.T @ design, design.T @ resid

    return evaluate


def _damped_step(price: Callable, carry: tuple, _) -> tuple[tuple, None]:
    """Try one damped step, and keep it only if it lowers the cost.

    ``carry`` holds the whitened state, the output of ``price`` there, and the
    damping.
    """
    u, (cost, normal, gradient), damping = carry
    scale = jnp.diag(normal) + 1e-9 * jnp.trace(normal) + 1e-12
    change = jnp.linalg.solve(normal + damping * jnp.diag(scale), gradient)
    # A step longer than 1.5 whitened units crosses the attractor.
    norm = jnp.linalg.norm(change)
    change = change * jnp.minimum(1.0, 1.5 / (norm + 1e-30))
    trial = price(u + change)
    better = trial[0] < cost
    kept = jax.tree.map(
        lambda new, old: jnp.where(better, new, old),
        (u + change, trial),
        (u, (cost, normal, gradient)),
    )
    return (*kept, jnp.where(better, damping / 4.0, damping * 5.0)), None


def model_orbit(
    ctx: SignalModel, params: dict[str, float], count: int = 30_000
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
    step = make_flow_step(ctx.spec, params, ctx.interval)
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
    ctx: SignalModel,
    orbit: np.ndarray,
    heads: np.ndarray,
    count: int,
    stride: int = DiagnosisSettings.search_stride,
) -> np.ndarray:
    """Return the start states of the orbit pieces most like each window.

    ``orbit`` has the states of the believed equations, ``(T, m)``, and
    ``heads`` the first samples of each window, ``(n, k)``. The search
    compares every ``stride``-th sample.

    Returns
    -------
    np.ndarray
        Physical states, ``(n, count, m)``, the best match first.
    """
    size = heads.shape[1]
    signal = (orbit[:, ctx.spec.observed_index] - ctx.obs_mean) / ctx.obs_scale
    ends = np.arange(size - 1, len(orbit), 2)
    tree = cKDTree(take_windows(signal, ends, size)[:, ::stride])
    _, found = tree.query(heads[:, ::stride], count)
    return orbit[ends[found.reshape(len(heads), count)] - size + 1]


def fit_windows(
    ctx: SignalModel,
    params: dict[str, float],
    windows: np.ndarray,
    orbit: np.ndarray,
    starts: int = 10,
    fit: Callable | None = None,
    settings: DiagnosisSettings = DiagnosisSettings(),
) -> WindowFit:
    """Fit each window from several starts and keep the lowest cost.

    Parameters
    ----------
    ctx, params
        The system with the believed vector field, and its parameters.
    windows : np.ndarray
        Noisy normalized samples, shape ``(n, length)``.
    orbit : np.ndarray
        The output of ``model_orbit`` for the same equations.
    starts : int, optional
        Number of start states.
    fit : Callable, optional
        The output of ``make_window_fit`` for this system and length, to use
        it again without a new compilation.
    settings : DiagnosisSettings, optional
        The stride of the search for start states, and the batch size.
    """
    count, length = windows.shape
    head = window_stages(length)[0][0]
    first = nearest_starts(
        ctx, orbit, windows[:, :head], starts, settings.search_stride
    )
    run, values = fit or make_window_fit(ctx, length), parameter_values(
        ctx, params
    )
    states, cost = _fit_in_batches(
        lambda some, seen: run(some, seen, values),
        first.reshape(count * starts, -1),
        np.repeat(windows, starts, axis=0),
        settings.fit_batch,
    )
    states, cost = states.reshape(count, starts, -1), cost.reshape(count, -1)
    best, rows = np.argmin(cost, axis=1), np.arange(count)
    return WindowFit(states[rows, best], cost[rows, best], length)


def _fit_in_batches(
    fit: Callable, starts: np.ndarray, windows: np.ndarray, batch: int
) -> tuple[np.ndarray, np.ndarray]:
    """Fit ``batch`` windows at a time, and join the states and the costs."""
    parts = [
        fit(starts[i : i + batch], windows[i : i + batch])
        for i in range(0, len(starts), batch)
    ]
    states, costs = zip(*parts, strict=True)
    return (
        np.concatenate([np.asarray(part) for part in states]),
        np.concatenate([np.asarray(part) for part in costs]),
    )
