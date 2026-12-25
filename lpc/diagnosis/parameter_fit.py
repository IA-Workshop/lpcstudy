"""Fit the parameters of the equations to the stored data.

``correct_parameters`` fits one relative change of each named parameter to all
library segments, together with the start state of each segment. Its steps are:

1. ``_start``: fit the states alone, with the believed parameters.
2. ``_eliminate``: remove the states from the normal equations. Each segment
   has its own state, so the equations have an *arrow form*, and a small system
   for the parameters is left (*Schur complement*).
3. ``_minimize``: repeat damped steps until the cost no longer falls.
4. ``_report``: give each change its standard error.
"""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass

import jax
import jax.numpy as jnp
import numpy as np

from lpc.diagnosis.settings import DiagnosisSettings
from lpc.diagnosis.window_fit import (
    fit_windows,
    make_trace,
    parameter_values,
    tangent_directions,
)
from lpc.signal.model import SignalModel


@dataclass(frozen=True)
class ParameterFit:
    """Hold the corrected parameters and the evidence for them."""

    params: dict[str, float]
    """The corrected parameters."""

    change: dict[str, float]
    """Relative change of each parameter from its believed value."""

    error: dict[str, float]
    """Standard error of each relative change for the given noise.

    It has a meaning only if the corrected equations are adequate."""

    covariance: tuple[tuple[float, ...], ...]
    """Covariance of the relative changes, in the order of ``params``.

    ``error`` holds the roots of its diagonal."""

    segments: int
    """Number of library segments."""

    used: int
    """Number of segments that the final fit used.

    A segment with a cost far above the others is left out, because its state
    fit ended in a wrong minimum."""

    iterations: int
    """Number of iterations, accepted or not."""

    converged: bool
    """True if the last accepted step lowered the cost by less than 1e-4
    relative, or if no damped step lowers it."""


@dataclass(frozen=True)
class _Problem:
    """Hold what stays the same during the joint fit."""

    segments: np.ndarray
    """Noisy normalized samples, ``(n, length)``."""

    believed: jnp.ndarray
    """The believed parameters, ``(p,)``."""

    noise: float
    """Noise level ``rho``."""

    prior: float
    """Weight of the prior on the squared relative changes."""

    parts: Callable
    """The compiled residuals and Jacobians (``_make_parts``)."""


@dataclass(frozen=True)
class _Point:
    """Hold one trial of the joint fit and its cost."""

    states: np.ndarray
    """Whitened start state of each segment, ``(n, m)``."""

    change: np.ndarray
    """Relative change of each parameter, ``(p,)``."""

    resid: np.ndarray
    """Residual of each sample, ``(n, length)``."""

    design: np.ndarray
    """Negative Jacobian of the residuals, ``(n, length, m + p)``."""

    cost: np.ndarray
    """Squared residual of each segment, ``(n,)``. ``inf`` if not finite."""


@dataclass(frozen=True)
class _Reduced:
    """Hold the system of the parameters after the states are eliminated."""

    matrix: np.ndarray
    """Normal matrix of the parameters, ``(p, p)``."""

    rhs: np.ndarray
    """Right side of the system, ``(p,)``."""

    solved: np.ndarray
    """State step of each segment, ``(n, m, p + 1)``: per unit of each
    parameter step, then for no parameter step."""


@dataclass(frozen=True)
class _Minimum:
    """Hold the end of the joint fit."""

    point: _Point
    """The last accepted trial."""

    limit: float
    """Cost above which a segment is left out."""

    iterations: int
    """Number of iterations, accepted or not."""

    converged: bool
    """True if the cost no longer falls."""


def correct_parameters(
    ctx: SignalModel,
    params: dict[str, float],
    segments: np.ndarray,
    noise: float,
    orbit: np.ndarray,
    settings: DiagnosisSettings = DiagnosisSettings(),
) -> ParameterFit:
    """Fit one relative change of each parameter to all library segments.

    ``params`` are the believed parameters, and ``ctx.spec`` holds the
    believed vector field. ``segments`` are noisy normalized samples,
    ``(n, length)``, with the noise level ``noise``. ``orbit`` is the output
    of ``model_orbit`` for the believed equations.

    Raises
    ------
    ValueError
        If a parameter is 0, because a relative change cannot move it.
    """
    believed = parameter_values(ctx, params)
    if not np.all(np.asarray(believed)):
        raise ValueError("a relative change cannot correct a parameter of 0")
    problem = _Problem(
        segments=segments,
        believed=believed,
        noise=noise,
        prior=noise**2 / settings.prior_scale**2,
        parts=_make_parts(ctx, segments.shape[1]),
    )
    found = fit_windows(
        ctx, params, segments, orbit, starts=3, settings=settings
    )
    states = ctx.whiten_states(found.states)
    start = _evaluate(problem, states, np.zeros(len(ctx.spec.params)))
    minimum = _minimize(problem, start, settings.max_iterations)
    return _report(problem, minimum, tuple(ctx.spec.params))


def _make_parts(ctx: SignalModel, length: int) -> Callable:
    """Compile the residuals and Jacobians of all segments."""
    trace = make_trace(ctx, length)
    root, center = jnp.asarray(ctx.unwhiten), jnp.asarray(ctx.state_mean)

    def one(u, change, segment, believed):
        """Return the residual and its negative Jacobian for one segment."""
        d_state, d_values = tangent_directions(ctx, believed)
        x, d_x = trace(
            center + root @ u, d_state, believed * (1.0 + change), d_values
        )
        return segment - x, d_x

    return jax.jit(jax.vmap(one, (0, None, 0, None)))


def _evaluate(
    problem: _Problem, states: np.ndarray, change: np.ndarray
) -> _Point:
    """Return the residuals, Jacobians and costs of all segments."""
    resid, design = map(
        np.asarray,
        problem.parts(states, change, problem.segments, problem.believed),
    )
    cost = np.sum(resid**2, axis=1)
    cost = np.where(np.isfinite(cost), cost, np.inf)
    return _Point(states, change, resid, design, cost)


def _minimize(problem: _Problem, point: _Point, most: int) -> _Minimum:
    """Take damped steps until the cost no longer falls.

    ``most`` is the largest number of iterations. A step that does not lower
    the cost is refused, and the next one has more damping.
    """
    limit = _cutoff(problem, point.cost)
    current, damping = _total(problem, point, limit), 1e-2
    converged, iteration = False, 0
    while iteration < most and not converged:
        iteration += 1
        trial = _take_step(problem, point, point.cost < limit, damping)
        value = _total(problem, trial, limit)
        if value < current:
            converged = bool(current - value < 1e-4 * current)
            point = trial
            # The cutoff tightens as the fit gets better, and never widens.
            limit = min(limit, _cutoff(problem, point.cost))
            current, damping = _total(problem, point, limit), damping / 4.0
        else:
            damping *= 6.0
            converged = damping > 1e8
    return _Minimum(point, limit, iteration, converged)


def _cutoff(problem: _Problem, cost: np.ndarray) -> float:
    """Return the cost above which a segment is left out."""
    unit = problem.noise**2 * problem.segments.shape[1]
    return unit * max(6.0, 4.0 * float(np.median(cost)) / unit)


def _total(problem: _Problem, point: _Point, limit: float) -> float:
    """Return the cost of the joint fit. A segment counts ``limit`` at most."""
    change = point.change
    return np.minimum(point.cost, limit).sum() + problem.prior * change @ change


def _take_step(
    problem: _Problem, point: _Point, used: np.ndarray, damping: float
) -> _Point:
    """Return the trial after one damped Gauss-Newton step."""
    system = _eliminate(problem, point, used, damping)
    count = len(point.change)
    move = np.linalg.solve(system.matrix, system.rhs)
    shift = system.solved[:, :, count] - system.solved[:, :, :count] @ move
    return _evaluate(problem, point.states + shift, point.change + move)


def _eliminate(
    problem: _Problem, point: _Point, used: np.ndarray, damping: float
) -> _Reduced:
    """Eliminate the states from the damped normal equations.

    A segment that is not ``used`` does not act on the parameters, but its own
    state still moves, so it can enter again.
    """
    resid, design, finite = _finite_parts(point)
    dim, count = point.states.shape[1], len(point.change)
    d_u, d_p = design[:, :, :dim], design[:, :, dim:]
    weight = (used & finite).astype(float)
    a = np.einsum("nki,nkj->nij", d_u, d_u)
    diagonal = np.einsum("nii->ni", a)
    a = a + (damping * diagonal + 1e-9)[:, :, None] * np.eye(dim)
    b = np.einsum("nki,nkj->nij", d_u, d_p)
    g_u = np.einsum("nki,nk->ni", d_u, resid)
    solved = np.linalg.solve(a, np.concatenate([b, g_u[..., None]], 2))
    c = np.einsum("n,nki,nkj->ij", weight, d_p, d_p)
    matrix = c + damping * np.diag(np.diag(c)) + problem.prior * np.eye(count)
    matrix = matrix - np.einsum(
        "n,nki,nkj->ij", weight, b, solved[:, :, :count]
    )
    rhs = np.einsum("n,nki,nk->i", weight, d_p, resid)
    rhs = rhs - problem.prior * point.change
    rhs = rhs - np.einsum("n,nki,nk->i", weight, b, solved[:, :, count])
    return _Reduced(matrix, rhs, solved)


def _finite_parts(point: _Point) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Return the residuals and Jacobians, with 0 for a segment that failed.

    The third array is True for each segment in which all values are finite.
    """
    finite = np.isfinite(point.design).all(axis=(1, 2))
    finite = finite & np.isfinite(point.cost)
    resid = np.where(finite[:, None], point.resid, 0.0)
    design = np.where(finite[:, None, None], point.design, 0.0)
    return resid, design, finite


def _report(
    problem: _Problem, minimum: _Minimum, names: tuple[str, ...]
) -> ParameterFit:
    """Return the corrected parameters with their covariance."""
    point = minimum.point
    used = point.cost < minimum.limit
    matrix = _eliminate(problem, point, used, 0.0).matrix
    covariance = problem.noise**2 * np.linalg.inv(matrix)

    def named(values: np.ndarray) -> dict[str, float]:
        """Return the values with the names of the parameters."""
        return dict(zip(names, map(float, values), strict=True))

    return ParameterFit(
        params=named(np.asarray(problem.believed) * (1.0 + point.change)),
        change=named(point.change),
        error=named(np.sqrt(np.diag(covariance))),
        covariance=tuple(tuple(map(float, row)) for row in covariance),
        segments=len(problem.segments),
        used=int(np.sum(used)),
        iterations=minimum.iterations,
        converged=minimum.converged,
    )
