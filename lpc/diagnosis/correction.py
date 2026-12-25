"""Correct the parameters of the equations from the stored data.

This is the second part of the *long-window method*. ``window_fit`` says
how that method differs from the study method, and
``docs/agent/notes/2026-12-24-long-window-method.md`` defines it.

``correct_parameters`` fits one relative change of each named parameter to
all library segments, together with the start state of each segment.
``diagnose`` makes the decision of the method:

* ``ADEQUATE``: the believed equations explain the recent signal.
* ``CORRECTED``: they do not, but equations with changed parameters do. The
  change of each parameter is then the explanation.
* ``CANNOT_TELL``: no change of the parameters explains the signal. The
  fitted parameters are then not an explanation, because something else is
  wrong.
"""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass

import jax
import jax.numpy as jnp
import numpy as np

from lpc.diagnosis.window_fit import (
    MISFIT_LIMIT,
    WindowFit,
    fit_windows,
    make_trace,
    make_window_fit,
    misfit_ratio,
    model_orbit,
    parameter_values,
)
from lpc.signal.context import SystemContext
from lpc.systems.orbits import make_flow_step

ADEQUATE: str = "adequate"
CORRECTED: str = "parameters corrected"
CANNOT_TELL: str = "cannot tell"

SEGMENT: int = 46
"""Number of samples of one library segment (1.5 Lyapunov times)."""

PRIOR_SCALE: float = 0.3
"""Standard deviation of the weak prior on the relative changes.

It only keeps the fit bounded along a direction that the data do not fix. The
data of 10 000 samples outweigh it by many orders of magnitude otherwise."""

MAX_ITERATIONS: int = 40
"""Largest number of joint Gauss-Newton iterations."""


@dataclass(frozen=True)
class ParameterFit:
    """Hold the corrected parameters and the evidence for them.

    Attributes
    ----------
    params : dict[str, float]
        The corrected parameters.
    change : dict[str, float]
        Relative change of each parameter from its believed value.
    error : dict[str, float]
        Standard error of each relative change for the given noise. It has a
        meaning only if the corrected equations are adequate.
    covariance : tuple[tuple[float, ...], ...]
        Covariance matrix of the relative changes, in the order of
        ``params``. ``error`` holds the roots of its diagonal.
    segments, used : int
        Number of library segments, and the number that the final fit used.
        A segment with a cost far above the others is left out, because its
        state fit ended in a wrong minimum.
    iterations : int
        Number of iterations, accepted or not.
    converged : bool
        True if the last accepted step lowered the cost by less than 1e-4
        relative, or if no damped step lowers it.
    """

    params: dict[str, float]
    change: dict[str, float]
    error: dict[str, float]
    covariance: tuple[tuple[float, ...], ...]
    segments: int
    used: int
    iterations: int
    converged: bool


@dataclass(frozen=True)
class Diagnosis:
    """Hold the verdict on the believed equations.

    Attributes
    ----------
    verdict : str
        ``ADEQUATE``, ``CORRECTED`` or ``CANNOT_TELL``.
    ratio_before : float
        Misfit ratio of the calibration windows with the believed equations.
    ratio_after : float or None
        The same with the corrected parameters. None if no correction ran.
    correction : ParameterFit or None
        The parameter fit. None if no correction ran.
    windows : WindowFit or None
        The fit of the calibration windows with the final parameters. None if
        the corrected equations have no bounded orbit.
    """

    verdict: str
    ratio_before: float
    ratio_after: float | None = None
    correction: ParameterFit | None = None
    windows: WindowFit | None = None


def library_segments(series: np.ndarray, first: int, size: int) -> np.ndarray:
    """Cut ``size`` samples from ``first`` on into segments without overlap."""
    count = size // SEGMENT
    return series[first : first + count * SEGMENT].reshape(count, SEGMENT)


def _make_parts(ctx: SystemContext, make_step: Callable) -> Callable:
    """Compile the residuals and Jacobians of all segments."""
    trace = make_trace(ctx, SEGMENT, make_step)
    root, center = jnp.asarray(ctx.unwhiten), jnp.asarray(ctx.state_mean)
    dim, count = ctx.spec.dim, len(ctx.spec.params)
    d_state = jnp.concatenate([root, jnp.zeros((dim, count))], axis=1)

    def one(u, change, segment, believed):
        """Return the residual and its negative Jacobian for one segment."""
        d_values = jnp.concatenate(
            [jnp.zeros((count, dim)), jnp.diag(believed)], axis=1
        )
        x, d_x = trace(
            center + root @ u, d_state, believed * (1.0 + change), d_values
        )
        return segment - x, d_x

    return jax.jit(jax.vmap(one, (0, None, 0, None)))


def correct_parameters(
    ctx: SystemContext,
    params: dict[str, float],
    segments: np.ndarray,
    noise: float,
    orbit: np.ndarray,
    make_step: Callable = make_flow_step,
) -> ParameterFit:
    """Fit one relative change of each parameter to all library segments.

    Each segment has its own start state, so the normal equations have an
    arrow form. The states are eliminated first (Schur complement), which
    leaves a small system for the parameters.

    Parameters
    ----------
    ctx : SystemContext
        The system. ``ctx.spec`` holds the believed vector field.
    params : dict[str, float]
        The believed parameters, none of them 0.
    segments : np.ndarray
        Noisy normalized samples, shape ``(n, SEGMENT)``.
    noise : float
        Noise level ``rho``.
    orbit : np.ndarray
        The output of ``model_orbit`` for the believed equations.
    make_step : Callable, optional
        Builder of the flow map (``orbits.make_flow_step``).

    Raises
    ------
    ValueError
        If a parameter is 0, because a relative change cannot move it.
    """
    believed = parameter_values(ctx, params)
    if not np.all(np.asarray(believed)):
        raise ValueError("a relative change cannot correct a parameter of 0")
    dim, count = ctx.spec.dim, len(ctx.spec.params)
    parts = _make_parts(ctx, make_step)
    prior = noise**2 / PRIOR_SCALE**2
    unit = noise**2 * SEGMENT

    def cost_of(resid):
        """Return the cost of each segment, ``inf`` if it is not finite."""
        cost = np.sum(resid**2, axis=1)
        return np.where(np.isfinite(cost), cost, np.inf)

    def evaluate(u, change):
        """Return the residuals, Jacobians and costs of all segments."""
        resid, design = map(np.asarray, parts(u, change, segments, believed))
        return resid, design, cost_of(resid)

    def cutoff(cost):
        """Return the cost above which a segment is left out."""
        return unit * max(6.0, 4.0 * float(np.median(cost)) / unit)

    def total(cost, change, limit):
        """Return the cost of the joint fit; a segment counts ``limit`` max."""
        return np.minimum(cost, limit).sum() + prior * change @ change

    def reduced(resid, design, used, damping, change):
        """Eliminate the states; return the parameter system and the rest.

        A segment that is left out does not act on the parameters, but its
        own state still moves, so it can enter again.
        """
        finite = np.isfinite(design).all(axis=(1, 2)) & np.isfinite(
            cost_of(resid)
        )
        design = np.where(finite[:, None, None], design, 0.0)
        resid = np.where(finite[:, None], resid, 0.0)
        d_u, d_p = design[:, :, :dim], design[:, :, dim:]
        weight = (used & finite).astype(float)
        a = np.einsum("nki,nkj->nij", d_u, d_u)
        diagonal = np.einsum("nii->ni", a)
        a = a + (damping * diagonal + 1e-9)[:, :, None] * np.eye(dim)
        b = np.einsum("nki,nkj->nij", d_u, d_p)
        g_u = np.einsum("nki,nk->ni", d_u, resid)
        solved = np.linalg.solve(a, np.concatenate([b, g_u[..., None]], 2))
        c = np.einsum("n,nki,nkj->ij", weight, d_p, d_p)
        matrix = c + damping * np.diag(np.diag(c)) + prior * np.eye(count)
        matrix = matrix - np.einsum(
            "n,nki,nkj->ij", weight, b, solved[:, :, :count]
        )
        rhs = np.einsum("n,nki,nk->i", weight, d_p, resid) - prior * change
        rhs = rhs - np.einsum("n,nki,nk->i", weight, b, solved[:, :, count])
        return matrix, rhs, solved

    fit = make_window_fit(ctx, SEGMENT, make_step)
    found = fit_windows(ctx, params, segments, orbit, starts=3, fit=fit)
    u, change = ctx.whiten_states(found.states), np.zeros(count)
    resid, design, cost = evaluate(u, change)
    limit = cutoff(cost)
    current, damping = total(cost, change, limit), 1e-2
    converged, iteration = False, 0
    while iteration < MAX_ITERATIONS and not converged:
        iteration += 1
        used = cost < limit
        matrix, rhs, solved = reduced(resid, design, used, damping, change)
        move = np.linalg.solve(matrix, rhs)
        shift = solved[:, :, count] - solved[:, :, :count] @ move
        trial = evaluate(u + shift, change + move)
        value = total(trial[2], change + move, limit)
        if value < current:
            converged = bool(current - value < 1e-4 * current)
            u, change = u + shift, change + move
            resid, design, cost = trial
            # The cutoff tightens as the fit gets better, and never widens.
            limit = min(limit, cutoff(cost))
            current, damping = total(cost, change, limit), damping / 4.0
        else:
            damping *= 6.0
            converged = damping > 1e8
    used = cost < limit
    matrix, _, _ = reduced(resid, design, used, 0.0, change)
    covariance = noise**2 * np.linalg.inv(matrix)
    error = np.sqrt(np.diag(covariance))
    names = tuple(ctx.spec.params)
    fitted = np.asarray(believed) * (1.0 + change)
    return ParameterFit(
        params=dict(zip(names, map(float, fitted), strict=True)),
        change=dict(zip(names, map(float, change), strict=True)),
        error=dict(zip(names, map(float, error), strict=True)),
        covariance=tuple(tuple(map(float, row)) for row in covariance),
        segments=len(segments),
        used=int(np.sum(used)),
        iterations=iteration,
        converged=converged,
    )


def diagnose(
    ctx: SystemContext,
    params: dict[str, float],
    windows: np.ndarray,
    segments: np.ndarray,
    noise: float,
    limit: float = MISFIT_LIMIT,
    make_step: Callable = make_flow_step,
) -> Diagnosis:
    """Test the believed equations, and correct their parameters if needed.

    Parameters
    ----------
    ctx : SystemContext
        The system. ``ctx.spec`` holds the believed vector field.
    params : dict[str, float]
        The believed parameters.
    windows : np.ndarray
        Noisy calibration windows, shape ``(n, length)``.
    segments : np.ndarray
        Noisy library segments (``library_segments``). The windows and the
        segments must not share samples.
    noise : float
        Noise level ``rho``.
    limit : float, optional
        Largest misfit ratio of adequate equations.
    make_step : Callable, optional
        Builder of the flow map (``orbits.make_flow_step``).
    """
    fit = make_window_fit(ctx, windows.shape[1], make_step)

    def refit(values: dict[str, float], orbit: np.ndarray) -> WindowFit:
        """Fit the windows with the given parameters."""
        return fit_windows(ctx, values, windows, orbit, fit=fit)

    orbit = model_orbit(ctx, params, make_step=make_step)
    found = refit(params, orbit)
    before = misfit_ratio(found, noise)
    if before <= limit:
        return Diagnosis(ADEQUATE, before, windows=found)
    correction = correct_parameters(
        ctx, params, segments, noise, orbit, make_step
    )
    try:
        orbit = model_orbit(ctx, correction.params, make_step=make_step)
    except ValueError:
        # Equations without a bounded orbit cannot explain a bounded signal.
        return Diagnosis(CANNOT_TELL, before, float("inf"), correction)
    found = refit(correction.params, orbit)
    after = misfit_ratio(found, noise)
    verdict = CORRECTED if after <= limit else CANNOT_TELL
    return Diagnosis(verdict, before, after, correction, found)
