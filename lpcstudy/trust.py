"""State how far ahead the equations can be trusted, and what ends a forecast.

This is version 2 of the *long-window method*, which is not the study method
(``window_fit.py`` says how they differ).
``docs/agent/notes/2026-12-24-trust-horizon.md`` defines it and its pass
criteria. Its numbers are exploratory, never study results.

Version 1 (``correction.diagnose``) says if the equations explain the window.
Two errors are still left after that: the start state has an error from the
noise of the window, and the parameters have an error from the noise of the
library. Both grow, and the one that reaches the tolerance first ends the
forecast. ``assess`` draws both errors from their covariance matrices and
follows them forward:

* the *equation horizon* of a parameter draw: when the drawn equations leave
  the corrected ones, from the same states (median over the states);
* the *start horizon*: when the forecasts from drawn start states leave those
  from the fitted ones, with the same equations;
* the *trust horizon*: the 5% quantile of the equation horizon.

None of this uses the true states or equations. It covers errors of the named
parameters only. Thus there is no statement if the verdict is "cannot tell".
"""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass

import jax
import jax.numpy as jnp
import numpy as np
from scipy import stats

from .correction import (
    ADEQUATE,
    CANNOT_TELL,
    CORRECTED,
    Diagnosis,
    ParameterFit,
    correct_parameters,
    diagnose,
)
from .data import SystemContext
from .systems import make_flow_step
from .window_fit import (
    MISFIT_LIMIT,
    WindowFit,
    make_trace,
    model_orbit,
    parameter_values,
)

DRAWS: int = 100
"""Number of parameter sets drawn from the covariance."""

STATES: int = 100
"""Number of windows whose states carry the parameter draws."""

TRUST_LEVEL: float = 0.05
"""Probability that the equation horizon is below the trust horizon."""


@dataclass(frozen=True)
class Horizons:
    """Hold the predicted divergence times (steps).

    Attributes
    ----------
    equation : np.ndarray
        Equation horizon of each parameter draw.
    start : float
        Start horizon.
    both : np.ndarray
        Horizon of each parameter draw with the start errors added.
    """

    equation: np.ndarray
    start: float
    both: np.ndarray

    @property
    def trust(self) -> float:
        """Return the trust horizon (steps)."""
        return float(np.quantile(self.equation, TRUST_LEVEL))

    @property
    def equation_share(self) -> float:
        """Return the fraction of draws that the equations end first."""
        return float(np.mean(self.equation < self.start))


@dataclass(frozen=True)
class Assessment:
    """Hold the verdict with its range.

    Attributes
    ----------
    verdict : str
        One of the verdicts of ``correction``.
    diagnosis : Diagnosis
        The result of version 1.
    correction : ParameterFit
        The parameter fit. If the believed equations are adequate, only its
        covariance is used, not its parameters.
    allowance : float
        Misfit ratio that the parameter errors may add after a correction.
        0 if no correction was needed.
    horizons : Horizons or None
        The predicted divergence times. None if the verdict is "cannot tell".
    """

    verdict: str
    diagnosis: Diagnosis
    correction: ParameterFit
    allowance: float
    horizons: Horizons | None


def make_paths(ctx: SystemContext, steps: int) -> Callable:
    """Compile the forecast of a batch of states, each with its parameters.

    Returns
    -------
    Callable
        ``paths(states, values) -> (x, last)`` for physical states ``(n, m)``
        and parameters ``(n, p)``. ``x`` ``(n, steps)`` is the normalized
        observation at the steps ``1..steps`` and ``last`` the final state.
    """
    names, index = tuple(ctx.spec.params), ctx.spec.observed_index

    def one(state, values):
        """Integrate one state."""
        params = {name: values[i] for i, name in enumerate(names)}
        step = make_flow_step(ctx.spec, params, ctx.interval)

        def body(s, _):
            """Take one step and read the observation."""
            s = step(s)
            return s, (s[index] - ctx.obs_mean) / ctx.obs_scale

        last, x = jax.lax.scan(body, state, None, length=steps)
        return x, last

    return jax.jit(jax.vmap(one))


def divergence_steps(gap: np.ndarray, tolerance: float) -> np.ndarray:
    """Return the first step at which ``|gap|`` exceeds the tolerance.

    ``gap`` has the steps ``1..H`` on its last axis. A gap that is not finite
    counts as an excess. A path that never exceeds the tolerance gets ``H``.
    """
    over = ~(np.abs(gap) <= tolerance)
    first = np.argmax(over, axis=-1) + 1
    return np.where(over.any(axis=-1), first, gap.shape[-1])


def window_designs(
    ctx: SystemContext, params: dict[str, float], fit: WindowFit
) -> tuple[np.ndarray, np.ndarray]:
    """Return the sensitivity of each window to its state and the parameters.

    Returns
    -------
    tuple[np.ndarray, np.ndarray]
        The change of the samples for a whitened change of the start state,
        ``(n, length, m)``, and for a relative change of each parameter,
        ``(n, length, p)``.
    """
    trace = make_trace(ctx, fit.length)
    dim, count = ctx.spec.dim, len(ctx.spec.params)
    values = parameter_values(ctx, params)
    d_state = jnp.concatenate(
        [jnp.asarray(ctx.unwhiten), jnp.zeros((dim, count))], axis=1
    )
    d_values = jnp.concatenate(
        [jnp.zeros((count, dim)), jnp.diag(values)], axis=1
    )
    run = jax.jit(jax.vmap(lambda s: trace(s, d_state, values, d_values)[1]))
    design = np.asarray(run(jnp.asarray(fit.states)))
    return design[:, :, :dim], design[:, :, dim:]


def misfit_allowance(
    d_state: np.ndarray, d_params: np.ndarray, draws: np.ndarray, noise: float
) -> float:
    """Return the misfit ratio that the parameter errors may add.

    A parameter error changes the window. The state fit absorbs the part in
    the span of ``d_state``, and the rest adds to the cost. The value is the
    95% quantile over the draws of the median over the windows.

    Parameters
    ----------
    d_state, d_params : np.ndarray
        The output of ``window_designs``.
    draws : np.ndarray
        Relative parameter errors, shape ``(k, p)``.
    noise : float
        Noise level ``rho``.
    """
    basis, _ = np.linalg.qr(d_state)
    inside = np.einsum("nti,ntp->nip", basis, d_params)
    left = d_params - np.einsum("nti,nip->ntp", basis, inside)
    cost = np.sum(np.einsum("ntp,kp->nkt", left, draws) ** 2, axis=2)
    free = d_state.shape[1] - d_state.shape[2]
    # ``misfit_ratio`` divides by the median that noise alone gives.
    unit = noise**2 * stats.chi2.median(free)
    return float(np.quantile(np.median(cost, axis=0) / unit, 0.95))


def predict_horizons(
    ctx: SystemContext,
    params: dict[str, float],
    fit: WindowFit,
    d_state: np.ndarray,
    draws: np.ndarray,
    noise: float,
    rng: np.random.Generator,
    steps: int,
    tolerance: float,
) -> Horizons:
    """Follow drawn start errors and parameter errors forward.

    Parameters
    ----------
    ctx : SystemContext
        The system. ``ctx.spec`` holds the believed vector field.
    params : dict[str, float]
        The parameters of the forecast.
    fit : WindowFit
        The fitted windows for these parameters.
    d_state : np.ndarray
        The first output of ``window_designs``.
    draws : np.ndarray
        Relative parameter errors, shape ``(k, p)``.
    noise : float
        Noise level ``rho``.
    rng : np.random.Generator
        Source of the start errors.
    steps : int
        Largest horizon.
    tolerance : float
        Error that ends a forecast (units of ``sigma_x``).
    """
    values = np.asarray(parameter_values(ctx, params))
    count, dim = fit.states.shape
    # With d_state = Q R, the covariance is noise^2 (R^T R)^-1, so a draw is
    # noise R^-1 z for a standard normal z.
    upper = np.linalg.qr(d_state, mode="r")
    normal = rng.standard_normal((count, dim, 1))
    shift = noise * np.linalg.solve(upper, normal)[:, :, 0]
    moved = fit.states + shift @ ctx.unwhiten.T

    def same(states: np.ndarray) -> np.ndarray:
        """Return the parameters, repeated for each state."""
        return np.broadcast_to(values, (len(states), len(values)))

    to_end = make_paths(ctx, fit.length - 1)
    ahead = make_paths(ctx, steps)
    end = np.asarray(to_end(fit.states, same(fit.states))[1])
    moved_end = np.asarray(to_end(moved, same(moved))[1])
    base = np.asarray(ahead(end, same(end))[0])
    start_gap = np.asarray(ahead(moved_end, same(end))[0]) - base
    start = float(np.median(divergence_steps(start_gap, tolerance)))

    used = min(STATES, count)

    def drawn(states: np.ndarray, change: np.ndarray) -> float:
        """Return the median horizon for one parameter error."""
        many = np.broadcast_to(values * (1.0 + change), (used, len(values)))
        gap = np.asarray(ahead(states[:used], many)[0]) - base[:used]
        return float(np.median(divergence_steps(gap, tolerance)))

    return Horizons(
        equation=np.array([drawn(end, change) for change in draws]),
        start=start,
        both=np.array([drawn(moved_end, change) for change in draws]),
    )


def assess(
    ctx: SystemContext,
    params: dict[str, float],
    windows: np.ndarray,
    segments: np.ndarray,
    noise: float,
    rng: np.random.Generator,
    steps: int,
    tolerance: float,
) -> Assessment:
    """Test the believed equations and state how far ahead they hold.

    Parameters
    ----------
    ctx, params, windows, segments, noise
        As in ``correction.diagnose``.
    rng : np.random.Generator
        Source of the drawn errors.
    steps : int
        Largest horizon.
    tolerance : float
        Error that ends a forecast (units of ``sigma_x``).
    """
    result = diagnose(ctx, params, windows, segments, noise)
    correction = result.correction or correct_parameters(
        ctx, params, segments, noise, model_orbit(ctx, params)
    )
    fit = result.windows
    if fit is None:
        return Assessment(CANNOT_TELL, result, correction, 0.0, None)
    final = params if result.verdict == ADEQUATE else correction.params
    # The covariance is relative to the believed parameters.
    ratio = np.asarray(parameter_values(ctx, params)) / np.asarray(
        parameter_values(ctx, final)
    )
    draws = ratio * rng.multivariate_normal(
        np.zeros(len(ratio)), np.asarray(correction.covariance), DRAWS
    )
    d_state, d_params = window_designs(ctx, final, fit)
    verdict, allowance = result.verdict, 0.0
    if verdict != ADEQUATE:
        allowance = misfit_allowance(d_state, d_params, draws, noise)
        accepted = result.ratio_after <= MISFIT_LIMIT + allowance
        verdict = CORRECTED if accepted else CANNOT_TELL
    if verdict == CANNOT_TELL:
        return Assessment(verdict, result, correction, allowance, None)
    horizons = predict_horizons(
        ctx, final, fit, d_state, draws, noise, rng, steps, tolerance
    )
    return Assessment(verdict, result, correction, allowance, horizons)
