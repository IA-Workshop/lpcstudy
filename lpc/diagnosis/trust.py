"""State how far ahead the equations can be trusted, and what ends a forecast.

Two errors are left after ``correction.diagnose`` accepts the equations. The
start state has an error from the noise of the window, and the parameters have
one from the noise of the library. Both grow, and the one that reaches the
tolerance first ends the forecast. ``assess`` draws both and follows them:

* the *equation horizon* of a parameter draw: when the drawn equations leave
  the corrected ones, from the same states (median over the states);
* the *start horizon*: when the forecasts from drawn start states leave those
  from the fitted ones, with the same equations;
* the *trust horizon*: a low quantile of the equation horizon, by default 5%.

None of this uses the true states or equations. It covers errors of the named
parameters only. Thus there is no statement if the verdict is "cannot tell".
"""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass, replace

import jax
import jax.numpy as jnp
import numpy as np
from scipy import stats

from lpc.diagnosis.correction import (
    ADEQUATE,
    CANNOT_TELL,
    CORRECTED,
    Diagnosis,
    ParameterFit,
    correct_parameters,
    diagnose,
)
from lpc.diagnosis.settings import DiagnosisSettings
from lpc.diagnosis.window_fit import (
    WindowFit,
    make_trace,
    make_window_fit,
    model_orbit,
    parameter_values,
    tangent_directions,
)
from lpc.signal.model import SignalModel
from lpc.systems.orbits import make_flow_step


@dataclass(frozen=True)
class Horizons:
    """Hold the predicted divergence times (steps)."""

    equation: np.ndarray
    """Equation horizon of each parameter draw."""

    start: float
    """Start horizon."""

    both: np.ndarray
    """Horizon of each parameter draw with the start errors added."""

    level: float = DiagnosisSettings.trust_level
    """Probability that the equation horizon is below the trust horizon."""

    @property
    def trust(self) -> float:
        """Return the trust horizon (steps)."""
        return float(np.quantile(self.equation, self.level))

    @property
    def equation_share(self) -> float:
        """Return the fraction of draws that the equations end first."""
        return float(np.mean(self.equation < self.start))


@dataclass(frozen=True)
class Assessment:
    """Hold the verdict with its range."""

    verdict: str
    """One of the verdicts of ``correction``."""

    diagnosis: Diagnosis
    """The verdict before the parameter errors are allowed for."""

    correction: ParameterFit
    """The parameter fit. If the believed equations are adequate, only its
    covariance is used, not its parameters."""

    allowance: float
    """Misfit ratio that the parameter errors may add after a correction.

    0 if no correction was needed."""

    horizons: Horizons | None
    """The predicted divergence times. None if the verdict is "cannot tell"."""


def make_paths(ctx: SignalModel, steps: int) -> Callable:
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
    ctx: SignalModel, params: dict[str, float], fit: WindowFit
) -> tuple[np.ndarray, np.ndarray]:
    """Return the sensitivity of each window to its state and the parameters.

    Returns
    -------
    tuple[np.ndarray, np.ndarray]
        The change of the samples for a whitened change of the start state,
        ``(n, length, m)``, and for a relative change of each parameter,
        ``(n, length, p)``.
    """
    trace, dim = make_trace(ctx, fit.length), ctx.spec.dim
    values = parameter_values(ctx, params)
    d_state, d_values = tangent_directions(ctx, values)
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
    ctx: SignalModel,
    params: dict[str, float],
    fit: WindowFit,
    draws: np.ndarray,
    noise: float,
    rng: np.random.Generator,
    steps: int,
    tolerance: float,
) -> Horizons:
    """Follow drawn start errors and parameter errors forward.

    Parameters
    ----------
    ctx, params
        The system with the believed vector field, and the parameters of the
        forecast.
    fit : WindowFit
        The fitted windows for these parameters.
    draws : np.ndarray
        Relative parameter errors, shape ``(k, p)``.
    noise, rng
        Noise level ``rho``, and the source of the synthetic noise.
    steps : int
        Largest horizon.
    tolerance : float
        Error that ends a forecast (units of ``sigma_x``).
    """
    values = np.asarray(parameter_values(ctx, params))
    same = np.broadcast_to(values, (len(fit.states), len(values)))
    end, moved_end = _window_ends(ctx, fit, same, noise, rng)
    ahead = make_paths(ctx, steps)
    base = np.asarray(ahead(end, same)[0])

    def horizon(states: np.ndarray, many: np.ndarray) -> float:
        """Return the median step at which the forecasts leave the base."""
        gap = np.asarray(ahead(states, many)[0]) - base
        return float(np.median(divergence_steps(gap, tolerance)))

    drawn = [np.broadcast_to(values * (1 + d), same.shape) for d in draws]
    return Horizons(
        equation=np.array([horizon(end, many) for many in drawn]),
        start=horizon(moved_end, same),
        both=np.array([horizon(moved_end, many) for many in drawn]),
    )


def _window_ends(
    ctx: SignalModel,
    fit: WindowFit,
    values: np.ndarray,
    noise: float,
    rng: np.random.Generator,
) -> tuple[np.ndarray, np.ndarray]:
    """Return the fitted states at the window end, and redrawn ones.

    A redrawn state comes from a new fit to the fitted orbit plus new noise.
    A draw from the linear covariance of the fit is not enough: the states that
    explain a long window lie on a curved valley, and a straight step leaves
    it. ``values`` ``(n, p)`` repeats the parameters for each window.
    """
    to_end = make_paths(ctx, fit.length - 1)
    later, end = map(np.asarray, to_end(fit.states, values))
    first = fit.states[:, ctx.spec.observed_index, None]
    window = np.hstack([(first - ctx.obs_mean) / ctx.obs_scale, later])
    synthetic = window + noise * rng.standard_normal(window.shape)
    # The fit starts at the state that made the window, so it ends in the
    # same valley. Jumps to a different valley are not part of the prediction.
    moved, _ = make_window_fit(ctx, fit.length)(
        fit.states, synthetic, jnp.asarray(values[0])
    )
    return end, np.asarray(to_end(moved, values)[1])


def assess(
    ctx: SignalModel,
    params: dict[str, float],
    windows: np.ndarray,
    segments: np.ndarray,
    noise: float,
    rng: np.random.Generator,
    steps: int,
    tolerance: float,
    settings: DiagnosisSettings = DiagnosisSettings(),
) -> Assessment:
    """Test the believed equations and state how far ahead they hold.

    Parameters
    ----------
    ctx, params, windows, segments, noise, settings
        As in ``correction.diagnose``.
    rng : np.random.Generator
        Source of the drawn errors.
    steps : int
        Largest horizon.
    tolerance : float
        Error that ends a forecast (units of ``sigma_x``).
    """
    result = diagnose(ctx, params, windows, segments, noise, settings)
    correction = result.correction or correct_parameters(
        ctx, params, segments, noise, model_orbit(ctx, params), settings
    )
    fit = result.windows
    if fit is None:
        return Assessment(CANNOT_TELL, result, correction, 0.0, None)
    final = params if result.verdict == ADEQUATE else correction.params
    draws = _draw_changes(
        correction,
        parameter_values(ctx, params) / parameter_values(ctx, final),
        rng,
        settings.draws,
    )
    verdict, allowance = result.verdict, 0.0
    if verdict != ADEQUATE:
        designs = window_designs(ctx, final, fit)
        allowance = misfit_allowance(*designs, draws, noise)
        accepted = result.ratio_after <= settings.misfit_limit + allowance
        verdict = CORRECTED if accepted else CANNOT_TELL
    if verdict == CANNOT_TELL:
        return Assessment(verdict, result, correction, allowance, None)
    horizons = predict_horizons(
        ctx, final, fit, draws, noise, rng, steps, tolerance
    )
    horizons = replace(horizons, level=settings.trust_level)
    return Assessment(verdict, result, correction, allowance, horizons)


def _draw_changes(
    correction: ParameterFit,
    ratio: np.ndarray,
    rng: np.random.Generator,
    count: int,
) -> np.ndarray:
    """Draw relative parameter errors from the covariance, ``(count, p)``.

    The covariance is relative to the believed parameters. ``ratio`` is the
    believed over the final parameters, so the draws are relative to those.
    """
    return np.asarray(ratio) * rng.multivariate_normal(
        np.zeros(len(ratio)), np.asarray(correction.covariance), count
    )
