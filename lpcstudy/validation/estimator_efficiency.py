"""Check that the state fit reaches the smallest error that theory allows.

The *Cramer-Rao bound* is the smallest error of an unbiased estimator. For the
state of a system it is ``rho nu``: the noise level ``rho`` times the factor
``nu`` of each state. Two checks of the validation gate use it (v3, section 6):

* V2 (:func:`check_cramer_rao`): least squares attains the bound at small
  noise.
* V7 (:func:`v7_efficiency`): the estimator of the study follows the bound
  over the noise sweep.
"""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass

import jax
import jax.numpy as jnp
import numpy as np

from lpc.conditions.observability import delay_map_forward, make_observability
from lpc.randomness import make_rng
from lpc.systems.orbits import make_flow_step
from lpcstudy.config import StudyConfig
from lpcstudy.data.context import SystemContext
from lpcstudy.hypotheses.criteria import bootstrap_statistic
from lpcstudy.records import Cell

# V7 band on the slope and on each efficiency, closed (v3, section 6;
# Methods v2, section M10; dimensionless).
V7_BAND = (0.9, 1.1)


def v7_noise_scaling(
    noise_cells: dict[float, Cell], config: StudyConfig
) -> dict:
    """Run check V7 on the cells of the noise sweep.

    Parameters
    ----------
    noise_cells : dict[float, Cell]
        Cells of the noise sweep, keyed by noise level (fraction of sigma_x).
        The cells hold the same test-sweep states at each level.
    config : StudyConfig
        Study configuration.
    """
    levels = sorted(noise_cells)
    deltas = np.column_stack(
        [noise_cells[r].splits["test"].moments.est_seed for r in levels]
    )
    first = noise_cells[levels[0]]
    return v7_efficiency(
        np.array(levels), deltas, first.oracles["test"].nu, config, first.system
    )


def v7_efficiency(
    levels: np.ndarray,
    deltas: np.ndarray,
    nu: np.ndarray,
    config: StudyConfig,
    system: str,
) -> dict:
    """Check that the estimator reaches the Cramer-Rao scaling (check V7).

    Two medians over the states must be in ``V7_BAND``: the slope of ``ln
    delta`` on ``ln rho``, and ``delta / (rho nu)`` at each level. The
    intervals are only reported. A state with a value that is not finite and
    positive is counted in ``n_nonfinite`` and kept as NaN, so V7 fails.

    Parameters
    ----------
    levels : np.ndarray
        Noise levels ``rho``, shape ``(L,)`` (fractions of sigma_x).
    deltas, nu : np.ndarray
        Root-mean-square whitened estimation error, shape ``(n, L)``, and
        oracle ``nu`` of each state, shape ``(n,)`` (dimensionless).
    """
    levels, deltas, nu = (
        np.asarray(a, dtype=float) for a in (levels, deltas, nu)
    )
    _check_shapes(levels, deltas, nu)
    bad = ~np.all(np.isfinite(deltas) & (deltas > 0), axis=1) | ~(
        np.isfinite(nu) & (nu > 0)
    )
    deltas = np.where(bad[:, None], np.nan, deltas)
    efficiency = deltas / (levels[None, :] * np.where(bad, np.nan, nu)[:, None])
    slope = _median_with_interval(
        _log_slopes(levels, deltas),
        config,
        make_rng(config.seed, system, "bootstrap", "V7", "slope"),
    )
    by_noise = {}
    for column, rho in zip(efficiency.T, levels):
        rng = make_rng(
            config.seed, system, "bootstrap", "V7", f"efficiency-{rho:g}"
        )
        by_noise[f"{rho:g}"] = _median_with_interval(column, config, rng)
    passes = {key: m.in_band for key, m in by_noise.items()}
    n_bad = int(bad.sum())
    return {
        "median_slope": slope.estimate,
        "ci": slope.interval,
        "threshold": list(V7_BAND),
        "slope_pass": slope.in_band,
        "efficiency_median_by_noise": {
            key: m.estimate for key, m in by_noise.items()
        },
        "efficiency_ci_by_noise": {
            key: m.interval for key, m in by_noise.items()
        },
        "efficiency_pass_by_noise": passes,
        "n_states": int(len(nu)),
        "n_nonfinite": n_bad,
        "n_dropped_resamples": {
            "slope": slope.n_dropped,
            "efficiency": {key: m.n_dropped for key, m in by_noise.items()},
        },
        "pass": bool(slope.in_band and all(passes.values()) and n_bad == 0),
    }


def _check_shapes(
    levels: np.ndarray, deltas: np.ndarray, nu: np.ndarray
) -> None:
    """Refuse arrays that do not agree, or fewer than two positive levels."""
    if (
        levels.ndim != 1
        or deltas.ndim != 2
        or deltas.shape[1] != len(levels)
        or nu.shape != (deltas.shape[0],)
    ):
        raise ValueError(
            f"V7 needs levels (L,), deltas (n, L), nu (n,); got "
            f"{levels.shape}, {deltas.shape}, {nu.shape}"
        )
    if len(np.unique(levels)) < 2 or not np.all(levels > 0):
        raise ValueError(
            f"V7 needs at least two distinct positive levels; got {levels}"
        )


def _log_slopes(levels: np.ndarray, deltas: np.ndarray) -> np.ndarray:
    """Return the least-squares slope of ``ln delta`` on ``ln rho``."""
    log_delta = np.log(deltas)
    centered = np.log(levels) - np.log(levels).mean()
    return (
        (log_delta - log_delta.mean(axis=1, keepdims=True))
        @ centered
        / np.sum(centered**2)
    )


@dataclass(frozen=True)
class _Median:
    """Hold a median over states with its reported interval.

    Attributes
    ----------
    estimate : float
        The median (dimensionless).
    interval : list[float]
        Lower and upper bound at 95 %.
    n_dropped : int
        NaN resamples that the interval dropped.
    """

    estimate: float
    interval: list[float]
    n_dropped: int

    @property
    def in_band(self) -> bool:
        """Return True if the median is in ``V7_BAND``. A NaN is not."""
        return bool(V7_BAND[0] <= self.estimate <= V7_BAND[1])


def _median_with_interval(
    values: np.ndarray, config: StudyConfig, rng: np.random.Generator
) -> _Median:
    """Return the median of ``values`` and its bootstrap interval.

    If a value is NaN, the median is NaN and no bootstrap runs.
    """
    if np.isnan(values).any():
        nan = float("nan")
        return _Median(float(np.median(values)), [nan, nan], 0)
    estimate, lower, upper, n_dropped = bootstrap_statistic(
        config, lambda idx: float(np.median(values[idx])), len(values), rng
    )
    return _Median(estimate, [lower, upper], int(n_dropped))


def check_cramer_rao(
    ctx: SystemContext,
    noise: float = 1e-4,
    n_states: int = 5,
    n_draws: int = 200,
    seed: int = 0,
) -> dict[str, float]:
    """Make sure that least squares attains ``rho^2 nu^2`` at small noise (V2).

    Parameters
    ----------
    noise : float, optional
        Small noise level ``rho`` (fraction of ``sigma_x``).
    n_states, n_draws : int, optional
        Number of test states, and of noise draws for each state.
    seed : int, optional
        Seed of the noise draws. It is the fixed literal 0 on purpose: the
        comparison must not move with the study seed, so it is outside
        ``make_rng``.

    Returns
    -------
    dict[str, float]
        Median, minimum and maximum over the states of the mean squared
        whitened error over ``rho^2 nu^2`` (dimensionless).
    """
    fit = _make_window_fit(ctx)
    rng = np.random.default_rng(seed)
    ratios = []
    for t in ctx.split_indices["test"][:n_states]:
        start, state = ctx.eval_states[t - ctx.history], ctx.eval_states[t]
        clean = fit.window(start)
        errors = []
        for _ in range(n_draws):
            target = clean + noise * rng.standard_normal(len(clean))
            estimate = fit.advance(_fit_start(fit, target, start))
            errors.append(np.sum((ctx.whiten @ (estimate - state)) ** 2))
        ratios.append(np.mean(errors) / (noise * fit.nu(start)) ** 2)
    return {
        "crlb_ratio_median": float(np.median(ratios)),
        "crlb_ratio_min": float(np.min(ratios)),
        "crlb_ratio_max": float(np.max(ratios)),
    }


@dataclass(frozen=True)
class _WindowFit:
    """Hold the compiled maps of the oldest state of a delay window.

    Attributes
    ----------
    window, jacobian : Callable
        Maps the state to the delay window, and to its Jacobian.
    advance : Callable
        Maps the state to the newest state of the window.
    nu : Callable
        Maps the state to its Cramer-Rao factor (dimensionless).
    """

    window: Callable[[np.ndarray], np.ndarray]
    jacobian: Callable[[np.ndarray], np.ndarray]
    advance: Callable[[np.ndarray], np.ndarray]
    nu: Callable[[np.ndarray], float]


def _make_window_fit(ctx: SystemContext) -> _WindowFit:
    """Compile the maps of :class:`_WindowFit` for one system."""
    step = make_flow_step(ctx.spec, ctx.spec.params, ctx.interval)
    index = ctx.spec.observed_index
    forward = delay_map_forward(
        step, index, ctx.obs_mean, ctx.obs_scale, ctx.delay, ctx.embed_dim
    )
    nu = make_observability(
        step, index, ctx.obs_scale, ctx.whiten, ctx.delay, ctx.embed_dim
    )
    window, jacobian = jax.jit(forward), jax.jit(jax.jacfwd(forward))
    advance = jax.jit(
        lambda s: jax.lax.fori_loop(0, ctx.history, lambda _, x: step(x), s)
    )
    return _WindowFit(
        window=lambda s: np.asarray(window(jnp.asarray(s))),
        jacobian=lambda s: np.asarray(jacobian(jnp.asarray(s))),
        advance=lambda s: np.asarray(advance(jnp.asarray(s))),
        nu=lambda s: float(nu(jnp.asarray(s[None, :]))[0]),
    )


def _fit_start(
    fit: _WindowFit, target: np.ndarray, start: np.ndarray
) -> np.ndarray:
    """Fit the oldest window state to ``target`` with three Gauss-Newton steps.

    The fit starts at the true state. No backward integration occurs.
    """
    estimate = start.copy()
    for _ in range(3):
        residual = target - fit.window(estimate)
        step = np.linalg.lstsq(fit.jacobian(estimate), residual, rcond=None)[0]
        estimate = estimate + step
    return estimate
