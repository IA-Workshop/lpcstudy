"""Measure the conditions and the errors that the error law relates."""

from __future__ import annotations

from collections.abc import Callable

import jax
import jax.numpy as jnp
import numpy as np

from lpc.alignment.arithmetic import ScreenSettings, to_host
from lpc.alignment.kernels import curvature_ratio, make_kernels
from lpc.conditions.instability import growth_exponent
from lpc.forecast.analog import AnalogLibrary, retrieval_spread
from lpc.forecast.setup import ForecastSetup
from lpc.signal.delay_vectors import delay_vectors
from lpc.state.estimator import StateEstimator
from lpc.state.fit_quality import gof_threshold
from lpcstudy.cells.study import Study
from lpcstudy.data.context import SystemContext
from lpcstudy.evaluation.library import build_library
from lpcstudy.evaluation.moments import ensemble_moments


def window_starts(estimator: StateEstimator, inputs: np.ndarray) -> np.ndarray:
    """Return the fitted window-start states of the estimator of PLP.

    This is one call of ``make_window_starts``, which has the details.
    """
    return make_window_starts(estimator)(inputs)


def make_window_starts(
    estimator: StateEstimator,
) -> Callable[[np.ndarray], np.ndarray]:
    """Compile the fit that gives the window-start states of PLP.

    ``StateEstimator.estimate_counted`` returns only the state at the end of
    the window. The geometry needs the state at the start. This function runs
    the same fit from the same starts and keeps the lowest cost.

    Parameters
    ----------
    estimator : StateEstimator
        Estimator with the starts ``"network"``, ``"pair"``, or both.

    Returns
    -------
    Callable[[np.ndarray], np.ndarray]
        Noisy normalized delay vectors ``(n, D)`` to states in physical units,
        ``(n, m)``.

    Raises
    ------
    ValueError
        If the estimator uses another start.
    """
    ctx = estimator.ctx
    for name in estimator.starts:
        if name not in ("network", "pair"):
            raise ValueError(f"no window start for the start {name!r}")
    refine = estimator.refinement().refine

    def fit(target: jnp.ndarray, starts: jnp.ndarray) -> jnp.ndarray:
        """Return the state of the lowest cost; a tie keeps the first."""
        finals, details = jax.vmap(refine, (0, None))(starts, target)
        return finals[jnp.argmin(details[0])]

    fit_all = jax.jit(jax.vmap(fit, (0, 1)))

    def start_states(inputs: np.ndarray) -> np.ndarray:
        """Fit each delay vector from every start."""
        guesses = [
            jnp.asarray(
                estimator.network.predict(jnp.asarray(inputs))
                if name == "network"
                else ctx.estimator_targets[estimator.pair_index(inputs)]
            )
            for name in estimator.starts
        ]
        fitted = fit_all(jnp.asarray(inputs), jnp.stack(guesses))
        return ctx.state_mean + np.asarray(fitted) @ np.asarray(ctx.unwhiten).T

    return start_states


def analog_parts(
    ctx: SystemContext,
    library: AnalogLibrary,
    times: np.ndarray,
    noise: float,
    draws: tuple[np.ndarray, np.ndarray],
    rows: np.ndarray,
) -> dict[str, np.ndarray]:
    """Return the starting error of CP, its two causes and their alignment.

    Parameters
    ----------
    ctx : SystemContext
        System context.
    library : AnalogLibrary
        Analog library.
    times : np.ndarray
        Time indices of the ``n`` states in the evaluation orbit.
    noise : float
        Noise level ``rho``.
    draws : tuple[np.ndarray, np.ndarray]
        Unit noise ``(n, M, D)`` of the forecasts, and independent unit noise
        ``(n, R, D)`` that measures the noise sensitivity.
    rows : np.ndarray
        Sensitivity of the observation to the whitened state, ``(n, nH, m)``.

    Returns
    -------
    dict[str, np.ndarray]
        ``start``: ``eps``, the root-mean-square offset over the forecast
        draws. ``quiet_start``: ``eps_0``. ``noise_sensitivity``: ``N`` from
        the independent draws. ``analog_aligned``, ``quiet_aligned`` and
        ``spread_aligned``, each ``(n, nH)``: the first-order forecast error
        of the offsets, of the noise-free offset, and of the spread of the
        analogs over the independent draws.
    """
    clean = delay_vectors(ctx.eval_clean, times, ctx.delay, ctx.embed_dim)
    truth = ctx.whiten_states(ctx.eval_states[times])

    def retrieve(unit: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        """Return the offsets and the delay vectors of the analogs."""
        noisy = (clean[:, None] + noise * unit).reshape(-1, ctx.embed_dim)
        found, _ = library.query(noisy, 1)
        states = ctx.whiten_states(ctx.library_states[found[:, 0]])
        shape = (*unit.shape[:2], -1)
        return (
            states.reshape(shape) - truth[:, None],
            library.analog_vectors(found).reshape(shape),
        )

    def forward(offsets: np.ndarray) -> np.ndarray:
        """Return the root-mean-square first-order forecast error."""
        ahead = np.einsum("nhi,nki->nkh", rows, offsets)
        return np.sqrt(np.mean(ahead**2, axis=1))

    offsets, _ = retrieve(draws[0])
    others, vectors = retrieve(draws[1])
    quiet, _ = retrieve(np.zeros((len(times), 1, ctx.embed_dim)))
    return {
        "start": np.sqrt(np.mean(np.sum(offsets**2, axis=2), axis=1)),
        "quiet_start": np.linalg.norm(quiet[:, 0], axis=1),
        "noise_sensitivity": retrieval_spread(vectors, noise),
        "analog_aligned": forward(offsets),
        "quiet_aligned": forward(quiet),
        "spread_aligned": forward(others - others.mean(axis=1, keepdims=True)),
    }


def measure_law(
    study: Study, setup: ForecastSetup, horizons: tuple[int, ...]
) -> tuple[dict[str, np.ndarray], dict]:
    """Measure the errors and the conditions of the test states.

    Parameters
    ----------
    study : Study
        The study. Its configuration sets the number of states, analogs and
        draws, and the seed.
    setup : ForecastSetup
        The forecasters of one system at one noise level.
    horizons : tuple[int, ...]
        Forecast horizons (steps), in increasing order.

    Returns
    -------
    tuple[dict[str, np.ndarray], dict]
        The arrays for each state (float64), and the counts of clipped errors,
        replacements and non-finite fits.
    """
    ctx, noise, config = setup.ctx, setup.noise, study.config
    window, last = config.steps_per_lyapunov, horizons[-1]
    lead = np.asarray(horizons)
    library = build_library(ctx, noise, config.core_library, last)
    unit = study.unit_noise(
        ctx, "test", "oracle", config.n_oracle_draws, ctx.embed_dim
    )
    spread = study.unit_noise(
        ctx, "test", "law-spread", config.n_oracle_draws, ctx.embed_dim
    )
    moments = ensemble_moments(setup, library, "test", unit, lead)

    # The cost of a good fit is rho^2 times chi^2 with D - m degrees.
    limit = noise**2 * gof_threshold(ctx.embed_dim - ctx.spec.dim)
    poor = ~(moments.lm_residual <= limit)

    times = ctx.split_indices["test"]
    old = ctx.eval_states[times - ctx.history]
    settings = ScreenSettings(
        noise=noise,
        library=config.core_library,
        horizons=tuple(sorted({window, *horizons})),
        precision="double",
    )
    kernels = make_kernels(ctx, settings)
    exact = to_host(kernels.geometry(jnp.asarray(old)))
    gain = np.linalg.norm(exact["rows"], axis=2)
    clean = delay_vectors(ctx.eval_clean, times, ctx.delay, ctx.embed_dim)
    guess = window_starts(setup.estimator, clean + noise * unit[:, 0])
    estimate = to_host(kernels.geometry(jnp.asarray(guess)))
    arrays = {
        "physics_error": np.sqrt(moments.sq_plp),
        "analog_error": np.sqrt(moments.sq_cp),
        "observability": exact["observability"],
        "gain": gain[:, lead],
        "growth": growth_exponent(gain[:, 1:], window),
        "physics_law": noise * exact["directional"][:, lead],
        "physics_at_estimate": noise * estimate["directional"][:, lead],
        "curvature": curvature_ratio(
            ctx, kernels, old, exact, noise, jnp.float64
        )[:, lead],
        **analog_parts(
            ctx, library, times, noise, (unit, spread), exact["rows"][:, lead]
        ),
    }
    counts = {
        "forecasts": int(unit.shape[0] * unit.shape[1] * len(horizons)),
        **(moments.clip_entries or {}),
        "fits": int(unit.shape[0] * unit.shape[1]),
        "poor_fits": int(np.sum(poor)),
        "states_with_poor_fit": int(np.sum(poor.any(axis=1))),
    }
    return arrays, counts
