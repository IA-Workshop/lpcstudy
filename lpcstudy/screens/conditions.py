"""Screen how much of the forecast error the conditions explain.

``docs/screens.md`` describes the measured quantities and the precision modes.
"""

from __future__ import annotations

import jax.numpy as jnp
import numpy as np

from lpc.alignment.arithmetic import ScreenSettings, real_type, to_host
from lpc.alignment.kernels import (
    Kernels,
    check_device,
    curvature_ratio,
    make_kernels,
    rms,
)
from lpc.conditions.instability import growth_exponent
from lpc.randomness import make_rng
from lpcstudy.data.context import SystemContext
from lpcstudy.screens.condition_scores import score_horizon
from lpcstudy.screens.tables import at_horizon, keep_horizons
from lpcstudy.screens.trial import (
    Fits,
    Trial,
    fit_queries,
    noisy_queries,
    set_trial,
)


def screen_system(
    ctx: SystemContext, seed: int, settings: ScreenSettings, split: str = "test"
) -> tuple[dict, dict[str, np.ndarray]]:
    """Run one screen and score the conditions.

    Parameters
    ----------
    ctx : SystemContext
        The system, with a library of at least ``settings.library`` states.
    seed : int
        Master seed of the reading noise.
    settings : ScreenSettings
        Size and precision of the screen.
    split : str
        The split of ``ctx`` that gives the evaluated states.

    Returns
    -------
    tuple[dict, dict[str, np.ndarray]]
        The scores with the count of dropped states, and the arrays for each
        state from which they come.
    """
    check_device()
    kernels = make_kernels(ctx, settings)
    trial = set_trial(ctx, settings, split)
    rng = make_rng(seed, ctx.spec.name, "screen-noise")
    queries = noisy_queries(trial, rng).reshape(-1, ctx.embed_dim)
    real = real_type(settings.precision)
    fits = fit_queries(trial, kernels, jnp.asarray(queries, real))
    old = jnp.asarray(trial.window_starts, _state_type(settings.precision))
    geometry = to_host(kernels.geometry(old))
    arrays = keep_horizons(
        _geometry_arrays(trial, kernels, geometry)
        | _physics_arrays(trial, kernels, fits)
        | _analog_arrays(trial, fits, geometry["rows"]),
        settings.horizons,
    )
    return _score_screen(trial, fits, arrays), arrays


def _state_type(precision: str) -> jnp.dtype:
    """Return the type of the true states on the device.

    In the paired mode the device splits each float64 state into a pair. That
    transfer is the only float64 value on the device.
    """
    return jnp.float32 if precision == "single" else jnp.float64


def _geometry_arrays(
    trial: Trial, kernels: Kernels, geometry: dict[str, np.ndarray]
) -> dict[str, np.ndarray]:
    """Return the conditions of each state from its true geometry."""
    settings = trial.settings
    gain = np.linalg.norm(geometry["rows"], axis=2)
    window = min(settings.window, trial.last)
    return {
        "observability": geometry["observability"],
        "gain": gain,
        "growth": growth_exponent(gain[:, 1:], window),
        "physics_directional": settings.noise * geometry["directional"],
        "curvature": curvature_ratio(
            trial.ctx,
            kernels,
            trial.window_starts,
            geometry,
            settings.noise,
            _state_type(settings.precision),
        ),
    }


def _physics_arrays(
    trial: Trial, kernels: Kernels, fits: Fits
) -> dict[str, np.ndarray]:
    """Return the error of the physics forecaster and its own prediction.

    The prediction is the geometry at the estimate of the first noise draw. It
    uses no true state.
    """
    count = len(trial.times)
    paths = np.asarray(kernels.paths(fits.starts), np.float64)
    paths = paths.reshape(trial.settings.draws, count, -1)
    guess = to_host(kernels.geometry(fits.starts[:count]))
    return {
        "physics_error": rms(paths - trial.truth),
        "physics_directional_guess": trial.settings.noise
        * guess["directional"],
    }


def _analog_arrays(
    trial: Trial, fits: Fits, rows: np.ndarray
) -> dict[str, np.ndarray]:
    """Return the error of the analog forecaster and its predicted sizes.

    The *mismatch* is the root-mean-square distance from the state to its
    analog (whitened units). ``rows`` is the sensitivity of the observation.
    """
    ctx, shape = trial.ctx, (trial.settings.draws, len(trial.times), -1)
    nearest = fits.analogs[:, 0]
    paths = trial.noisy[nearest[:, None] + np.arange(trial.last + 1)]
    offset = (
        ctx.whiten_states(ctx.library_states[nearest]).reshape(shape)
        - ctx.whiten_states(ctx.eval_states[trial.times])[None]
    )
    return {
        "analog_error": rms(paths.reshape(shape) - trial.truth),
        "mismatch": np.sqrt(np.mean(np.sum(offset**2, axis=2), axis=0)),
        "analog_directional": rms(np.einsum("nhi,kni->knh", rows, offset)),
    }


def _score_screen(
    trial: Trial, fits: Fits, arrays: dict[str, np.ndarray]
) -> dict:
    """Score each horizon, and count the fits that never moved."""
    settings = trial.settings
    return {
        "system": trial.ctx.spec.name,
        "precision": settings.precision,
        "states": len(trial.times),
        "fits": len(fits.analogs),
        "fits_without_step": fits.unmoved,
        "horizons": {
            str(h): score_horizon(at_horizon(arrays, j), h, settings.noise)
            for j, h in enumerate(settings.horizons)
        },
    }
