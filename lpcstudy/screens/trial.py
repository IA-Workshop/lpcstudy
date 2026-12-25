"""Give both screens the same states, readings and fits.

``set_trial`` chooses the states and reads the library, ``noisy_queries`` draws
the readings, and ``fit_queries`` fits a start state to each reading.
"""

from __future__ import annotations

from dataclasses import dataclass

import jax.numpy as jnp
import numpy as np

from lpc.alignment.arithmetic import ScreenSettings
from lpc.alignment.kernels import Kernels
from lpc.signal.delay_vectors import delay_vectors
from lpcstudy.data.context import SystemContext


@dataclass(frozen=True)
class Trial:
    """Hold the evaluated states and the library of one screen.

    Attributes
    ----------
    ctx : SystemContext
        The true system.
    settings : ScreenSettings
        Size and precision of the screen.
    times : np.ndarray
        Time indices of the ``n`` evaluated states (steps).
    truth : np.ndarray
        Noise-free observations at horizons ``0..last``, ``(n, last + 1)``.
    library : np.ndarray
        Time indices of the analogs (steps).
    noisy : np.ndarray
        The library observations with noise, in units of ``sigma_x``.
    """

    ctx: SystemContext
    settings: ScreenSettings
    times: np.ndarray
    truth: np.ndarray
    library: np.ndarray
    noisy: np.ndarray

    @property
    def last(self) -> int:
        """Return the largest horizon (steps)."""
        return self.settings.horizons[-1]

    @property
    def window_starts(self) -> np.ndarray:
        """Return the true states at the start of each reading window."""
        return self.ctx.eval_states[self.times - self.ctx.history]


@dataclass(frozen=True)
class Fits:
    """Hold the fits of the physics forecaster to ``q`` readings.

    Attributes
    ----------
    analogs : np.ndarray
        Time indices of the nearest analogs, nearest first, ``(q, k)``.
    starts : jnp.ndarray
        Fitted states at the start of the window.
    unmoved : int
        Number of fits that accepted no step. Such a fit is a sign of a
        failure, not of a good start.
    """

    analogs: np.ndarray
    starts: jnp.ndarray
    unmoved: int


def set_trial(
    ctx: SystemContext, settings: ScreenSettings, split: str
) -> Trial:
    """Choose the evaluated states and read the library with noise."""
    last = settings.horizons[-1]
    times = ctx.split_indices[split]
    return Trial(
        ctx=ctx,
        settings=settings,
        times=times,
        truth=ctx.eval_clean[times[:, None] + np.arange(last + 1)],
        library=ctx.library_admissible(settings.library, last),
        noisy=ctx.library_clean + settings.noise * ctx.library_unit_noise,
    )


def clean_queries(trial: Trial) -> np.ndarray:
    """Return the noise-free delay vectors of the states, ``(n, D)``."""
    ctx = trial.ctx
    return delay_vectors(ctx.eval_clean, trial.times, ctx.delay, ctx.embed_dim)


def noisy_queries(trial: Trial, rng: np.random.Generator) -> np.ndarray:
    """Return the delay vectors with noise, ``(draws, n, D)``.

    Both screens pass a generator with the label ``screen-noise``, so their
    start errors can be compared state by state.
    """
    clean = clean_queries(trial)
    draw = rng.standard_normal((trial.settings.draws, *clean.shape))
    return clean + trial.settings.noise * draw


def fit_queries(trial: Trial, kernels: Kernels, queries: jnp.ndarray) -> Fits:
    """Fit a window-start state to each query, from its nearest analogs.

    Parameters
    ----------
    trial : Trial
        The states and the library.
    kernels : Kernels
        The compiled functions of the believed equations.
    queries : jnp.ndarray
        Delay vectors ``(q, D)``. Their type sets the type of the fit.
    """
    ctx = trial.ctx
    keys = delay_vectors(trial.noisy, trial.library, ctx.delay, ctx.embed_dim)
    found = np.asarray(
        kernels.nearest(queries, jnp.asarray(keys, queries.dtype))
    )
    analogs = trial.library[found]
    starts = ctx.library_states[analogs - ctx.history]
    fitted, accepted = kernels.fit(queries, jnp.asarray(starts, queries.dtype))
    return Fits(analogs, fitted, int(np.sum(np.asarray(accepted) == 0)))
