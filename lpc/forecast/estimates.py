"""Estimate the four conditions of a moment from its signal alone."""

from __future__ import annotations

from dataclasses import dataclass

import jax.numpy as jnp
import numpy as np

from lpc.conditions.instability import growth_exponent
from lpc.floors import TINY
from lpc.forecast.analog import AnalogLibrary, retrieval_spread
from lpc.forecast.setup import ForecastSetup


@dataclass
class ConditionEstimates:
    """Hold the four conditions, as a forecaster in use can know them.

    The shapes use ``n`` moments and ``E`` noisy copies of each. A single
    measured signal has ``E = 1``.
    """

    distance: np.ndarray
    """Recurrence distance ``R``, ``(n, E)``."""

    est_nu: np.ndarray
    """Observability factor ``nu(s_hat)`` at the estimate, ``(n, E)``."""

    growth_proxy: np.ndarray
    """Growth rate ``Lambda_hat`` of the model at ``s_hat`` (1/step)."""

    noise_sens: np.ndarray
    """Deployable noise sensitivity ``N_hat``, ``(n, E)``."""


def noise_sensitivity(
    setup: ForecastSetup,
    library: AnalogLibrary,
    inputs: np.ndarray,
    unit: np.ndarray,
) -> np.ndarray:
    """Return the noise sensitivity ``N_hat`` of each delay vector, (n, E).

    This is a parametric bootstrap. It adds new noise to each observed delay
    vector of ``inputs``, ``(n, E, D)``, and repeats the search for its
    analog. ``unit`` holds the standard-normal noise, ``(n, E, K, D)``.
    """
    perturbed = inputs[:, :, None, :] + setup.noise * unit
    found, _ = library.query(
        perturbed.reshape(-1, perturbed.shape[-1]), setup.n_analogs
    )
    vectors = library.analog_vectors(found).reshape(perturbed.shape)
    return retrieval_spread(vectors, setup.noise)


@dataclass(frozen=True)
class ModelGrowth:
    """Hold the error growth of the model from ``N`` states."""

    gains: np.ndarray
    """Gains ``g_H`` for ``H = 1, 2, ...``, ``(N, steps)``, all finite."""

    rate: np.ndarray
    """Growth rate ``Lambda_hat`` over the window, ``(N,)`` (1/step)."""

    replaced: np.ndarray
    """True where a gain was not finite, ``(N,)``."""

    floored: np.ndarray
    """True where a gain met the floor under the logarithm, ``(N,)``."""


def model_growth(
    setup: ForecastSetup, states: np.ndarray, steps: int, window: int
) -> ModelGrowth:
    """Compute the gains and the growth rate of the model at ``states``.

    ``states`` are physical states, ``(N, m)``. ``steps`` is the largest
    horizon of the gains and ``window`` the window of the rate (steps).
    """
    amplify = setup.amplification(max(steps, window))
    gains, replaced, floored = sanitize_gains(
        np.asarray(amplify(jnp.asarray(states))), window
    )
    rate = growth_exponent(gains, window)
    return ModelGrowth(gains, rate, replaced, floored)


def sanitize_gains(
    gains: np.ndarray, window: int
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Replace the non-finite gains of the evaluation draws and flag them.

    ``gains`` holds ``g_H`` of ``N`` draws, ``(N, amp_steps)``. NaN and
    ``+inf`` become ``1e300``.

    Returns
    -------
    clean : np.ndarray
        Gains after the replacement.
    replaced : np.ndarray
        Boolean, ``(N,)``: a gain of the draw is not finite. The counter is
        ``gain_replacements``.
    floored : np.ndarray
        Boolean, ``(N,)``: after the replacement, a gain of the first
        ``window`` horizons is below ``1e-300``, the floor under the
        logarithm in ``growth_exponent``. The counter is ``gain_floor``.
    """
    replaced = ~np.isfinite(gains).all(axis=1)
    clean = np.nan_to_num(gains, nan=1e300, posinf=1e300)
    floored = (clean[:, :window] < TINY).any(axis=1)
    return clean, replaced, floored
