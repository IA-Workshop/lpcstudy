"""Hold the known errors of both forecasts, from which a weight is learned.

The fit of a weight needs past forecasts whose outcome is known. A simulation
of the equations gives them, or a stored record.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np


@dataclass
class ErrorMoments:
    """Hold the second moments of both forecast errors at each state.

    A moment is a mean over noisy repeats of one state. The shapes use ``n``
    states and ``nH`` horizons.
    """

    horizons: np.ndarray
    """Horizons, ``(nH,)`` (steps)."""

    sq_cp: np.ndarray
    """``E_C = E[e_C^2]``, ``(n, nH)`` (squared error units)."""

    sq_plp: np.ndarray
    """``E_P = E[e_P^2]``, ``(n, nH)`` (squared error units)."""

    cross: np.ndarray
    """``C = E[e_C e_P]``, ``(n, nH)`` (squared error units)."""


@dataclass
class ForecastErrors:
    """Hold the errors of single forecasts.

    The shapes use ``n`` states, ``E`` noisy repeats and ``nH`` horizons.
    """

    horizons: np.ndarray
    """Horizons (steps)."""

    cp_err: np.ndarray
    """CP errors against the noise-free truth, ``(n, E, nH)`` (sigma_x)."""

    plp_err: np.ndarray
    """PLP errors against the noise-free truth, ``(n, E, nH)`` (sigma_x)."""

    verify_noise: np.ndarray
    """Noise ``rho * z`` of the verifying observation, ``(n, E, nH)``."""
