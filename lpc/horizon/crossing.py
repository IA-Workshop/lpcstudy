"""Find how long a forecast stays inside a tolerance."""

from __future__ import annotations

import numpy as np


def characteristic_horizon(
    mse: np.ndarray, horizons: np.ndarray, noise: float, theta: float
) -> tuple[np.ndarray, np.ndarray]:
    """Return the first horizon at which the RMS error exceeds ``theta``.

    The root-mean-square (RMS) error is against the noisy truth. Thus the
    function adds the verification noise in quadrature to the expected
    squared error. A state with an error that never exceeds ``theta`` is
    *censored*: its horizon is only known to be at least ``H_max``.

    Parameters
    ----------
    mse : np.ndarray
        Expected squared error against the noise-free truth, shape
        ``(n, nH)``, on the horizons ``1..H_max`` (squared units of
        ``sigma_x``).
    horizons : np.ndarray
        Horizons ``1..H_max`` (steps).
    noise : float
        Verification-noise level ``rho`` (fraction of ``sigma_x``).
    theta : float
        Tolerance (fraction of ``sigma_x``).

    Returns
    -------
    tuple[np.ndarray, np.ndarray]
        Horizon in steps (``H_max`` if censored), and the event indicator.

    Raises
    ------
    ValueError
        If the horizons are not ``1..H_max``.
    """
    if not np.array_equal(horizons, np.arange(1, len(horizons) + 1)):
        raise ValueError("characteristic horizon needs horizons 1..H_max")
    exceed = np.sqrt(mse + noise**2) > theta
    event = exceed.any(axis=1)
    first = np.where(event, exceed.argmax(axis=1) + 1, len(horizons))
    return first, event


def realized_horizon(
    errors: np.ndarray, horizons: np.ndarray, theta: float
) -> tuple[np.ndarray, np.ndarray]:
    """Return the first horizon at which a realized error exceeds ``theta``.

    A *realized* error is the actual forecast error against the noisy
    truth, not an expected error. A path with an error that never exceeds
    ``theta`` is censored.

    Parameters
    ----------
    errors : np.ndarray
        Realized errors against the noisy truth, shape ``(..., nH)``, on
        the horizons ``1..H_max`` (fractions of ``sigma_x``).
    horizons : np.ndarray
        Horizons ``1..H_max`` (steps). Only the length is used.
    theta : float
        Tolerance (fraction of ``sigma_x``).

    Returns
    -------
    tuple[np.ndarray, np.ndarray]
        First-passage horizon in steps (``H_max`` if censored), and the
        event indicator.
    """
    exceed = np.abs(errors) > theta
    event = exceed.any(axis=-1)
    first = np.where(event, exceed.argmax(axis=-1) + 1, len(horizons))
    return first, event
