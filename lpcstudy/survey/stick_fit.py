"""Fit the constants of the swinging sticks to stored clips."""

from __future__ import annotations

from collections.abc import Sequence

import jax
import jax.numpy as jnp
import numpy as np
from scipy.optimize import least_squares

from lpcstudy.survey.stick import (
    CONSTANTS,
    ERROR_SHAPES,
    FRAME_TIME,
    KNOTS,
    TORQUES,
    Clip,
    field,
    read_angles,
)

UNIFORM_STICKS = np.r_[5.4, -0.02, 0, -25, 0, -3, np.zeros(CONSTANTS - 6)]
"""First constants: uniform sticks of the published lengths, no friction."""

UNITS = np.r_[
    [5, 0.05, 1, 25, 0.1, 3],
    np.full(8, 0.05),
    np.ones(len(KNOTS)),
    np.full(2 * ERROR_SHAPES, 0.001),
]
"""Size of a step of one in each constant."""

LAGS = (24, 60)
"""Images over which the fit compares changes of speed (0.4 s and 1 s)."""

STRIDES = (5, 10)
"""Images between the starts of two changes, for each lag."""

SCALES = np.array([[0.015, 0.03], [0.022, 0.04]])
"""Usual error (rad/s) of a change of speed, for each lag and stick."""


def fit_constants(clips: Sequence[Clip]) -> np.ndarray:
    """Fit all constants to the changes of speed. Outliers count less.

    A weak penalty keeps each reading error near zero, within its unit.
    """
    states = [jnp.asarray(clip.states) for clip in clips]

    def residual(steps):
        """Return the scaled errors of all clips and the penalty."""
        errors = []
        for clip in states:
            pairs = _speed_changes(clip, steps * UNITS)
            for (seen, found), stride, scale in zip(
                pairs, STRIDES, SCALES, strict=True
            ):
                errors.append(((found - seen)[::stride] / scale).ravel())
        return jnp.concatenate([*errors, steps[TORQUES:]])

    found = least_squares(
        jax.jit(residual),
        UNIFORM_STICKS / UNITS,
        jac=jax.jit(jax.jacfwd(residual)),
        loss="soft_l1",
        f_scale=3,
        max_nfev=40,
    )
    return found.x * UNITS


def _speed_changes(states, constants):
    """Return measured and computed changes of speed for each lag.

    Both use states that are corrected for the reading errors.
    """

    def error(state):
        """Return the reading error of both angles."""
        return read_angles(state, constants) - state[:2]

    def correct(state):
        """Return the corrected state. Its error is of second order."""
        rate = field(state, constants)
        shift, turn = jax.jvp(error, (state,), (rate,))
        return state - jnp.concatenate([shift, turn])

    states = jax.vmap(correct)(states)
    turn = jax.vmap(field, (0, None))(states, constants)[:, 2:]
    sums = jnp.cumsum((turn[1:] + turn[:-1]) / 2 * FRAME_TIME, axis=0)
    sums = jnp.concatenate([jnp.zeros((1, 2)), sums])
    speeds = states[:, 2:]
    return [
        (speeds[lag:] - speeds[:-lag], sums[lag:] - sums[:-lag]) for lag in LAGS
    ]


def explained_changes(clips: Sequence[Clip], constants: np.ndarray):
    """Return the explained share of the 1 s speed changes of both sticks."""
    pairs = [
        _speed_changes(jnp.asarray(clip.states), jnp.asarray(constants))[-1]
        for clip in clips
    ]
    seen, found = [np.concatenate(x) for x in zip(*pairs, strict=True)]
    return 1 - ((seen - found) ** 2).sum(0) / ((seen - seen.mean(0)) ** 2).sum(
        0
    )
