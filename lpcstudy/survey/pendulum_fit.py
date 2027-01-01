"""Fit the ten pendulum constants to stored launches."""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass

import jax
import jax.numpy as jnp
import numpy as np

from lpc.randomness import make_rng
from lpcstudy.survey.pendulum import Launch, orbit

WINDOW = 195
"""Frames of one stored window. This is one Lyapunov time."""

WINDOWS = 240
POINTS = np.linspace(0, WINDOW, 33).round().astype(int)
ITERATIONS = 14
UNITS = np.array([10, 1, 700, 70, 0.3, 0.1, 1, 1, 0.01, 0.01])
"""Size of a step of one in each constant."""

LARGEST_START_STEP = np.array([0.02, 0.02, 0.5, 0.5])
"""Largest change of a start state in one step (rad, rad/s)."""

OUTLIER = 9.0
"""A window with more than this multiple of the median cost has no vote."""


@dataclass(frozen=True, slots=True)
class ConstantFit:
    """Hold fitted constants and the quality of the fit.

    ``misfit`` is the median reduced chi-square for the camera noise.
    ``left_out`` counts the outliers in the last step, and ``last_step`` is
    the largest change of a constant in it, in ``UNITS``.
    """

    constants: np.ndarray
    misfit: float
    left_out: int
    last_step: float


def fit_constants(launches: Sequence[Launch], seed: int) -> ConstantFit:
    """Fit the constants to random windows of the launches.

    Gauss-Newton steps change the constants and the start state of each
    window together. The first values come from the accelerations.
    """
    starts, readings, noise = draw_windows(
        launches, make_rng(seed, "pendulum", "fit-windows")
    )
    constants = jnp.array(constants_from_accelerations(launches))
    linearize = jax.jit(jax.vmap(_linearize, (0, None, 0, 0)))
    for _ in range(ITERATIONS):
        parts = linearize(starts, constants, readings, noise)
        kept = _inliers(parts[0])
        change, start_change = _joint_step(*parts, kept)
        constants = constants + UNITS * change
        starts = starts + start_change
    cost = (linearize(starts, constants, readings, noise)[0] ** 2).sum(1)
    freedom = readings.shape[1] - starts.shape[1]
    return ConstantFit(
        np.asarray(constants),
        float(jnp.median(cost)) / freedom,
        int((~kept).sum()),
        float(jnp.abs(change).max()),
    )


def draw_windows(launches: Sequence[Launch], rng: np.random.Generator):
    """Draw window starts, readings and noise (rad) from the launches."""
    edge = 40
    starts, readings, noise = [], [], []
    for index in rng.integers(0, len(launches), WINDOWS):
        launch = launches[index]
        first = rng.integers(edge, len(launch.angles) - WINDOW - edge)
        starts.append(launch.states[first])
        readings.append(launch.angles[first + POINTS].ravel())
        noise.append(np.tile(launch.camera_noise, len(POINTS)))
    return tuple(jnp.array(np.stack(x)) for x in (starts, readings, noise))


def constants_from_accelerations(launches: Sequence[Launch]) -> np.ndarray:
    """Estimate six constants from the accelerations. The others are 0."""
    states = np.concatenate([x.states[20:-20] for x in launches])
    turns = np.concatenate([x.accelerations[20:-20] for x in launches])
    angle_1, angle_2, speed_1, speed_2 = states.T
    cosine, sine = np.cos(angle_1 - angle_2), np.sin(angle_1 - angle_2)
    zero, slip = np.zeros_like(sine), speed_1 - speed_2
    first = [turns[:, 0], zero, np.sin(angle_1), zero, speed_1, slip]
    second = [zero, turns[:, 1], zero, np.sin(angle_2), zero, -slip]
    known = [
        cosine * turns[:, 1] + sine * speed_2**2,
        cosine * turns[:, 0] - sine * speed_1**2,
    ]
    matrix = np.concatenate([np.stack(first, 1), np.stack(second, 1)])
    found = np.linalg.lstsq(matrix, -np.concatenate(known), rcond=None)[0]
    return np.r_[found, np.zeros(len(UNITS) - len(found))]


def _linearize(start, constants, readings, noise):
    """Return the scaled residual and its derivatives for one window."""

    def residual(start, constants):
        """Return the weighted angle errors."""
        angles = orbit(start, constants, WINDOW)[POINTS, :2].ravel()
        return (angles - readings) / noise

    by_start, by_constants = jax.jacfwd(residual, (0, 1))(start, constants)
    return residual(start, constants), by_start, by_constants * UNITS


def _inliers(residuals: jnp.ndarray) -> jnp.ndarray:
    """Say which windows have a finite and not too large cost."""
    cost = (residuals**2).sum(1)
    return cost < OUTLIER * jnp.nanmedian(cost)


def _joint_step(residuals, by_start, by_constants, kept):
    """Solve one linear step. Each window has its own start state."""
    normal = jnp.einsum("nij,nik->njk", by_start, by_start)
    solve = jnp.linalg.solve(normal, jnp.swapaxes(by_start, 1, 2))
    # Remove from each window what a change of its start state explains.
    reduced = by_constants - by_start @ (solve @ by_constants)
    rest = residuals - jnp.einsum(
        "nij,njk,nk->ni", by_start, solve, residuals
    )
    weight = kept[:, None]
    change = jnp.linalg.lstsq(
        jnp.where(weight[..., None], reduced, 0).reshape(-1, len(UNITS)),
        -jnp.where(weight, rest, 0).ravel(),
    )[0]
    combined = residuals + by_constants @ change
    start_change = -jnp.einsum("njk,nk->nj", solve, combined)
    limit = LARGEST_START_STEP
    start_change = jnp.clip(jnp.nan_to_num(start_change), -limit, limit)
    return change, start_change
