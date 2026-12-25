"""Fit the constants of the swinging sticks to stored clips."""

from __future__ import annotations

from collections.abc import Sequence

import jax
import jax.numpy as jnp
import numpy as np
from scipy.optimize import least_squares

from lpcstudy.survey.stick import (
    FRAME_TIME,
    KNOTS,
    Clip,
    field,
    orbit,
)

UNIFORM_STICKS = np.r_[
    5.4, -0.02, 0, -25, 0, -3, np.zeros(8), np.zeros(len(KNOTS))
]
"""First constants: uniform sticks of the published lengths, no friction."""

UNITS = np.r_[5, 0.05, 1, 25, 0.1, 3, np.full(8, 0.05), np.ones(len(KNOTS))]
"""Size of a step of one in each constant."""

LAG = 6
"""Images over which the first fit compares changes of speed (0.1 s)."""

WINDOWS = (60, 156)
"""Images of one window in the two later fits."""

SCALES = (0.003, 0.01)
"""Angle errors (rad) from which a window counts less in these fits."""

ITERATIONS = 10


def fit_constants(clips: Sequence[Clip]) -> tuple[np.ndarray, float]:
    """Return the constants and the typical angle error (rad) of a window.

    The first fit matches changes of speed over 0.1 s. The later ones match
    whole windows, each with its own start state.
    """
    constants = _fit_speed_changes(clips)
    for frames, scale in zip(WINDOWS, SCALES, strict=True):
        constants, error = _fit_windows(clips, constants, frames, scale)
    return constants, error


def speed_changes(clip: Clip, constants: np.ndarray):
    """Return measured and computed speed changes over ``LAG`` images."""
    rates = jax.vmap(field, (0, None))(clip.states, jnp.asarray(constants))
    turn = rates[:, 2:]
    sums = jnp.cumsum((turn[1:] + turn[:-1]) / 2 * FRAME_TIME, axis=0)
    sums = jnp.concatenate([jnp.zeros((1, 2)), sums])
    speeds = clip.states[:, 2:]
    return speeds[LAG:] - speeds[:-LAG], sums[LAG:] - sums[:-LAG]


def _fit_speed_changes(clips: Sequence[Clip]) -> np.ndarray:
    """Fit the constants to the speed changes, with less vote for outliers."""

    def residual(steps):
        """Return the errors of all clips."""
        pairs = [speed_changes(clip, steps * UNITS) for clip in clips]
        return jnp.concatenate(
            [(found - seen)[::2].ravel() for seen, found in pairs]
        )

    found = least_squares(
        jax.jit(residual),
        UNIFORM_STICKS / UNITS,
        jac=jax.jit(jax.jacfwd(residual)),
        loss="soft_l1",
        f_scale=0.03,
        max_nfev=40,
    )
    return found.x * UNITS


def _fit_windows(clips, constants, frames: int, scale: float):
    """Fit constants and window starts together by damped Gauss-Newton."""
    angles, starts = _cut_windows(clips, frames)

    def residual(start, steps, seen):
        """Return the scaled angle errors of one window."""
        path = orbit(start, steps * UNITS, frames)[:, :2]
        return ((path - seen) / scale).ravel()

    def linearize(start, steps, seen):
        """Return the residual and its derivatives."""
        slopes = jax.jacfwd(residual, (0, 1))(start, steps, seen)
        return residual(start, steps, seen), *slopes

    many = jax.jit(jax.vmap(linearize, (0, None, 0)))
    errors = jax.jit(jax.vmap(residual, (0, None, 0)))

    def cost(starts, steps) -> float:
        """Return the sum of log(1 + r^2 / 9), which limits outliers."""
        total = jnp.log1p(errors(starts, steps, angles) ** 2 / 9).sum()
        return float(jnp.where(jnp.isfinite(total), total, jnp.inf))

    steps, damping = jnp.asarray(constants / UNITS), 1e-3
    best = cost(starts, steps)
    for _ in range(ITERATIONS):
        parts = many(starts, steps, angles)
        while damping < 1e6:
            start_change, change = _joint_step(*parts, damping)
            trial = cost(starts + start_change, steps + change)
            if trial < best:
                break
            damping *= 5
        else:
            break
        starts, steps = starts + start_change, steps + change
        gain, best, damping = 1 - trial / best, trial, damping / 5
        if gain < 1e-4:
            break
    left = errors(starts, steps, angles) * scale
    typical = float(jnp.median(jnp.sqrt((left**2).mean(axis=1))))
    return np.asarray(steps) * UNITS, typical


def _cut_windows(clips: Sequence[Clip], frames: int):
    """Return the angles and start states of half-overlapping windows."""
    angles, starts = [], []
    for clip in clips:
        for first in range(0, len(clip.angles) - frames, frames // 2):
            angles.append(clip.angles[first : first + frames + 1])
            starts.append(clip.states[first])
    return jnp.array(np.stack(angles)), jnp.array(np.stack(starts))


def _joint_step(residual, by_start, by_constants, damping: float):
    """Solve one linear step. Each window has its own start state."""
    weight = 1 / jnp.sqrt(1 + residual**2 / 9)
    residual = residual * weight
    by_start = by_start * weight[..., None]
    by_constants = by_constants * weight[..., None]
    normal = jnp.einsum("nij,nik->njk", by_start, by_start)
    solve = jnp.linalg.solve(normal, jnp.swapaxes(by_start, 1, 2))
    # Remove from each window what a change of its start state explains.
    reduced = by_constants - by_start @ (solve @ by_constants)
    rest = residual - jnp.einsum("nij,njk,nk->ni", by_start, solve, residual)
    square = jnp.einsum("nij,nik->jk", reduced, reduced)
    diagonal = jnp.diag(jnp.diag(square) + 1e-6)
    change = -jnp.linalg.solve(
        square + damping * diagonal, jnp.einsum("nij,ni->j", reduced, rest)
    )
    left = residual + by_constants @ change
    return -jnp.einsum("njk,nk->nj", solve, left), change


def explained_changes(clips: Sequence[Clip], constants: np.ndarray):
    """Return the explained share of the speed changes of both sticks."""
    pairs = [speed_changes(clip, constants) for clip in clips]
    seen, found = [np.concatenate(x) for x in zip(*pairs, strict=True)]
    return 1 - ((seen - found) ** 2).sum(0) / ((seen - seen.mean(0)) ** 2).sum(
        0
    )
