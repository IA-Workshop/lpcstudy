"""Forecast stick 2 from noisy readings, and repair one cause at a time."""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass
from functools import partial

import jax
import jax.numpy as jnp
import numpy as np
from scipy.spatial import cKDTree
from scipy.stats import chi2

from lpc.randomness import make_rng
from lpcstudy.survey.stick import FRAME_TIME, Clip, orbit, read_angles
from lpcstudy.survey.stick_theory import (
    HORIZON,
    PRESENT,
    READING_FRAMES,
    SPREAD,
    TARGET,
    Theory,
    linear_theory,
)

STATES = 6
"""Test states of one clip."""

DRAWS = 40
CAMERA_NOISE = np.array([0.0002, 0.0004])
"""Independent noise of each angle in the images (rad)."""

PLANS = (((3, 8), (5, 8), (7, 20)), ((7, 20),))
"""Readings that each stage of a fit uses, and its steps.

A fast motion has many wrong minima. Each first guess is tried in two ways:
with the readings added in stages, and with all readings at once.
"""

LONGER = ((7, 150),)
"""Plan that continues a fit whose last step still lowered the cost."""

FINISHED = 1e-6
"""Largest relative decrease of the cost in the last step of a finished fit."""

BATCH = 16
LIBRARY_STRIDE = 4
NEIGHBORS = 2


@dataclass(frozen=True, slots=True)
class ClipResult:
    """Hold the errors (rad) of one clip, one row for each test state.

    ``errors`` are signed, one for each draw. ``law``, ``push`` and
    ``growth`` are predictions at the fitted state of the first draw, and
    ``factors`` are the size, gain and alignment there. ``clean_error`` has
    no added noise, and ``exact_errors`` have the computed motion in place of
    the film. ``amplified`` has the error of the first draw's theory as it is
    and with the size, gain or alignment set to its typical value.
    """

    errors: np.ndarray
    misfit: np.ndarray
    law: np.ndarray
    push: np.ndarray
    growth: np.ndarray
    factors: np.ndarray
    clean_error: np.ndarray
    exact_errors: np.ndarray
    amplified: np.ndarray
    unfinished_fits: int

    def size(self) -> np.ndarray:
        """Return the root-mean-square error over all draws but the first."""
        return np.sqrt((self.errors[:, 1:] ** 2).mean(axis=1))

    def exact_size(self) -> np.ndarray:
        """Return the same with the computed motion as the truth."""
        return np.sqrt((self.exact_errors[:, 1:] ** 2).mean(axis=1))


class Library:
    """Hold stored readings and the states at which they started."""

    def __init__(self, clips: Sequence[Clip]) -> None:
        """Cut the clips into windows."""
        readings, states = [], []
        for clip in clips:
            last = len(clip.angles) - PRESENT
            first = np.arange(0, last, LIBRARY_STRIDE)
            readings.append(clip.angles[first[:, None] + READING_FRAMES])
            states.append(clip.states[first])
        table = np.concatenate(readings)
        self.states = np.concatenate(states)
        self.tree = cKDTree(_features(table.reshape(len(table), -1)))

    def starts(self, readings: np.ndarray) -> np.ndarray:
        """Return three first guesses of the state for each reading.

        Two are the nearest stored states, on the same turn. One takes the
        speeds from a cubic through the readings.
        """
        nearest = self.tree.query(_features(readings), k=NEIGHBORS)[1]
        states = self.states[nearest].copy()
        gap = readings[:, None, :2] - states[..., :2]
        states[..., :2] += 2 * np.pi * np.round(gap / (2 * np.pi))
        times = READING_FRAMES * FRAME_TIME
        powers = np.linalg.pinv(np.vander(times, 4, increasing=True))
        angles = readings.reshape(len(readings), -1, 2)
        cubic = np.einsum("pr,nra->npa", powers[:2], angles)
        return np.concatenate(
            [states, cubic.reshape(len(readings), 1, 4)], axis=1
        )


def _features(readings: np.ndarray) -> np.ndarray:
    """Return the cosine and sine of each angle, and the turns between them.

    The turns separate motions that show the same angles at other speeds.
    """
    turns = readings[:, 2:] - readings[:, :-2]
    return np.concatenate([np.cos(readings), np.sin(readings), turns], axis=1)


def test_frames(clip: Clip) -> np.ndarray:
    """Return the first reading of the evenly spaced test states."""
    last = len(clip.angles) - 1 - TARGET
    return np.linspace(0, last, STATES).astype(int)


def usual_moment(
    clips: Sequence[Clip], constants: np.ndarray, noise: float
) -> tuple[np.ndarray, float]:
    """Return the median size, gain and alignment, and the median law (rad).

    They come from the filmed states, not from forecasts.
    """
    states = np.concatenate([x.states[test_frames(x)] for x in clips])
    theory = linear_theory(states, constants, np.hypot(noise, CAMERA_NOISE))
    return np.median(theory.factors(), axis=0), float(np.median(theory.law))


def forecast_clip(
    clip: Clip,
    library: Library,
    constants: np.ndarray,
    *,
    seed: int,
    noise: float,
    typical: np.ndarray,
) -> ClipResult:
    """Forecast from each test state of a clip, with and without repairs.

    ``noise`` is the added noise of each reading (rad). ``typical`` holds the
    usual size, gain and alignment, from clips other than this one.
    """
    rng = make_rng(seed, "stick", "readings", noise)
    first = test_frames(clip)
    film = clip.angles[first[:, None] + READING_FRAMES].reshape(STATES, -1)
    target = clip.angles[first + TARGET, 1]
    scale = np.hypot(noise, CAMERA_NOISE)
    clean, _, _ = fit_states(film, library, constants, CAMERA_NOISE)
    motion = run(clean, constants, TARGET)
    shown = np.asarray(read_angles(motion, constants))
    exact = shown[:, READING_FRAMES].reshape(STATES, -1)
    added = rng.normal(size=(STATES, DRAWS, film.shape[1]))

    def forecast(truth, sizes, target):
        """Return the errors, the states and the misfits of all draws."""
        readings = truth[:, None] + added * np.tile(sizes, len(READING_FRAMES))
        states, cost, step = fit_states(
            readings.reshape(-1, film.shape[1]), library, constants, scale
        )
        ends = read_angles(run(states, constants, TARGET)[:, -1], constants)
        ends = np.asarray(ends)[:, 1].reshape(STATES, DRAWS)
        misfit = cost / chi2.median(film.shape[1] - 4)
        return (
            wrap(ends - target[:, None]),
            states.reshape(STATES, DRAWS, 4)[:, 0],
            misfit.reshape(STATES, DRAWS),
            int((step > FINISHED).sum()),
        )

    errors, fitted, misfit, unfinished = forecast(
        film, np.full(2, noise), target
    )
    theory = linear_theory(fitted, constants, scale)
    future = clip.angles[first[:, None] + np.arange(PRESENT, TARGET + 1), 1]
    return ClipResult(
        errors,
        misfit,
        theory.law,
        theory.push,
        theory.growth,
        theory.factors(),
        np.abs(wrap(shown[:, -1, 1] - target)),
        forecast(exact, scale, shown[:, -1, 1])[0],
        repair_amplifiers(
            theory, motion[:, PRESENT], constants, future, typical, rng
        ),
        unfinished,
    )


def fit_states(readings, library: Library, constants, scale):
    """Fit the state at the first reading by damped least squares.

    Each fit runs from all first guesses in both ways and keeps the lowest
    cost. A fit that is not finished continues. The last value is the relative
    decrease of the cost in the last step.
    """
    problem = (
        jnp.asarray(readings),
        jnp.asarray(constants),
        jnp.asarray(np.tile(scale, len(READING_FRAMES))),
    )
    starts = jnp.asarray(library.starts(readings))
    tried = [_fit_all(plan, starts, *problem) for plan in PLANS]
    states, costs, gains = [
        np.concatenate(x, axis=1) for x in zip(*tried, strict=True)
    ]
    best = (np.arange(len(costs)), np.nanargmin(costs, axis=1))
    states, costs, gains = states[best], costs[best], gains[best]
    late = np.flatnonzero(gains > FINISHED)
    for part in np.split(late, range(BATCH, len(late), BATCH)):
        if len(part) == 0:
            continue
        # A fixed number of rows needs only one compilation.
        rows = np.resize(part, BATCH)
        more = _fit_all(
            LONGER, states[rows, None], problem[0][rows], *problem[1:]
        )
        states[rows], costs[rows], gains[rows] = [
            np.asarray(x)[:, 0] for x in more
        ]
    return states, costs, gains


@partial(jax.jit, static_argnums=0)
def _fit_all(plan, starts, readings, constants, scales):
    """Fit all readings from all their guesses with one plan."""

    def fit(start, reading):
        """Fit one reading from one guess."""
        return _fit_one(plan, start, reading, constants, scales)

    return jax.vmap(jax.vmap(fit, (0, None)))(starts, readings)


def _fit_one(plan, start, reading, constants, scales):
    """Return the fitted state, its cost and the last relative decrease."""
    state = start
    for count, steps in plan:
        frames, size = READING_FRAMES[:count], 2 * count

        def residual(state, frames=frames, size=size):
            """Return the weighted errors of the first readings."""
            path = orbit(state, constants, int(frames[-1]))
            shown = read_angles(path[frames], constants)
            error = shown.ravel() - reading[:size]
            return error / scales[:size]

        improve = partial(_improve, residual)
        (state, _), gains = jax.lax.scan(
            improve, (state, 1e-2), None, length=steps
        )
    return state, (residual(state) ** 2).sum(), gains[-1]


def _improve(residual, carry, _):
    """Take one damped step and keep it if the cost falls."""
    state, damping = carry
    now, slope = residual(state), jax.jacfwd(residual)(state)
    normal = slope.T @ slope
    damped = normal + damping * jnp.diag(jnp.diag(normal))
    trial = state - jnp.linalg.solve(damped, slope.T @ now)
    cost, new = (now**2).sum(), (residual(trial) ** 2).sum()
    better = new < cost
    state = jnp.where(better, trial, state)
    damping = jnp.where(better, damping / 5, damping * 5)
    return (state, damping), jnp.where(better, (cost - new) / cost, 0.0)


def run(states: np.ndarray, constants: np.ndarray, frames: int) -> np.ndarray:
    """Return the motion from each state."""
    paths = _run_all(jnp.asarray(states), jnp.asarray(constants), frames)
    return np.asarray(paths)


@partial(jax.jit, static_argnums=2)
def _run_all(states, constants, frames: int):
    """Return the motion from all states."""
    return jax.vmap(orbit, (0, None, None))(states, constants, frames)


def repair_amplifiers(
    theory: Theory,
    present: np.ndarray,
    constants: np.ndarray,
    future: np.ndarray,
    typical: np.ndarray,
    rng: np.random.Generator,
) -> np.ndarray:
    """Return the error against the film with one factor made typical.

    The columns are no repair, then a repair of size, gain and alignment. The
    start error is drawn from the theory. A shorter forecast repairs the gain.
    A factor that is already below its typical value stays.
    """
    size, gain, alignment = theory.factors().T
    root = np.linalg.cholesky(theory.present)
    drawn = np.einsum("nij,ndj->ndi", root, rng.normal(size=(STATES, DRAWS, 4)))
    smaller = np.minimum(1, typical[0] / size)[:, None, None] * drawn
    # Turn the error: shrink its sensitive part and keep its total size.
    axis = theory.rows[:, -1] / gain[:, None]
    along = np.einsum("ni,nij,nj->n", axis, theory.present, axis)
    shrink = np.minimum(1, typical[2] / alignment)
    grow = np.sqrt((size**2 - along * shrink**2) / (size**2 - along))
    part = np.einsum("ndi,ni->nd", drawn, axis)[..., None] * axis[:, None]
    turned = shrink[:, None, None] * part + grow[:, None, None] * (drawn - part)
    gains = np.linalg.norm(theory.rows, axis=2)
    usual = gains <= typical[1]
    # The gain at lag 0 is one unit of angle 2, so a shorter lag exists.
    lags = np.where(
        usual.any(axis=1),
        gains.shape[1] - 1 - usual[:, ::-1].argmax(axis=1),
        0,
    )
    starts = present[:, None, None] + SPREAD * np.stack(
        [drawn, smaller, turned], axis=1
    )
    paths = run(starts.reshape(-1, 4), constants, HORIZON)
    shown = np.asarray(read_angles(paths, constants))[..., 1]
    paths = shown.reshape(STATES, 3, DRAWS, -1)
    errors = wrap(paths - future[:, None, None])
    sizes = np.sqrt((errors**2).mean(axis=2))
    rows = np.arange(STATES)
    return np.stack(
        [
            sizes[:, 0, -1],
            sizes[:, 1, -1],
            sizes[rows, 0, lags],
            sizes[:, 2, -1],
        ],
        axis=1,
    )


def wrap(angles: np.ndarray) -> np.ndarray:
    """Return angles between -pi and pi."""
    return (angles + np.pi) % (2 * np.pi) - np.pi
