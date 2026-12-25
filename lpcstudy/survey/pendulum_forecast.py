"""Forecast the lower arm of the pendulum and predict the forecast errors."""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass

import jax
import jax.numpy as jnp
import numpy as np
from scipy.spatial import cKDTree
from scipy.stats import chi2

from lpc.randomness import make_rng
from lpcstudy.survey.pendulum import Launch, energy_share, orbit

HORIZON = 195
"""Frames from the present to the forecast target: one Lyapunov time."""

READING_FRAMES = np.linspace(0, 192, 7).round().astype(int)
"""Frames of the seven readings. The last one is the present."""

PRESENT = int(READING_FRAMES[-1])
ADDED_NOISE = 0.01
"""Approved noise that is added to each angle reading (rad)."""

DRAWS = 40
STATES = 40
"""Test states of one launch."""

LOWEST_ENERGY = 0.15
"""Smallest energy, as a share of that of both arms upright."""

EDGE = 40
FIT_STEPS = 14
LIBRARY_STRIDE = 6


@dataclass(frozen=True, slots=True)
class LaunchResult:
    """Hold the errors and predictions of the test states of one launch.

    Each array has one value for each state. The errors are root-mean-square
    values over all draws but the first (rad). ``law`` is the prediction at
    the fitted state of the first draw. ``without_direction`` and
    ``growth_rate`` replace parts of it (rules P2 to P4). ``misfit`` has one
    value for each state and draw.
    """

    first_frames: np.ndarray
    physics_error: np.ndarray
    analog_error: np.ndarray
    law: np.ndarray
    without_direction: np.ndarray
    growth_rate: np.ndarray
    misfit: np.ndarray
    speed_error: np.ndarray
    unfinished_fits: int


def test_frames(launch: Launch, constants: np.ndarray) -> np.ndarray:
    """Return the first reading frames of the evenly spaced test states."""
    enough = energy_share(launch.states, constants) >= LOWEST_ENERGY
    last = min(
        np.flatnonzero(enough)[-1] - PRESENT,
        len(enough) - 1 - EDGE - PRESENT - HORIZON,
    )
    frames = np.linspace(EDGE, last, STATES).astype(int)
    if np.diff(frames).min() < HORIZON:
        raise ValueError(f"{STATES} states do not fit in {last} frames")
    return frames


def forecast_launch(
    launch: Launch,
    library: Sequence[Launch],
    constants: np.ndarray,
    *,
    seed: int,
    added_noise: float = ADDED_NOISE,
) -> LaunchResult:
    """Forecast from each test state of a launch and predict the errors.

    ``added_noise`` is the noise of each angle reading (rad).
    """
    rng = make_rng(seed, "pendulum", "readings")
    frames = test_frames(launch, constants)
    clean = launch.angles[frames[:, None] + READING_FRAMES]
    noise = added_noise * rng.normal(size=(DRAWS, *clean.shape))
    readings = np.swapaxes(clean + noise, 0, 1).reshape(-1, clean[0].size)
    stored = _store(library, added_noise, rng)
    nearest = stored.search(readings)
    scale = np.sqrt(added_noise**2 + launch.camera_noise**2)
    starts, cost, step = _fit_states(
        readings, stored.starts(nearest, readings), constants, scale
    )
    target = launch.angles[frames + PRESENT + HORIZON, 1]
    shape = (len(frames), DRAWS)
    ends, present = _run_forward(starts, constants)
    copied = readings[:, -1] + stored.turns[nearest[:, 0]]
    fitted = starts.reshape(*shape, 4)[:, 0]
    freedom = clean[0].size - 4
    speeds = present.reshape(*shape, 4)[:, 0, 2:]
    return LaunchResult(
        frames,
        _draw_error(ends.reshape(shape), target),
        _draw_error(copied.reshape(shape), target),
        *_predict(fitted, constants, scale, stored.spread),
        # The median of chi-square makes a misfit of 1 the noise alone.
        misfit=(cost / chi2.median(freedom)).reshape(shape),
        speed_error=speeds - launch.states[frames + PRESENT, 2:],
        unfinished_fits=int((step > 1e-6).sum()),
    )


@dataclass(frozen=True, slots=True)
class _Store:
    """Hold stored readings, their states and what followed them."""

    tree: cKDTree
    states: np.ndarray
    turns: np.ndarray
    spread: np.ndarray

    def search(self, readings: np.ndarray) -> np.ndarray:
        """Return the two nearest stored windows of each reading."""
        return self.tree.query(_on_circles(readings), k=2)[1]

    def starts(self, nearest: np.ndarray, readings: np.ndarray):
        """Return the nearest states, on the same turn as the readings."""
        states = self.states[nearest].copy()
        gap = readings[:, None, :2] - states[..., :2]
        states[..., :2] += 2 * np.pi * np.round(gap / (2 * np.pi))
        return states


def _store(
    library: Sequence[Launch], added_noise: float, rng: np.random.Generator
) -> _Store:
    """Cut the library into windows with noisy readings."""
    readings, states, turns = [], [], []
    for launch in library:
        end = len(launch.angles) - PRESENT - HORIZON - EDGE
        first = np.arange(EDGE, end, LIBRARY_STRIDE)
        readings.append(launch.angles[first[:, None] + READING_FRAMES])
        states.append(launch.states[first])
        now = first + PRESENT
        turns.append(launch.angles[now + HORIZON, 1] - launch.angles[now, 1])
    table = np.concatenate(readings)
    table = table + added_noise * rng.normal(size=table.shape)
    states = np.concatenate(states)
    spread = np.r_[wrap(states[:, :2]).std(0), states[:, 2:].std(0)]
    tree = cKDTree(_on_circles(table.reshape(len(table), -1)))
    return _Store(tree, states, np.concatenate(turns), spread)


def _on_circles(angles: np.ndarray) -> np.ndarray:
    """Replace each angle by its cosine and sine."""
    return np.concatenate([np.cos(angles), np.sin(angles)], axis=1)


def wrap(angles: np.ndarray) -> np.ndarray:
    """Return angles between -pi and pi."""
    return (angles + np.pi) % (2 * np.pi) - np.pi


def _draw_error(forecasts: np.ndarray, target: np.ndarray) -> np.ndarray:
    """Return the r.m.s. error (rad) over all draws but the first."""
    errors = wrap(forecasts[:, 1:] - target[:, None])
    return np.sqrt((errors**2).mean(axis=1))


def _fit_states(readings, starts, constants, scale):
    """Fit the state at the first reading by damped least squares.

    Each fit runs from both starts and keeps the lower cost. The last value
    is the relative decrease of the cost in the last step.
    """
    weights = jnp.array(np.tile(scale, len(READING_FRAMES)))

    def residual(state, reading):
        """Return the weighted reading errors."""
        path = orbit(state, jnp.array(constants), PRESENT)
        return (path[READING_FRAMES, :2].ravel() - reading) / weights

    def improve(carry, _):
        """Take one damped step and keep it if the cost falls."""
        state, damping, reading = carry
        now = residual(state, reading)
        slope = jax.jacfwd(residual)(state, reading)
        normal = slope.T @ slope
        damped = normal + damping * jnp.diag(jnp.diag(normal))
        trial = state - jnp.linalg.solve(damped, slope.T @ now)
        cost, new = (now**2).sum(), (residual(trial, reading) ** 2).sum()
        better = new < cost
        state = jnp.where(better, trial, state)
        damping = jnp.where(better, damping / 5, damping * 5)
        gain = jnp.where(better, (cost - new) / cost, 0.0)
        return (state, damping, reading), gain

    def fit(start, reading):
        """Fit one reading from one start."""
        (state, _, _), gains = jax.lax.scan(
            improve, (start, 1e-2, reading), None, length=FIT_STEPS
        )
        return state, (residual(state, reading) ** 2).sum(), gains[-1]

    run = jax.jit(jax.vmap(jax.vmap(fit, (0, None))))
    states, costs, gains = map(np.asarray, run(starts, readings))
    best = (np.arange(len(costs)), np.nanargmin(costs, axis=1))
    return states[best], costs[best], gains[best]


def _run_forward(starts: np.ndarray, constants: np.ndarray):
    """Return the lower angle at the target and the state at present."""

    def run(start):
        """Return the target angle and the present state."""
        path = orbit(start, jnp.array(constants), PRESENT + HORIZON)
        return path[-1, 1], path[PRESENT]

    return map(np.asarray, jax.jit(jax.vmap(run))(starts))


def _predict(states, constants, scale, spread):
    """Predict the physics error with three versions of the error law.

    To first order, the readings give the start state a covariance, and the
    equations carry it to the target. The first value uses all of it. The
    second is the size of the present error times the largest gain. The third
    replaces that gain by exponential growth at the fitted mean rate, as the
    comparison of methods version 4 does.
    """
    lags = np.r_[np.arange(6, HORIZON, 9), HORIZON]

    def derivatives(state):
        """Return the path derivatives by the start state."""
        def path(start):
            """Return the states up to the target."""
            return orbit(start, jnp.array(constants), PRESENT + HORIZON)

        return jax.jacfwd(path)(state)

    slopes = np.asarray(jax.jit(jax.vmap(derivatives))(states))
    seen = slopes[:, READING_FRAMES, :2] / scale[:, None]
    seen = seen.reshape(len(states), -1, 4)
    covariance = np.linalg.inv(np.swapaxes(seen, 1, 2) @ seen)
    reach = slopes[:, PRESENT + HORIZON, 1]
    law = np.sqrt(np.einsum("ni,nij,nj->n", reach, covariance, reach))
    now = slopes[:, PRESENT]
    size = np.einsum("nij,njk,nik->ni", now, covariance, now) / spread**2
    back = np.linalg.inv(now)
    gains = np.einsum("nlj,njk->nlk", slopes[:, PRESENT + lags, 1], back)
    gains = np.linalg.norm(gains * spread, axis=2)
    centered = lags - lags.mean()
    rate = np.log(gains) @ centered / (centered**2).sum()
    present_error = np.sqrt(size.sum(axis=1))
    return (
        law,
        present_error * gains[:, -1],
        present_error * np.exp(rate * HORIZON),
    )
