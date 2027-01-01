"""Measure the pendulum forecasts again after a repair of each cause.

The rules are in ``docs/agent/notes/2026-12-25-pendulum-causes.md``. Three
versions of the motion share the noise of the readings:

* ``film``: the filmed motion, which the equations describe only in part.
* ``twin``: the motion that the equations give from the same start. It is the
  repair of wrong equations, and the control where the equations are right.
* ``bare``: the filmed motion, forecast by equations without friction. It is
  the control where the equations are known to be wrong.
"""

from __future__ import annotations

from collections.abc import Sequence
from functools import partial

import jax
import jax.numpy as jnp
import numpy as np

from lpc.randomness import make_rng
from lpcstudy.survey import pendulum_forecast as forecast
from lpcstudy.survey.pendulum import FRAME_TIME, Launch, orbit

NOISES = (0.01, 0.03)
"""Added noise of each angle reading (rad)."""

DRAWS = 12
SPAN = forecast.PRESENT + forecast.HORIZON
"""Frames from the first reading to the target."""

FRICTION = slice(4, 8)
"""Places of the four friction constants."""

READINGS = forecast.READING_FRAMES


def measure_launch(
    launch: Launch, library: Sequence[Launch], constants: np.ndarray, seed: int
) -> dict[str, np.ndarray]:
    """Forecast one launch before and after the repairs of the sources.

    The library must not contain the launch. ``n`` counts the test states.

    Returns
    -------
    dict[str, np.ndarray]
        For each motion and noise, with a name such as ``film0.01_error``:

        * ``error`` and ``copy``: signed errors of the physics and the copy
          forecast (rad), ``(n, DRAWS)``.
        * ``law``: predicted size of the error from the readings (rad).
        * ``push``: error for random pushes on both angular accelerations of
          unit strength.
        * ``distance``: squared distance of the nearest stored motion.
        * ``readings``: noise variance of all 14 readings together. Two equal
          motions have twice this squared distance on average.

        For the film only, ``near`` is the copy error with a stored motion as
        similar as the readings allow, ``covariance`` is that of the present
        error, and ``gains`` are the slopes of the target at each later frame.
        ``clean_error`` and ``clean_copy`` are the errors without added noise.
        ``present``, ``future`` and ``spread`` serve ``repair_amplifiers``.
    """
    frames = forecast.test_frames(launch, constants)
    count, camera = len(frames), launch.camera_noise
    clean = launch.angles[frames[:, None] + READINGS].reshape(count, -1)
    target = launch.angles[frames + SPAN, 1]
    quiet = forecast._store(library, 0.0, make_rng(1, "pendulum", "cause"))
    nearest = quiet.search(clean)
    starts, _, _ = forecast._fit_states(
        clean, quiet.starts(nearest, clean), constants, camera
    )
    path = run_orbits(starts, constants)
    copied = clean[:, -1] + quiet.turns[nearest[:, 0]]
    later = np.arange(forecast.HORIZON + 1)
    arrays = {
        "frames": frames,
        "spread": quiet.spread,
        "present": path[:, forecast.PRESENT],
        "future": launch.angles[frames[:, None] + forecast.PRESENT + later, 1],
        "clean_error": np.abs(forecast.wrap(path[:, -1, 1] - target)),
        "clean_copy": np.abs(forecast.wrap(copied - target)),
    }
    twin = path[:, READINGS, :2].reshape(count, -1)
    bare = constants.copy()
    bare[FRICTION] = 0.0
    for noise in NOISES:
        rng = make_rng(seed, "pendulum", "cause", f"{noise:g}")
        scale = np.sqrt(noise**2 + camera**2)
        added = noise * rng.normal(size=(count, DRAWS, clean.shape[1]))
        filmed = np.tile(camera, len(READINGS)) * rng.normal(size=added.shape)
        store = forecast._store(library, noise, rng)
        motions = {
            "film": (clean, added, constants, target),
            "twin": (twin, added + filmed, constants, path[:, -1, 1]),
            "bare": (clean, added, bare, target),
        }
        for motion, (readings, errors, used, end) in motions.items():
            part, state = _forecast_draws(
                store, readings[:, None] + errors, used, scale, end
            )
            sizes, slopes, covariance = predict_sources(state, used, scale)
            if motion == "film":
                part |= _present_error(slopes, covariance, quiet.spread)
            arrays |= {
                f"{motion}{noise}_{name}": values
                for name, values in (part | sizes).items()
            }
        _, _, covariance = predict_sources(starts, constants, scale)
        # A similar stored motion starts one reading error away.
        shift = np.einsum(
            "nij,ndj->ndi",
            np.linalg.cholesky(covariance),
            rng.normal(size=(count, DRAWS, 4)),
        )
        other = run_orbits((starts[:, None] + shift).reshape(-1, 4), constants)
        turn = other[:, SPAN, 1] - other[:, forecast.PRESENT, 1]
        copy = clean[:, None, -1] + added[..., -1] + turn.reshape(count, DRAWS)
        arrays[f"film{noise}_near"] = forecast.wrap(copy - target[:, None])
    return arrays


def run_orbits(states: np.ndarray, constants: np.ndarray) -> np.ndarray:
    """Return the states up to the target, ``(n, SPAN + 1, 4)``."""
    step = partial(orbit, constants=jnp.array(constants), frames=SPAN)
    return np.asarray(jax.jit(jax.vmap(step))(jnp.array(states)))


def _forecast_draws(
    store: forecast._Store,
    readings: np.ndarray,
    constants: np.ndarray,
    scale: np.ndarray,
    target: np.ndarray,
) -> tuple[dict[str, np.ndarray], np.ndarray]:
    """Return the errors of both forecasts, and the states of draw 1."""
    count, draws, _ = readings.shape
    flat = readings.reshape(count * draws, -1)
    nearest = store.search(flat)
    states, _, _ = forecast._fit_states(
        flat, store.starts(nearest, flat), constants, scale
    )
    ends = run_orbits(states, constants)[:, -1, 1]
    copied = flat[:, -1] + store.turns[nearest[:, 0]]
    gap = forecast._on_circles(flat) - store.tree.data[nearest[:, 0]]
    ends, copied = (x.reshape(count, draws) for x in (ends, copied))
    return {
        "error": forecast.wrap(ends - target[:, None]),
        "copy": forecast.wrap(copied - target[:, None]),
        "distance": (gap**2).sum(axis=1).reshape(count, draws)[:, 0],
        "readings": np.full(count, len(READINGS) * (scale**2).sum()),
    }, states.reshape(count, draws, 4)[:, 0]


def predict_sources(
    states: np.ndarray, constants: np.ndarray, scale: np.ndarray
) -> tuple[dict[str, np.ndarray], np.ndarray, np.ndarray]:
    """Predict the error from the readings and from pushes of unit strength.

    A push at one frame acts like a change of the start state. The fit of the
    start removes the part of it that the readings show.

    Returns
    -------
    tuple[dict[str, np.ndarray], np.ndarray, np.ndarray]
        ``law`` and ``push``, each ``(n,)``. The derivatives of the path by
        the start state, ``(n, SPAN + 1, 4, 4)``. The covariance of the fitted
        start, ``(n, 4, 4)``.
    """
    fixed = jnp.array(constants)
    slope = jax.jacfwd(lambda state: orbit(state, fixed, SPAN))
    slopes = np.asarray(jax.jit(jax.vmap(slope))(jnp.array(states)))
    seen = slopes[:, READINGS, :2] / scale[:, None]
    flat = seen.reshape(len(states), -1, 4)
    covariance = np.linalg.inv(np.swapaxes(flat, 1, 2) @ flat)
    reach = slopes[:, SPAN, 1]
    law = np.sqrt(np.einsum("ni,nij,nj->n", reach, covariance, reach))
    pushes = np.linalg.inv(slopes)[..., 2:] * np.sqrt(FRAME_TIME)
    effect = np.einsum("ni,nfij->nfj", reach, pushes)
    weight = np.einsum("ni,nij->nj", reach, covariance)
    for k, frame in enumerate(READINGS):
        absorbed = np.einsum("nj,naj,nab->nb", weight, seen[:, k], seen[:, k])
        effect[:, :frame] -= np.einsum(
            "nj,nfjk->nfk", absorbed, pushes[:, :frame]
        )
    push = np.sqrt((effect[:, :SPAN] ** 2).sum(axis=(1, 2)))
    return {"law": law, "push": push}, slopes, covariance


def _present_error(
    slopes: np.ndarray, covariance: np.ndarray, spread: np.ndarray
) -> dict[str, np.ndarray]:
    """Return the covariance of the present error and the later gains.

    Both use the spread of the stored states as the unit of each variable.
    """
    now = slopes[:, forecast.PRESENT]
    at_present = np.einsum("nij,njk,nlk->nil", now, covariance, now)
    later = slopes[:, forecast.PRESENT :, 1]
    back = np.linalg.inv(now)
    return {
        "covariance": at_present / spread[:, None] / spread,
        "gains": np.einsum("nlj,njk->nlk", later, back) * spread,
    }


def split_law(arrays: dict[str, np.ndarray], noise: float) -> np.ndarray:
    """Split the predicted error into size, gain and alignment, ``(n, 3)``.

    ``arrays`` is the output of ``measure_launch``.
    """
    key = f"film{noise}"
    trace = np.trace(arrays[f"{key}_covariance"], axis1=1, axis2=2)
    gain = np.linalg.norm(arrays[f"{key}_gains"][:, -1], axis=1)
    size = np.sqrt(trace)
    return np.column_stack([size, gain, arrays[f"{key}_law"] / size / gain])


def repair_amplifiers(
    arrays: dict[str, np.ndarray],
    constants: np.ndarray,
    noise: float,
    usual: np.ndarray,
    seed: int,
) -> np.ndarray:
    """Return the error before and after the repair of each amplifier.

    A repair makes one factor of ``split_law`` its usual value, and keeps a
    factor that is already below it: it shrinks the present error, shortens
    the forecast, or turns the present error. ``usual`` has the usual values,
    ``(3,)``. The columns are: no repair, size, gain, alignment.
    """
    covariance = arrays[f"film{noise}_covariance"]
    gains = np.linalg.norm(arrays[f"film{noise}_gains"], axis=2)
    factors = split_law(arrays, noise)
    count, draws = len(covariance), forecast.DRAWS
    rng = make_rng(seed, "pendulum", "cause", "amplifier", f"{noise:g}")
    error = np.einsum(
        "nij,ndj->ndi",
        np.linalg.cholesky(covariance),
        rng.normal(size=(count, draws, 4)),
    )
    shrink, _, turn = np.minimum(1.0, usual / factors).T
    steep = arrays[f"film{noise}_gains"][:, -1] / gains[:, -1:]
    along = np.einsum("ni,nij,nj->n", steep, covariance, steep)
    total = factors[:, 0] ** 2
    # The turned error keeps its size, so the rest of it grows.
    stretch = np.sqrt((total - along * turn**2) / (total - along))
    part = np.einsum("ndi,ni->nd", error, steep)[..., None] * steep[:, None]
    turned = turn[:, None, None] * part + stretch[:, None, None] * (
        error - part
    )
    versions = np.stack([error, shrink[:, None, None] * error, turned], axis=1)
    starts = arrays["present"][:, None, None] + versions * arrays["spread"]
    step = partial(
        orbit, constants=jnp.array(constants), frames=forecast.HORIZON
    )
    angle = jax.jit(jax.vmap(lambda state: step(state)[:, 1]))
    paths = np.asarray(angle(jnp.array(starts.reshape(-1, 4))))
    paths = paths.reshape(count, 3, draws, -1)
    gap = forecast.wrap(paths - arrays["future"][:, None, None])
    errors = np.sqrt((gap**2).mean(axis=2))
    # The last frame at which the gain is still at most the usual gain.
    low = gains <= usual[1]
    last = low.shape[1] - 1 - low[:, ::-1].argmax(axis=1)
    last = np.where(low.any(axis=1), last, 0)
    row = np.arange(count)
    return np.column_stack(
        [
            errors[:, 0, -1],
            errors[:, 1, -1],
            errors[row, 0, last],
            errors[:, 2, -1],
        ]
    )
