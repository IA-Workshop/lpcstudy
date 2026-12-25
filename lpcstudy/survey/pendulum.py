"""Hold the double-pendulum equations and read the filmed launches."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import jax
import jax.numpy as jnp
import numpy as np
from scipy.signal import savgol_filter

from lpcstudy.survey.pendulum_split import refuse_reserved

FRAME_TIME = 1 / 400
"""Published time between frames (s). One frame is one RK4 step."""

SMOOTHING = 33
"""Frames of the filter that gives angles, speeds and accelerations."""


@dataclass(frozen=True, slots=True)
class Launch:
    """Hold one launch, one row for each frame.

    Attributes
    ----------
    angles : np.ndarray
        Filmed angles of the upper and lower arm from the vertical (rad).
    states : np.ndarray
        Smoothed angles (rad) and angular speeds (rad/s).
    accelerations : np.ndarray
        Smoothed angular accelerations (rad/s^2).
    camera_noise : np.ndarray
        Noise of each angle (rad), from the scatter of the arm length.
    """

    angles: np.ndarray
    states: np.ndarray
    accelerations: np.ndarray
    camera_noise: np.ndarray


def read_launch(folder: Path, number: int, *, reserved: bool = False) -> Launch:
    """Read one launch. Refuse a reserved one unless ``reserved`` is true.

    The files give the pixels of the red, green and blue marker. Gravity
    points along the first axis of the picture.
    """
    if not reserved:
        refuse_reserved(number)
    table = np.genfromtxt(folder / f"{number}.csv", delimiter=",")
    arms = np.diff(table.reshape(-1, 3, 2), axis=1)
    lengths = np.linalg.norm(arms, axis=2)
    angles = np.unwrap(np.arctan2(arms[..., 1], arms[..., 0]), axis=0)
    return make_launch(angles, lengths.std(axis=0) / lengths.mean(axis=0))


def make_launch(angles: np.ndarray, camera_noise: np.ndarray) -> Launch:
    """Make a launch from its angles (rad), shape (frames, 2)."""
    smooth, speeds, accelerations = (
        savgol_filter(
            angles, SMOOTHING, 5, deriv=order, delta=FRAME_TIME, axis=0
        )
        for order in range(3)
    )
    states = np.concatenate([smooth, speeds], axis=1)
    return Launch(angles, states, accelerations, camera_noise)


def field(state: jnp.ndarray, constants: jnp.ndarray) -> jnp.ndarray:
    """Return the time derivative of the state (rad/s, rad/s^2).

    The constants are the inertia of the upper and lower arm, the gravity
    terms of both (1/s^2), and the friction of both joints (1/s). All are
    divided by the inertia that couples the arms.
    """
    upper, lower, gravity_1, gravity_2, friction_1, friction_2 = constants
    angle_1, angle_2, speed_1, speed_2 = state
    cosine = jnp.cos(angle_1 - angle_2)
    sine = jnp.sin(angle_1 - angle_2)
    drag = friction_2 * (speed_1 - speed_2)
    torque_1 = (
        -sine * speed_2**2
        - gravity_1 * jnp.sin(angle_1)
        - friction_1 * speed_1
        - drag
    )
    torque_2 = sine * speed_1**2 - gravity_2 * jnp.sin(angle_2) + drag
    determinant = upper * lower - cosine**2
    return jnp.stack(
        [
            speed_1,
            speed_2,
            (lower * torque_1 - cosine * torque_2) / determinant,
            (upper * torque_2 - cosine * torque_1) / determinant,
        ]
    )


def orbit(state: jnp.ndarray, constants: jnp.ndarray, frames: int):
    """Return the states at frames 0 to ``frames``, shape (frames + 1, 4)."""

    def advance(now: jnp.ndarray, _: None):
        half = FRAME_TIME / 2
        k1 = field(now, constants)
        k2 = field(now + half * k1, constants)
        k3 = field(now + half * k2, constants)
        k4 = field(now + FRAME_TIME * k3, constants)
        after = now + FRAME_TIME / 6 * (k1 + 2 * k2 + 2 * k3 + k4)
        return after, after

    _, later = jax.lax.scan(advance, state, None, length=frames)
    return jnp.concatenate([state[None], later])


def energy_share(states: np.ndarray, constants: np.ndarray) -> np.ndarray:
    """Return the energy, divided by that of both arms upright at rest."""
    upper, lower, gravity_1, gravity_2 = constants[:4]
    angle_1, angle_2, speed_1, speed_2 = np.moveaxis(states, -1, 0)
    motion = (
        upper * speed_1**2 / 2
        + lower * speed_2**2 / 2
        + speed_1 * speed_2 * np.cos(angle_1 - angle_2)
    )
    height = gravity_1 * (1 - np.cos(angle_1)) + gravity_2 * (
        1 - np.cos(angle_2)
    )
    return (motion + height) / (2 * (gravity_1 + gravity_2))
