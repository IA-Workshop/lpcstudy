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

DRY_SPEED = 0.5
"""Joint speed (rad/s) at which dry friction reaches 76% of its value."""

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
    arms, camera_noise = calibrate_markers(table.reshape(-1, 3, 2))
    angles = np.unwrap(np.arctan2(arms[..., 1], arms[..., 0]), axis=0)
    return make_launch(angles, camera_noise)


def calibrate_markers(markers: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Turn marker pixels into arm vectors and give the angle noise (rad).

    The markers do not sit exactly on the joints, and markers at different
    depth are shifted in the picture. Constant offsets describe both. Rigid
    arms fix the offsets: they make the measured lengths constant. The noise
    is the scatter of the length that remains, divided by the length.
    """
    _, joint, tip = np.moveaxis(markers, 1, 0)
    # A circle fit finds the pivot: |joint|^2 = 2 pivot . joint + constant.
    ones = np.ones((len(joint), 1))
    pivot = _solve(np.hstack([2 * joint, ones]), (joint**2).sum(1))[:2]
    upper = joint - pivot
    along = upper / np.linalg.norm(upper, axis=1, keepdims=True)
    across = np.stack([-along[:, 1], along[:, 0]], axis=1)
    lower = tip - joint
    length = np.linalg.norm(lower, axis=1, keepdims=True)
    unit = lower / length
    # An offset changes the length by its component along the lower arm.
    parts = [(unit * along).sum(1), (unit * across).sum(1), *unit.T]
    matrix = np.column_stack([*parts, ones])
    offset = _solve(matrix, length[:, 0])
    upper = upper + offset[0] * along + offset[1] * across
    lower = lower - offset[0] * along - offset[1] * across - offset[2:4]
    arms = np.stack([upper, lower], axis=1)
    lengths = np.linalg.norm(arms, axis=2)
    return arms, lengths.std(axis=0) / lengths.mean(axis=0)


def _solve(matrix: np.ndarray, values: np.ndarray) -> np.ndarray:
    """Return the least-squares solution."""
    return np.linalg.lstsq(matrix, values, rcond=None)[0]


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
    terms of both (1/s^2), the viscous friction of both joints (1/s), and
    the dry friction of both (1/s^2). All are divided by the inertia that
    couples the arms. The last two constants are the rest angles (rad),
    because the markers do not show the exact vertical.
    """
    upper, lower, gravity_1, gravity_2 = constants[:4]
    viscous_1, viscous_2, dry_1, dry_2, rest_1, rest_2 = constants[4:]
    angle_1, angle_2, speed_1, speed_2 = state
    cosine = jnp.cos(angle_1 - angle_2)
    sine = jnp.sin(angle_1 - angle_2)
    slip = speed_1 - speed_2
    drag = viscous_2 * slip + dry_2 * jnp.tanh(slip / DRY_SPEED)
    torque_1 = (
        -sine * speed_2**2
        - gravity_1 * jnp.sin(angle_1 - rest_1)
        - viscous_1 * speed_1
        - dry_1 * jnp.tanh(speed_1 / DRY_SPEED)
        - drag
    )
    torque_2 = sine * speed_1**2 - gravity_2 * jnp.sin(angle_2 - rest_2) + drag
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
        """Take one RK4 step."""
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
    rest_1, rest_2 = constants[-2:]
    angle_1, angle_2, speed_1, speed_2 = np.moveaxis(states, -1, 0)
    motion = (
        upper * speed_1**2 / 2
        + lower * speed_2**2 / 2
        + speed_1 * speed_2 * np.cos(angle_1 - angle_2)
    )
    height = gravity_1 * (1 - np.cos(angle_1 - rest_1)) + gravity_2 * (
        1 - np.cos(angle_2 - rest_2)
    )
    return (motion + height) / (2 * (gravity_1 + gravity_2))
