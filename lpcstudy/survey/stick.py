"""Hold the equations of the swinging sticks and the motion of one clip."""

from __future__ import annotations

from dataclasses import dataclass

import jax
import jax.numpy as jnp
import numpy as np
from scipy.interpolate import CubicSpline
from scipy.signal import savgol_filter

FRAME_TIME = 1 / 60
"""Time between images (s)."""

SUBSTEPS = 3
"""RK4 steps for each image."""

SMOOTHING = 11
"""Images of the filter that gives angles and speeds."""

EDGE = 8
"""Images at each end of a clip that are not used."""

DRY_SPEED = 0.15
"""Joint speed (rad/s) at which dry friction reaches 76% of its value."""

MECHANICAL = 14
"""Constants before the torque values."""

KNOTS = np.concatenate(
    [
        np.linspace(-np.pi, -2.0, 14)[:-1],
        np.linspace(-2.0, -0.6, 5)[:-1],
        np.linspace(-0.6, 0.6, 15)[:-1],
        np.linspace(0.6, 2.0, 5)[:-1],
        np.linspace(2.0, np.pi, 14)[:-1],
    ]
)
"""Relative angles (rad) at which the torque between the sticks is given.

They are dense where the sticks overlap, because the torque changes there.
"""

TABLE = 1024


def _torque_table() -> np.ndarray:
    """Return the periodic cubic spline of each knot on an even grid."""
    unit = np.eye(len(KNOTS))
    spline = CubicSpline(
        np.r_[KNOTS, KNOTS[0] + 2 * np.pi],
        np.vstack([unit, unit[:1]]),
        bc_type="periodic",
    )
    return spline(np.linspace(-np.pi, np.pi, TABLE, endpoint=False))


SHAPES = _torque_table()


@dataclass(frozen=True, slots=True)
class Clip:
    """Hold the filmed angles (rad) and smoothed states of one clip."""

    angles: np.ndarray
    states: np.ndarray


def make_clip(angles: np.ndarray) -> Clip:
    """Make a clip from its angles (rad), shape (images, 2)."""
    parts = [
        savgol_filter(angles, SMOOTHING, 4, deriv=k, delta=FRAME_TIME, axis=0)
        for k in (0, 1)
    ]
    inside = slice(EDGE, -EDGE)
    return Clip(angles[inside], np.concatenate(parts, axis=1)[inside])


def field(state: jnp.ndarray, constants: jnp.ndarray) -> jnp.ndarray:
    """Return the time derivative of the state (rad/s, rad/s^2)."""
    return _field(state, constants, _pull_table(constants))


def _pull_table(constants: jnp.ndarray) -> jnp.ndarray:
    """Return the torque between the sticks on the even grid."""
    return jnp.asarray(SHAPES) @ constants[MECHANICAL:]


def _field(
    state: jnp.ndarray, constants: jnp.ndarray, table: jnp.ndarray
) -> jnp.ndarray:
    """Return the time derivative with the torque table made beforehand.

    All constants are divided by the inertia of stick 2 about its hinge. They
    are the inertia of stick 1, the coupling, the gravity terms of both sticks
    (sine and cosine), the viscous, dry and air friction of stick 1, the
    viscous and dry friction of the hinge, the air friction of stick 2, a
    steady torque on each stick, and the torque between the sticks at each of
    ``KNOTS``.
    """
    inertia, coupling, sine_1, cosine_1, sine_2, cosine_2 = constants[:6]
    viscous, dry, air_1, hinge, hinge_dry, air_2 = constants[6:12]
    steady_1, steady_2 = constants[12:MECHANICAL]
    angle_1, angle_2, speed_1, speed_2 = state
    relative, slip = angle_2 - angle_1, speed_2 - speed_1
    cosine, sine = jnp.cos(relative), jnp.sin(relative)
    place = (relative + jnp.pi) / (2 * jnp.pi) * TABLE
    lower = jnp.floor(place)
    weight, index = place - lower, lower.astype(int) % TABLE
    pull = (1 - weight) * table[index] + weight * table[(index + 1) % TABLE]
    joint = hinge * slip + hinge_dry * jnp.tanh(slip / DRY_SPEED) + pull
    torque_1 = (
        coupling * sine * speed_2**2
        - sine_1 * jnp.sin(angle_1)
        - cosine_1 * jnp.cos(angle_1)
        - viscous * speed_1
        - dry * jnp.tanh(speed_1 / DRY_SPEED)
        - air_1 * speed_1 * jnp.abs(speed_1)
        + joint
        + steady_1
    )
    torque_2 = (
        -coupling * sine * speed_1**2
        - sine_2 * jnp.sin(angle_2)
        - cosine_2 * jnp.cos(angle_2)
        - air_2 * speed_2 * jnp.abs(speed_2)
        - joint
        + steady_2
    )
    mixed = coupling * cosine
    determinant = inertia - mixed**2
    return jnp.stack(
        [
            speed_1,
            speed_2,
            (torque_1 - mixed * torque_2) / determinant,
            (inertia * torque_2 - mixed * torque_1) / determinant,
        ]
    )


def orbit(state: jnp.ndarray, constants: jnp.ndarray, frames: int):
    """Return the states at images 0 to ``frames``, shape (frames + 1, 4)."""
    step = FRAME_TIME / SUBSTEPS
    table = _pull_table(constants)

    def advance(now: jnp.ndarray, _: None):
        """Advance by one image with RK4 steps."""
        for _ in range(SUBSTEPS):
            k1 = _field(now, constants, table)
            k2 = _field(now + step / 2 * k1, constants, table)
            k3 = _field(now + step / 2 * k2, constants, table)
            k4 = _field(now + step * k3, constants, table)
            now = now + step / 6 * (k1 + 2 * k2 + 2 * k3 + k4)
        return now, now

    _, later = jax.lax.scan(advance, state, None, length=frames)
    return jnp.concatenate([state[None], later])
