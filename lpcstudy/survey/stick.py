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

SUBSTEPS = 1
"""RK4 steps for each image.

Compared with 12 steps, one step changes an angle by 4e-6 rad (median) and
6e-5 rad (95% of states) after one Lyapunov time.
"""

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

TORQUES = MECHANICAL + len(KNOTS)
"""Constants before the reading errors."""

ERROR_SHAPES = 20
"""Shapes of the reading error of one angle."""

CONSTANTS = TORQUES + 2 * ERROR_SHAPES
HINGE_ARM = 0.637
"""Distance from the pivot to the hinge. Unit: the long side of stick 2."""

PLACES = np.linspace(-0.792, 1.0, 9)
"""Places on stick 2 where its air drag acts, from the hinge (same unit)."""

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
    return jnp.asarray(SHAPES) @ constants[MECHANICAL:TORQUES]


def _field(
    state: jnp.ndarray, constants: jnp.ndarray, table: jnp.ndarray
) -> jnp.ndarray:
    """Return the time derivative with the torque table made beforehand.

    All constants are divided by the inertia of stick 2 about its hinge. They
    are the inertia of stick 1, the coupling, the gravity terms of both sticks
    (sine and cosine), the viscous, dry and air friction of stick 1, the
    viscous and dry friction of the hinge, a steady torque on stick 1, the linear and quadratic drag of the air on
    stick 2 as its hinge moves, the torque between the sticks at each of
    ``KNOTS``, and the sizes of the reading errors (see ``read_angles``).
    """
    inertia, coupling, sine_1, cosine_1, sine_2, cosine_2 = constants[:6]
    viscous, dry, air_1, hinge, hinge_dry = constants[6:11]
    steady, slow_drag, fast_drag = constants[11:MECHANICAL]
    angle_1, angle_2, speed_1, speed_2 = state
    relative, slip = angle_2 - angle_1, speed_2 - speed_1
    cosine, sine = jnp.cos(relative), jnp.sin(relative)
    place = (relative + jnp.pi) / (2 * jnp.pi) * TABLE
    lower = jnp.floor(place)
    weight, index = place - lower, lower.astype(int) % TABLE
    pull = (1 - weight) * table[index] + weight * table[(index + 1) % TABLE]
    joint = hinge * slip + hinge_dry * jnp.tanh(slip / DRY_SPEED) + pull
    # Air speed across stick 2 at each place.
    air = PLACES * speed_2 - HINGE_ARM * cosine * speed_1
    drag = -(slow_drag + fast_drag * jnp.abs(air)) * air / len(PLACES)
    torque_1 = (
        coupling * sine * speed_2**2
        - sine_1 * jnp.sin(angle_1)
        - cosine_1 * jnp.cos(angle_1)
        - viscous * speed_1
        - dry * jnp.tanh(speed_1 / DRY_SPEED)
        - air_1 * speed_1 * jnp.abs(speed_1)
        + joint
        + steady
        - HINGE_ARM * cosine * drag.sum()
    )
    torque_2 = (
        -coupling * sine * speed_1**2
        - sine_2 * jnp.sin(angle_2)
        - cosine_2 * jnp.cos(angle_2)
        - joint
        + PLACES @ drag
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


def read_angles(states: jnp.ndarray, constants: jnp.ndarray) -> jnp.ndarray:
    """Return the angles that the images show for true states.

    The error of each angle is a sum of ``ERROR_SHAPES`` shapes. They stand
    for an imperfect scale of angles, a camera that is slightly tilted, and a
    camera that records the rows of an image one after the other.
    """
    sizes = constants[TORQUES:].reshape(2, ERROR_SHAPES)
    errors = jnp.einsum("...as,as->...a", _error_shapes(states), sizes)
    return states[..., :2] + errors


def _error_shapes(states: jnp.ndarray) -> jnp.ndarray:
    """Return the shapes, with the axes (..., angle, shape)."""
    angle_1, angle_2, speed_1, speed_2 = jnp.moveaxis(states, -1, 0)
    relative = angle_2 - angle_1
    scan = [
        speed * jnp.sin(angle)
        for speed in (speed_1, speed_2)
        for angle in (angle_1, angle_2)
    ]
    tilt = [*_waves(angle_1 - 2 * angle_2, 1), *_waves(relative, 2)]
    own = [
        [*_waves(angle_1, 4), *_waves(angle_2, 1)],
        [*_waves(angle_2, 4), *_waves(angle_1, 1)],
    ]
    return jnp.stack([jnp.stack([*x, *scan, *tilt], -1) for x in own], -2)


def _waves(angle: jnp.ndarray, orders: int) -> list[jnp.ndarray]:
    """Return the sines and cosines of the first multiples of an angle."""
    turns = [k * angle for k in range(1, orders + 1)]
    return [f(turn) for turn in turns for f in (jnp.sin, jnp.cos)]
