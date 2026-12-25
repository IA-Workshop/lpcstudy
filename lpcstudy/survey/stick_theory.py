"""Predict the forecast error of the sticks and split it by its causes."""

from __future__ import annotations

from dataclasses import dataclass

import jax
import jax.numpy as jnp
import numpy as np
from scipy.stats import norm

from lpcstudy.survey.stick import FRAME_TIME, orbit, read_angles

HORIZON = 156
"""Images from the present to the target: one Lyapunov time."""

READING_FRAMES = np.linspace(0, HORIZON, 7).round().astype(int)
"""Images of the seven readings. The last one is the present."""

PRESENT = int(READING_FRAMES[-1])
TARGET = PRESENT + HORIZON
SPREAD = np.array([1.8, 1.8, 2.5, 2.5])
"""Fixed units of the state in gains and sizes (rad, rad/s)."""


@dataclass(frozen=True, slots=True)
class Theory:
    """Hold what linear theory says at each fitted start state.

    ``law`` is the error (rad) that the readings cause at the target.
    ``push`` is the error (rad) for random pushes of unit strength on both
    accelerations, which stand for wrong equations. ``growth`` replaces the
    gain in ``law`` by growth at the mean rate. ``start`` and ``present`` are
    covariances of the state error, the second in ``SPREAD`` units.
    ``rows[:, k]`` is the change of angle 2, k images after the present, for
    each unit of the present state.
    """

    law: np.ndarray
    push: np.ndarray
    growth: np.ndarray
    start: np.ndarray
    present: np.ndarray
    rows: np.ndarray

    def factors(self) -> np.ndarray:
        """Return size, gain and alignment. Their product is the law."""
        size = np.sqrt(np.trace(self.present, axis1=1, axis2=2))
        gain = np.linalg.norm(self.rows[:, -1], axis=1)
        return np.stack([size, gain, self.law / (size * gain)], axis=1)


def linear_theory(
    states: np.ndarray, constants: np.ndarray, scale: np.ndarray
) -> Theory:
    """Linearize the motion from each start state.

    ``scale`` is the noise of a reading of each angle (rad).
    """
    slopes, shown = map(
        np.asarray, _sensitivity(jnp.asarray(states), jnp.asarray(constants))
    )
    seen = shown[:, READING_FRAMES] / scale[:, None]
    flat = seen.reshape(len(states), -1, 4)
    start = np.linalg.inv(np.swapaxes(flat, 1, 2) @ flat)
    reach = shown[:, TARGET, 1]
    law = np.sqrt(np.einsum("ni,nij,nj->n", reach, start, reach))
    now = slopes[:, PRESENT]
    present = np.einsum("nij,njk,nlk->nil", now, start, now)
    present = present / SPREAD[:, None] / SPREAD
    back = np.linalg.inv(now)
    rows = np.einsum("nlj,njk->nlk", shown[:, PRESENT:, 1], back) * SPREAD
    growth = np.sqrt(np.trace(present, axis1=1, axis2=2)) * _mean_growth(rows)
    push = _push_error(slopes, seen, start, reach)
    return Theory(law, push, growth, start, present, rows)


@jax.jit
def _sensitivity(states, constants):
    """Return the change of later states and read angles with a start state."""

    def path(state):
        """Return the states and the angles that the images show."""
        motion = orbit(state, constants, TARGET)
        return motion, read_angles(motion, constants)

    return jax.vmap(jax.jacfwd(path))(states)


def _mean_growth(rows: np.ndarray) -> np.ndarray:
    """Return the growth to the target at the fitted mean rate."""
    lags = np.r_[np.arange(5, HORIZON, 7), HORIZON]
    gains = np.log(np.linalg.norm(rows[:, lags], axis=2))
    centered = lags - lags.mean()
    return np.exp(gains @ centered / (centered**2).sum() * HORIZON)


def _push_error(slopes, seen, start, reach) -> np.ndarray:
    """Return the target error for random pushes of unit strength.

    A push at image j acts like a change of the start state. The fit takes up
    a part of the pushes that come before a reading.
    """
    pushes = np.linalg.inv(slopes[:, :TARGET])[..., 2:] * np.sqrt(FRAME_TIME)
    effect = np.einsum("ni,nfij->nfj", reach, pushes)
    toward = np.einsum("ni,nij->nj", reach, start)
    for index, frame in enumerate(READING_FRAMES):
        taken = np.einsum(
            "nj,naj,nab->nb", toward, seen[:, index], seen[:, index]
        )
        effect[:, :frame] -= np.einsum("nj,nfjk->nfk", taken, pushes[:, :frame])
    return np.sqrt((effect**2).sum(axis=(1, 2)))


def push_strength(mean_error: np.ndarray, push: np.ndarray) -> float:
    """Estimate the strength of the pushes from known mean errors.

    The median of a squared standard normal variable is 0.455.
    """
    return float(np.sqrt(np.median((mean_error / push) ** 2) / 0.455))


def equation_odds(law, push, strength: float) -> np.ndarray:
    """Return the probability that wrong equations cause the larger error."""
    return 2 * norm.sf(law / (strength * push))
