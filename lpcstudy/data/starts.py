"""Draw the start states of the trajectories of a run."""

from __future__ import annotations

from typing import NamedTuple

import numpy as np

from lpc.randomness import make_rng
from lpcstudy.config import StudyConfig


class Starts(NamedTuple):
    """Hold the start states of the two data trajectories."""

    main_index: int
    """Index into the statistics orbit after its burn-in."""

    main_state: np.ndarray
    """Start state of the main trajectory, ``(m,)``."""

    estimator_index: int
    """Index for the trajectory that trains the state estimator."""

    estimator_state: np.ndarray
    """Start state of that trajectory, ``(m,)``."""


def draw_starts(
    seed: int,
    system: str,
    stats: np.ndarray,
    unwhiten: np.ndarray,
    eta: float = StudyConfig.start_perturbation,
) -> Starts:
    """Draw the start states of the main and the estimator trajectories.

    A start is ``stats[k] + eta * (unwhiten @ u)``: a point of the statistics
    orbit ``stats`` ``(n, m)``, moved by ``eta`` (whitened units) in a random
    direction. ``unwhiten`` is ``C^{1/2}``.

    One generator ``make_rng(seed, "start", system)`` gives, in this order,
    ``k`` and ``u`` of the main trajectory, then those of the other. The label
    has no embedding dimension, so the robustness variants of one system have
    the same start (common random numbers).
    """
    rng = make_rng(seed, "start", system)
    n_states, dim = stats.shape
    main_index = int(rng.integers(0, n_states))
    main_noise = rng.standard_normal(dim)
    estimator_index = int(rng.integers(0, n_states))
    estimator_noise = rng.standard_normal(dim)
    return Starts(
        main_index,
        stats[main_index] + eta * (unwhiten @ main_noise),
        estimator_index,
        stats[estimator_index] + eta * (unwhiten @ estimator_noise),
    )
