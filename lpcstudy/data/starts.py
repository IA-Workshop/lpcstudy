"""Draw the start states of the trajectories of a run."""

from __future__ import annotations

from typing import NamedTuple

import numpy as np

from lpc.randomness import make_rng

START_PERTURBATION: float = 1e-6
"""Size ``eta`` of the perturbation of a start state (whitened units).

A mathematics check set this value. The perturbation grows to the size of
the attractor in about ln(1/eta) = 14 Lyapunov times. This leaves at least
70 of the 100 Lyapunov times of the burn-in. The margin from the attractor
to the edge of its basin is more than 10^4 eta: about 0.015 to 0.02 for
Rossler, and 0.15 to 0.2 for Chua (whitened units)."""


class Starts(NamedTuple):
    """Hold the start states of the two data trajectories.

    The seed selects these start states.

    Attributes
    ----------
    main_index, estimator_index : int
        The index ``k`` into the statistics orbit after its burn-in.
    main_state, estimator_state : np.ndarray
        The start state ``stats[k] + eta C^{1/2} u``, shape ``(m,)`` for a
        state of dimension ``m``, float64. ``u`` is a standard normal vector.
    """

    main_index: int
    main_state: np.ndarray
    estimator_index: int
    estimator_state: np.ndarray


def draw_starts(
    seed: int,
    system: str,
    stats: np.ndarray,
    unwhiten: np.ndarray,
    eta: float = START_PERTURBATION,
) -> Starts:
    """Draw the start states of the main and the estimator trajectories.

    The draws come from one generator ``make_rng(seed, "start", system)``,
    in this order: ``k_main`` (``integers(0, n)``), ``u_main``
    (``standard_normal(m)``), ``k_est`` and ``u_est``. A start is
    ``stats[k] + eta * (unwhiten @ u)``. This is a point of the sampled
    *invariant measure* (the long-run distribution of the states), moved by
    ``eta`` (whitened units) in a random direction. The label has no
    embedding dimension. Thus the robustness variants of one system, which
    change ``D``, have the same start (common random numbers). This choice
    decides from which points of the attractor the data of the study come.

    Parameters
    ----------
    seed : int
        The master seed (``config.seed``). It can be any non-negative
        integer, also a 62-bit integer.
    system : str
        The system name, which is a label of the generator.
    stats : np.ndarray
        The statistics orbit after its burn-in, shape ``(n, m)`` for ``n``
        states of dimension ``m``.
    unwhiten : np.ndarray
        ``C^{1/2}``, shape ``(m, m)``.
    eta : float, optional
        The size of the perturbation (whitened units).

    Returns
    -------
    Starts
        The two indices and start states.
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
