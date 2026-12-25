"""Rehearse each repair of the analog forecast on the nearby stored moments.

The error of an analog forecast depends on which stored moment is the nearest,
and that is partly luck. A rehearsal repeats the noisy search many times among
the ``K`` stored moments near the present one, and gives the root-mean-square
error over the repetitions.

A longer record is not available yet. Its new moments are modeled by the same
neighborhood, made smaller. If the attractor has the local dimension ``d``, a
record with ``c`` times as many moments has its neighbors closer by the factor
``c^(-1/d)``.
"""

from __future__ import annotations

from dataclasses import dataclass

import jax
import jax.numpy as jnp
import numpy as np
from scipy.spatial import cKDTree

from lpc.threads import worker_count


@dataclass(frozen=True)
class Neighborhood:
    """Hold the stored moments near each present moment.

    ``n`` counts the present moments, ``K`` the neighbors and ``D`` the
    readings of a delay vector.
    """

    vectors: np.ndarray
    """Neighbor delay vector minus the present one, ``(n, K, D)``."""

    errors: np.ndarray
    """First-order forecast error if CP copies the neighbor, ``(n, K)``."""


def find_neighborhood(
    stored: tuple[np.ndarray, np.ndarray],
    present: tuple[np.ndarray, np.ndarray],
    gradient: np.ndarray,
    count: int = 200,
    directed: bool = True,
) -> Neighborhood:
    """Find the stored moments near each present moment.

    Parameters
    ----------
    stored, present : tuple[np.ndarray, np.ndarray]
        Delay vectors ``(L, D)`` or ``(n, D)``, and whitened states ``(L, m)``
        or ``(n, m)``, of the stored and of the present moments.
    gradient : np.ndarray
        Sensitivity of the forecast to the present state, ``(n, m)``.
    count : int, optional
        Number ``K`` of neighbors.
    directed : bool, optional
        False gives the control: each offset keeps its size and gets a random
        direction.
    """
    _, near = cKDTree(stored[0]).query(
        present[0], k=count, workers=worker_count()
    )
    offsets = stored[1][near] - present[1][:, None]
    if directed:
        errors = np.einsum("nkm,nm->nk", offsets, gradient)
    else:
        size = np.linalg.norm(offsets, axis=2) / np.sqrt(offsets.shape[2])
        errors = size * np.linalg.norm(gradient, axis=1)[:, None]
    return Neighborhood(stored[0][near] - present[0][:, None], errors)


def rehearse_search(
    near: Neighborhood,
    noise: float,
    rng: np.random.Generator,
    growth: float = 1.0,
    dimension: float = 2.0,
    draws: int = 128,
    batch: int = 25,
    kept_share: float = 0.5,
) -> np.ndarray:
    """Return the predicted error of the analog forecast, ``(n,)``.

    Parameters
    ----------
    near : Neighborhood
        The stored moments near each present moment.
    noise : float
        Noise level of the query, of the record and of the copied reading.
    rng : np.random.Generator
        Generator of the repetitions.
    growth : float, optional
        Length of the record relative to the present record, at least 1.
    dimension : float, optional
        Local dimension ``d`` of the attractor.
    draws : int, optional
        Number of repetitions.
    batch : int, optional
        Number of moments in one call. It changes only the memory use and the
        order of the random numbers.
    kept_share : float, optional
        Share of the shrunk neighbors that each repetition keeps. The random
        subset makes the new record different each time.

    Raises
    ------
    ValueError
        If ``growth`` is below 1.
    """
    if growth < 1.0:
        raise ValueError(f"growth must be at least 1, got {growth}")
    # The new part of the record is ``growth - 1`` times the old part. Each
    # repetition keeps a share of the shrunk neighbors, so they must be closer.
    extra = growth > 1.0
    factor = ((growth - 1.0) / kept_share) ** (-1.0 / dimension) if extra else 1
    found = []
    for first in range(0, len(near.errors), batch):
        part = slice(first, first + batch)
        vectors, errors = near.vectors[part], near.errors[part]
        shape = (len(errors), draws, *vectors.shape[1:])
        query = rng.standard_normal((shape[0], draws, 1, shape[3]))
        groups = [(vectors, rng.standard_normal(shape), errors, None)]
        if extra:
            kept = rng.random(shape[:3]) < kept_share
            groups.append(
                (
                    factor * vectors,
                    rng.standard_normal(shape),
                    factor * errors,
                    kept,
                )
            )
        found.append(np.asarray(_search(groups, query, noise)))
    return np.sqrt(np.concatenate(found) + noise**2)


@jax.jit
def _search(groups: list, query: jnp.ndarray, noise: float) -> jnp.ndarray:
    """Return the mean squared error over the repetitions of the search."""
    distances, errors = [], []
    for vectors, unit, error, kept in groups:
        gap = vectors[:, None] + noise * (unit - query)
        distance = jnp.sum(gap**2, axis=3)
        if kept is not None:
            distance = jnp.where(kept, distance, jnp.inf)
        distances.append(distance)
        errors.append(jnp.broadcast_to(error[:, None], distance.shape))
    nearest = jnp.argmin(jnp.concatenate(distances, axis=2), axis=2)
    copied = jnp.take_along_axis(
        jnp.concatenate(errors, axis=2), nearest[:, :, None], axis=2
    )
    return jnp.mean(copied[:, :, 0] ** 2, axis=1)
