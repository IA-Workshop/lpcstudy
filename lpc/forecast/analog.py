"""Forecast by analogy: find the most similar past, and copy what came next.

The search gives two of the four conditions. *Recurrence* is the distance to the
nearest past example. *Noise sensitivity* is how far the noise moves the example
that the search finds (:func:`retrieval_spread`).
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from scipy.spatial import cKDTree

from lpc.signal.context import SystemContext
from lpc.signal.delay_vectors import delay_vectors
from lpc.threads import worker_count


@dataclass
class AnalogLibrary:
    """Hold the nearest-neighbor search over the library delay vectors.

    The library is a long noisy trajectory. CP finds the library vector
    nearest to the query and copies the observations after it.

    Attributes
    ----------
    indices : np.ndarray
        Admissible library time indices (steps).
    noisy_series : np.ndarray
        Noisy normalized library observations (units of sigma_x).
    tree : cKDTree
        Search tree over the admissible delay vectors.
    """

    indices: np.ndarray
    noisy_series: np.ndarray
    tree: cKDTree

    @classmethod
    def build(
        cls, ctx: SystemContext, noise: float, size: int, horizon_max: int
    ) -> "AnalogLibrary":
        """Build a library of ``size`` analogs at noise level ``noise``.

        Parameters
        ----------
        ctx : SystemContext
            System context.
        noise : float
            Observation-noise level (fraction of sigma_x).
        size : int
            Library size ``n_lib``: the first ``n_lib`` admissible points.
            So a smaller library is a part of each larger library.
        horizon_max : int
            Largest forecast horizon (steps).

        Returns
        -------
        AnalogLibrary
            The library.
        """
        noisy = ctx.library_clean + noise * ctx.library_unit_noise
        indices = ctx.library_admissible(size, horizon_max)
        vectors = delay_vectors(noisy, indices, ctx.delay, ctx.embed_dim)
        return cls(indices=indices, noisy_series=noisy, tree=cKDTree(vectors))

    def analog_vectors(self, lib_idx: np.ndarray) -> np.ndarray:
        """Return the delay vectors of the selected analogs.

        Parameters
        ----------
        lib_idx : np.ndarray
            Library time indices, shape ``(n, k)``: ``n`` queries and ``k``
            analogs.

        Returns
        -------
        np.ndarray
            Mean delay vector of the ``k`` analogs of each query, shape
            ``(n, D)`` for the embedding dimension ``D``.
        """
        return self.tree.data[lib_idx - self.indices[0]].mean(axis=1)

    def query(
        self, vectors: np.ndarray, n_analogs: int
    ) -> tuple[np.ndarray, np.ndarray]:
        """Return library time indices and distances of the nearest analogs.

        Parameters
        ----------
        vectors : np.ndarray
            Query delay vectors, shape ``(n, D)``: ``n`` queries, embedding
            dimension ``D``.
        n_analogs : int
            Number of analogs ``k``.

        Returns
        -------
        tuple[np.ndarray, np.ndarray]
            Time indices (steps) and distances (units of sigma_x), each of
            shape ``(n, k)``.
        """
        dist, pos = self.tree.query(
            vectors, k=n_analogs, workers=worker_count()
        )
        dist = dist.reshape(len(vectors), n_analogs)
        pos = pos.reshape(len(vectors), n_analogs)
        return self.indices[pos], dist


def retrieval_spread(analog_vecs: np.ndarray, noise: float) -> np.ndarray:
    """Return the noise sensitivity ``N`` of the analog retrieval.

    ``N`` is the fourth local predictability condition (Theorem P2(c),
    v3). The formula is ``N = sqrt(mean_r ||V_r - mean_r V_r||^2 / D) / rho``.
    Here ``V_r`` is the delay vector of the analog retrieved in draw ``r``.
    ``N = 0`` if the noise never changes the retrieved analog. ``N`` is
    about 1 if the analog moves by about one noise standard deviation in
    each coordinate.

    Parameters
    ----------
    analog_vecs : np.ndarray
        Retrieved analog delay vectors, shape ``(..., R, D)``, for ``R``
        draws.
    noise : float
        Noise level ``rho`` (fraction of sigma_x).

    Returns
    -------
    np.ndarray
        Noise sensitivity, shape ``(...)`` (dimensionless).
    """
    centered = analog_vecs - analog_vecs.mean(axis=-2, keepdims=True)
    dim = analog_vecs.shape[-1]
    return np.sqrt(np.mean(np.sum(centered**2, axis=-1), axis=-1) / dim) / noise
