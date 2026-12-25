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

        The library holds the first ``size`` admissible points, so a smaller
        library is a part of each larger library. ``horizon_max`` is the
        largest forecast horizon (steps).
        """
        noisy = ctx.library_clean + noise * ctx.library_unit_noise
        indices = ctx.library_admissible(size, horizon_max)
        vectors = delay_vectors(noisy, indices, ctx.delay, ctx.embed_dim)
        return cls(indices=indices, noisy_series=noisy, tree=cKDTree(vectors))

    def analog_vectors(self, lib_idx: np.ndarray) -> np.ndarray:
        """Return the mean delay vector of the analogs of each query, (n, D).

        ``lib_idx`` holds the time indices of the ``k`` analogs, ``(n, k)``.
        """
        return self.tree.data[lib_idx - self.indices[0]].mean(axis=1)

    def query(
        self, vectors: np.ndarray, n_analogs: int
    ) -> tuple[np.ndarray, np.ndarray]:
        """Return library time indices and distances of the nearest analogs.

        Both have the shape ``(n, n_analogs)`` for query delay vectors
        ``(n, D)``. The distances are in units of sigma_x.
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
    Here ``V_r`` is the delay vector of the analog retrieved in draw ``r``,
    from ``analog_vecs`` with the shape ``(..., R, D)``, and ``rho`` is
    ``noise``.

    ``N = 0`` if the noise never changes the retrieved analog. ``N`` is
    about 1 if the analog moves by about one noise standard deviation in
    each coordinate.
    """
    centered = analog_vecs - analog_vecs.mean(axis=-2, keepdims=True)
    dim = analog_vecs.shape[-1]
    return np.sqrt(np.mean(np.sum(centered**2, axis=-1), axis=-1) / dim) / noise
