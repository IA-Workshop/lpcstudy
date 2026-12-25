"""Hold the simulated records of one system, with the true states."""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

from lpc.signal.model import SignalModel


@dataclass
class SystemContext(SignalModel):
    """Hold the data of one system that do not depend on noise or library size.

    :func:`build_context` makes one context for each system. The arrays are
    float64. ``L`` is the library length, ``T`` the length of the evaluation
    trajectory, and ``m`` the state dimension. One step is one observation
    interval.
    """

    lambda_max: float
    """The largest Lyapunov exponent (per natural time unit)."""

    acf_time: int
    """The time of ``delay_vectors.autocorrelation_time`` (steps)."""

    spacing: int
    """The distance between sampled states (steps)."""

    state_cov: np.ndarray
    """The covariance ``C`` of the invariant measure, ``(m, m)``."""

    library_states: np.ndarray
    """The latent (hidden) library states, ``(L, m)``."""

    library_clean: np.ndarray
    """The normalized noise-free library observations, ``(L,)``."""

    library_unit_noise: np.ndarray
    """Standard normal library noise, ``(L,)``.

    A later step multiplies it by the noise level ``rho``."""

    eval_states: np.ndarray
    """The latent states of the evaluation trajectory, ``(T, m)``."""

    eval_clean: np.ndarray
    """The normalized noise-free evaluation observations, ``(T,)``."""

    split_indices: dict[str, np.ndarray]
    """The time indices of each split, into the evaluation trajectory."""

    meta: dict = field(default_factory=dict)
    """Diagnostic data: sizes, timings, and these items.

    * ``lyapunov_orbit_max_abs`` and ``trajectory_max_abs`` (keys
      ``statistics``, ``main`` and ``estimator``): ``max |x|`` of each orbit
      with its burn-in, from the guard that refuses a diverging orbit.
    * ``start_index`` and ``start_state`` (keys ``main`` and ``estimator``):
      the raw start of each orbit, before the burn-in.
    * ``main_digest`` and ``estimator_digest``: ``digests.array_digest`` of
      the trajectories after the burn-in. They show if two runs used the same
      trajectory, which sets the tier of a comparison between devices."""

    def library_admissible(self, size: int, horizon_max: int) -> np.ndarray:
        """Return the library times that can be analogs.

        An *analog* is a past library state that CP uses. It needs a full
        delay window before it, and ``horizon_max`` future values after it
        (steps). ``size`` is the library size ``n_lib``.

        Raises
        ------
        ValueError
            If the stored library is too short for ``size`` and
            ``horizon_max``.
        """
        indices = np.arange(self.history, self.history + size)
        if indices[-1] + horizon_max >= len(self.library_clean):
            raise ValueError("library segment too short for requested size")
        return indices
