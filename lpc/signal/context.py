"""Hold the measured record of one system, its units and its true states."""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

from lpc.systems.catalog import SystemSpec


@dataclass
class SystemContext:
    """Hold the data of one system that do not depend on noise or library size.

    :func:`build_context` makes one context for each system. The arrays are
    float64. ``L`` is the library length, ``T`` the length of the evaluation
    trajectory, and ``m`` the state dimension. One step is one observation
    interval.
    """

    spec: SystemSpec
    """The system: equations, parameters and start state."""

    lambda_max: float
    """The largest Lyapunov exponent (per natural time unit)."""

    interval: float
    """The observation interval ``Delta`` (natural time units)."""

    delay: int
    """The delay ``tau_d`` (steps)."""

    embed_dim: int
    """The embedding dimension ``D``."""

    acf_time: int
    """The time of ``delay_vectors.autocorrelation_time`` (steps)."""

    spacing: int
    """The distance between sampled states (steps)."""

    obs_mean: float
    """The mean of the observation (observation units)."""

    obs_scale: float
    """The standard deviation ``sigma_x`` of the observation."""

    state_mean: np.ndarray
    """The mean of the invariant measure, ``(m,)``."""

    whiten: np.ndarray
    """``C^{-1/2}``, ``(m, m)``. It changes states to whitened states."""

    unwhiten: np.ndarray
    """``C^{1/2}``, ``(m, m)``. It changes whitened states back."""

    state_cov: np.ndarray
    """The covariance ``C`` of the invariant measure, for the platform record."""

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

    estimator_inputs: np.ndarray
    """Noise-free delay vectors that train the state estimator ``psi``."""

    estimator_targets: np.ndarray
    """The whitened latent states at the *start* of each delay window.

    The order is that of ``estimator_inputs``. The learned estimate is the
    initial value of a Gauss-Newton refinement in these coordinates."""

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

    @property
    def history(self) -> int:
        """Return the delay-window length ``(D-1) tau_d`` in steps."""
        return (self.embed_dim - 1) * self.delay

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

    def whiten_states(self, states: np.ndarray) -> np.ndarray:
        """Return the latent states in whitened coordinates.

        The whitened state is ``C^{-1/2} (s - mean)`` (dimensionless).
        """
        return (states - self.state_mean) @ self.whiten.T
