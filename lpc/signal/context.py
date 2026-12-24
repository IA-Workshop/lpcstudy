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
    trajectory, and ``m`` the state dimension.

    Attributes
    ----------
    spec : SystemSpec
        The system description (equations, parameters, start state).
    lambda_max : float
        The largest Lyapunov exponent (per natural time unit of the
        equations). It is the growth rate of very small errors.
    interval : float
        The observation interval ``Delta`` (natural time units). One step is
        one interval.
    delay : int
        The delay ``tau_d`` in steps.
    embed_dim : int
        The embedding dimension ``D``.
    acf_time : int
        The autocorrelation time of ``x`` in steps (envelope definition, see
        :func:`lpc.signal.delay_vectors.autocorrelation_time`).
    spacing : int
        The distance between sampled states (steps).
    obs_mean, obs_scale : float
        The mean and the standard deviation ``sigma_x`` of the observation
        (observation units).
    state_mean : np.ndarray
        The mean of the invariant measure, shape ``(m,)``.
    whiten, unwhiten : np.ndarray
        ``C^{-1/2}`` and ``C^{1/2}``, shape ``(m, m)``. They change states
        to whitened states and back.
    state_cov : np.ndarray
        The covariance ``C = np.cov(stats.T)`` of the invariant measure,
        from which ``whiten`` and ``unwhiten`` come. The context keeps it
        for the platform record.
    library_states : np.ndarray
        The latent (hidden) library states, shape ``(L, m)``.
    library_clean : np.ndarray
        The normalized noise-free library observations, shape ``(L,)``.
    library_unit_noise : np.ndarray
        Standard normal library noise, shape ``(L,)``. A later step
        multiplies it by the noise level ``rho`` (fraction of sigma_x).
    eval_states : np.ndarray
        The latent states of the evaluation trajectory, shape ``(T, m)``.
    eval_clean : np.ndarray
        The normalized noise-free observations of the evaluation
        trajectory, shape ``(T,)``.
    split_indices : dict[str, np.ndarray]
        The time indices of each split, into the evaluation trajectory.
    estimator_inputs : np.ndarray
        Noise-free delay vectors for the training of the state estimator
        ``psi``.
    estimator_targets : np.ndarray
        The whitened latent states at the *start* of each delay window
        (``s_{t-(D-1) tau}``), in the order of ``estimator_inputs``. The
        learned estimate is the initial value of a Gauss-Newton refinement
        in these coordinates.
    meta : dict
        Diagnostic data: sizes, timings, and these items.

        * Orbit maxima of the *orbit guard* (the check that refuses a
          diverging orbit). ``lyapunov_orbit_max_abs`` is the maximum of the
          Lyapunov orbit. ``trajectory_max_abs`` has the keys
          ``statistics``, ``main`` and ``estimator``. Each value is
          ``max |x|`` of that orbit, with the burn-in.
        * The start states: ``start_index`` and ``start_state``, with the
          keys ``main`` and ``estimator``. Each is the raw start, before the
          burn-in.
        * ``main_digest`` and ``estimator_digest``: the SHA-256 digests of
          the main and estimator trajectories after the burn-in (float64,
          C order, see ``digests.array_digest``). They show if two runs
          used the same trajectory, which sets the tier of a comparison
          between devices. ``context_record`` writes them to the results.
    """

    spec: SystemSpec
    lambda_max: float
    interval: float
    delay: int
    embed_dim: int
    acf_time: int
    spacing: int
    obs_mean: float
    obs_scale: float
    state_mean: np.ndarray
    whiten: np.ndarray
    unwhiten: np.ndarray
    state_cov: np.ndarray
    library_states: np.ndarray
    library_clean: np.ndarray
    library_unit_noise: np.ndarray
    eval_states: np.ndarray
    eval_clean: np.ndarray
    split_indices: dict[str, np.ndarray]
    estimator_inputs: np.ndarray
    estimator_targets: np.ndarray
    meta: dict = field(default_factory=dict)

    @property
    def history(self) -> int:
        """Return the delay-window length ``(D-1) tau_d`` in steps."""
        return (self.embed_dim - 1) * self.delay

    def library_admissible(self, size: int, horizon_max: int) -> np.ndarray:
        """Return the library indices that can be analogs.

        An *analog* is a past library state that CP uses. It needs a full
        delay window before it and ``horizon_max`` future values after it.
        Thus only some library times can be analogs.

        Parameters
        ----------
        size : int
            The library size ``n_lib``.
        horizon_max : int
            The largest forecast horizon (steps). Each analog needs this
            number of future values.

        Returns
        -------
        np.ndarray
            Library time indices ``i`` with full history and full future.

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
