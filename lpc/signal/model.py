"""Hold what the method knows about one signal and its equations."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from lpc.systems.spec import SystemSpec


@dataclass
class SignalModel:
    """Hold the equations, the units and the training pairs of one signal.

    The forecasts and the conditions use these values. The arrays are
    float64. ``m`` is the state dimension. One step is one observation
    interval. The *whitened* state has unit variance in each direction.
    """

    spec: SystemSpec
    """The system: equations, parameters and start state."""

    interval: float
    """The observation interval ``Delta`` (natural time units)."""

    delay: int
    """The delay ``tau_d`` (steps)."""

    embed_dim: int
    """The embedding dimension ``D``."""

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

    estimator_inputs: np.ndarray
    """Noise-free delay vectors that train the state estimator ``psi``."""

    estimator_targets: np.ndarray
    """The whitened latent states at the *start* of each delay window.

    The order is that of ``estimator_inputs``. The learned estimate is the
    initial value of a Gauss-Newton refinement in these coordinates."""

    @property
    def history(self) -> int:
        """Return the delay-window length ``(D-1) tau_d`` in steps."""
        return (self.embed_dim - 1) * self.delay

    def whiten_states(self, states: np.ndarray) -> np.ndarray:
        """Return the latent states in whitened coordinates.

        The whitened state is ``C^{-1/2} (s - mean)`` (dimensionless).
        """
        return (states - self.state_mean) @ self.whiten.T
