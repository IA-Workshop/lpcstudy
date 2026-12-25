"""Hold what both forecasts need, and compile their functions once."""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass, field

from lpc.conditions.instability import make_amplification
from lpc.forecast.paths import make_observation_paths
from lpc.signal.model import SignalModel
from lpc.state.estimator import StateEstimator


@dataclass
class ForecastSetup:
    """Hold the inputs of the CP and PLP forecasts at one noise level.

    The two private fields cache the compiled functions by step count.
    """

    ctx: SignalModel
    """The signal and its equations."""

    noise: float
    """Observation-noise level ``rho`` (fraction of sigma_x)."""

    estimator: StateEstimator
    """State estimator ``psi``.

    It makes a learned initial guess, then refines it with the model."""

    model_step: Callable
    """Flow map of PLP: the nominal model or a misspecified model."""

    n_analogs: int = 1
    """Number ``k`` of analogs that CP averages."""

    _paths: dict[int, Callable] = field(default_factory=dict, repr=False)
    """Compiled observation paths, by number of steps."""

    _amp: dict[int, Callable] = field(default_factory=dict, repr=False)
    """Compiled amplification functions, by number of steps."""

    def paths(self, n_steps: int) -> Callable:
        """Return the compiled function of the PLP observation path.

        The path has ``n_steps`` steps. The function is compiled at the
        first call and cached.
        """
        if n_steps not in self._paths:
            self._paths[n_steps] = make_observation_paths(
                self.model_step,
                self.ctx.spec.observed_index,
                self.ctx.obs_mean,
                self.ctx.obs_scale,
                n_steps,
            )
        return self._paths[n_steps]

    def amplification(self, n_steps: int) -> Callable:
        """Return the compiled function of the model amplification ``g_H``.

        The amplification is the factor by which the model stretches a small
        error in the state over ``H`` steps (dimensionless). It gives the
        deployable growth proxies. The function covers ``n_steps`` steps and
        is cached.
        """
        if n_steps not in self._amp:
            self._amp[n_steps] = make_amplification(
                self.model_step,
                self.ctx.spec.observed_index,
                self.ctx.obs_scale,
                self.ctx.unwhiten,
                n_steps,
            )
        return self._amp[n_steps]
