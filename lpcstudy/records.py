"""Record types that the stages of the study pass to one another.

``cells`` creates these records, and the folders ``hypotheses``,
``sensitivity``, ``dump`` and ``run`` read them. They live here so that
a reader of the records does not import the code that makes them.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

from lpc.blend.profile import NOISE_SENS_FLOOR, ProfileProxies
from lpc.blend.regimes import RegimeMap
from lpcstudy.baselines.error_predictor import ErrorPredictor
from lpcstudy.config import StudyConfig
from lpcstudy.data.context import SystemContext
from lpcstudy.evaluation.exact import StateOracles
from lpcstudy.evaluation.moments import EnsembleMoments
from lpcstudy.evaluation.scoring import EvaluationDraws
from lpcstudy.evaluation.setup import ScoringSetup


@dataclass
class SplitData:
    """Hold the oracle moments and evaluation draws of one split of a cell."""

    moments: EnsembleMoments
    """Oracle moments of the states of the split."""

    evals: EvaluationDraws | None
    """Evaluation draws, or None if the cell has none."""


@dataclass
class Cell:
    """Hold the results of one cell."""

    system: str
    """System name."""

    noise: float
    """Noise level ``rho``, as a fraction of sigma_x."""

    library_size: int
    """Number of points in the analog library."""

    label: str
    """Variant label. ``"base"`` is not a robustness variant."""

    setup: ScoringSetup
    """The two forecasters."""

    splits: dict[str, SplitData]
    """Data of each split.

    A core cell has all three splits. A sweep cell has only ``"test"``, with
    only the test-sweep states."""

    oracles: dict[str, StateOracles]
    """Oracle quantities of the same states."""

    horizons: np.ndarray
    """Horizons of the stored moments and evaluations (steps)."""

    @property
    def ctx(self) -> SystemContext:
        """Return the system context (trajectory, embedding and splits)."""
        return self.setup.ctx


@dataclass
class FittedRules:
    """Hold the allocation rules fitted on construction and calibration data."""

    proxies: ProfileProxies
    """Fitted deployable proxies of the seeds and of the observability."""

    global_weights: np.ndarray
    """Weight of rule A2 for each horizon, ``(H_max,)``."""

    predictor: ErrorPredictor
    """Error predictor of rule A3."""

    regimes: dict[int, RegimeMap]
    """Calibrated regime maps of rule A5, by the number of regimes ``K``."""

    chosen_regimes: int
    """The chosen ``K``."""

    handled: dict[str, object] = field(default_factory=dict)
    """Counters of the fit. Empty if the rules are not from ``fit_rules``."""


@dataclass
class RuleScores:
    """Hold the scores of one rule on one split.

    Shapes use ``n`` states, ``E`` draws and ``nH`` horizons. Errors are
    against the noise-free truth, and squared errors have their squared units.
    """

    mse: np.ndarray
    """Mean squared error for each horizon, ``(nH,)``."""

    state_mse_ref: np.ndarray
    """Squared error of each state at ``H_ref``, averaged over the draws,
    ``(n,)``."""

    regret: np.ndarray
    """Mean exact excess error ``V(w) - V(w*)`` for each horizon, ``(nH,)``
    (Theorem P1(a))."""

    agreement: float
    """Fraction of the decisive states at ``H_ref`` where the rule gives more
    weight to the better forecaster.

    It is NaN if no state is decisive. The NaN stays visible."""

    km_median: float
    """Kaplan-Meier median of the realized horizons (Lyapunov times).

    It is NaN if the horizons are not contiguous."""

    rmst: float
    """Restricted mean of the realized horizons, with the same rule."""

    durations: np.ndarray = field(default_factory=lambda: np.empty(0))
    """Realized horizons, ``(n, E)``. Empty if not contiguous."""

    events: np.ndarray = field(default_factory=lambda: np.empty(0))
    """Event flags, ``(n, E)``. Empty if not contiguous."""


def oracle_profile(cell: Cell, split: str, config: StudyConfig) -> np.ndarray:
    """Oracle four-coordinate profile of one split, one row per state.

    The coordinates are ``ln(eps_s/rho)``, ``ln(delta/rho)``, the growth rate
    per Lyapunov time, and the log noise sensitivity (with a floor so the log
    is defined).
    """
    m, o = cell.splits[split].moments, cell.oracles[split]
    return np.column_stack(
        [
            np.log(m.analog_seed / cell.noise),
            np.log(m.est_seed / cell.noise),
            o.growth * config.steps_per_lyapunov,
            np.log(m.noise_sens + NOISE_SENS_FLOOR),
        ]
    )
