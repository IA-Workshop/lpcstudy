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
    """Hold the oracle moments and evaluation draws of one split of a cell.

    Attributes
    ----------
    moments : EnsembleMoments
        Oracle moments of the states of the split.
    evals : EvaluationDraws or None
        Evaluation draws, or None if the cell has no evaluation draws.
    """

    moments: EnsembleMoments
    evals: EvaluationDraws | None


@dataclass
class Cell:
    """Hold the results of one cell.

    Attributes
    ----------
    system : str
        System name.
    noise : float
        Noise level rho, as a fraction of sigma_x (dimensionless).
    library_size : int
        Number of points in the analog library.
    label : str
        Variant label. It is ``"base"`` for a cell that is not a robustness
        variant.
    setup : ScoringSetup
        The two forecasters.
    splits : dict[str, SplitData]
        Data for each split. A core cell has all three splits. A sweep cell
        has only ``"test"``, with only the test-sweep states.
    oracles : dict[str, StateOracles]
        Oracle quantities of the states for each split, with the same
        restriction.
    horizons : np.ndarray
        Horizons of the stored moments and evaluations (steps).
    """

    system: str
    noise: float
    library_size: int
    label: str
    setup: ScoringSetup
    splits: dict[str, SplitData]
    oracles: dict[str, StateOracles]
    horizons: np.ndarray

    @property
    def ctx(self) -> SystemContext:
        """Return the system context (trajectory, embedding and splits)."""
        return self.setup.ctx


@dataclass
class FittedRules:
    """Hold the allocation rules fitted on construction and calibration data.

    Attributes
    ----------
    proxies : ProfileProxies
        Fitted deployable proxies of the seeds and of the observability.
    global_weights : np.ndarray
        Rule A2 weight for each horizon 1..H_max, shape ``(H_max,)``
        (dimensionless).
    predictor : ErrorPredictor
        Rule A3 error predictor.
    regimes : dict[int, RegimeMap]
        Calibrated rule A5 regime maps, by the number of regimes ``K``.
    chosen_regimes : int
        The chosen ``K``.
    handled : dict[str, object]
        Counters of the fit (``fit_counters``). Empty if the rules do not
        come from ``fit_rules``.
    """

    proxies: ProfileProxies
    global_weights: np.ndarray
    predictor: ErrorPredictor
    regimes: dict[int, RegimeMap]
    chosen_regimes: int
    handled: dict[str, object] = field(default_factory=dict)


@dataclass
class RuleScores:
    """Hold the scores of one rule on one split.

    Shapes use ``n`` states, ``E`` draws and ``nH`` horizons.

    Attributes
    ----------
    mse : np.ndarray
        Realized mean squared error against the noise-free truth for each
        horizon, shape ``(nH,)`` (squared error units).
    state_mse_ref : np.ndarray
        Realized squared error of each state at ``H_ref``, averaged over the
        draws, shape ``(n,)`` (squared error units).
    regret : np.ndarray
        Mean exact excess error ``V(w) - V(w*)`` for each horizon, shape
        ``(nH,)`` (Theorem P1(a)) (squared error units).
    agreement : float
        Fraction of the decisive states at ``H_ref`` where the rule gives
        more weight to the better forecaster. It is NaN if no state is
        decisive. The NaN stays visible and is not replaced.
    km_median, rmst : float
        Kaplan-Meier median and restricted mean of the realized horizons
        (Lyapunov times). NaN if the horizons are not contiguous.
    durations, events : np.ndarray
        Realized horizons and event flags, shape ``(n, E)``. Empty if the
        horizons are not contiguous.
    """

    mse: np.ndarray
    state_mse_ref: np.ndarray
    regret: np.ndarray
    agreement: float
    km_median: float
    rmst: float
    durations: np.ndarray = field(default_factory=lambda: np.empty(0))
    events: np.ndarray = field(default_factory=lambda: np.empty(0))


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
