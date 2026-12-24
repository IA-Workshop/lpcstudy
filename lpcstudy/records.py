"""Record types that the stages of the study pass to one another.

``pipeline`` creates these records, and ``analysis``, ``ablation``, ``dump``
and ``experiments`` read them. They live here so that a reader of the records
does not import the pipeline.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

from .allocation import (
    NOISE_SENS_FLOOR,
    ErrorPredictor,
    ProfileProxies,
    RegimeMap,
)
from .config import StudyConfig
from .data import SystemContext
from .ensemble import EnsembleMoments, EvaluationDraws, ForecastSetup
from .oracle import StateOracles


@dataclass
class SplitData:
    """Oracle moments and evaluation draws of one split in one cell."""

    moments: EnsembleMoments
    evals: EvaluationDraws | None


@dataclass
class Cell:
    """The results of one cell (one forecast experiment).

    Attributes
    ----------
    system : str
        System name.
    noise : float
        Noise level.
    library_size : int
        Library size.
    label : str
        Variant label (``"base"`` unless a robustness variant).
    setup : ForecastSetup
        The two forecasters.
    splits : dict[str, SplitData]
        Data per split (core cells: all three; sweep cells: ``"test"`` only,
        restricted to the test-sweep states).
    oracles : dict[str, StateOracles]
        Oracle state quantities per split (same restriction).
    horizons : np.ndarray
        Horizons at which moments and evaluations are stored.
    """

    system: str
    noise: float
    library_size: int
    label: str
    setup: ForecastSetup
    splits: dict[str, SplitData]
    oracles: dict[str, StateOracles]
    horizons: np.ndarray

    @property
    def ctx(self) -> SystemContext:
        """The system context (trajectory, embedding and splits)."""
        return self.setup.ctx


@dataclass
class FittedRules:
    """The allocation rules fitted on construction and calibration data."""

    proxies: ProfileProxies
    global_weights: np.ndarray
    predictor: ErrorPredictor
    regimes: dict[int, RegimeMap]
    chosen_regimes: int
    handled: dict[str, object] = field(default_factory=dict)


@dataclass
class RuleScores:
    """The scores of one rule on one split.

    Attributes
    ----------
    mse : np.ndarray
        Realized mean squared error per horizon ``(nH,)`` (noise-free truth).
    state_mse_ref : np.ndarray
        Per-state realized squared error at ``H_ref`` averaged over draws
        ``(n,)``.
    regret : np.ndarray
        Mean exact excess error ``V(w) - V(w*)`` per horizon ``(nH,)``
        (Theorem P1(a)).
    agreement : float
        Fraction of decisive states at ``H_ref`` where the rule weights the
        better forecaster more (NaN when no state is decisive: visible, not
        replaced; DEF-0001, J).
    km_median, rmst : float
        Kaplan-Meier median and restricted mean of realized horizons
        (Lyapunov times; ``nan`` if horizons are not contiguous).
    durations, events : np.ndarray
        Realized horizons and event flags ``(n, E)`` (empty if not contiguous).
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
