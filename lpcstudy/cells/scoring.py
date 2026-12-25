"""Apply the fitted allocation rules and measure their errors.

``rule_weights`` gives the weight of each rule on one split, and
``score_rules`` gives the error, regret and realized horizon of each rule.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from lpc.blend.closed_form import closed_form_weight
from lpc.blend.profile import deployable_profile
from lpc.blend.weight import excess_mse, oracle_weight
from lpc.floors import TINY
from lpc.horizon.crossing import realized_horizon
from lpc.horizon.survival import kaplan_meier
from lpcstudy.config import StudyConfig
from lpcstudy.records import FittedRules, RuleScores, SplitData


def rule_weights(
    rules: FittedRules,
    split: SplitData,
    noise: float,
    config: StudyConfig,
    horizons: np.ndarray,
) -> dict[str, np.ndarray]:
    """Return the weights of each rule on the evaluation draws of one split.

    A weight of 1 uses only CP, and a weight of 0 uses only PLP. The rules
    are A0 (always CP), A1 (always PLP), A2 (one global weight), A3 (error
    predictor), A4 (closed form from the estimated seeds), A5 (regimes),
    A4o (closed form from the oracle seeds) and A* (the oracle best weight).

    ``noise`` is the noise level of the split, which a deployed rule knows.
    ``horizons`` are those of the arrays of the split (steps).

    Returns
    -------
    dict[str, np.ndarray]
        Map from the rule label to the weights, shape ``(n, E, nH)``: ``n``
        states, ``E`` draws, ``nH`` horizons.
    """
    ev = split.evals
    shape = ev.cp_err.shape
    eps_hat, delta_hat = rules.proxies.seeds(ev, noise)
    profile = deployable_profile(
        ev, rules.proxies, noise, config.steps_per_lyapunov
    )
    regime_map = rules.regimes[rules.chosen_regimes]
    regime = regime_map.assign(profile)
    moments = split.moments
    oracle_cf = closed_form_weight(moments.analog_seed**2, moments.est_seed**2)
    return {
        "A0": np.ones(shape),
        "A1": np.zeros(shape),
        "A2": np.broadcast_to(rules.global_weights[horizons - 1], shape).copy(),
        "A3": rules.predictor.weights(ev.inputs, horizons),
        "A4": np.broadcast_to(
            closed_form_weight(eps_hat**2, delta_hat**2)[..., None], shape
        ).copy(),
        "A5": regime_map.weights[regime][..., horizons - 1],
        "A4o": np.broadcast_to(oracle_cf[:, None, None], shape).copy(),
        "A*": np.broadcast_to(oracle_weight(moments)[:, None, :], shape).copy(),
    }


def score_rules(
    weights: dict[str, np.ndarray],
    split: SplitData,
    horizons: np.ndarray,
    config: StudyConfig,
    theta: float,
) -> dict[str, RuleScores]:
    """Score each rule on a split.

    ``weights`` has the weights of each rule, ``(n, E, nH)``. ``theta`` is the
    error tolerance of the realized horizons (units of the errors).
    ``RuleScores`` defines the scores.
    """
    column = int(np.nonzero(horizons == config.reference_horizon)[0][0])
    task = _Task(
        split=split,
        horizons=horizons,
        column=column,
        ratio=np.sqrt(
            split.moments.sq_cp[:, column]
            / np.maximum(split.moments.sq_plp[:, column], TINY)
        ),
        theta=theta,
        unit_time=config.steps_per_lyapunov,
    )
    return {name: _score(task, w) for name, w in weights.items()}


@dataclass(frozen=True)
class _Task:
    """Hold what the scores of all rules share."""

    split: SplitData
    """The moments and the evaluation draws."""

    horizons: np.ndarray
    """Horizons of the arrays (steps)."""

    column: int
    """Column of the reference horizon."""

    ratio: np.ndarray
    """Root-mean-square error of CP over that of PLP at the reference
    horizon, for each state."""

    theta: float
    """Error tolerance of the realized horizons."""

    unit_time: int
    """Steps of one Lyapunov time."""


def _score(task: _Task, w: np.ndarray) -> RuleScores:
    """Score one rule. Its blended error is ``w e_C + (1 - w) e_P``."""
    ev = task.split.evals
    err = w * ev.cp_err + (1 - w) * ev.plp_err
    sq = err**2
    median, mean, durations, events = _realized(task, err - ev.verify_noise)
    return RuleScores(
        mse=sq.mean(axis=(0, 1)),
        state_mse_ref=sq[:, :, task.column].mean(axis=1),
        regret=np.mean(excess_mse(task.split.moments, w), axis=(0, 1)),
        agreement=_agreement(task, w),
        km_median=median,
        rmst=mean,
        durations=durations,
        events=events,
    )


def _agreement(task: _Task, w: np.ndarray) -> float:
    """Return how often the rule favors the better forecaster.

    Only the *decisive* states count: the errors of the two forecasters differ
    by a factor of at least 1.1. The value is NaN if there are none.
    """
    decisive = np.abs(np.log(task.ratio)) >= np.log(1.1)
    if not decisive.any():
        return float("nan")
    favors_cp = w[:, :, task.column].mean(axis=1) > 0.5
    cp_better = task.ratio < 1.0
    return float(np.mean(favors_cp[decisive] == cp_better[decisive]))


def _realized(
    task: _Task, err: np.ndarray
) -> tuple[float, float, np.ndarray, np.ndarray]:
    """Return the Kaplan-Meier median and mean, the horizons and the events.

    They need every horizon from 1 on. Without them, the two numbers are NaN
    and the two arrays are empty.
    """
    count = len(task.horizons)
    if not np.array_equal(task.horizons, np.arange(1, count + 1)):
        return float("nan"), float("nan"), np.empty(0), np.empty(0)
    durations, events = realized_horizon(err, task.horizons, task.theta)
    curve = kaplan_meier(durations, events, count)
    lt = task.unit_time
    median, mean = curve.median() / lt, curve.restricted_mean() / lt
    return median, mean, durations, events
