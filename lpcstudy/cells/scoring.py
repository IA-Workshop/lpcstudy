"""Apply the fitted allocation rules and measure their errors.

``rule_weights`` gives the weight of each rule on one split, and
``score_rules`` gives the error, regret and realized horizon of each rule.
"""

from __future__ import annotations

import numpy as np

from lpc.blend.closed_form import closed_form_weight
from lpc.blend.profile import deployable_profile
from lpc.blend.weight import excess_mse, oracle_weight
from lpc.floors import TINY
from lpc.horizon.crossing import realized_horizon
from lpc.horizon.survival import kaplan_meier
from lpcstudy.config import StudyConfig
from lpcstudy.records import FittedRules, RuleScores, SplitData


# Evaluation.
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

    Parameters
    ----------
    rules : FittedRules
        Fitted rules.
    split : SplitData
        Split with evaluation draws and oracle moments.
    noise : float
        Noise level of the split (dimensionless). A deployed rule knows it.
    config : StudyConfig
        Study configuration.
    horizons : np.ndarray
        Horizons of the arrays of the split (steps).

    Returns
    -------
    dict[str, np.ndarray]
        Map from the rule label to the weights (dimensionless), shape
        ``(n, E, nH)``: ``n`` states, ``E`` draws, ``nH`` horizons.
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

    For each rule the blended error is ``w e_C + (1 - w) e_P``. The scores
    are its mean squared error, and its *regret*: the excess over the best
    weight. They are also its agreement with the better forecaster, and the
    Kaplan-Meier summary of its realized horizons. A state is *decisive* if
    the root-mean-square (RMS) errors of CP and PLP at ``H_ref`` differ by a
    factor of at least 1.1.

    Parameters
    ----------
    weights : dict[str, np.ndarray]
        Rule weights, shape ``(n, E, nH)`` (dimensionless).
    split : SplitData
        Split data.
    horizons : np.ndarray
        Horizons (steps).
    config : StudyConfig
        Study configuration.
    theta : float
        Error tolerance of the realized horizons (units of the errors).

    Returns
    -------
    dict[str, RuleScores]
        Scores of each rule.
    """
    ev, moments = split.evals, split.moments
    ref = int(np.nonzero(horizons == config.reference_horizon)[0][0])
    decisive_ratio = np.sqrt(
        moments.sq_cp[:, ref] / np.maximum(moments.sq_plp[:, ref], TINY)
    )
    decisive = np.abs(np.log(decisive_ratio)) >= np.log(1.1)
    cp_better = decisive_ratio < 1.0
    contiguous = np.array_equal(horizons, np.arange(1, len(horizons) + 1))
    lt = config.steps_per_lyapunov
    scores: dict[str, RuleScores] = {}
    for name, w in weights.items():
        err = w * ev.cp_err + (1 - w) * ev.plp_err
        sq = err**2
        regret = np.mean(excess_mse(moments, w), axis=(0, 1))
        favors_cp = w[:, :, ref].mean(axis=1) > 0.5
        agreement = (
            float(np.mean(favors_cp[decisive] == cp_better[decisive]))
            if decisive.any()
            else float("nan")
        )
        km_median = rmst = float("nan")
        durations = events = np.empty(0)
        if contiguous:
            durations, events = realized_horizon(
                err - ev.verify_noise, horizons, theta
            )
            curve = kaplan_meier(durations, events, len(horizons))
            km_median, rmst = curve.median() / lt, curve.restricted_mean() / lt
        scores[name] = RuleScores(
            mse=sq.mean(axis=(0, 1)),
            state_mse_ref=sq[:, :, ref].mean(axis=1),
            regret=regret,
            agreement=agreement,
            km_median=km_median,
            rmst=rmst,
            durations=durations,
            events=events,
        )
    return scores
