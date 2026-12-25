"""Run the three regime tests together."""

from __future__ import annotations

import numpy as np

from lpc.blend.profile import deployable_profile
from lpc.blend.regimes import regime_regret, state_horizon_target
from lpc.blend.weight import curvature, oracle_weight
from lpcstudy.config import StudyConfig
from lpcstudy.hypotheses.h3.importances import h3b_importances
from lpcstudy.hypotheses.h3.regime_cost import h3c_ratio
from lpcstudy.hypotheses.h3.regime_horizons import h3a_logrank
from lpcstudy.hypotheses.identifiers import check_keys
from lpcstudy.records import Cell, FittedRules, RuleScores


def h3_regimes(
    cell: Cell,
    rules: FittedRules,
    scores: dict[str, RuleScores],
    config: StudyConfig,
) -> dict:
    """Test H3a to H3c and give the regime curve.

    Parameters
    ----------
    cell : Cell
        Core cell.
    rules : FittedRules
        Fitted rules, with the regime maps.
    scores : dict[str, RuleScores]
        Test scores, for H3a and H3c.
    config : StudyConfig
        Study configuration.
    """
    profile = _profile(cell, "test", rules, config)
    out = {
        "H3a": _horizon_test(cell, rules, scores["A5"], profile, config),
        "H3b": _structure_test(cell, rules, config),
        "H3c": h3c_ratio(
            scores["A5"].state_mse_ref,
            scores["A4"].state_mse_ref,
            config,
            cell.system,
        ),
        "regime_curve": _regime_curve(cell, rules, profile, config),
    }
    check_keys(out)
    return out


def _profile(
    cell: Cell, split: str, rules: FittedRules, config: StudyConfig
) -> np.ndarray:
    """Return the deployable profile of one split."""
    return deployable_profile(
        cell.splits[split].evals,
        rules.proxies,
        cell.noise,
        config.steps_per_lyapunov,
    )


def _horizon_test(
    cell: Cell,
    rules: FittedRules,
    a5: RuleScores,
    profile: np.ndarray,
    config: StudyConfig,
) -> dict:
    """Return H3a for the chosen number of regimes, on the first draw."""
    chosen = rules.regimes[rules.chosen_regimes]
    return h3a_logrank(
        chosen.assign(profile)[:, 0],
        a5.durations[:, 0],
        a5.events[:, 0],
        chosen.horizons_km,
        state_horizon_target(
            cell.splits["test"].moments, cell.noise, config.primary_threshold
        ),
        config.steps_per_lyapunov,
        rules.chosen_regimes,
    )


def _structure_test(
    cell: Cell, rules: FittedRules, config: StudyConfig
) -> dict:
    """Return H3b on the construction states."""
    m = cell.splits["construction"].moments
    col = config.reference_horizon - 1
    horizon = state_horizon_target(m, cell.noise, config.primary_threshold)
    return h3b_importances(
        _profile(cell, "construction", rules, config),
        oracle_weight(m)[:, col],
        curvature(m)[:, col],
        np.log(horizon),
        config,
        cell.system,
    )


def _regime_curve(
    cell: Cell, rules: FittedRules, profile: np.ndarray, config: StudyConfig
) -> dict:
    """Return the regret ratio and the real number of regimes for each ``K``."""
    m = cell.splits["test"].moments
    col = config.reference_horizon - 1
    return {
        "regret_ratio_by_K": {
            str(k): regime_regret(regimes, profile, m, col)[1]
            for k, regimes in rules.regimes.items()
        },
        "realized_K": {
            str(k): regimes.n_regimes for k, regimes in rules.regimes.items()
        },
    }
