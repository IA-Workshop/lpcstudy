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

    The three tests are sufficiency, structure and the cost of regimes.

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

    Returns
    -------
    dict
        Results of H3a (:func:`h3a_logrank`), H3b (:func:`h3b_importances`)
        and H3c (:func:`h3c_ratio`), and the reported ``regime_curve``: the
        regret ratio and the realized number of regimes for each requested
        ``K``.
    """
    test = cell.splits["test"]
    m, ev = test.moments, test.evals
    col = config.reference_horizon - 1
    lt = config.steps_per_lyapunov
    profile = deployable_profile(ev, rules.proxies, cell.noise, lt)
    curve = {
        k: regime_regret(rmap, profile, m, col)[1]
        for k, rmap in rules.regimes.items()
    }
    realized = {k: rmap.n_regimes for k, rmap in rules.regimes.items()}

    chosen = rules.chosen_regimes
    rmap = rules.regimes[chosen]
    regime = rmap.assign(profile)
    t_state = state_horizon_target(m, cell.noise, config.primary_threshold)
    a5 = scores["A5"]
    h3a = h3a_logrank(
        regime[:, 0],
        a5.durations[:, 0],
        a5.events[:, 0],
        rmap.horizons_km,
        t_state,
        lt,
        chosen,
    )

    regime_curve = {
        "regret_ratio_by_K": {str(k): v for k, v in curve.items()},
        "realized_K": {str(k): v for k, v in realized.items()},
    }

    con = cell.splits["construction"]
    con_profile = deployable_profile(con.evals, rules.proxies, cell.noise, lt)
    h3b = h3b_importances(
        con_profile,
        oracle_weight(con.moments)[:, col],
        curvature(con.moments)[:, col],
        np.log(
            state_horizon_target(
                con.moments, cell.noise, config.primary_threshold
            )
        ),
        config,
        cell.system,
    )

    h3c = h3c_ratio(
        scores["A5"].state_mse_ref,
        scores["A4"].state_mse_ref,
        config,
        cell.system,
    )
    out = {"H3a": h3a, "H3b": h3b, "H3c": h3c, "regime_curve": regime_curve}
    check_keys(out)
    return out
