"""Remove each condition from the regime tree."""

from __future__ import annotations

import numpy as np

from lpc.blend.profile import deployable_profile
from lpc.blend.regimes import state_horizon_target
from lpc.blend.weight import oracle_weight
from lpc.randomness import make_rng
from lpcstudy.cells.rules import fit_regime_maps
from lpcstudy.cells.scoring import score_rules
from lpcstudy.config import StudyConfig
from lpcstudy.records import Cell, FittedRules
from lpcstudy.sensitivity.ablation.conditions import CONDITIONS
from lpcstudy.sensitivity.ablation.readings import A5_LEVEL, ratio_rows


def a5_ablation_block(
    core: Cell,
    rules: FittedRules,
    a5_state_mse: np.ndarray,
    config: StudyConfig,
) -> dict:
    """Compute row (b3): A5 refitted on the three coordinates other than X.

    The refit is the A5 procedure, ``rules.fit_regime_maps``, on the
    deployable profile without column ``X``. It fits a tree for each number
    of regimes ``K`` on construction and the leaf weights on calibration,
    and it selects ``K`` by the v3 rule. The refit is scored on test as A5
    is. ``full`` is the same refit on all four columns, checked bit for bit
    against A5.

    Parameters
    ----------
    core : Cell
        Core cell.
    rules : FittedRules
        Fitted rules: the proxies for the profile, and rule A2 (one global
        weight for each horizon) for empty regimes.
    a5_state_mse : np.ndarray
        Squared error of A5 on each test state at ``H_ref`` (squared error
        units).
    config : StudyConfig
        Study configuration.

    Returns
    -------
    dict
        ``role``, ``level``, ``n_states``, ``full`` (``reproduces_A5``,
        ``chosen_K``), ``without`` (for each condition: the ratio row,
        ``chosen_K``, ``n_empty_regimes``) and ``threshold``.
    """
    lt = config.steps_per_lyapunov
    col = config.reference_horizon - 1
    con, cal, test = (
        core.splits[s] for s in ("construction", "calibration", "test")
    )
    profiles = [
        deployable_profile(s.evals, rules.proxies, core.noise, lt)
        for s in (con, cal, test)
    ]
    w_target = oracle_weight(con.moments)[:, col]
    t_target = np.log(
        state_horizon_target(con.moments, core.noise, config.primary_threshold)
    )

    def refit(columns: list[int]) -> tuple[np.ndarray, int, int]:
        """Return the test MSE, chosen ``K`` and empty regimes of a refit."""
        con_p, cal_p, test_p = (p[..., columns] for p in profiles)
        regimes, chosen = fit_regime_maps(
            con_p,
            cal_p,
            w_target,
            t_target,
            cal.moments,
            cal.evals,
            rules.global_weights,
            config,
        )
        rmap = regimes[chosen]
        weight = rmap.weights[rmap.assign(test_p)][..., core.horizons - 1]
        scores = score_rules(
            {"A5": weight},
            test,
            core.horizons,
            config,
            config.primary_threshold,
        )
        return scores["A5"].state_mse_ref, chosen, int(rmap.empty.sum())

    all_columns = list(range(len(CONDITIONS)))
    full_mse, full_k, _ = refit(all_columns)
    mse, fits = {}, {}
    for j, name in enumerate(CONDITIONS):
        mse[name], chosen, empty = refit([k for k in all_columns if k != j])
        fits[name] = {"chosen_K": chosen, "n_empty_regimes": empty}
    rows = ratio_rows(
        mse,
        a5_state_mse,
        A5_LEVEL,
        config.bootstrap_resamples,
        config.bootstrap_block,
        make_rng(config.seed, core.system, "bootstrap", "ablation-A5"),
    )
    return {
        "role": "estimate",
        "level": A5_LEVEL,
        "n_states": int(len(a5_state_mse)),
        "full": {
            "reproduces_A5": bool(np.array_equal(full_mse, a5_state_mse)),
            "chosen_K": full_k,
        },
        "without": {k: {**rows[k], **fits[k]} for k in CONDITIONS},
        "threshold": (
            "estimate, no pass/fail: r = MSE(A5 without X)/MSE(A5) at H_ref, "
            "paired block bootstrap; reading by the table of M-2 (WU-0041b), "
            "without the boundary rule"
        ),
    }
