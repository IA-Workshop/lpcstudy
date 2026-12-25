"""Remove each condition from the regime tree: row (b3).

Rule A5 looks up the weight of a regime. A regression tree sorts the states
into ``K`` regimes by their profile, the four conditions R, O, I and N. Row
(b3) refits A5 on the three conditions other than one of them, ``X``.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from lpc.blend.profile import deployable_profile
from lpc.blend.regimes import state_horizon_target
from lpc.blend.weight import oracle_weight
from lpc.randomness import make_rng
from lpcstudy.acceptance import PRIMARY_LEVEL
from lpcstudy.cells.rules import fit_regime_maps
from lpcstudy.cells.scoring import score_rules
from lpcstudy.config import StudyConfig
from lpcstudy.records import Cell, FittedRules
from lpcstudy.sensitivity.ablation.conditions import CONDITIONS
from lpcstudy.sensitivity.ablation.readings import (
    PairedBootstrap,
    ratio_rows,
)

A5_THRESHOLD = (
    "estimate, no pass/fail: r = MSE(A5 without X)/MSE(A5) at H_ref, "
    "paired block bootstrap; reading by the table of M-2 (WU-0041b), "
    "without the boundary rule"
)
"""The reading rule of the A5 rows, as the results state it."""


@dataclass(frozen=True)
class _TreeData:
    """Hold what each refit of A5 reads.

    Attributes
    ----------
    core : Cell
        Core cell.
    global_weights : np.ndarray
        Rule A2, one weight for each horizon, for a regime with no state.
    profiles : tuple[np.ndarray, ...]
        Deployable profiles of the construction, calibration and test
        splits.
    w_target, t_target : np.ndarray
        Best weight and log horizon of each construction state.
    """

    core: Cell
    global_weights: np.ndarray
    profiles: tuple[np.ndarray, ...]
    w_target: np.ndarray
    t_target: np.ndarray


def _tree_data(
    core: Cell, rules: FittedRules, config: StudyConfig
) -> _TreeData:
    """Return the profiles and the two targets of the regime tree."""
    moments = core.splits["construction"].moments
    horizons = state_horizon_target(
        moments, core.noise, config.primary_threshold
    )
    return _TreeData(
        core,
        rules.global_weights,
        tuple(
            deployable_profile(
                core.splits[s].evals,
                rules.proxies,
                core.noise,
                config.steps_per_lyapunov,
            )
            for s in ("construction", "calibration", "test")
        ),
        oracle_weight(moments)[:, config.reference_horizon - 1],
        np.log(horizons),
    )


def _refit_a5(
    data: _TreeData, columns: list[int], config: StudyConfig
) -> tuple[np.ndarray, dict[str, int]]:
    """Refit A5 on some columns of the profile, and score it on test as A5.

    ``rules.fit_regime_maps`` fits a tree for each ``K`` on construction and
    the leaf weights on calibration, and it selects ``K`` by the v3 rule.
    The result is the squared error of each test state at ``H_ref``, then
    ``chosen_K`` and ``n_empty_regimes`` (the regimes with no state).
    """
    core, calibration = data.core, data.core.splits["calibration"]
    construction_p, calibration_p, test_p = (
        p[..., columns] for p in data.profiles
    )
    regimes, chosen = fit_regime_maps(
        construction_p,
        calibration_p,
        data.w_target,
        data.t_target,
        calibration.moments,
        calibration.evals,
        data.global_weights,
        config,
    )
    rmap = regimes[chosen]
    weight = rmap.weights[rmap.assign(test_p)][..., core.horizons - 1]
    scores = score_rules(
        {"A5": weight},
        core.splits["test"],
        core.horizons,
        config,
        config.primary_threshold,
    )
    fit = {"chosen_K": chosen, "n_empty_regimes": int(rmap.empty.sum())}
    return scores["A5"].state_mse_ref, fit


def a5_ablation_block(
    core: Cell,
    rules: FittedRules,
    a5_state_mse: np.ndarray,
    config: StudyConfig,
) -> dict:
    """Compute A5 refitted without each condition ``X``, against A5.

    ``a5_state_mse`` is the squared error of A5 on each test state at
    ``H_ref`` (squared error units). ``full`` is the same refit on all four
    conditions, checked bit for bit against A5.

    Returns
    -------
    dict
        ``role``, ``level``, ``n_states``, ``full`` (``reproduces_A5``,
        ``chosen_K``), ``without`` (for each condition: the ratio row,
        ``chosen_K``, ``n_empty_regimes``) and ``threshold``.
    """
    data = _tree_data(core, rules, config)
    columns = list(range(len(CONDITIONS)))
    full_mse, full_fit = _refit_a5(data, columns, config)
    mse, fits = {}, {}
    for j, name in enumerate(CONDITIONS):
        kept = [k for k in columns if k != j]
        mse[name], fits[name] = _refit_a5(data, kept, config)
    rows = ratio_rows(
        mse,
        a5_state_mse,
        PairedBootstrap(
            PRIMARY_LEVEL,
            config.bootstrap_resamples,
            config.bootstrap_block,
            make_rng(config.seed, core.system, "bootstrap", "ablation-A5"),
        ),
    )
    return {
        "role": "estimate",
        "level": PRIMARY_LEVEL,
        "n_states": int(len(a5_state_mse)),
        "full": {
            "reproduces_A5": bool(np.array_equal(full_mse, a5_state_mse)),
            "chosen_K": full_fit["chosen_K"],
        },
        "without": {k: {**rows[k], **fits[k]} for k in CONDITIONS},
        "threshold": A5_THRESHOLD,
    }
