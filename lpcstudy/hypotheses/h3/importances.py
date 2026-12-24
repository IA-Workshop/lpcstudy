"""Test H3b: instability sets the horizon, and not the weight."""

from __future__ import annotations

import numpy as np
from sklearn.tree import DecisionTreeRegressor

from lpc.randomness import make_rng, sklearn_seed
from lpcstudy.config import StudyConfig
from lpcstudy.hypotheses.criteria import (
    PROFILE_NAMES,
    combined_decision,
    criterion_decision,
    finite_or_none,
)
from lpcstudy.statistics.bootstrap import bootstrap_values
from lpcstudy.statistics.intervals import percentile_interval
from lpcstudy.statistics.verdicts import criterion_verdict

H3B_LEAVES = 8
"""Fixed number of leaves of each H3b tree.

See DEC-0008 A3 (verdict guards) in docs/agent/records/decisions.md.
"""


def _h3b_trees(
    seed: int,
) -> tuple[DecisionTreeRegressor, DecisionTreeRegressor]:
    """Return the weight tree and the horizon tree of H3b, each with 8 leaves.

    ``max_leaf_nodes = 8`` is fixed, so the estimand does not depend on the
    number of regimes K that the data choose. See DEC-0008 A3 (verdict guards)
    in docs/agent/records/decisions.md.

    Parameters
    ----------
    seed : int
        Master seed.

    Returns
    -------
    tuple of DecisionTreeRegressor
        The weight tree and the horizon tree, not fitted.
    """
    return (
        DecisionTreeRegressor(
            max_leaf_nodes=H3B_LEAVES,
            random_state=sklearn_seed(seed, "h3b-weight-tree"),
        ),
        DecisionTreeRegressor(
            max_leaf_nodes=H3B_LEAVES,
            random_state=sklearn_seed(seed, "h3b-horizon-tree"),
        ),
    )


def _state_rows(idx: np.ndarray, n_draws: int) -> np.ndarray:
    """Return the rows of the flat ``(n * E, p)`` profile of the states ``idx``.

    State ``i`` has the rows ``i * E, ..., i * E + E - 1``: all of its ``E``
    draws. The rows of ``idx`` are concatenated in the order of ``idx``, so a
    resample keeps the draws of a state together.

    Parameters
    ----------
    idx : np.ndarray
        State indices.
    n_draws : int
        Number of draws ``E`` of each state.

    Returns
    -------
    np.ndarray
        Row indices, shape ``(len(idx) * E,)``.
    """
    return (idx[:, None] * n_draws + np.arange(n_draws)).ravel()


def h3b_importances(
    con_profile: np.ndarray,
    w_target: np.ndarray,
    curvature_ref: np.ndarray,
    t_target: np.ndarray,
    config: StudyConfig,
    system: str,
) -> dict:
    """Test H3b, "instability sets the horizon, not the weight" (v3, section 2).

    A regression tree splits the states into groups at thresholds of the
    profile columns. The *impurity importance* of a column is its share of the
    total error reduction of the splits. H3b requires that ``Lambda_tilde`` is
    important for the horizon, but not for the weight. Two trees with
    ``max_leaf_nodes = 8`` fit the deployable profiles of the construction
    states. The fixed count keeps the estimand independent of K. The weight
    tree fits ``w*(H_ref)`` with the curvature ``c`` at ``H_ref`` as the sample
    weight (the curvature-weighted regret of Theorem P3(a),
    proposal_and_methods_v3.md). The horizon tree fits ``ln T``, with no
    weights. The ``E`` draws of a state share its target. The point estimate
    is the fit on all data. See DEC-0008 A3 (verdict guards) in
    docs/agent/records/decisions.md.

    The interval is a moving-block bootstrap of the construction states, at
    95 %, with ``make_rng(config.seed, system, "h3b-bootstrap")``. All draws of
    a state stay together, and each resample fits both trees again, with the
    curvature of the resampled rows. The intervals are percentile intervals.
    The importances are in [0, 1], and under the hypothesis the weight
    importance is at the bound 0, where a basic interval is anti-conservative.
    The intervals take the fitted proxies as fixed. Their coverage is not
    sure, because the split column can change between resamples. For this
    reason, the result gives ``stability``. The parts are:

    * ``weight_lambda``: the importance of ``Lambda_tilde`` in the weight
      tree. It passes if and only if the interval is in [0, 0.2).
    * ``D``: ``imp_t(Lambda_tilde)`` minus the largest ``imp_t`` of the other
      columns, from the joint importance vector of each resample. It passes if
      and only if the lower bound is above 0 (strict).
    * ``stability``: the fraction of the ``B`` resamples with ``D > 0``
      (strict). A failed resample and ``D = 0`` count as "not first".

    A tree with one leaf has no split. Its importances are 0/0, so they cannot
    be computed, and they are not zero. ``tree_.n_leaves == 1`` finds such a
    fit. In a resample, the failure rule applies. A degenerate fit on all data
    makes that part inconclusive. ``pass`` needs both parts to pass.

    Parameters
    ----------
    con_profile : np.ndarray
        Deployable profile of the construction states, shape ``(n, E, 4)``
        for ``n`` states and ``E`` draws, in time order.
    w_target, curvature_ref, t_target : np.ndarray
        ``w*(H_ref)`` (dimensionless), the curvature ``c`` at ``H_ref``
        (squared error units) and ``ln T`` (log of steps) of each state,
        shape ``(n,)``.
    config : StudyConfig
        Study configuration: seed and bootstrap settings.
    system : str
        System name, a label of the bootstrap generator.

    Returns
    -------
    dict
        ``weight_lambda``, ``D``, ``stability``, ``weight_tree_importance``
        and ``horizon_tree_importance`` (vectors of the fit on all data, keyed
        by column, None if degenerate), ``degenerate_fits``,
        ``nan_resamples``, ``n_states``, ``n_resamples``, ``max_leaf_nodes``,
        ``threshold``, ``verdict``, ``reason`` and ``pass``.

    Raises
    ------
    ValueError
        If the shapes disagree, or the profile does not have
        ``len(PROFILE_NAMES)`` columns.
    """
    n_states, n_draws, n_coords = con_profile.shape
    if n_coords != len(PROFILE_NAMES) or any(
        a.shape != (n_states,) for a in (w_target, curvature_ref, t_target)
    ):
        raise ValueError(
            f"H3b needs a profile (n, E, {len(PROFILE_NAMES)}) and three (n,) "
            f"targets; got {con_profile.shape}, {w_target.shape}, "
            f"{curvature_ref.shape}, {t_target.shape}"
        )
    lam = PROFILE_NAMES.index("lambda_tilde")
    others = np.array([j for j in range(n_coords) if j != lam])

    def importances(idx: np.ndarray) -> np.ndarray:
        """Return the importances of the two trees fit on ``idx``."""
        return _tree_importances(
            con_profile, w_target, curvature_ref, t_target, idx, config
        )

    point, values = bootstrap_values(
        importances,
        n_states,
        config.bootstrap_resamples,
        config.bootstrap_block,
        make_rng(config.seed, system, "h3b-bootstrap"),
    )
    imp_w, imp_t = point[:n_coords], point[n_coords:]
    d_values = values[:, n_coords + lam] - values[:, n_coords + others].max(
        axis=1
    )
    d_point = imp_t[lam] - imp_t[others].max()
    w_lo, w_hi, w_failed = percentile_interval(values[:, lam], 0.95)
    d_lo, d_hi, d_failed = percentile_interval(d_values, 0.95)
    degenerate_point = {
        "weight_tree": bool(np.isnan(imp_w).all()),
        "horizon_tree": bool(np.isnan(imp_t).all()),
    }
    parts = {
        "weight_lambda": _named_degeneracy(
            criterion_verdict(
                imp_w[lam],
                w_lo,
                w_hi,
                (0.0, 0.2),
                (True, False),
                n_states=n_states,
            ),
            "weight_tree",
            degenerate_point,
        ),
        "D": _named_degeneracy(
            criterion_verdict(
                d_point,
                d_lo,
                d_hi,
                (0.0, np.inf),
                (False, True),
                n_states=n_states,
            ),
            "horizon_tree",
            degenerate_point,
        ),
    }
    stability = (
        float(np.count_nonzero(d_values > 0.0) / len(d_values))
        if len(d_values)
        else None
    )
    out = {
        "weight_lambda": {
            "importance": finite_or_none(imp_w[lam]),
            "ci": [w_lo, w_hi],
            "level": 0.95,
            "band": [0.0, 0.2],
            "n_failed_resamples": w_failed,
            **criterion_decision(*parts["weight_lambda"]),
        },
        "D": {
            "value": finite_or_none(d_point),
            "ci": [d_lo, d_hi],
            "level": 0.95,
            "n_failed_resamples": d_failed,
            **criterion_decision(*parts["D"]),
        },
        "stability": stability,
        "weight_tree_importance": {
            n: finite_or_none(v) for n, v in zip(PROFILE_NAMES, imp_w)
        },
        "horizon_tree_importance": {
            n: finite_or_none(v) for n, v in zip(PROFILE_NAMES, imp_t)
        },
        "degenerate_fits": {
            "weight_tree": int(
                np.isnan(values[:, :n_coords]).any(axis=1).sum()
            ),
            "horizon_tree": int(
                np.isnan(values[:, n_coords:]).any(axis=1).sum()
            ),
            "full_data": degenerate_point,
        },
        "nan_resamples": int(np.isnan(values).any(axis=1).sum()),
        "n_states": int(n_states),
        "n_resamples": int(len(values)),
        "max_leaf_nodes": H3B_LEAVES,
        "threshold": (
            "weight tree: Lambda_tilde importance interval inside [0, 0.2); "
            "horizon tree: D = importance(Lambda_tilde) - max(other "
            "importances) lower bound > 0"
        ),
    }
    out.update(combined_decision(parts))
    return out


def _tree_importances(
    profile: np.ndarray,
    w_target: np.ndarray,
    curvature: np.ndarray,
    t_target: np.ndarray,
    idx: np.ndarray,
    config: StudyConfig,
) -> np.ndarray:
    """Fit both H3b trees on the states ``idx`` and join their importances.

    A tree with a single leaf has no importance (0/0): its entries are NaN.
    """
    n_draws, n_coords = profile.shape[1:]
    x = profile.reshape(-1, n_coords)[_state_rows(idx, n_draws)]
    tree_w, tree_t = _h3b_trees(config.seed)
    tree_w.fit(
        x,
        np.repeat(w_target[idx], n_draws),
        sample_weight=np.repeat(curvature[idx], n_draws),
    )
    tree_t.fit(x, np.repeat(t_target[idx], n_draws))
    return np.concatenate(
        [
            (
                tree.feature_importances_
                if tree.tree_.n_leaves > 1
                else np.full(n_coords, np.nan)
            )
            for tree in (tree_w, tree_t)
        ]
    )


def _named_degeneracy(
    decision: tuple[str, str | None], tree: str, degenerate: dict[str, bool]
) -> tuple[str, str | None]:
    """Name the single-leaf tree in the reason of a part it made undefined."""
    verdict, reason = decision
    if reason == "not computable" and degenerate[tree]:
        reason = (
            f"not computable: degenerate full-data fit ({tree} has a "
            "single leaf)"
        )
    return verdict, reason
