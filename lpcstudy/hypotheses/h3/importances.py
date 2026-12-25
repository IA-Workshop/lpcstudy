"""Test H3b: instability sets the horizon, and not the weight.

A regression tree splits the states into groups at thresholds of the profile
columns. The *impurity importance* of a column is its share of the total
error reduction of the splits. ``Lambda_tilde`` (instability) must be
important for the horizon, but not for the weight.

The intervals are percentile intervals. The importances are in [0, 1], and
under the hypothesis the weight importance is at the bound 0, where a basic
interval is anti-conservative. The intervals take the fitted proxies as
fixed. Their coverage is not sure, because the split column can change
between resamples. For this reason, the result gives ``stability``.

See DEC-0008 A3 (verdict guards) in docs/agent/records/decisions.md.
"""

from __future__ import annotations

from dataclasses import dataclass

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

Thus the estimand does not depend on the number of regimes that the data
choose.
"""

H3B_WEIGHT_BAND = (0.0, 0.2)
"""Band of the weight importance: ``[0, 0.2)``, dimensionless."""

INSTABILITY = PROFILE_NAMES.index("lambda_tilde")
"""Column of ``Lambda_tilde`` in the profile."""


def h3b_importances(
    con_profile: np.ndarray,
    w_target: np.ndarray,
    curvature_ref: np.ndarray,
    t_target: np.ndarray,
    config: StudyConfig,
    system: str,
) -> dict:
    """Test H3b, "instability sets the horizon, not the weight" (v3, section 2).

    Both parts must pass: ``weight_lambda`` (:func:`_weight_part`) and ``D``
    (:func:`_horizon_part`). The bootstrap resamples construction states, and
    each resample fits both trees again.

    Parameters
    ----------
    con_profile : np.ndarray
        Deployable profile of the construction states, shape ``(n, E, 4)``
        for ``n`` states in time order and ``E`` draws.
    w_target, curvature_ref, t_target : np.ndarray
        ``w*(H_ref)`` (dimensionless), the curvature at ``H_ref`` (squared
        error units) and ``ln T`` (log of steps), shape ``(n,)``.
    """
    data = _TreeData(con_profile, w_target, curvature_ref, t_target)
    point, values = bootstrap_values(
        lambda idx: _tree_importances(data, idx, config),
        len(con_profile),
        config.bootstrap_resamples,
        config.bootstrap_block,
        make_rng(config.seed, system, "h3b-bootstrap"),
    )
    n_coords = len(PROFILE_NAMES)
    weight = _Importances(point[:n_coords], values[:, :n_coords])
    horizon = _Importances(point[n_coords:], values[:, n_coords:])
    parts = {
        "weight_lambda": _weight_part(weight, len(con_profile)),
        "D": _horizon_part(horizon, len(con_profile)),
    }
    return {
        **parts,
        "stability": _stability(horizon),
        "weight_tree_importance": weight.by_column(),
        "horizon_tree_importance": horizon.by_column(),
        "degenerate_fits": {
            "weight_tree": weight.n_degenerate,
            "horizon_tree": horizon.n_degenerate,
            "full_data": {
                "weight_tree": weight.is_degenerate,
                "horizon_tree": horizon.is_degenerate,
            },
        },
        "nan_resamples": int(np.isnan(values).any(axis=1).sum()),
        "n_states": int(len(con_profile)),
        "n_resamples": int(len(values)),
        "max_leaf_nodes": H3B_LEAVES,
        "threshold": (
            "weight tree: Lambda_tilde importance interval inside [0, 0.2); "
            "horizon tree: D = importance(Lambda_tilde) - max(other "
            "importances) lower bound > 0"
        ),
        **combined_decision(
            {name: (p["verdict"], p["reason"]) for name, p in parts.items()}
        ),
    }


@dataclass(frozen=True)
class _TreeData:
    """Hold the profile and the targets of the two trees.

    The fields are the arrays of :func:`h3b_importances`. The class raises
    ``ValueError`` if their shapes disagree.
    """

    profile: np.ndarray
    weight: np.ndarray
    curvature: np.ndarray
    log_horizon: np.ndarray

    def __post_init__(self) -> None:
        """Refuse a wrong number of columns or of states."""
        n_states, _, n_coords = self.profile.shape
        targets = (self.weight, self.curvature, self.log_horizon)
        if n_coords != len(PROFILE_NAMES) or any(
            a.shape != (n_states,) for a in targets
        ):
            shapes = ", ".join(str(a.shape) for a in targets)
            raise ValueError(
                f"H3b needs a profile (n, E, {len(PROFILE_NAMES)}) and three "
                f"(n,) targets; got {self.profile.shape}, {shapes}"
            )


def _tree_importances(
    data: _TreeData, idx: np.ndarray, config: StudyConfig
) -> np.ndarray:
    """Fit both H3b trees on the states ``idx`` and join their importances.

    The weight tree fits ``w*(H_ref)`` with the curvature as the sample weight
    (the curvature-weighted regret of Theorem P3(a),
    proposal_and_methods_v3.md). The horizon tree fits ``ln T`` with no
    weights. The draws of a state share its target.
    """
    n_draws, n_coords = data.profile.shape[1:]
    x = data.profile.reshape(-1, n_coords)[_state_rows(idx, n_draws)]
    tree_w, tree_t = _h3b_trees(config.seed)
    tree_w.fit(
        x,
        np.repeat(data.weight[idx], n_draws),
        sample_weight=np.repeat(data.curvature[idx], n_draws),
    )
    tree_t.fit(x, np.repeat(data.log_horizon[idx], n_draws))
    return np.concatenate([_column_shares(tree) for tree in (tree_w, tree_t)])


def _state_rows(idx: np.ndarray, n_draws: int) -> np.ndarray:
    """Return the rows of the flat ``(n * E, p)`` profile of the states ``idx``.

    State ``i`` has the rows ``i * E, ..., i * E + E - 1``, one for each of its
    ``E`` draws. Thus a resample keeps the draws of a state together.
    """
    return (idx[:, None] * n_draws + np.arange(n_draws)).ravel()


def _h3b_trees(
    seed: int,
) -> tuple[DecisionTreeRegressor, DecisionTreeRegressor]:
    """Return the weight tree and the horizon tree of H3b, not fitted."""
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


def _column_shares(tree: DecisionTreeRegressor) -> np.ndarray:
    """Return the importances of a fitted tree, NaN if it has one leaf.

    Such a tree has no split, so its importances are 0/0. They are not zero.
    """
    if tree.tree_.n_leaves > 1:
        return tree.feature_importances_
    return np.full(tree.n_features_in_, np.nan)


@dataclass(frozen=True)
class _Importances:
    """Hold the column importances of one tree (dimensionless).

    Attributes
    ----------
    point : np.ndarray
        Importances of the fit on all data, one per profile column.
    values : np.ndarray
        Importances of each resample, shape ``(resamples, columns)``.
    """

    point: np.ndarray
    values: np.ndarray

    @property
    def is_degenerate(self) -> bool:
        """Return True if the tree of the fit on all data has one leaf."""
        return bool(np.isnan(self.point).all())

    @property
    def n_degenerate(self) -> int:
        """Return the number of resamples whose tree has one leaf."""
        return int(np.isnan(self.values).any(axis=1).sum())

    def by_column(self) -> dict[str, float | None]:
        """Return the importances of the fit on all data, keyed by column."""
        return {
            name: finite_or_none(v)
            for name, v in zip(PROFILE_NAMES, self.point)
        }


def _weight_part(weight: _Importances, n_states: int) -> dict:
    """Return the importance of ``Lambda_tilde`` in the weight tree.

    The interval must be in [0, 0.2). A degenerate fit on all data makes the
    part inconclusive.
    """
    estimate = weight.point[INSTABILITY]
    lower, upper, n_failed = percentile_interval(
        weight.values[:, INSTABILITY], 0.95
    )
    decision = criterion_verdict(
        estimate,
        lower,
        upper,
        H3B_WEIGHT_BAND,
        (True, False),
        n_states=n_states,
    )
    return {
        "importance": finite_or_none(estimate),
        "ci": [lower, upper],
        "level": 0.95,
        "band": list(H3B_WEIGHT_BAND),
        "n_failed_resamples": n_failed,
        **_tree_decision(decision, "weight_tree", weight.is_degenerate),
    }


def _horizon_part(horizon: _Importances, n_states: int) -> dict:
    """Return the lead ``D`` of ``Lambda_tilde`` in the horizon tree.

    The lower bound must be above 0 (strict). A degenerate fit on all data
    makes the part inconclusive.
    """
    estimate = _instability_lead(horizon.point)
    lower, upper, n_failed = percentile_interval(
        _instability_lead(horizon.values), 0.95
    )
    decision = criterion_verdict(
        estimate, lower, upper, (0.0, np.inf), (False, True), n_states=n_states
    )
    return {
        "value": finite_or_none(estimate),
        "ci": [lower, upper],
        "level": 0.95,
        "n_failed_resamples": n_failed,
        **_tree_decision(decision, "horizon_tree", horizon.is_degenerate),
    }


def _instability_lead(importances: np.ndarray) -> np.ndarray:
    """Return the importance of ``Lambda_tilde`` minus the largest other one.

    The last axis holds the profile columns.
    """
    others = np.delete(importances, INSTABILITY, axis=-1)
    return importances[..., INSTABILITY] - others.max(axis=-1)


def _stability(horizon: _Importances) -> float | None:
    """Return the fraction of resamples in which ``Lambda_tilde`` is first.

    A failed resample and a tie (``D = 0``) count as "not first".
    """
    lead = _instability_lead(horizon.values)
    return (
        float(np.count_nonzero(lead > 0.0) / len(lead)) if len(lead) else None
    )


def _tree_decision(
    decision: tuple[str, str | None], tree: str, degenerate: bool
) -> dict:
    """Return the decision keys, and name a tree that has a single leaf."""
    verdict, reason = decision
    if reason == "not computable" and degenerate:
        reason = (
            f"not computable: degenerate full-data fit ({tree} has a "
            "single leaf)"
        )
    return criterion_decision(verdict, reason)
