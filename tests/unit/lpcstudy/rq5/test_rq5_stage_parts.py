"""Unit tests of the helpers of two RQ5 stages.

The stages are the explanation-fidelity test and the corrective
decision-utility test. See tests T5d and T5e in
docs/agent/notes/rq5/plan-t5bde.md, sections 2.4 and 2.5.

References: ``DecisionTreeRegressor.apply`` for the stored-tree walk (exact);
hand-computed toy gains; a linear target for the effect regressors; counts of
resampled rows (exact). Tolerances are 1e-12 where float64 sums of a few terms
are compared.
"""

from __future__ import annotations

import numpy as np
import pytest
from sklearn.tree import DecisionTreeRegressor

from lpc.randomness import make_rng
from lpcstudy.phase_j.learner import Learner, Setting
from lpcstudy.rq5 import explain, policy


def _arrays(tree, weights):
    """Return the arrays of a stored A5 tree, as a dump holds them."""
    t = tree.tree_
    return {
        "a5_feature": t.feature, "a5_threshold": t.threshold,
        "a5_left": t.children_left, "a5_right": t.children_right,
        "a5_leaf_ids": np.nonzero(t.children_left == -1)[0],
        "a5_weights": weights,
    }


def test_stored_allocator_matches_sklearn_tree() -> None:
    """The array walk reaches the leaf of ``tree.apply``.

    The check includes values near a threshold.
    """
    rng = make_rng(3, "stage-parts", "tree")
    x = rng.normal(size=(300, 4))
    tree = DecisionTreeRegressor(max_leaf_nodes=9, random_state=0).fit(x, x[:, 0] + x[:, 2] ** 2)
    leaves = np.nonzero(tree.tree_.children_left == -1)[0]
    weights = rng.uniform(size=(len(leaves), 12))
    f = explain.stored_allocator(_arrays(tree, weights), horizon=5)
    thresholds = tree.tree_.threshold[tree.tree_.children_left != -1]
    probe = np.concatenate([x, np.tile(thresholds[:3, None], (1, 4)) + 1e-9])
    expected = weights[np.searchsorted(leaves, tree.apply(probe.astype(np.float32))), :5].mean(axis=1)
    np.testing.assert_allclose(f(probe), expected, rtol=0, atol=1e-15)
    with pytest.raises(ValueError):
        explain.stored_allocator(_arrays(tree, weights), horizon=13)


def test_state_resamples_multiplicity_and_strata() -> None:
    """Each resample keeps the origin count of each seed and its own rows.

    A resample draws only the rows of that seed.
    """
    n_states, per, seeds = 12, 3, 2
    state = np.tile(np.repeat(np.arange(n_states), per), seeds)
    owner = np.repeat(np.arange(seeds), n_states * per)
    for rows in explain.state_resamples(state, owner, n_states, 5, 1, "s", ("a", "b")):
        assert len(rows) == seeds * n_states * per
        assert np.bincount(owner[rows], minlength=2).tolist() == [n_states * per] * 2
        assert np.all(np.bincount(state[rows]) % per == 0)


def test_direction_reading_cases() -> None:
    """Check the direction reading at its edges.

    "Consistent" needs lower > 0 and point >= 0.1. "Contradicted" needs
    upper < 0.
    """
    assert explain.direction_reading(0.3, {"lower_95": 0.1, "upper_95": 0.5}) == "consistent"
    assert explain.direction_reading(0.05, {"lower_95": 0.01, "upper_95": 0.1}) == "inconclusive"
    assert explain.direction_reading(-0.3, {"lower_95": -0.5, "upper_95": -0.1}) == "contradicted"


def test_deletion_scores_nan_where_constant() -> None:
    """Exclude a constant |phi| row (NaN), and score ties 0.5."""
    phi = np.array([[1.0, 0.0, 0.0, 0.0], [2.0, 2.0, 2.0, 2.0]])
    resp = np.array([[0.0, 0.0, 0.0, 0.0], [1.0, 2.0, 3.0, 4.0]])
    score = explain.deletion_scores(phi, resp)
    assert score[0] == 0.5 and np.isnan(score[1])


def test_fit_effect_models_recovers_linear_gains() -> None:
    """Regressors fit y = x0 and y = -x1 out of fold: correlation above 0.95."""
    rng = make_rng(4, "stage-parts", "effect")
    x = rng.normal(size=(600, 4))
    seeds = np.repeat(np.arange(3), 200)
    learner = Learner(seed=1, grid=(Setting("a", 40, 0.2, 6, 5, 1.0),))
    fit = explain.fit_effect_models(x, x[:, 0], -x[:, 1], seeds, learner)
    assert np.corrcoef(fit["oof"][:, 0], x[:, 0])[0, 1] > 0.95
    assert np.corrcoef(fit["oof"][:, 1], -x[:, 1])[0, 1] > 0.95
    with pytest.raises(ValueError):
        explain.fit_effect_models(x[:200], x[:200, 0], x[:200, 1], seeds[:200], learner)


def _toy():
    """Return two seeds of 6 origins (3 states x 2 draws) and integer gains."""
    base = np.full((2, 6), 10.0)
    dl_cp = np.array([[3.0, 0, 5, 1, 0, 0], [0, 0, 0, 4, 2, 0]])
    dl_plp = np.array([[0.0, 6, 0, 0, 2, 0], [1, 0, 7, 0, 0, 2]])
    return base, base - dl_cp, base - dl_plp, dl_cp, dl_plp


def test_evaluate_system_toy_values() -> None:
    """Perfect predictions equal the oracle (regret 0).

    Zero predictions do nothing.

    Budget 1/3 of 6 origins = 2 per seed. Oracle gains: seed 0 takes 6 and 5,
    seed 1 takes 7 and 4, so the mean gain per origin is 22 / 12 and the
    reduction 22 / 12 / 10.
    """
    base, loss_cp, loss_plp, dl_cp, dl_plp = _toy()
    perfect = np.stack([dl_cp, dl_plp], axis=-1)
    result = policy.evaluate_system(
        base, loss_cp, loss_plp, perfect, np.zeros_like(perfect), (1.0, 2.0),
        2, ("a", "b"), "toy", 5, 30, fractions=(1 / 3,),
    )
    row = result["budgets"][str(1 / 3)]
    assert row["oracle"]["reduction"] == pytest.approx(22 / 12 / 10, abs=1e-12)
    assert row["lpc"]["reduction"] == pytest.approx(22 / 12 / 10, abs=1e-12)
    assert row["lpc"]["regret"] == pytest.approx(0.0, abs=1e-12)
    assert row["emp"]["n_enhanced"] == 0 and row["emp"]["reduction"] == 0.0
    mean_each = np.mean((dl_cp + dl_plp) / 2)
    assert row["random_reduction"] == pytest.approx(2 / 6 * mean_each / 10, abs=1e-12)
    assert set(result["samples"]) >= {"lpc", "emp", "random", "oracle", "regret_lpc"}
    assert len(result["samples"]["lpc"]) == 30
