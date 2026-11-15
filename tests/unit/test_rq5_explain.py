"""Tests of ``lpcstudy/rq5/explain.py`` (T13, T14 and the T5d statistics).

References: closed-form Shapley values of an additive function and of a
one-split stump, a brute-force neighbor search, ``scipy.stats.spearmanr``,
and hand-built rankings for Kendall W and the deletion rate. Tolerance: 1e-12
for closed forms in float64 (a few additions of O(1) terms); exact for ranks;
4 Monte Carlo standard errors for the one sampled comparison, at a fixed seed.
"""

from __future__ import annotations

import numpy as np
import pytest
from scipy.stats import spearmanr
from sklearn.tree import DecisionTreeRegressor

from lpcstudy.allocation import RegimeMap
from lpcstudy.data import make_rng
from lpcstudy.rq5 import explain


def test_exact_shapley_additive() -> None:
    """An additive f gives phi_j = a_j (x_j - mean of background_j)."""
    rng = make_rng(1, "test-explain", "additive")
    background = rng.normal(size=(50, 4))
    x = rng.normal(size=4)
    a = np.array([1.5, -2.0, 0.0, 0.25])
    phi = explain.exact_shapley(lambda m: m @ a, x, background)
    np.testing.assert_allclose(
        phi, a * (x - background.mean(axis=0)), atol=1e-12
    )
    value = float(x @ a - (background @ a).mean())
    assert abs(phi.sum() - value) < 1e-12


def test_exact_shapley_stump_zero_off_split() -> None:
    """A function of feature 0 only gives zero for the other features."""
    rng = make_rng(1, "test-explain", "stump")
    background = rng.uniform(size=(40, 4))
    x = np.array([0.9, 0.1, 0.2, 0.3])
    phi = explain.exact_shapley(
        lambda m: (m[:, 0] > 0.5).astype(float), x, background
    )
    np.testing.assert_array_equal(phi[1:], 0.0)
    assert abs(phi[0] - (1.0 - (background[:, 0] > 0.5).mean())) < 1e-12


def test_allocator_function_reads_weight_means() -> None:
    """The map equals the hand mean of the regime weight over 1..horizon."""
    x = np.array([[0.0, 0.0], [1.0, 0.0]] * 4)
    tree = DecisionTreeRegressor(max_depth=1).fit(x, x[:, 0])
    leaves = np.unique(tree.apply(x))
    weights = np.vstack([np.linspace(0, 1, 40), np.linspace(1, 0, 40)])
    regime_map = RegimeMap(tree, leaves, weights, np.full(2, np.nan))
    f = explain.allocator_function(regime_map, [0, 1], horizon=10)
    np.testing.assert_allclose(
        f(x[:2]),
        [weights[0, :10].mean(), weights[1, :10].mean()],
        atol=1e-15,
    )
    with pytest.raises(ValueError):
        explain.allocator_function(regime_map, horizon=41)


def test_conditional_resample_neighbors() -> None:
    """The picked row is one of the k nearest other rows (brute force)."""
    rng = make_rng(2, "test-explain", "knn")
    x = rng.normal(size=(60, 3))
    k = 4
    out, pick = explain.conditional_resample(
        x, 0, make_rng(2, "test-explain", "draw"), neighbors=k
    )
    others = x[:, 1:] / x[:, 1:].std(axis=0)
    for i in range(len(x)):
        dist = np.linalg.norm(others - others[i], axis=1)
        dist[i] = np.inf
        assert pick[i] in np.argsort(dist)[:k]
    np.testing.assert_array_equal(out[:, 0], x[pick, 0])
    np.testing.assert_array_equal(out[:, 1:], x[:, 1:])


def test_conditional_resample_copy_feature_and_marginal() -> None:
    """With x0 equal to x1 the new x0 is a neighbor's x1; independent
    features keep the marginal mean within 4 standard errors."""
    rng = make_rng(3, "test-explain", "copy")
    n = 4000
    base = rng.normal(size=(n, 3))
    base[:, 0] = base[:, 1]
    out, pick = explain.conditional_resample(
        base, 0, make_rng(3, "test-explain", "draw"), neighbors=5
    )
    np.testing.assert_array_equal(out[:, 0], base[pick, 1])
    assert np.abs(out[:, 0] - base[:, 0]).mean() < np.abs(
        base[:, 0] - base[rng.permutation(n), 0]
    ).mean()
    free = rng.normal(size=(n, 3))
    resampled, _ = explain.conditional_resample(
        free, 0, make_rng(3, "test-explain", "free"), neighbors=20
    )
    assert abs(resampled[:, 0].mean() - free[:, 0].mean()) < 4 / np.sqrt(n)


def test_rank_agreement_against_scipy_and_exclusion() -> None:
    """Per-origin Spearman equals scipy's; constant rows are excluded."""
    rng = make_rng(4, "test-explain", "rank")
    phi = rng.normal(size=(6, 4))
    response = rng.normal(size=(6, 4))
    phi[1] = 0.5
    response[2] = 3.0
    result = explain.rank_agreement(phi, response)
    assert result["n_excluded"] == 2 and result["n_used"] == 4
    for i in (0, 3, 4, 5):
        expected = spearmanr(np.abs(phi[i]), response[i]).statistic
        assert abs(result["values"][i] - expected) < 1e-12
    assert np.isnan(result["values"][1]) and np.isnan(result["values"][2])


def test_deletion_agreement_ties_half() -> None:
    """Strict comparison, a tie scores 0.5, constant |phi| is excluded."""
    phi = np.array([[3, 1, 2, 0], [0, 4, 1, 2], [1, 1, 1, 1], [5, 0, 0, 1]])
    response = np.array(
        [[2.0, 0, 0, 1.0], [1.0, 0, 0, 3.0], [1, 2, 3, 4], [2.0, 2.0, 0, 2.0]]
    )
    result = explain.deletion_agreement(phi, response)
    assert result["n_excluded"] == 1 and result["n_ties"] == 1
    assert result["rate"] == (1.0 + 0.0 + 0.5) / 3.0


def test_seed_stability_hand_cases() -> None:
    """Identical seeds give W = 1; reversed ranks give W = 0 and rho = -1."""
    phi = np.tile(np.array([4.0, 3.0, 2.0, 1.0]), (5, 1))
    same = explain.seed_stability([phi, phi, phi])
    assert same["min_pairwise"] == 1.0
    np.testing.assert_allclose(same["kendall_w"], 1.0, atol=1e-15)
    flipped = explain.seed_stability([phi, phi[:, ::-1]])
    assert flipped["min_pairwise"] == -1.0
    np.testing.assert_allclose(flipped["kendall_w"], 0.0, atol=1e-15)
    with pytest.raises(ValueError):
        explain.seed_stability([phi])


def test_failure_links_values() -> None:
    """B1, B2 equal scipy's Spearman; B4 equals the hand agreement."""
    rng = make_rng(5, "test-explain", "links")
    n = 90
    profile = rng.normal(size=(n, 4))
    g_cp = profile[:, 0] + rng.normal(size=n)
    g_plp = -profile[:, 1] + rng.normal(size=n)
    category = np.array(list("ABCD"))[np.arange(n) % 4]
    out = explain.failure_links(profile, g_cp, g_plp, category)
    assert abs(out["b1"] - spearmanr(profile[:, 0], g_cp).statistic) < 1e-12
    assert abs(out["b2"] - spearmanr(profile[:, 1], g_plp).statistic) < 1e-12
    mask = np.isin(category, ["A", "B"])
    z = (profile - profile.mean(axis=0)) / profile.std(axis=0)
    pred = (z[:, 0] > z[:, 1])[mask]
    truth = (category == "A")[mask]
    assert out["b4"]["n"] == int(mask.sum())
    assert abs(out["b4"]["agreement"] - (pred == truth).mean()) < 1e-15
    assert out["b4"]["majority"] == max(truth.mean(), 1 - truth.mean())
    assert set(out["b3"]) == {"b1_by_I", "b2_by_I", "b1_by_N", "b2_by_N"}
