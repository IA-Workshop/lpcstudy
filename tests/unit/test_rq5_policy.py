"""Test ``lpcstudy/rq5/policy.py``: budget policies and the knapsack bound.

A policy picks, for each *origin* (a pair of test state and noise draw), an
action: none, enhance CP, or enhance PLP. The cost-weighted reference is the
linear-programming (LP) relaxation of the multiple-choice knapsack problem
(MCKP). See test T5e in docs/agent/notes/rq5/plan-t5bde.md, section 2.5.

The references are:

* brute force over all 3^N action assignments (integer-valued gains, so
  equality is exact);
* a Monte Carlo mean of seeded random policies (4 standard errors);
* ``scipy.optimize.linprog`` on the full LP relaxation (1e-9, the default
  feasibility tolerance of the solver);
* toy examples computed by hand.
"""

from __future__ import annotations

import itertools

import numpy as np
import pytest
from scipy.optimize import linprog

from lpc.randomness import make_rng
from lpcstudy.rq5 import policy


def _gain(actions, dl_cp, dl_plp) -> float:
    """Return the total gain of the actions (1 enhances CP, 2 enhances PLP)."""
    return float(
        sum(
            (dl_cp[i] if a == 1 else dl_plp[i] if a == 2 else 0.0)
            for i, a in enumerate(actions)
        )
    )


@pytest.mark.parametrize("count,budget", [(4, 1), (5, 2), (6, 3), (6, 1)])
def test_oracle_policy_brute_force(count: int, budget: int) -> None:
    """The oracle gain equals the best of all 3^N assignments with <= K."""
    rng = make_rng(7, "test-policy", "oracle", count, budget)
    dl_cp = rng.integers(-4, 9, size=count).astype(float)
    dl_plp = rng.integers(-4, 9, size=count).astype(float)
    best = max(
        _gain(a, dl_cp, dl_plp)
        for a in itertools.product((0, 1, 2), repeat=count)
        if sum(x != 0 for x in a) <= budget
    )
    chosen = policy.oracle_policy(dl_cp, dl_plp, budget / count)
    assert (chosen != 0).sum() <= budget
    assert _gain(chosen, dl_cp, dl_plp) == best


def test_budget_policy_skips_nonpositive() -> None:
    """The policy enhances only positive predictions, with the larger action."""
    actions = policy.budget_policy(
        np.array([3.0, -1.0, 0.0, 1.0]), np.array([1.0, -2.0, 0.0, 2.0]), 1.0
    )
    np.testing.assert_array_equal(actions, [1, 0, 0, 2])
    ten = policy.budget_policy(np.ones(10), np.ones(10), 0.25)
    assert (ten != 0).sum() == 2
    with pytest.raises(ValueError):
        policy.budget_policy(np.ones(3), np.ones(3), 1.5)


def test_random_expectation_monte_carlo() -> None:
    """The analytic value matches the mean of 1e5 seeded random policies."""
    rng = make_rng(8, "test-policy", "random")
    count, fraction, draws = 10, 0.3, 100_000
    dl_cp = rng.normal(size=count)
    dl_plp = rng.normal(size=count) + 0.5
    picks = np.argsort(rng.random((draws, count)), axis=1)[:, :3]
    coin = rng.integers(0, 2, size=(draws, 3))
    values = np.where(coin == 0, dl_cp[picks], dl_plp[picks]).sum(axis=1)
    values = values / count
    se = values.std(ddof=1) / np.sqrt(draws)
    exact = policy.random_expectation(dl_cp, dl_plp, fraction)
    assert abs(values.mean() - exact) < 4 * se


def test_policy_outcomes_toy() -> None:
    """Check the gain, reduction, cost, negative share and regret by hand."""
    base = np.array([4.0, 4.0, 2.0, 2.0])
    cp = np.array([2.0, 5.0, 2.0, 2.0])
    plp = np.array([3.0, 4.0, 1.0, 2.0])
    out = policy.policy_outcomes(
        np.array([1, 1, 2, 0]), base, cp, plp, (1.0, 3.0), oracle_gain=1.0
    )
    assert out["nmse_base"] == 3.0 and out["nmse_post"] == 2.5
    assert out["gain"] == 0.5 and out["reduction"] == 0.5 / 3.0
    assert out["cost"] == 5.0 and out["n_enhanced"] == 3
    assert out["negative_share"] == 1.0 / 3.0 and out["regret"] == 0.5
    none = policy.policy_outcomes(np.zeros(4, int), base, cp, plp, (1.0, 1.0))
    assert np.isnan(none["negative_share"]) and np.isnan(none["regret"])
    with pytest.raises(ValueError):
        policy.policy_outcomes(np.array([3, 0, 0, 0]), base, cp, plp, (1, 1))


def _lp_reference(dl_cp, dl_plp, costs, budget) -> float:
    """Return the optimum of the full LP relaxation by ``linprog``."""
    count = len(dl_cp)
    value = np.concatenate([np.maximum(dl_cp, 0), np.maximum(dl_plp, 0)])
    cost = np.concatenate([np.full(count, costs[0]), np.full(count, costs[1])])
    pick = np.hstack([np.eye(count), np.eye(count)])
    result = linprog(
        -value,
        A_ub=np.vstack([pick, cost]),
        b_ub=np.concatenate([np.ones(count), [budget]]),
        bounds=(0, 1),
        method="highs",
    )
    return -float(result.fun)


@pytest.mark.parametrize("trial", range(6))
def test_mckp_bound_against_lp_and_brute_force(trial: int) -> None:
    """The hull greedy equals the LP optimum and bounds every integer one."""
    rng = make_rng(9, "test-policy", "mckp", trial)
    count = 5
    dl_cp = rng.integers(-2, 10, size=count).astype(float)
    dl_plp = rng.integers(-2, 12, size=count).astype(float)
    costs = (1.0, [2.0, 3.0, 1.0, 5.0, 2.0, 1.0][trial])
    budget = float(rng.integers(1, 9))
    bound = policy.mckp_bound(dl_cp, dl_plp, costs, budget)
    assert abs(bound - _lp_reference(dl_cp, dl_plp, costs, budget)) < 1e-9
    price = {0: 0.0, 1: costs[0], 2: costs[1]}
    integer = max(
        _gain(a, dl_cp, dl_plp)
        for a in itertools.product((0, 1, 2), repeat=count)
        if sum(price[x] for x in a) <= budget
    )
    assert integer <= bound + 1e-12
    chosen = policy.cost_budget_policy(dl_cp, dl_plp, costs, budget)
    assert sum(price[int(x)] for x in chosen) <= budget
    assert _gain(chosen, dl_cp, dl_plp) <= integer + 1e-12


def test_mckp_unit_costs_equal_oracle() -> None:
    """With unit costs and budget K the bound equals the oracle gain."""
    rng = make_rng(9, "test-policy", "unit")
    dl_cp, dl_plp = rng.normal(size=12), rng.normal(size=12)
    chosen = policy.oracle_policy(dl_cp, dl_plp, 0.25)
    assert (
        abs(
            policy.mckp_bound(dl_cp, dl_plp, (1.0, 1.0), 3.0)
            - _gain(chosen, dl_cp, dl_plp)
        )
        < 1e-12
    )
    with pytest.raises(ValueError):
        policy.mckp_bound(dl_cp, dl_plp, (0.0, 1.0), 3.0)


def test_action_record_roundtrip(tmp_path) -> None:
    """The record keeps the actions of each policy and the development label."""
    record = policy.ActionRecord(
        "lorenz63",
        "DEV-1",
        np.arange(3),
        0.25,
        {"lpc": np.array([0, 1, 2]), "oracle": np.array([2, 0, 0])},
    )
    path = record.save(tmp_path)
    data = np.load(path)
    np.testing.assert_array_equal(data["policy_lpc"], [0, 1, 2])
    assert "DEVELOPMENT" in path.with_suffix(".json").read_text()


def test_fit_reduction_models_selects_and_predicts() -> None:
    """On a toy with signal, the CV gain is positive and the fit has 2 models.

    The fit returns two regressors of the right output length. CV is
    cross-validation.

    Reference: the oracle gain per origin is 0.25 E[|x0| in the top quartile]
    = about 0.39, so a fitted policy must clear 0.3.
    """
    rng = make_rng(10, "test-policy", "fit")
    n = 600
    x = rng.normal(size=(n, 3))
    ids = np.repeat(np.arange(3), n // 3)
    dl_cp = x[:, 0] + 0.1 * rng.normal(size=n)
    dl_plp = -x[:, 0] + 0.1 * rng.normal(size=n)
    fit = policy.fit_reduction_models(x, dl_cp, dl_plp, ids, 0.25, 10, 1)
    assert max(fit["scores"].values()) > 0.3
    assert fit["models"][0].predict(x).shape == (n,)


def test_cost_weighted_bound_is_per_origin_and_dominates_the_gains() -> None:
    """``bound_gain`` is in the units of ``gain``: per origin, and at least it.

    Reference: with one seed, equal costs and a budget of ``beta N`` actions,
    the LP bound is the sum of the largest ``beta N`` of ``max(dl, 0)``,
    computed by sorting in the test (independent of the hull greedy). The
    comparison is exact up to round-off of one sum.
    """
    rng = np.random.default_rng(11)
    size = 200
    base = np.ones((1, size))
    loss_cp = base - rng.uniform(-0.2, 0.5, size=(1, size))
    loss_plp = base - rng.uniform(-0.2, 0.5, size=(1, size))
    pred = rng.uniform(size=(1, size, 2))
    out = policy.evaluate_system(
        base, loss_cp, loss_plp, pred, pred, (1.0, 1.0), 1, ("DEV-1",),
        "syn", 3, 20, fractions=(0.25,),
    )
    row = out["cost_weighted"]["0.25"]
    best = np.sort(np.maximum(np.maximum(base - loss_cp, base - loss_plp), 0.0)[0])[::-1]
    expected = best[: size // 4].sum() / size
    assert row["bound_gain"] == pytest.approx(expected, rel=1e-12)
    for name in ("lpc", "emp"):
        assert row[name]["gain"] <= row["bound_gain"] + 1e-12
        assert 0.0 <= row[name]["gap_to_bound"] <= 1.0
