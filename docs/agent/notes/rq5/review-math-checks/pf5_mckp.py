"""Pre-freeze check 5: policy.mckp_bound and cost_budget_policy.

Independent references:
  - LP relaxation of the multiple-choice knapsack solved by scipy.optimize
    linprog (HiGHS): max sum_i sum_a v_ia x_ia, sum_a x_ia <= 1, x >= 0,
    sum c_a x_ia <= B. Must equal mckp_bound to 1e-9 relative.
  - Integer optimum by enumeration over 3^N actions (N <= 8). mckp_bound must
    be >= it (LP bound), and the greedy integral policy must be feasible and
    <= it.
Random instances: values with negative entries, ties, zero CP value, equal
costs, and the frozen cost ratio (c_PLP / c_CP about 600 to 2900).
CPU, < 30 s.
"""

from __future__ import annotations

import itertools

import numpy as np
from scipy.optimize import linprog

from lpcstudy.rq5 import policy


def lp_reference(v_cp, v_plp, costs, budget):
    n = len(v_cp)
    c = -np.concatenate([v_cp, v_plp])  # x = [x_cp(0..n-1), x_plp(0..n-1)]
    a_ub = np.zeros((n + 1, 2 * n))
    for i in range(n):
        a_ub[i, i] = a_ub[i, n + i] = 1.0
    a_ub[n, :n], a_ub[n, n:] = costs[0], costs[1]
    b_ub = np.concatenate([np.ones(n), [budget]])
    res = linprog(c, A_ub=a_ub, b_ub=b_ub, bounds=(0, None), method="highs")
    return -res.fun


def integer_opt(v_cp, v_plp, costs, budget):
    best = 0.0
    for acts in itertools.product((0, 1, 2), repeat=len(v_cp)):
        acts = np.array(acts)
        cost = costs[0] * np.sum(acts == 1) + costs[1] * np.sum(acts == 2)
        if cost <= budget + 1e-12:
            best = max(best, float(policy.realized_gain(acts, v_cp, v_plp).sum()))
    return best


if __name__ == "__main__":
    rng = np.random.default_rng(17)
    lp_err = 0.0
    viol_bound = viol_feas = viol_int = 0
    cases = 0
    for trial in range(400):
        n = int(rng.integers(1, 9))
        kind = trial % 4
        v_cp = rng.normal(0.0, 1.0, n)
        v_plp = rng.normal(0.0, 1.0, n)
        if kind == 1:
            v_cp[: n // 2] = 0.0
            v_plp = np.round(v_plp, 1)
        costs = {
            0: (1.0, float(rng.uniform(1.0, 5.0))),
            1: (1.0, 1.0),
            2: (float(rng.uniform(1.0, 5.0)), 1.0),
            3: (1.7e-6, 1.7e-6 * float(rng.uniform(600, 2900))),
        }[kind]
        budget = float(rng.uniform(0.0, 1.2) * n * max(costs))
        bound = policy.mckp_bound(v_cp, v_plp, costs, budget)
        ref = lp_reference(np.maximum(v_cp, 0), np.maximum(v_plp, 0), costs, budget)
        lp_err = max(lp_err, abs(bound - ref) / max(1.0, abs(ref)))
        opt = integer_opt(v_cp, v_plp, costs, budget)
        acts = policy.cost_budget_policy(v_cp, v_plp, costs, budget)
        cost = costs[0] * np.sum(acts == 1) + costs[1] * np.sum(acts == 2)
        gain = float(policy.realized_gain(acts, v_cp, v_plp).sum())
        viol_bound += int(bound < opt - 1e-9)
        viol_feas += int(cost > budget * (1 + 1e-12) + 1e-15)
        viol_int += int(gain > opt + 1e-9)
        cases += 1
    print(f"{cases} instances: max relative |mckp_bound - linprog| = {lp_err:.2e}")
    print(f"  bound < integer optimum: {viol_bound}; greedy over budget: {viol_feas};"
          f" greedy above integer optimum: {viol_int}")
