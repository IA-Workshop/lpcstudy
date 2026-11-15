"""T5e: corrective decision utility of the LPC and empirical policies.

An action is 0 (none), 1 (enhance CP) or 2 (enhance PLP). Gains are
``dL_a = L0 - L_a`` in sigma_x^2 units at the 30-step window. The budget
holds in expectation over a bootstrap, so every reference is recomputed on the
rows it is given (AM-31). The cost-weighted oracle is the LP relaxation of the
multiple-choice knapsack, solved by the convex-hull greedy.
"""

from __future__ import annotations

import json
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from lpcstudy.contribution import GRID, LABEL, make_estimator

NONE, CP, PLP = 0, 1, 2
"""Action codes."""


def budget_count(count: int, fraction: float) -> int:
    """Return ``K = floor(fraction * count)`` for a fraction in [0, 1]."""
    if not 0.0 <= fraction <= 1.0:
        raise ValueError("budget fraction must lie in [0, 1]")
    return int(np.floor(fraction * count + 1e-12))


def _top_actions(
    value_cp: np.ndarray, value_plp: np.ndarray, fraction: float
) -> np.ndarray:
    cp = np.asarray(value_cp, dtype=np.float64)
    plp = np.asarray(value_plp, dtype=np.float64)
    if cp.shape != plp.shape or cp.ndim != 1:
        raise ValueError("values must be two 1-D arrays of one length")
    best = np.maximum(cp, plp)
    choice = np.where(plp > cp, PLP, CP)
    order = np.argsort(-best, kind="stable")[: budget_count(len(cp), fraction)]
    order = order[best[order] > 0.0]
    actions = np.zeros(len(cp), dtype=np.int8)
    actions[order] = choice[order]
    return actions


def budget_policy(
    pred_cp: np.ndarray, pred_plp: np.ndarray, fraction: float
) -> np.ndarray:
    """Enhance the top ``K`` origins by predicted reduction, if positive.

    Each origin takes the action of the larger prediction (CP on a tie).

    Parameters
    ----------
    pred_cp, pred_plp : np.ndarray
        Predicted reductions, ``(N,)``.
    fraction : float
        Action-count budget ``beta``.

    Returns
    -------
    np.ndarray
        Actions, ``(N,)`` int8.
    """
    return _top_actions(pred_cp, pred_plp, fraction)


def oracle_policy(
    dl_cp: np.ndarray, dl_plp: np.ndarray, fraction: float
) -> np.ndarray:
    """Return the best actions under the count budget, from true gains.

    With unit costs the top ``K`` of ``max(dl_cp, dl_plp, 0)`` is exactly
    optimal.
    """
    return _top_actions(dl_cp, dl_plp, fraction)


def random_expectation(
    dl_cp: np.ndarray, dl_plp: np.ndarray, fraction: float
) -> float:
    """Expected mean reduction per origin of a random policy.

    Random picks ``K`` origins and one of the two actions with equal chance,
    so the expectation is ``(K / N) mean((dl_cp + dl_plp) / 2)``, with no
    Monte Carlo error.
    """
    cp = np.asarray(dl_cp, dtype=np.float64)
    plp = np.asarray(dl_plp, dtype=np.float64)
    if cp.shape != plp.shape or cp.ndim != 1 or len(cp) == 0:
        raise ValueError("gains must be two non-empty 1-D arrays")
    return budget_count(len(cp), fraction) / len(cp) * float(
        np.mean((cp + plp) / 2.0)
    )


def policy_outcomes(
    actions: np.ndarray,
    loss_base: np.ndarray,
    loss_cp: np.ndarray,
    loss_plp: np.ndarray,
    costs: tuple[float, float],
    oracle_gain: float | None = None,
) -> dict:
    """Outcomes of a policy.

    Parameters
    ----------
    actions : np.ndarray
        Selected actions, ``(N,)``.
    loss_base, loss_cp, loss_plp : np.ndarray
        Losses without enhancement and after each enhancement, ``(N,)``.
    costs : tuple[float, float]
        Unit cost of the CP and of the PLP action.
    oracle_gain : float, optional
        Mean gain per origin of the oracle on the same rows, for the regret.

    Returns
    -------
    dict
        ``nmse_base``, ``nmse_post``, ``gain`` (mean per origin), ``reduction``
        (relative), ``cost``, ``n_enhanced``, ``negative_share`` (enhanced
        origins with a negative gain; NaN if none), ``regret`` (NaN without
        ``oracle_gain`` or if it is not positive).
    """
    act = np.asarray(actions)
    base = np.asarray(loss_base, dtype=np.float64)
    parts = (base, np.asarray(loss_cp), np.asarray(loss_plp))
    if any(a.shape != act.shape or a.ndim != 1 for a in parts):
        raise ValueError("all inputs must be 1-D arrays of one length")
    if not np.isin(act, (NONE, CP, PLP)).all():
        raise ValueError("actions must be 0, 1 or 2")
    if base.mean() <= 0.0 or not all(np.isfinite(a).all() for a in parts):
        raise ValueError("losses must be finite with a positive base mean")
    post = np.where(act == CP, parts[1], np.where(act == PLP, parts[2], base))
    gain_each = base - post
    enhanced = act != NONE
    gain = float(gain_each.mean())
    regret = float("nan")
    if oracle_gain is not None and oracle_gain > 0.0:
        regret = (oracle_gain - gain) / oracle_gain
    return {
        "nmse_base": float(base.mean()),
        "nmse_post": float(post.mean()),
        "gain": gain,
        "reduction": gain / float(base.mean()),
        "cost": float(
            costs[0] * np.sum(act == CP) + costs[1] * np.sum(act == PLP)
        ),
        "n_enhanced": int(enhanced.sum()),
        "negative_share": (
            float((gain_each[enhanced] < 0).mean())
            if enhanced.any()
            else float("nan")
        ),
        "regret": regret,
    }


def _hull_steps(
    value_cp: np.ndarray,
    value_plp: np.ndarray,
    costs: tuple[float, float],
) -> tuple[np.ndarray, ...]:
    """Upper-hull increments of every origin's (cost, value) options.

    Returns ``(origin, rank, cost, value, action)`` arrays of the increments
    with positive value, where ``rank`` orders the increments of one origin.
    """
    if min(costs) <= 0.0:
        raise ValueError("costs must be positive")
    cheap, dear = (CP, PLP) if costs[0] <= costs[1] else (PLP, CP)
    c1, c2 = costs[cheap - 1], costs[dear - 1]
    values = {CP: np.maximum(value_cp, 0.0), PLP: np.maximum(value_plp, 0.0)}
    v1, v2 = values[cheap], values[dear]
    with np.errstate(divide="ignore", invalid="ignore"):
        slope_first = v1 / c1
        slope_second = np.where(
            c2 > c1, (v2 - v1) / (c2 - c1), np.where(v2 > v1, np.inf, -np.inf)
        )
    skip = (v2 > v1) & (slope_second > slope_first)
    two = (v2 > v1) & ~skip
    n = len(v1)
    index = np.arange(n)
    origin, rank, cost, value, action = [], [], [], [], []
    first = (~skip) & (v1 > 0.0)
    for mask, step, c, v, a in (
        (first, 0, np.full(n, c1), v1, np.full(n, cheap)),
        (two, 1, np.full(n, c2 - c1), v2 - v1, np.full(n, dear)),
        (skip, 0, np.full(n, c2), v2, np.full(n, dear)),
    ):
        origin.append(index[mask])
        rank.append(np.full(int(mask.sum()), step))
        cost.append(c[mask])
        value.append(v[mask])
        action.append(a[mask])
    return tuple(np.concatenate(p) for p in
                 (origin, rank, cost, value, action))


def _ordered_steps(
    value_cp: np.ndarray, value_plp: np.ndarray, costs: tuple[float, float]
) -> tuple[np.ndarray, ...]:
    origin, rank, cost, value, action = _hull_steps(
        np.asarray(value_cp, dtype=np.float64),
        np.asarray(value_plp, dtype=np.float64),
        costs,
    )
    order = np.lexsort((origin, rank, -(value / cost)))
    return origin[order], cost[order], value[order], action[order]


def mckp_bound(
    dl_cp: np.ndarray,
    dl_plp: np.ndarray,
    costs: tuple[float, float],
    budget: float,
) -> float:
    """LP relaxation of the multiple-choice knapsack: an upper bound on gain.

    Each origin picks at most one action. Hull increments are taken in order
    of value per cost, the last one fractionally (AM-31).

    Returns
    -------
    float
        The largest total gain over fractional choices within ``budget``.
    """
    if budget < 0.0:
        raise ValueError("budget must not be negative")
    _, cost, value, _ = _ordered_steps(dl_cp, dl_plp, costs)
    room = np.concatenate(([float(budget)], float(budget) - np.cumsum(cost)))
    taken = np.clip(room[:-1] / cost, 0.0, 1.0)
    return float(np.sum(taken * value))


def cost_budget_policy(
    pred_cp: np.ndarray,
    pred_plp: np.ndarray,
    costs: tuple[float, float],
    budget: float,
) -> np.ndarray:
    """Greedy integral policy by predicted reduction per unit cost.

    Hull increments are taken in order until the next does not fit.
    """
    origin, cost, _, action = _ordered_steps(pred_cp, pred_plp, costs)
    fits = np.cumsum(cost) <= budget + 1e-12
    count = int(fits.sum()) if fits.all() else int(np.argmin(fits))
    actions = np.zeros(len(pred_cp), dtype=np.int8)
    for row in range(count):
        actions[origin[row]] = action[row]
    return actions


@dataclass
class ActionRecord:
    """Per-origin selected actions of each policy (AM-32).

    Attributes
    ----------
    system, seed_id : str
        Identifiers of the origins.
    origin : np.ndarray
        Origin index in the cell, ``(N,)``.
    budget : float
        Action-count fraction.
    actions : dict[str, np.ndarray]
        Policy name to ``(N,)`` int8 actions.
    """

    system: str
    seed_id: str
    origin: np.ndarray
    budget: float
    actions: dict[str, np.ndarray]

    def save(self, directory: Path) -> Path:
        """Write ``actions_<system>_<seed>.npz`` and a label sidecar."""
        directory.mkdir(parents=True, exist_ok=True)
        path = directory / f"actions_{self.system}_{self.seed_id}.npz"
        np.savez(
            path,
            origin=self.origin,
            **{f"policy_{k}": v.astype(np.int8) for k, v in
               self.actions.items()},
        )
        path.with_suffix(".json").write_text(
            json.dumps(
                {
                    "label": LABEL,
                    "system": self.system,
                    "seed_id": self.seed_id,
                    "budget": self.budget,
                    "policies": sorted(self.actions),
                }
            )
        )
        return path


def fit_reduction_models(
    features: np.ndarray,
    dl_cp: np.ndarray,
    dl_plp: np.ndarray,
    seed_id: np.ndarray,
    fraction: float,
    seed: int,
    rows_per_state: int = 4,
) -> dict:
    """Fit the CP and PLP reduction regressors, tuned by leave-one-seed-out.

    The grid is ``contribution.GRID``. A configuration is scored by the mean
    over held-out seeds of the realized gain of :func:`budget_policy` at
    ``fraction``, the same rule for every policy.

    Parameters
    ----------
    features : np.ndarray
        ``(N, p)``, without the residual block.
    dl_cp, dl_plp : np.ndarray
        Realized gains, ``(N,)``.
    seed_id : np.ndarray
        Seed of each origin, ``(N,)``; at least two distinct seeds.
    fraction : float
        Primary budget.
    seed : int
        Master seed for the learner.
    rows_per_state : int
        Draws per test state, for the leaf size.

    Returns
    -------
    dict
        ``models`` (the ``(cp, plp)`` regressors refit on all rows),
        ``setting`` (name), ``scores`` (name to CV gain).
    """
    x = np.asarray(features, dtype=np.float64)
    gains = (np.asarray(dl_cp, dtype=np.float64),
             np.asarray(dl_plp, dtype=np.float64))
    ids = np.asarray(seed_id)
    folds: Sequence = np.unique(ids)
    if len(folds) < 2:
        raise ValueError("need at least two seeds")
    scores: dict[str, float] = {}
    for setting in GRID:
        total = []
        for held in folds:
            test = ids == held
            pred = [
                make_estimator("regression", setting, seed, rows_per_state)
                .fit(x[~test], g[~test])
                .predict(x[test])
                for g in gains
            ]
            chosen = budget_policy(pred[0], pred[1], fraction)
            realized = np.where(
                chosen == CP,
                gains[0][test],
                np.where(chosen == PLP, gains[1][test], 0.0),
            )
            total.append(float(realized.mean()))
        scores[setting.name] = float(np.mean(total))
    best = max(GRID, key=lambda s: scores[s.name])
    models = tuple(
        make_estimator("regression", best, seed, rows_per_state).fit(x, g)
        for g in gains
    )
    return {"models": models, "setting": best.name, "scores": scores}
