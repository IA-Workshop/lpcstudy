"""Compare policies that choose which forecasts to improve under a budget.

The study design is docs/study/proposal_and_methods_v3.md (v3). The study
blends an analog forecaster (CP) and a physics-based forecaster (PLP). An
*origin* is a pair (test state, noise draw). An *action* on an origin is
0 (none), 1 (enhance CP: a library ten times larger) or 2 (enhance PLP:
the G2 estimator, which was not validated). See test T5e in
docs/agent/notes/rq5/plan-t5bde.md, section 2.5.

The *gain* of action ``a`` is ``dL_a = L0 - L_a``. Here ``L0`` and ``L_a``
are the window losses without and with the action, over a 30-step window
(sigma_x^2 units). A *policy* picks the actions from predicted gains:

* The *LPC policy* predicts from the deployable profile of the four local
  predictability conditions (LPC profile).
* The *empirical policy* predicts from the raw noisy history.
* The *oracle* policy uses the true gains, and the *random* policy has an
  analytic expectation. These two are references.

The *count budget* allows actions on a fraction ``beta`` of the origins of
each seed. The *cost-weighted budget* limits the total cost in seconds. Its
reference is the linear-programming (LP) relaxation of the multiple-choice
knapsack, solved by a greedy pass over the convex hull of each origin. The
budget holds only in expectation over a bootstrap resample. Thus each
reference is computed again on the rows of each resample.
"""

from __future__ import annotations

import json
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path

import joblib
import numpy as np

from lpcstudy.phase_j.analysis import LABEL
from lpcstudy.phase_j.learner import GRID, Learner, Setting, make_estimator
from lpcstudy.rq5 import store
from lpcstudy.rq5.diagnosis import HELD_OUT_SEEDS, label_text
from lpcstudy.rq5.explain import interval_summary, state_resamples
from lpcstudy.rq5.guard import resolve_seed
from lpcstudy.rq5.interventions import WINDOW, window_loss
from lpcstudy.rq5.spec import CellSpec, RQ5Spec
from lpcstudy.rq5.sweep import PLP_INTERVENTION
from lpcstudy.rq5.t5b_train import (
    LENGTHS,
    NOISE,
    SIZE,
    STEPS,
    TRAIN_SEEDS,
    VARIANT,
    history_features,
)

NONE, CP, PLP = 0, 1, 2
"""Action codes: no action, enhance CP, enhance PLP."""

SPEC = RQ5Spec("t5e", ("train", "heldout"), ("lorenz63", "rossler", "chua"))
"""Stages and systems of this test."""
PRIMARY = 0.25
"""Primary count budget ``beta``: a fraction of the origins (dimensionless)."""
FRACTIONS = (0.10, 0.25, 0.50)
"""All count budgets that the test reports (dimensionless)."""
MODELS_FILE = "t5e_models.joblib"
"""File name of the gain regressors that the training stage fits."""
STREAM = ("t5e", "boot")
"""Random-number labels of the resamples of this test.

They differ from the labels of the explanation test (``explain``).
"""
COSTS: dict[str, tuple[float, float]] = {
    "lorenz63": (1.6423314809799195e-06, 0.0011028081625699996),
    "rossler": (1.758873462677002e-06, 0.001822386845946312),
    "chua": (1.7746537923812866e-06, 0.005131279483437538),
}
"""Cost of the CP and the PLP (G2) action of each system (s per origin).

The values were measured on DEV-1, with the driver on the GPU, and copied
from the cell metadata. They are fixed. The variation rows of
``variation`` read these values, not the metadata of the held-out seed.
"""
POLICIES = ("lpc", "emp", "oracle")
"""Policies with an action for each origin. The random policy is analytic."""


def budget_count(count: int, fraction: float) -> int:
    """Return the number of actions ``K = floor(fraction * count)``.

    Raises
    ------
    ValueError
        If ``fraction`` is outside [0, 1].
    """
    if not 0.0 <= fraction <= 1.0:
        raise ValueError("budget fraction must lie in [0, 1]")
    # The 1e-12 keeps a product such as 0.1 * 100 = 9.999... at 10.
    return int(np.floor(fraction * count + 1e-12))


def _top_actions(
    value_cp: np.ndarray, value_plp: np.ndarray, fraction: float
) -> np.ndarray:
    """Return the actions on the ``K`` origins with the largest positive value.

    Each origin takes the action with the larger value, and CP on a tie.

    Raises
    ------
    ValueError
        If the values are not two 1-D arrays of one length.
    """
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
    """Return the actions of a policy under the count budget.

    The policy enhances the ``K`` origins with the largest predicted gain,
    if that gain is positive. Each origin takes the action of the larger
    prediction, and CP on a tie.

    Parameters
    ----------
    pred_cp, pred_plp : np.ndarray
        Predicted gains, shape ``(N,)`` for ``N`` origins (sigma_x^2 units).
    fraction : float
        Count budget ``beta`` (dimensionless).

    Returns
    -------
    np.ndarray
        Actions, shape ``(N,)``, int8.
    """
    return _top_actions(pred_cp, pred_plp, fraction)


def oracle_policy(
    dl_cp: np.ndarray, dl_plp: np.ndarray, fraction: float
) -> np.ndarray:
    """Return the best actions under the count budget, from the true gains.

    Each action costs 1 unit. Thus the top ``K`` origins of
    ``max(dl_cp, dl_plp, 0)`` give the exact optimum.
    """
    return _top_actions(dl_cp, dl_plp, fraction)


def random_expectation(
    dl_cp: np.ndarray, dl_plp: np.ndarray, fraction: float
) -> float:
    """Return the expected mean gain per origin of the random policy.

    The random policy picks ``K`` origins, and one of the two actions with
    equal probability. Thus the expectation is
    ``(K / N) mean((dl_cp + dl_plp) / 2)``, with no Monte Carlo error.

    Raises
    ------
    ValueError
        If the gains are not two non-empty 1-D arrays of one length.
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
    """Return the outcomes of a policy.

    Parameters
    ----------
    actions : np.ndarray
        Selected actions, shape ``(N,)``.
    loss_base, loss_cp, loss_plp : np.ndarray
        Losses without an action and after each action, shape ``(N,)``
        (sigma_x^2 units).
    costs : tuple[float, float]
        Cost of one CP action and of one PLP action (s).
    oracle_gain : float, optional
        Mean gain per origin of the oracle on the same rows, for the regret.

    Returns
    -------
    dict
        ``nmse_base`` and ``nmse_post``, the mean losses. ``gain``, the mean
        per origin. ``reduction``, the gain over ``nmse_base``. ``cost``
        and ``n_enhanced``. ``negative_share``, the fraction of enhanced
        origins with a negative gain, NaN if none. ``regret``, NaN if
        ``oracle_gain`` is None or not positive.

    Raises
    ------
    ValueError
        If an input is not 1-D of the length of ``actions``, an action is
        not 0, 1 or 2, a loss is not finite, or the mean base loss is not
        positive.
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
    """Return the increments along the upper hull of the options of each origin.

    The options of an origin are the points (cost, value): none at (0, 0),
    and each action with its value floored at 0. An increment is one step
    along the upper concave hull of these points.

    Returns
    -------
    tuple of np.ndarray
        ``(origin, rank, cost, value, action)`` of each increment with a
        positive value. ``rank`` orders the increments of one origin.

    Raises
    ------
    ValueError
        If a cost is not positive.
    """
    if min(costs) <= 0.0:
        raise ValueError("costs must be positive")
    cheap, dear = (CP, PLP) if costs[0] <= costs[1] else (PLP, CP)
    # The action codes CP = 1 and PLP = 2 index costs from 1.
    c1, c2 = costs[cheap - 1], costs[dear - 1]
    values = {CP: np.maximum(value_cp, 0.0), PLP: np.maximum(value_plp, 0.0)}
    v1, v2 = values[cheap], values[dear]
    with np.errstate(divide="ignore", invalid="ignore"):
        slope_first = v1 / c1
        slope_second = np.where(
            c2 > c1, (v2 - v1) / (c2 - c1), np.where(v2 > v1, np.inf, -np.inf)
        )
    # If the second slope is steeper, the cheap point is below the hull. Then
    # the hull goes from the origin to the dear point in one increment.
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
    """Return the hull increments in decreasing order of value per cost.

    Ties go by rank, then by origin. The output is
    ``(origin, cost, value, action)``.
    """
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
    """Return the LP relaxation of the multiple-choice knapsack.

    The relaxation is an upper bound on the total gain. Each origin picks
    at most one action. The hull increments go in order of value per cost,
    and the last increment can be fractional.

    Returns
    -------
    float
        The largest total gain of fractional choices in ``budget`` (s).

    Raises
    ------
    ValueError
        If ``budget`` is negative, or a cost is not positive.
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
    """Return the actions of a greedy policy under the cost-weighted budget.

    The policy takes whole hull increments of the predicted gains, in order
    of gain per cost, and stops at the first that does not fit. A second
    increment of an origin changes its action to the dearer one.

    Raises
    ------
    ValueError
        If a cost is not positive.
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
    """Hold the selected action of each policy for each origin.

    Attributes
    ----------
    system, seed_id : str
        System and development seed ID of the origins.
    origin : np.ndarray
        Index of each origin in the cell, shape ``(N,)``.
    budget : float
        Count budget ``beta`` (dimensionless).
    actions : dict[str, np.ndarray]
        Policy name to its int8 actions, shape ``(N,)``.
    """

    system: str
    seed_id: str
    origin: np.ndarray
    budget: float
    actions: dict[str, np.ndarray]

    def save(self, directory: Path) -> Path:
        """Write ``actions_<system>_<seed>.npz`` and a JSON file of labels.

        Returns
        -------
        Path
            Path of the ``.npz`` file.
        """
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
                    "plp_action": PLP_INTERVENTION,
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
    grid: Sequence[Setting] = GRID,
) -> dict:
    """Fit the regressors of the CP and PLP gains.

    Each fold of the tuning leaves one seed out. The score of a setting is
    the mean, over the held-out seeds, of the realized gain of
    ``budget_policy`` at ``fraction``. Each policy uses the same rule.

    Parameters
    ----------
    features : np.ndarray
        Shape ``(N, p)`` for ``N`` origins and ``p`` features. They do not
        include the residual block.
    dl_cp, dl_plp : np.ndarray
        Realized gains, shape ``(N,)`` (sigma_x^2 units).
    seed_id : np.ndarray
        Seed of each origin, shape ``(N,)``, with two or more seeds.
    fraction : float
        Primary count budget (dimensionless).
    seed : int
        Master seed of the learner.
    rows_per_state : int
        Draws for each test state, for the leaf size.
    grid : sequence of Setting
        Settings to try. The default is ``learner.GRID``.

    Returns
    -------
    dict
        ``models``, the (cp, plp) regressors refit on all rows. ``setting``,
        the name of the selected setting. ``scores``, name to score.

    Raises
    ------
    ValueError
        If there are fewer than two seeds.
    """
    x = np.asarray(features, dtype=np.float64)
    gains = (np.asarray(dl_cp, dtype=np.float64),
             np.asarray(dl_plp, dtype=np.float64))
    ids = np.asarray(seed_id)
    folds: Sequence = np.unique(ids)
    if len(folds) < 2:
        raise ValueError("need at least two seeds")
    scores: dict[str, float] = {}
    for setting in grid:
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
    best = max(grid, key=lambda s: scores[s.name])
    models = tuple(
        make_estimator("regression", best, seed, rows_per_state).fit(x, g)
        for g in gains
    )
    return {"models": models, "setting": best.name, "scores": scores}


@dataclass
class SeedOrigins:
    """Hold the origins of one seed and system, flat over (state, draw).

    Attributes
    ----------
    features : dict[str, np.ndarray]
        Input name to ``(N, p)``. "lpc" is the deployable profile, and
        "history_<length>" the raw history. No input has the residual
        block, the conditions or an outcome.
    base, loss_cp, loss_plp : np.ndarray
        Window loss over ``WINDOW`` steps without an action and after each
        action, shape ``(N,)`` (sigma_x^2 units). The blend weight is
        that of allocation rule A5, unchanged.
    draws : int
        Draws ``E`` for each test state. Origin ``i`` is state ``i // E``.
    costs : tuple[float, float]
        Cost of the CP and the PLP action, from the cell metadata (s per
        origin).
    """

    features: dict[str, np.ndarray]
    base: np.ndarray
    loss_cp: np.ndarray
    loss_plp: np.ndarray
    draws: int
    costs: tuple[float, float]


def load_origins(directory: Path, variant: str = VARIANT) -> SeedOrigins:
    """Read one cell of the store into the features and losses of each origin.

    ``variant`` selects only the cost of the PLP action. The PLP errors
    always come from the module constant ``VARIANT``.

    Raises
    ------
    KeyError
        If the cell has no driver array, or no "costs" metadata entry.
    """
    data = store.read_deployable(directory)
    meta = store.read_meta(directory)
    costs = meta["costs"]  # type: ignore[index]
    weight = data["weight_a5"][..., :STEPS]
    cp0, plp0 = data["cp_err"][..., :STEPS], data["plp_err"][..., :STEPS]
    n_states, draws = weight.shape[:2]
    taps = tuple(int(v) for v in meta["taps"])  # type: ignore[attr-defined]

    def flat(array: np.ndarray) -> np.ndarray:
        """Return the array with one row for each origin."""
        return array.reshape(n_states * draws, -1)

    features = {"lpc": flat(data["profile_test"])}
    for name in LENGTHS:
        features[f"history_{name}"] = flat(
            history_features(data["history"], name, (taps[0], taps[1]))
        )
    return SeedOrigins(
        features=features,
        base=window_loss(weight, cp0, plp0, WINDOW).reshape(-1),
        loss_cp=window_loss(weight, data["cp_err1"], plp0, WINDOW).reshape(-1),
        loss_plp=window_loss(
            weight, cp0, data[f"plp_err2_{VARIANT}"], WINDOW
        ).reshape(-1),
        draws=draws,
        costs=(float(costs["cp"]), float(costs[f"plp_{variant}"])),
    )


def realized_gain(
    actions: np.ndarray, dl_cp: np.ndarray, dl_plp: np.ndarray
) -> np.ndarray:
    """Return the gain of each origin under its action (sigma_x^2 units)."""
    return np.where(actions == CP, dl_cp, np.where(actions == PLP, dl_plp, 0.0))


def seed_actions(
    pred_lpc: np.ndarray,
    pred_emp: np.ndarray,
    dl_cp: np.ndarray,
    dl_plp: np.ndarray,
    fraction: float,
) -> dict[str, np.ndarray]:
    """Return the actions of each policy, with the budget applied per seed.

    Each array has a leading seed axis of length ``S``. The predictions are
    ``(S, N, 2)``, the CP and PLP gains. The true gains are ``(S, N)``. The
    "lpc" and "emp" policies use only the predictions.
    """
    return {
        "lpc": np.stack([budget_policy(p[:, 0], p[:, 1], fraction) for p in pred_lpc]),
        "emp": np.stack([budget_policy(p[:, 0], p[:, 1], fraction) for p in pred_emp]),
        "oracle": np.stack(
            [oracle_policy(a, b, fraction) for a, b in zip(dl_cp, dl_plp)]
        ),
    }


def _resample_statistics(
    rows: np.ndarray,
    arrays: dict[str, np.ndarray],
    fraction: float,
    seeds: int,
    size: int,
) -> dict[str, float]:
    """Return the outcomes of one resample, pooled over the seeds.

    ``rows`` index the flat ``(S * N)`` arrays, with ``N = size``. The
    oracle and random references are computed again on these rows. The
    outcomes are reductions: each mean gain over the mean base loss. The
    regrets are relative to the oracle gain.
    """
    base = arrays["base"][rows].mean()
    owner = rows // size
    oracle_gain = random_gain = 0.0
    for seed in range(seeds):
        local = rows[owner == seed] - seed * size
        cp, plp = arrays["dl_cp"][seed][local], arrays["dl_plp"][seed][local]
        oracle_gain += realized_gain(oracle_policy(cp, plp, fraction), cp, plp).sum()
        random_gain += random_expectation(cp, plp, fraction) * len(local)
    count = len(rows)
    out = {
        "lpc": arrays["gain_lpc"][rows].mean(),
        "emp": arrays["gain_emp"][rows].mean(),
        "random": random_gain / count,
        "oracle": oracle_gain / count,
    }
    reduction = {k: v / base for k, v in out.items()}
    reduction["regret_lpc"] = (out["oracle"] - out["lpc"]) / out["oracle"]
    reduction["regret_emp"] = (out["oracle"] - out["emp"]) / out["oracle"]
    return reduction


def evaluate_system(
    base: np.ndarray,
    loss_cp: np.ndarray,
    loss_plp: np.ndarray,
    pred_lpc: np.ndarray,
    pred_emp: np.ndarray,
    costs: tuple[float, float],
    draws: int,
    seeds: Sequence[str],
    system: str,
    rng_seed: int,
    n_resamples: int,
    fractions: Sequence[float] = FRACTIONS,
    skip_states: int = 0,
) -> dict:
    """Return the outcomes of the four policies of one system.

    ``base``, the losses and the predictions have a leading seed axis:
    ``(S, N)`` and ``(S, N, 2)``. The budget holds per seed. Each count
    budget gives point outcomes. The primary budget also gets a stratified
    moving-block bootstrap of test states with fixed selections. Each
    resample computes the oracle and random references again. Each
    cost-weighted budget ``B = beta N c_PLP`` compares the greedy policy
    with the LP bound, as point values per origin. A budget *binds* if it is
    less than the total cost of all useful hull increments.

    ``skip_states`` earlier test states are not in the arrays (states of
    the recalibration). The resampler draws blocks over all
    ``skip_states + N / E`` states, so the resamples of a variation align
    with those of the base condition. A removed state has no origins.

    Returns
    -------
    dict
        "budgets" and "cost_weighted", each by fraction. "samples", the
        resampled outcomes at the primary budget. "actions", the actions
        at the primary budget. The stage removes the last two from the JSON.
    """
    dl_cp, dl_plp = base - loss_cp, base - loss_plp
    seed_count, size = base.shape
    out: dict = {"budgets": {}, "cost_weighted": {}}
    for fraction in fractions:
        acts = seed_actions(pred_lpc, pred_emp, dl_cp, dl_plp, fraction)
        oracle_gain = float(realized_gain(acts["oracle"], dl_cp, dl_plp).mean())
        row = {
            name: policy_outcomes(
                acts[name].ravel(), base.ravel(), loss_cp.ravel(),
                loss_plp.ravel(), costs, oracle_gain,
            )
            for name in POLICIES
        }
        row["random_reduction"] = float(
            np.mean([random_expectation(a, b, fraction) for a, b in zip(dl_cp, dl_plp)])
            / base.mean()
        )
        out["budgets"][str(fraction)] = row
        budget = fraction * size * costs[1]
        bound = float(np.mean(
            [mckp_bound(a, b, costs, budget) for a, b in zip(dl_cp, dl_plp)]
        )) / size
        needed = [
            float(_ordered_steps(a, b, costs)[1].sum()) for a, b in zip(dl_cp, dl_plp)
        ]
        cost_row: dict = {
            "budget": budget,
            "bound_gain": bound,
            "binding_seeds": int(sum(need > budget for need in needed)),
            "seeds": seed_count,
        }
        for name, pred in (("lpc", pred_lpc), ("emp", pred_emp)):
            chosen = np.stack([
                cost_budget_policy(p[:, 0], p[:, 1], costs, budget) for p in pred
            ])
            gain = float(realized_gain(chosen, dl_cp, dl_plp).mean())
            cost_row[name] = {
                "gain": gain,
                "cost": float(
                    costs[0] * (chosen == CP).sum() / seed_count
                    + costs[1] * (chosen == PLP).sum() / seed_count
                ),
                "gap_to_bound": (bound - gain) / bound if bound > 0 else float("nan"),
            }
        out["cost_weighted"][str(fraction)] = cost_row
    acts = seed_actions(pred_lpc, pred_emp, dl_cp, dl_plp, PRIMARY)
    arrays = {
        "base": base.ravel(),
        "dl_cp": dl_cp,
        "dl_plp": dl_plp,
        "gain_lpc": realized_gain(acts["lpc"], dl_cp, dl_plp).ravel(),
        "gain_emp": realized_gain(acts["emp"], dl_cp, dl_plp).ravel(),
    }
    state = np.tile(np.arange(size) // draws, seed_count) + skip_states
    owner = np.repeat(np.arange(seed_count), size)
    samples = [
        _resample_statistics(rows, arrays, PRIMARY, seed_count, size)
        for rows in state_resamples(
            state, owner, size // draws + skip_states, n_resamples, rng_seed,
            system, seeds, STREAM,
        )
    ]
    column = {k: np.array([s[k] for s in samples]) for k in samples[0]}
    out["samples"] = column
    out["actions"] = acts
    return out


def summarize(samples: dict[str, np.ndarray], point: dict) -> dict:
    """Return the intervals and readings from the resampled reductions.

    ``point`` is the point row of the primary budget. The readings are:

    * "LPC policy better" if the one-sided 95 % lower bound of
      ``reduction_lpc - reduction_emp`` is positive.
    * "empirical better" if its upper bound is negative.
    * "not resolved" otherwise.

    A policy is "useful" if the lower bound of its reduction minus the
    random expectation is positive.
    """
    diff = samples["lpc"] - samples["emp"]
    pairs = {
        "lpc_minus_emp": diff,
        "lpc_minus_random": samples["lpc"] - samples["random"],
        "emp_minus_random": samples["emp"] - samples["random"],
        "regret_lpc": samples["regret_lpc"],
        "regret_emp": samples["regret_emp"],
    }
    out = {name: interval_summary(values) for name, values in pairs.items()}
    gap = out["lpc_minus_emp"]
    out["reading"] = (
        "LPC policy better" if gap["lower_95"] > 0.0
        else "empirical better" if gap["upper_95"] < 0.0
        else "not resolved"
    )
    for name in ("lpc", "emp"):
        out[f"{name}_useful"] = bool(out[f"{name}_minus_random"]["lower_95"] > 0.0)
    out["point_reduction_lpc"] = point["lpc"]["reduction"]
    out["point_reduction_emp"] = point["emp"]["reduction"]
    return out


def _stack(origins: Sequence[SeedOrigins], name: str) -> np.ndarray:
    """Return the input ``name`` of each seed, stacked on a seed axis."""
    return np.stack([o.features[name] for o in origins])


def _gains(origins: Sequence[SeedOrigins]) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Return the base, CP and PLP losses, each stacked on a seed axis."""
    base = np.stack([o.base for o in origins])
    return (
        base,
        np.stack([o.loss_cp for o in origins]),
        np.stack([o.loss_plp for o in origins]),
    )


def _flat_fit(
    origins: Sequence[SeedOrigins], name: str, setting: Setting, held: int | None,
    seed: int,
) -> tuple:
    """Fit the two gain regressors on input ``name`` of all seeds but ``held``.

    If ``held`` is None, the fit uses all seeds.
    """
    keep = [i for i in range(len(origins)) if i != held]
    x = np.concatenate([origins[i].features[name] for i in keep])
    gains = [
        np.concatenate([getattr(origins[i], f"loss_{a}") for i in keep])
        for a in ("cp", "plp")
    ]
    base = np.concatenate([origins[i].base for i in keep])
    return tuple(
        make_estimator("regression", setting, seed, origins[0].draws).fit(x, base - g)
        for g in gains
    )


def predict_gains(models: tuple, x: np.ndarray) -> np.ndarray:
    """Return the predicted gains of the CP and PLP models, ``(N, 2)``."""
    return np.stack([m.predict(x) for m in models], axis=1)


def train_system(
    origins: Sequence[SeedOrigins],
    seeds: Sequence[str],
    seed: int,
    grid: Sequence[Setting] = GRID,
    with_oof: bool = True,
) -> dict:
    """Tune and refit the gain models of the LPC and empirical policies.

    The empirical policy also selects its history length by the same
    cross-validation (CV) score. This choice is in its favor.

    Returns
    -------
    dict
        "selection", the names and CV scores. "models", refit on all seeds.
        "oof", the leave-one-seed-out predictions of each seed for both
        policies, ``(S, N, 2)``. If ``with_oof`` is False, "oof" is empty,
        and the seeds can have different numbers of origins.
    """
    ids = np.concatenate([np.full(len(o.base), s) for s, o in zip(seeds, origins)])
    dl_cp = np.concatenate([o.base - o.loss_cp for o in origins])
    dl_plp = np.concatenate([o.base - o.loss_plp for o in origins])
    fits = {}
    for name in ("lpc", *(f"history_{k}" for k in LENGTHS)):
        fits[name] = fit_reduction_models(
            np.concatenate([o.features[name] for o in origins]),
            dl_cp, dl_plp, ids, PRIMARY, seed, origins[0].draws, grid,
        )
    emp = max(
        (n for n in fits if n != "lpc"),
        key=lambda n: max(fits[n]["scores"].values()),
    )
    by_name = {s.name: s for s in grid}
    chosen = {"lpc": "lpc", "emp": emp}
    oof = {} if not with_oof else {
        family: np.stack([
            predict_gains(
                _flat_fit(origins, name, by_name[fits[name]["setting"]], held, seed),
                origins[held].features[name],
            )
            for held in range(len(origins))
        ])
        for family, name in chosen.items()
    }
    return {
        "selection": {
            "lpc": fits["lpc"]["setting"],
            "emp": emp,
            "emp_setting": fits[emp]["setting"],
            "scores": {n: f["scores"] for n, f in fits.items()},
        },
        "models": {
            "lpc": fits["lpc"]["models"],
            "emp": fits[emp]["models"],
            "emp_name": emp,
        },
        "oof": oof,
    }


def _system_costs(
    root: Path, system: str,
    override: tuple[float, float] | Mapping[str, tuple[float, float]] | None,
) -> tuple[float, float]:
    """Return the action costs of a system (s per origin).

    ``override`` is one pair or a map from system to pair. If it is None,
    the costs come from the cell metadata of the first training seed.
    """
    if isinstance(override, Mapping):
        return override[system]
    if override is not None:
        return override
    cell = CellSpec(system, NOISE, SIZE).label
    return load_origins(store.cell_directory(root, TRAIN_SEEDS[0], system, cell)).costs


def _record(
    out_dir: Path, system: str, seeds: Sequence[str], result: dict
) -> None:
    """Write the action record of each seed at the primary budget."""
    for position, seed in enumerate(seeds):
        ActionRecord(
            system, seed, np.arange(result["actions"]["lpc"].shape[1]),
            PRIMARY, {k: v[position] for k, v in result["actions"].items()},
        ).save(out_dir)


def binding_counts(systems: Mapping[str, Mapping[str, object]]) -> dict[str, int]:
    """Count the cost-weighted budgets that bind.

    The count is over the systems, budgets and seeds. A budget binds if it
    is less than the total cost of all useful hull increments. A count of 0
    in "binding" means that the cost-weighted rows never separated the
    budgets. The count is reported, and nothing changes because of it.
    """
    rows = [
        row
        for entry in systems.values()
        if "cost_weighted" in entry
        for row in entry["cost_weighted"].values()  # type: ignore[union-attr]
    ]
    return {
        "budget_seeds": sum(int(r["seeds"]) for r in rows),
        "binding": sum(int(r["binding_seeds"]) for r in rows),
    }


def run(
    spec: RQ5Spec,
    seed_id: str,
    stage: str,
    out_dir: Path,
    n_resamples: int = 2000,
    learner: Learner | None = None,
    costs: tuple[float, float] | Mapping[str, tuple[float, float]] | None = None,
) -> Mapping[str, object]:
    """Run one stage of this test (the ``RQ5Run`` protocol).

    Stage "train" fits the gain models of both policies on ``TRAIN_SEEDS``,
    and scores their out-of-fold actions there. Stage "heldout" applies the
    saved models to ``HELD_OUT_SEEDS``. A decision uses only the
    deployable inputs of a seed. Both policies get the same actions, budget
    and rows. The actions go to ``actions_<system>_<seed>.npz``. The costs
    are ``costs`` (one pair, or a map such as ``COSTS``), else the DEV-1
    cell metadata. If ``out_dir/overrides.json`` exists, ``variation``
    runs one held-out seed at the condition that the file names.

    Raises
    ------
    ValueError
        If the stage is not known.
    lpcstudy.rq5.guard.RQ5Refusal
        If the seed ID is refused.
    FileExistsError
        If the output file of the stage exists.
    """
    # Import here: variation imports this module (circular import).
    from lpcstudy.rq5 import variation

    rng_seed = spec.check(seed_id, stage)
    condition = variation.read_condition(out_dir)
    if condition is not None:
        return variation.t5e_variation(
            spec, seed_id, stage, out_dir, condition, n_resamples=n_resamples
        )
    # The cells are beside the "t5e" output directory, or in it.
    root = out_dir.parent if out_dir.name == "t5e" else out_dir
    learner = learner or Learner(seed=rng_seed)
    seeds = TRAIN_SEEDS if stage == "train" else HELD_OUT_SEEDS
    for seed in seeds:
        resolve_seed(seed)
    target = out_dir / ("t5e_train.json" if stage == "train" else "t5e_analysis.json")
    if target.exists():
        raise FileExistsError(f"{target} already written")
    saved = {} if stage == "train" else joblib.load(out_dir / MODELS_FILE)
    models: dict[str, object] = {}
    systems: dict[str, object] = {}
    deltas: dict[str, dict[str, np.ndarray]] = {}
    for system in spec.systems:
        cell = CellSpec(system, NOISE, SIZE).label
        origins = [
            load_origins(store.cell_directory(root, seed, system, cell))
            for seed in seeds
        ]
        if stage == "train":
            fit = train_system(origins, seeds, rng_seed, learner.grid)
            models[system] = fit["models"]
            preds = (fit["oof"]["lpc"], fit["oof"]["emp"])
            extra = {"selection": fit["selection"]}
        elif system in saved:
            pair = saved[system]
            preds = tuple(
                np.stack([
                    predict_gains(pair[family], o.features[
                        "lpc" if family == "lpc" else pair["emp_name"]
                    ])
                    for o in origins
                ])
                for family in ("lpc", "emp")
            )
            extra = {}
        else:
            systems[system] = {"estimable": False, "reason": "no trained model"}
            continue
        base, loss_cp, loss_plp = _gains(origins)
        result = evaluate_system(
            base, loss_cp, loss_plp, preds[0], preds[1],
            _system_costs(root, system, costs), origins[0].draws, seeds, system,
            rng_seed, n_resamples,
        )
        samples = result.pop("samples")
        deltas[system] = samples
        _record(out_dir, system, seeds, result)
        result.pop("actions")
        result["summary"] = summarize(samples, result["budgets"][str(PRIMARY)])
        systems[system] = {**result, **extra}
    average = None
    if deltas:
        mean = {
            k: np.mean([d[k] for d in deltas.values()], axis=0)
            for k in next(iter(deltas.values()))
        }
        average = summarize(mean, {
            "lpc": {"reduction": float(np.mean([systems[s]["summary"]["point_reduction_lpc"] for s in deltas]))},
            "emp": {"reduction": float(np.mean([systems[s]["summary"]["point_reduction_emp"] for s in deltas]))},
        })
    out_dir.mkdir(parents=True, exist_ok=True)
    if stage == "train":
        joblib.dump(models, out_dir / MODELS_FILE)
    summary = {"stage": stage, "seeds": list(seeds), "systems": systems,
               "average": average, "plp_action": PLP_INTERVENTION,
               "cost_weighted_binding": binding_counts(systems),
               "label": label_text(seeds)}
    target.write_text(json.dumps(summary, indent=2, sort_keys=True, default=float))
    return summary
