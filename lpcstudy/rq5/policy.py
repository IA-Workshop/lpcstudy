"""T5e: corrective decision utility of the LPC and empirical policies.

An action is 0 (none), 1 (enhance CP) or 2 (enhance PLP, the G2 intervention,
not validated; AM-42). Gains are
``dL_a = L0 - L_a`` in sigma_x^2 units at the 30-step window. The budget
holds in expectation over a bootstrap, so every reference is recomputed on the
rows it is given (AM-31). The cost-weighted oracle is the LP relaxation of the
multiple-choice knapsack, solved by the convex-hull greedy.
"""

from __future__ import annotations

import json
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path

import joblib
import numpy as np

from lpcstudy.contribution import GRID, LABEL, Learner, Setting, make_estimator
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
"""Action codes."""

SPEC = RQ5Spec("t5e", ("train", "heldout"), ("lorenz63", "rossler", "chua"))
PRIMARY = 0.25
FRACTIONS = (0.10, 0.25, 0.50)
MODELS_FILE = "t5e_models.joblib"
STREAM = ("t5e", "boot")
"""RQ5 stream labels of the T5e resamples (distinct from T5d's, AM-43)."""
COSTS: dict[str, tuple[float, float]] = {
    "lorenz63": (1.6423314809799195e-06, 0.0011028081625699996),
    "rossler": (1.758873462677002e-06, 0.001822386845946312),
    "chua": (1.7746537923812866e-06, 0.005131279483437538),
}
"""Seconds per origin of the CP and PLP (G2) actions, frozen (AM-43).

Measured in the DEV-1 cell meta (driver device GPU), recorded in AM-43. T5e
and its T5f rows read these, not the held-out seed's own meta."""
POLICIES = ("lpc", "emp", "oracle")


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
    grid : sequence of Setting
        Settings tried.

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
    """The T5e origins of one seed and system, flattened over (state, draw).

    Attributes
    ----------
    features : dict[str, np.ndarray]
        Candidate name to ``(N, p)``: ``lpc`` is the deployable profile and
        ``history_<length>`` the raw history. Neither holds the residual
        block, the conditions or any outcome.
    base, loss_cp, loss_plp : np.ndarray
        Window-30 loss without enhancement and after each, ``(N,)``, under the
        original A5 weight.
    draws : int
        Draws per test state ``E`` (origin ``i`` is state ``i // E``).
    costs : tuple[float, float]
        Seconds per origin of the CP and PLP action, from the cell's meta.
    """

    features: dict[str, np.ndarray]
    base: np.ndarray
    loss_cp: np.ndarray
    loss_plp: np.ndarray
    draws: int
    costs: tuple[float, float]


def load_origins(directory: Path, variant: str = VARIANT) -> SeedOrigins:
    """Read one cell of the store into per-origin features and losses.

    Raises
    ------
    KeyError
        If the cell lacks a driver array, or the ``costs`` meta entry.
    """
    data = store.read_deployable(directory)
    meta = store.read_meta(directory)
    costs = meta["costs"]  # type: ignore[index]
    weight = data["weight_a5"][..., :STEPS]
    cp0, plp0 = data["cp_err"][..., :STEPS], data["plp_err"][..., :STEPS]
    n_states, draws = weight.shape[:2]
    taps = tuple(int(v) for v in meta["taps"])  # type: ignore[attr-defined]

    def flat(array: np.ndarray) -> np.ndarray:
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
    """Return each origin's gain under its action."""
    return np.where(actions == CP, dl_cp, np.where(actions == PLP, dl_plp, 0.0))


def seed_actions(
    pred_lpc: np.ndarray,
    pred_emp: np.ndarray,
    dl_cp: np.ndarray,
    dl_plp: np.ndarray,
    fraction: float,
) -> dict[str, np.ndarray]:
    """Return the actions of each policy, budget applied per seed.

    All arrays have a leading seed axis: predictions ``(S, N, 2)`` (CP and
    PLP reduction), gains ``(S, N)``. The decisions of ``lpc`` and ``emp`` use
    the predictions only (AM-31).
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
    """Pooled outcomes of one resample; oracle and random are recomputed."""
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
    """Outcomes of the LPC, empirical, random and oracle policies of a system.

    The first four arguments after ``base`` have a leading seed axis: losses
    ``(S, N)`` and predictions ``(S, N, 2)``. The budget holds per seed.
    Primary budget ``PRIMARY``: point outcomes and, from a stratified
    moving-block bootstrap of test states with the selection fixed, the
    unadjusted intervals of the reduction differences and regrets; random and
    oracle are recomputed inside every resample (AM-31). Other budgets and the
    cost-weighted budget ``B = beta N c_PLP`` (greedy against the LP bound of
    the multiple-choice knapsack) are point values. Gains and the bound are
    per origin (the bound is the seed total divided by ``N``). Each
    cost-weighted row counts the seeds whose budget binds, that is, is below
    the total cost of all useful hull increments (``binding_seeds`` of
    ``seeds``).

    ``skip_states`` is the number of earlier test states that were removed
    from the arrays (recalibration states, AM-43). The resampler still draws
    blocks over all ``skip_states + N / E`` states, so that a variation's
    resamples align with the base condition's; the removed states have no
    origins and carry zero weight.

    Returns
    -------
    dict
        ``budgets`` (per fraction), ``cost_weighted`` (per fraction), and
        ``bootstrap`` (arrays under the key ``"samples"``, removed from the
        JSON form by the stage) plus ``readings``.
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
    """Intervals and readings from resampled reductions.

    ``point`` is the primary budget's point row. Readings: "LPC policy
    better" if the one-sided 95 % lower bound of ``reduction_lpc -
    reduction_emp`` is positive, "empirical better" if its upper bound is
    negative, else "not resolved"; a policy is "useful" if the lower bound of
    its reduction minus the random expectation is positive.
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
    return np.stack([o.features[name] for o in origins])


def _gains(origins: Sequence[SeedOrigins]) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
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
    """Tune and refit the LPC and empirical reduction models of one system.

    The empirical family also chooses its history length, the more favorable
    choice to it, by the same CV metric. Returns ``selection`` (names and CV
    scores), ``models`` (refit on all seeds) and ``oof`` (leave-one-seed-out
    predictions per seed, both families, ``(S, N, 2)``; empty with
    ``with_oof`` false, which also allows seeds with different numbers of origins).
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
    if isinstance(override, Mapping):
        return override[system]
    if override is not None:
        return override
    cell = CellSpec(system, NOISE, SIZE).label
    return load_origins(store.cell_directory(root, TRAIN_SEEDS[0], system, cell)).costs


def _record(
    out_dir: Path, system: str, seeds: Sequence[str], result: dict
) -> None:
    for position, seed in enumerate(seeds):
        ActionRecord(
            system, seed, np.arange(result["actions"]["lpc"].shape[1]),
            PRIMARY, {k: v[position] for k, v in result["actions"].items()},
        ).save(out_dir)


def binding_counts(systems: Mapping[str, Mapping[str, object]]) -> dict[str, int]:
    """Count the cost-weighted budgets that bind, over systems, budgets and seeds.

    A budget binds when it is below the total cost of all useful hull increments. A count of
    zero in ``binding`` means the cost-weighted secondary never separated the
    budgets (reported, not changed).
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
    """Run a T5e stage (the ``RQ5Run`` protocol).

    Stage ``train`` fits both policies' reduction models per system on
    ``TRAIN_SEEDS`` (leave-one-seed-out tuning of the realized gain at the
    primary budget) and evaluates their out-of-fold decisions there. Stage
    ``heldout`` applies the saved models to ``HELD_OUT_SEEDS``. A decision
    uses a seed's deployable features only; losses enter the evaluation, the
    references and the training targets. Both policies get the same actions,
    the same budget ``beta N`` per seed and the same rows. The per-origin
    actions of the LPC, empirical and oracle policies go to
    ``actions_<system>_<seed>.npz`` (AM-32); the random policy is analytic.
    Costs default to the seconds per origin in DEV-1's cell metadata;
    ``costs`` is one pair or a per-system mapping (the frozen ``COSTS``). Writes ``t5e_train.json``
    or ``t5e_analysis.json``; a second call raises ``FileExistsError``. If
    ``out_dir/overrides.json`` exists, one held-out seed is read at the
    condition it names (``rq5.variation``). The summary counts the
    cost-weighted budgets that bind (``cost_weighted_binding``).

    Raises
    ------
    ValueError
        For an unknown stage.
    lpcstudy.rq5.guard.RQ5Refusal
        For a refused seed id.
    """
    from lpcstudy.rq5 import variation

    rng_seed = spec.check(seed_id, stage)
    condition = variation.read_condition(out_dir)
    if condition is not None:
        return variation.t5e_variation(
            spec, seed_id, stage, out_dir, condition, n_resamples=n_resamples
        )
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
               "label": label_text(seed_id)}
    target.write_text(json.dumps(summary, indent=2, sort_keys=True, default=float))
    return summary
