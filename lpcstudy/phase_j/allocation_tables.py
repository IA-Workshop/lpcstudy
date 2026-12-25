"""Make the tables of the weight decision (experiments A and D)."""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass

import numpy as np

from lpcstudy.acceptance import SECONDARY_LEVEL
from lpcstudy.phase_j.allocation_scores import (
    AllocScore,
    Allocation,
    allocation_targets,
    kappa_baseline,
    kish_size,
    score_allocation,
    separation_weight,
)
from lpcstudy.phase_j.context import Context, ProfileFits, setting_record
from lpcstudy.phase_j.dependence import dependence_bias
from lpcstudy.phase_j.estimates import (
    FULL,
    add_holm,
    difference_row,
    estimate_row,
    guard_sizes,
    ratio_row,
    shapley_rows,
)
from lpcstudy.phase_j.jobs import profile_inputs
from lpcstudy.phase_j.system_data import SystemData
from lpcstudy.phase_j.targets import HorizonTargets, MOMENTS
from lpcstudy.sensitivity.ablation.conditions import (
    CONDITIONS,
    SUBSETS,
    subset_key,
)

FULL_KEY: str = subset_key(FULL)
"""Key of the full profile, ``"ROIN"``."""
ALLOCATION_RUNGS: dict[str, tuple[str, ...]] = {
    "oracle": (
        "none",
        "separation",
        "RO",
        "R",
        "O",
        "I",
        "N",
        "ROIN",
        "X",
        "X+F",
    ),
    "deployable": (
        "none",
        "A2 (stored)",
        "separation",
        "A4 (stored)",
        "RO",
        "R",
        "O",
        "I",
        "N",
        "ROIN",
        "X",
        "A3 (stored)",
        "X+F",
    ),
}
"""Rungs of the D ladder of allocation, simplest first.

See the phase J plan, section 4.D.
"""


@dataclass(frozen=True)
class RuleScores:
    """Hold the scores of each allocation rule on the test states.

    Attributes
    ----------
    decision : dict[str, AllocScore]
        Scores of the ``L_A`` fits, the constant, the separation formula and
        the stored rules.
    unit : dict[str, AllocScore]
        Scores of the ``L_w`` fits and their constant.
    test : Allocation
        Targets of the test states.
    """

    decision: dict[str, AllocScore]
    unit: dict[str, AllocScore]
    test: Allocation

    def guard(self, reference: str) -> tuple[float, float]:
        """Return the guard sizes with ``reference`` as the reference rule."""
        excess = self.decision[reference].subst - self.test.v_star
        return guard_sizes(self.test.kappa, excess)


def allocation_block(
    ctx: Context, targets: HorizonTargets, fits: ProfileFits
) -> tuple[dict, dict[str, AllocScore]]:
    """Return the A and D results for allocation at one horizon and profile.

    The second item holds the ``L_A`` scores of each rule, for
    :func:`gap_block`.
    """
    constants = {
        "kappa": kappa_baseline(targets.train.kappa, targets.train.u),
        "unit": float(targets.train.u.mean()),
    }
    scores = _score_rules(ctx.data, targets, fits, constants)
    decision, unit = scores.decision, scores.unit
    record = {
        "horizon": ctx.data.horizon_label(
            int(ctx.data.horizons[targets.column])
        ),
        "profile": fits.kind,
        "scoring": (
            "moment form" if fits.kind == "oracle" else "realized per draw"
        ),
        **_target_summary(ctx.data, targets, decision["none"], constants),
        "subsets": _subset_rows(scores, _fit_records(fits), ctx.index),
        "drop_one": _allocation_drops(scores, ctx.index),
        "shapley_L_A": shapley_rows(
            {s: decision[subset_key(s)].mse for s in SUBSETS}, ctx.index
        ),
        "shapley_L_w": shapley_rows(
            {s: unit[subset_key(s)].excess_w for s in SUBSETS}, ctx.index
        ),
        "ladder": _allocation_ladder(scores, fits.kind, ctx.index),
        "dependence_bias": (
            _dependence_rows(ctx, targets.column, decision)
            if fits.kind == "deployable"
            else {}
        ),
    }
    return record, decision


def _score_rules(
    data: SystemData,
    targets: HorizonTargets,
    fits: ProfileFits,
    constants: dict[str, float],
) -> RuleScores:
    """Score every allocation rule on the test states."""
    score = _test_scorer(data, targets, fits.kind)
    shape = (len(targets.test.u), 1 if fits.kind == "oracle" else data.n_draws)
    decision = {"none": score(np.full(shape, constants["kappa"]))}
    unit = {"none": score(np.full(shape, constants["unit"]))}
    for key, result in fits.results.items():
        family, name = key.split("/", 1)
        (decision if family == "A" else unit)[name] = score(result.pred)
    decision["separation"] = score(
        separation_weight(profile_inputs(data, fits.kind, "test"))
    )
    if fits.kind == "deployable":
        for rule, weight in _stored_weights(data, targets.column).items():
            decision[rule] = score(weight)
    return RuleScores(decision, unit, targets.test)


def _test_scorer(
    data: SystemData, targets: HorizonTargets, kind: str
) -> Callable[[np.ndarray], AllocScore]:
    """Return the function that scores weights on the test states.

    The oracle profile has the moment form, and the deployable profile the
    realized score.
    """
    moments = _test_moments(data, targets.column)
    errors = (
        _test_errors(data, targets.column) if kind == "deployable" else None
    )

    def score(pred: np.ndarray) -> AllocScore:
        """Score the weights ``pred`` on the test states."""
        return score_allocation(pred, targets.test, moments, errors)

    return score


def _test_moments(
    data: SystemData, column: int, suffix: str = ""
) -> tuple[np.ndarray, ...]:
    """Return ``(E_C, E_P, C)`` of the test states at one horizon column.

    The suffixes ``_A`` and ``_B`` select one half of the oracle draws.
    """
    step = data.horizons[column] - 1
    return tuple(data.test[f"{k}{suffix}"][:, step] for k in MOMENTS)


def _test_errors(
    data: SystemData, column: int
) -> tuple[np.ndarray, np.ndarray]:
    """Return the per-draw CP and PLP test errors at one horizon column."""
    t = data.test
    return t["cp_err"][:, :, column], t["plp_err"][:, :, column]


def _stored_weights(data: SystemData, column: int) -> dict[str, np.ndarray]:
    """Return the dumped weights of A2 to A5. A5 exists only at ``H_ref``."""
    weights = {
        f"{rule} (stored)": data.test[f"{rule.lower()}_weight"][:, :, column]
        for rule in ("A2", "A3", "A4")
    }
    if column == data.ref_index:
        weights["A5 (stored)"] = data.test["a5_weight_href"]
    return weights


def _target_summary(
    data: SystemData,
    targets: HorizonTargets,
    constant: AllocScore,
    constants: dict[str, float],
) -> dict:
    """Describe the test targets, and the score of the constant rule."""
    test = targets.test
    monte_carlo = _oracle_noise(data, targets).mean()
    return {
        "n_states": len(test.u),
        "n_eff_kappa": kish_size(test.kappa),
        "n_eff_constant_excess": kish_size(constant.subst - test.v_star),
        "constant_weight": constants,
        "share_u_below_0": float(np.mean(test.u <= 0.0)),
        "share_u_above_1": float(np.mean(test.u >= 1.0)),
        "n_curvature_floor": test.n_floor + targets.train.n_floor,
        "oracle_mc_bias_over_constant_excess": float(
            monte_carlo / constant.excess.mean()
        ),
    }


def _oracle_noise(data: SystemData, targets: HorizonTargets) -> np.ndarray:
    """Estimate the excess of each state from the finite number of oracle draws.

    The estimate is ``kappa (u_A - u_B)^2 / 4``, with ``u_A`` and ``u_B`` the
    clipped minimizers from the two halves of the draws.
    """
    u_a, u_b = (
        allocation_targets(*_test_moments(data, targets.column, half)).w_star
        for half in ("_A", "_B")
    )
    return targets.test.kappa * (u_a - u_b) ** 2 / 4.0


def _fit_records(fits: ProfileFits) -> dict[str, dict]:
    """Return the chosen settings per input set, by loss family."""
    records: dict[str, dict] = {}
    for key, result in fits.results.items():
        family, name = key.split("/", 1)
        records.setdefault(name, {})[family] = setting_record(result)
    return records


def _subset_rows(
    scores: RuleScores, records: dict[str, dict], index: np.ndarray
) -> dict[str, dict]:
    """Return the losses of every condition subset, beside the separation."""
    baseline = scores.decision["none"].excess
    rows = {}
    for key in map(subset_key, SUBSETS):
        score, unit = scores.decision[key], scores.unit[key]
        rows[key] = {
            "mse": float(score.mse.mean()),
            "L_A": float(score.excess.mean()),
            "L_w": float(unit.excess_w.mean()),
            "n_pred_clipped": score.n_clipped,
            "n_pred_clipped_w": unit.n_clipped,
            "fit": records.get(key, {"A": "closed form", "W": "closed form"}),
            "G": ratio_row(
                baseline - score.excess,
                baseline,
                index,
                SECONDARY_LEVEL,
                read=False,
            ),
            "mse_vs_separation": _mse_ratio(
                scores, (key, "separation"), index, SECONDARY_LEVEL
            ),
        }
    return rows


def _mse_ratio(
    scores: RuleScores, pair: tuple[str, str], index: np.ndarray, level: float
) -> dict:
    """Return the MSE ratio of a pair of rules, with the guard of the second."""
    first, second = (scores.decision[name].mse for name in pair)
    return ratio_row(first, second, index, level, n_eff=scores.guard(pair[1]))


def _allocation_drops(scores: RuleScores, index: np.ndarray) -> dict[str, dict]:
    """Return the loss of dropping each condition from the full model."""
    level = 1.0 - 0.05 / len(CONDITIONS)
    drop = {}
    for j, name in enumerate(CONDITIONS):
        key = subset_key(tuple(c for c in FULL if c != j))
        drop[name] = {
            **_against_full(scores, key, index, level),
            "L_w_ratio": ratio_row(
                scores.unit[key].excess_w,
                scores.unit[FULL_KEY].excess_w,
                index,
                level,
                read=False,
            ),
        }
    add_holm(drop)
    return drop


def _against_full(
    scores: RuleScores, name: str, index: np.ndarray, level: float
) -> dict:
    """Compare one rule with the full profile: MSE and excess loss."""
    rule, full = scores.decision[name], scores.decision[FULL_KEY]
    return {
        **difference_row(rule.mse, full.mse, index, level),
        "mse_ratio": _mse_ratio(scores, (name, FULL_KEY), index, level),
        "excess_ratio": ratio_row(
            rule.excess, full.excess, index, level, read=False
        ),
    }


def _allocation_ladder(
    scores: RuleScores, kind: str, index: np.ndarray
) -> dict:
    """Return the D ladder of allocation: each rung against the full profile.

    Each rung is also compared with the rung below it.
    """
    decision = scores.decision
    rungs = _ladder_rungs(decision, kind)
    family = [k for k in rungs if k != FULL_KEY]
    level = 1.0 - 0.05 / len(family)
    vs_full = {k: _against_full(scores, k, index, level) for k in family}
    add_holm(vs_full)
    return {
        "rungs": rungs,
        "level": level,
        "vs_full": vs_full,
        "vs_below": {
            f"{below} -> {name}": _mse_ratio(
                scores, (below, name), index, SECONDARY_LEVEL
            )
            for below, name in zip(rungs[:-1], rungs[1:])
        },
        "mse": {k: float(decision[k].mse.mean()) for k in rungs},
        "L_A": {k: float(decision[k].excess.mean()) for k in rungs},
    }


def _ladder_rungs(scores: dict[str, AllocScore], kind: str) -> list[str]:
    """Return the rungs that have a score.

    Stored A5 is inserted before the full profile if it exists.
    """
    rungs = [k for k in ALLOCATION_RUNGS[kind] if k in scores]
    if kind == "deployable" and "A5 (stored)" in scores:
        rungs.insert(rungs.index(FULL_KEY), "A5 (stored)")
    return rungs


def _dependence_rows(
    ctx: Context, column: int, scores: dict[str, AllocScore]
) -> dict[str, dict]:
    """Return the dependence bias of every deployable model."""
    data = ctx.data
    halves = tuple(_test_moments(data, column, f"_{tag}") for tag in ("A", "B"))
    return {
        name: dependence_bias(
            sc.weight,
            _test_errors(data, column),
            _test_moments(data, column),
            halves,
            data.half_sizes,
            ctx.index,
        )
        for name, sc in scores.items()
    }


def gap_block(
    oracle: dict[str, AllocScore],
    deployable: dict[str, AllocScore],
    index: np.ndarray,
) -> dict:
    """Return the theory and estimation gaps of allocation at one horizon (D).

    The theory gap ``L_A(oracle F)`` is an upper bound on what exact
    conditions leave. It is the floor of Theorem P3
    (proposal_and_methods_v3.md) plus the error of the learner (math spec,
    section M-2, rule 3). The estimation gap is ``L_A(deployable F) -
    L_A(oracle F)``. For each condition, a hybrid estimates only that one
    coordinate.
    """
    exact = oracle[FULL_KEY].excess
    return {
        "theory_gap_upper_bound": estimate_row(exact, index),
        "estimation_gap": estimate_row(
            deployable[FULL_KEY].excess - exact, index
        ),
        "by_condition": {
            name: estimate_row(deployable[f"swap-{name}"].excess - exact, index)
            for name in CONDITIONS
            if f"swap-{name}" in deployable
        },
    }
