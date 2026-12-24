"""Make the tables of the weight decision (experiments A and D)."""

from __future__ import annotations

from collections.abc import Callable

import numpy as np

from lpcstudy.phase_j.allocation_scores import (
    AllocScore,
    Allocation,
    allocation_targets,
    kappa_baseline,
    kish_size,
    score_allocation,
    separation_weight,
)
from lpcstudy.phase_j.context import Context, setting_record
from lpcstudy.phase_j.dependence import dependence_bias
from lpcstudy.phase_j.estimates import (
    FULL,
    SHAPLEY_LEVEL,
    add_holm,
    difference_row,
    estimate_row,
    guard_sizes,
    ratio_row,
    shapley_rows,
)
from lpcstudy.phase_j.jobs import profile_inputs
from lpcstudy.phase_j.learner import FitResult
from lpcstudy.phase_j.system_data import SystemData
from lpcstudy.sensitivity.ablation.conditions import (
    CONDITIONS,
    SUBSETS,
    subset_key,
)


def allocation_block(
    ctx: Context,
    column: int,
    kind: str,
    results: dict[str, FitResult],
    train: Allocation,
    test: Allocation,
) -> dict:
    """Return the A and D results for allocation at one horizon and profile.

    ``column`` is the index of the horizon in ``data.horizons``. ``results``
    maps the job keys of :func:`allocation_jobs` to their fits. ``train`` and
    ``test`` are the targets of the two splits. The result keeps the scores of
    each rule under ``_scores`` for :func:`gap_block`.
    """
    data, index = ctx.data, ctx.index
    constants = {
        "kappa": kappa_baseline(train.kappa, train.u),
        "unit": float(train.u.mean()),
    }
    scores, unit_scores = _allocation_scores(
        data, column, kind, results, test, constants
    )

    def n_eff_of(reference: str) -> tuple[float, float]:
        """Return the guard sizes with ``reference`` as the reference rule."""
        return guard_sizes(test.kappa, scores[reference].subst - test.v_star)

    u_a, u_b = (
        np.clip(_u_half(data.test, data, column, tag), 0, 1)
        for tag in ("A", "B")
    )
    oracle_mc = test.kappa * (u_a - u_b) ** 2 / 4.0
    constant = scores["none"]
    return {
        "horizon": data.horizon_label(int(data.horizons[column])),
        "profile": kind,
        "scoring": "moment form" if kind == "oracle" else "realized per draw",
        "n_states": len(test.u),
        "n_eff_kappa": kish_size(test.kappa),
        "n_eff_constant_excess": kish_size(constant.subst - test.v_star),
        "constant_weight": constants,
        "share_u_below_0": float(np.mean(test.u <= 0.0)),
        "share_u_above_1": float(np.mean(test.u >= 1.0)),
        "n_curvature_floor": test.n_floor + train.n_floor,
        "oracle_mc_bias_over_constant_excess": float(
            oracle_mc.mean() / constant.excess.mean()
        ),
        "subsets": _subset_rows(
            scores, unit_scores, _fit_records(results), index, n_eff_of
        ),
        "drop_one": _allocation_drops(scores, unit_scores, index, n_eff_of),
        "shapley_L_A": shapley_rows(
            {s: scores[subset_key(s)].mse for s in SUBSETS}, index
        ),
        "shapley_L_w": shapley_rows(
            {s: unit_scores[subset_key(s)].excess_w for s in SUBSETS}, index
        ),
        "ladder": _allocation_ladder(ctx, kind, scores, n_eff_of, column),
        "dependence_bias": (
            _dependence_rows(ctx, column, scores)
            if kind == "deployable"
            else {}
        ),
        "_scores": scores,
    }


def _test_moments(
    data: SystemData, column: int, suffix: str = ""
) -> tuple[np.ndarray, ...]:
    """Return ``(E_C, E_P, C)`` of the test states at one horizon column."""
    step = data.horizons[column] - 1
    return tuple(
        data.test[f"{k}{suffix}"][:, step] for k in ("E_C", "E_P", "C")
    )


def _test_errors(
    data: SystemData, column: int
) -> tuple[np.ndarray, np.ndarray]:
    """Return the per-draw CP and PLP test errors at one horizon column."""
    t = data.test
    return t["cp_err"][:, :, column], t["plp_err"][:, :, column]


def _allocation_scores(
    data: SystemData,
    column: int,
    kind: str,
    results: dict[str, FitResult],
    test: Allocation,
    constants: dict[str, float],
) -> tuple[dict[str, AllocScore], dict[str, AllocScore]]:
    """Score every allocation model on the test states.

    The first item holds the ``L_A`` fits, the constant, the separation
    formula and the stored rules. The second item holds the ``L_w`` fits.
    """
    realized = kind == "deployable"
    moments = _test_moments(data, column)
    errors = _test_errors(data, column) if realized else None
    shape = (len(test.u), 1 if kind == "oracle" else data.n_draws)

    def score(pred: np.ndarray) -> AllocScore:
        """Score the weights ``pred`` on the test states."""
        return score_allocation(pred, test, moments, errors)

    scores = {"none": score(np.full(shape, constants["kappa"]))}
    unit_scores = {"none": score(np.full(shape, constants["unit"]))}
    for key, result in results.items():
        family, name = key.split("/", 1)
        target = scores if family == "A" else unit_scores
        target[name] = score(result.pred)
    scores["separation"] = score(
        separation_weight(profile_inputs(data, kind, "test"))
    )
    if realized:
        for rule in ("A2", "A3", "A4"):
            scores[f"{rule} (stored)"] = score(
                data.test[f"{rule.lower()}_weight"][:, :, column]
            )
        if column == data.ref_index:
            scores["A5 (stored)"] = score(data.test["a5_weight_href"])
    return scores, unit_scores


def _fit_records(results: dict[str, FitResult]) -> dict[str, dict]:
    """Return the chosen settings per input set, by loss family."""
    records: dict[str, dict] = {}
    for key, result in results.items():
        family, name = key.split("/", 1)
        records.setdefault(name, {})[family] = setting_record(result)
    return records


def _subset_rows(
    scores: dict[str, AllocScore],
    unit_scores: dict[str, AllocScore],
    records: dict[str, dict],
    index: np.ndarray,
    n_eff_of: Callable[[str], tuple[float, float]],
) -> dict[str, dict]:
    """Return the losses of every condition subset, beside the separation."""
    baseline, separation = scores["none"], scores["separation"]
    rows = {}
    for s in SUBSETS:
        key = subset_key(s)
        sc, usc = scores[key], unit_scores[key]
        rows[key] = {
            "mse": float(sc.mse.mean()),
            "L_A": float(sc.excess.mean()),
            "L_w": float(usc.excess_w.mean()),
            "n_pred_clipped": sc.n_clipped,
            "n_pred_clipped_w": usc.n_clipped,
            "fit": records.get(key, {"A": "closed form", "W": "closed form"}),
            "G": ratio_row(
                baseline.excess - sc.excess,
                baseline.excess,
                index,
                SHAPLEY_LEVEL,
                read=False,
            ),
            "mse_vs_separation": ratio_row(
                sc.mse,
                separation.mse,
                index,
                SHAPLEY_LEVEL,
                n_eff=n_eff_of("separation"),
            ),
        }
    return rows


def _allocation_drops(
    scores: dict[str, AllocScore],
    unit_scores: dict[str, AllocScore],
    index: np.ndarray,
    n_eff_of: Callable[[str], tuple[float, float]],
) -> dict[str, dict]:
    """Return the loss of dropping each condition from the full model."""
    level = 1.0 - 0.05 / len(CONDITIONS)
    full_key = subset_key(FULL)
    full, unit_full = scores[full_key], unit_scores[full_key]
    drop = {}
    for j, name in enumerate(CONDITIONS):
        key = subset_key(tuple(c for c in FULL if c != j))
        without, unit_without = scores[key], unit_scores[key]
        drop[name] = {
            **difference_row(without.mse, full.mse, index, level),
            "mse_ratio": ratio_row(
                without.mse, full.mse, index, level, n_eff=n_eff_of(full_key)
            ),
            "excess_ratio": ratio_row(
                without.excess, full.excess, index, level, read=False
            ),
            "L_w_ratio": ratio_row(
                unit_without.excess_w,
                unit_full.excess_w,
                index,
                level,
                read=False,
            ),
        }
    add_holm(drop)
    return drop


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


def _u_half(t: dict, data: SystemData, column: int, tag: str) -> np.ndarray:
    """Return ``u`` at one horizon from the moments of one half of the draws."""
    h = data.horizons[column] - 1
    return allocation_targets(
        t[f"E_C_{tag}"][:, h], t[f"E_P_{tag}"][:, h], t[f"C_{tag}"][:, h]
    ).u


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


def _allocation_ladder(
    ctx: Context, kind: str, scores: dict, n_eff_of, column: int
) -> dict:
    """Return the D ladder of allocation: each rung against the full profile.

    Stored A5 is inserted before the full profile if it exists. Each rung is
    also compared with the rung below it.
    """
    index = ctx.index
    rungs = [k for k in ALLOCATION_RUNGS[kind] if k in scores]
    if kind == "deployable" and "A5 (stored)" in scores:
        rungs.insert(rungs.index("ROIN"), "A5 (stored)")
    full = "ROIN"
    family = [k for k in rungs if k != full]
    level = 1.0 - 0.05 / len(family)
    vs_full = {}
    for name in family:
        row = difference_row(scores[name].mse, scores[full].mse, index, level)
        row["mse_ratio"] = ratio_row(
            scores[name].mse,
            scores[full].mse,
            index,
            level,
            n_eff=n_eff_of(full),
        )
        row["excess_ratio"] = ratio_row(
            scores[name].excess, scores[full].excess, index, level, read=False
        )
        vs_full[name] = row
    add_holm(vs_full)
    vs_below = {}
    for below, name in zip(rungs[:-1], rungs[1:]):
        vs_below[f"{below} -> {name}"] = ratio_row(
            scores[below].mse,
            scores[name].mse,
            index,
            SHAPLEY_LEVEL,
            n_eff=n_eff_of(name),
        )
    return {
        "rungs": rungs,
        "level": level,
        "vs_full": vs_full,
        "vs_below": vs_below,
        "mse": {k: float(scores[k].mse.mean()) for k in rungs},
        "L_A": {k: float(scores[k].excess.mean()) for k in rungs},
    }


def gap_block(ctx: Context, oracle: dict, deployable: dict) -> dict:
    """Return the theory and estimation gaps of allocation at one horizon (D).

    The theory gap ``L_A(oracle F)`` is an upper bound on what exact
    conditions leave. It is the floor of Theorem P3
    (proposal_and_methods_v3.md) plus the error of the learner (math spec,
    section M-2, rule 3). The estimation gap is ``L_A(deployable F) -
    L_A(oracle F)``. For each condition, a hybrid estimates only that one
    coordinate.
    """
    index = ctx.index
    o, d = oracle["_scores"], deployable["_scores"]
    full = "ROIN"
    out = {
        "theory_gap_upper_bound": estimate_row(o[full].excess, index),
        "estimation_gap": estimate_row(d[full].excess - o[full].excess, index),
        "by_condition": {},
    }
    for name in CONDITIONS:
        key = f"swap-{name}"
        if key in d:
            out["by_condition"][name] = estimate_row(
                d[key].excess - o[full].excess, index
            )
    return out
