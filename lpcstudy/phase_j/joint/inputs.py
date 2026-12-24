"""Prepare the first-stage fits that experiment C shares."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from lpcstudy.phase_j import allocation_scores
from lpcstudy.phase_j import horizon_scores
from lpcstudy.phase_j import jobs as phase_j_jobs
from lpcstudy.phase_j import learner as phase_j_learner
from lpcstudy.phase_j import system_data
from lpcstudy.phase_j.joint.cross_fit import (
    Mapper,
    alloc_job,
    out_of_fold,
    quantile_job,
    run_jobs,
    with_cross_fit,
)
from lpcstudy.phase_j.joint.policies import (
    full_grid_weight,
    policy_crossing,
    pooled_weight,
    quantile_triplet,
)

MOMENTS = ("E_C", "E_P", "C")


@dataclass(frozen=True)
class JointInputs:
    """What both fitting stages of one system read.

    Attributes
    ----------
    data : SystemData
        The system's dump.
    targets : dict[int, tuple[Allocation, Allocation]]
        Training and test allocation targets per evaluation-horizon column.
    train_cross, test_cross : Crossing
        Crossing times of the oracle hybrid.
    profiles : dict[str, tuple[np.ndarray, np.ndarray]]
        Training and test model inputs per profile kind.
    a2_full : np.ndarray
        The A2 weight on ``1..H_max``.
    a2_train : Crossing
        Crossing times of the A2 hybrid on the training states.
    cap : float
        ``ln H_max``, the largest log horizon (log steps).
    """

    data: system_data.SystemData
    targets: dict
    train_cross: horizon_scores.Crossing
    test_cross: horizon_scores.Crossing
    profiles: dict[str, tuple[np.ndarray, np.ndarray]]
    a2_full: np.ndarray
    a2_train: horizon_scores.Crossing
    cap: float


@dataclass(frozen=True)
class StageOne:
    """The stage 1 fits, clipped and capped, with their counts.

    ``weights`` is keyed by (model, profile kind, split), ``quantiles`` by
    (profile kind, split). ``g_train`` holds the crossing times of the learned
    deployable hybrid on the training states.
    """

    results: dict
    weights: dict[tuple[str, str, str], np.ndarray]
    quantiles: dict[tuple[str, str], np.ndarray]
    n_clipped: dict[str, int]
    quantile_counts: dict[str, int]
    g_train: horizon_scores.Crossing


def joint_inputs(
    data: system_data.SystemData, arrays: dict[str, np.ndarray]
) -> tuple[JointInputs, dict[str, int]]:
    """Return the shared inputs and the counts of the rebuilt A2 weight."""
    a2_full, a2_counts = _rebuilt_a2(data, arrays)
    a4_dumped = data.test["a4_weight"]
    if not np.all(a4_dumped == a4_dumped[:, :, :1]):
        raise ValueError("the stored A4 weight depends on the horizon")
    inputs = JointInputs(
        data=data,
        targets={
            c: tuple(
                allocation_scores.allocation_targets(
                    *(split[k][:, h] for k in MOMENTS)
                )
                for split in (data.train, data.test)
            )
            for c, h in enumerate(data.horizons - 1)
        },
        train_cross=_oracle_crossing(data, data.train),
        test_cross=_oracle_crossing(data, data.test),
        profiles={
            kind: (
                phase_j_jobs.profile_inputs(data, kind, "train"),
                phase_j_jobs.profile_inputs(data, kind, "test"),
            )
            for kind in ("oracle", "deployable")
        },
        a2_full=a2_full,
        a2_train=split_crossing(data, data.train, a2_full),
        cap=float(np.log(data.h_max)),
    )
    return inputs, a2_counts


def _rebuilt_a2(
    data: system_data.SystemData, arrays: dict[str, np.ndarray]
) -> tuple[np.ndarray, dict[str, int]]:
    """Return A2 on ``1..H_max`` from the construction moments, with counts.

    Raises
    ------
    ValueError
        If the weight differs from the dumped one at an evaluation horizon.
    """
    e_c, e_p, c = (arrays[f"split/construction/{k}"] for k in MOMENTS)
    a2_full = pooled_weight(e_c, e_p, c)
    counts = {
        "pooled_curvature_floor": int(
            np.sum(
                np.sum(e_c + e_p - 2 * c, 0) < allocation_scores.CURVATURE_FLOOR
            )
        ),
        "columns_at_0_or_1": int(np.sum((a2_full == 0.0) | (a2_full == 1.0))),
    }
    dumped = data.test["a2_weight"]
    rebuilt = np.broadcast_to(a2_full[data.horizons - 1], dumped.shape)
    if not np.array_equal(rebuilt, dumped):
        raise ValueError(
            "A2 rebuilt on 1..H_max differs from split/test/a2_weight"
        )
    return a2_full, counts


def _oracle_crossing(
    data: system_data.SystemData, split: dict[str, np.ndarray]
) -> horizon_scores.Crossing:
    """Return the crossing times of the oracle hybrid on one split."""
    return horizon_scores.crossing_time(
        *(split[k] for k in MOMENTS), data.noise, data.theta
    )


def split_crossing(
    data: system_data.SystemData,
    split: dict[str, np.ndarray],
    weight: np.ndarray,
) -> horizon_scores.Crossing:
    """Return the crossing times of the hybrid with ``weight`` on one split."""
    return policy_crossing(
        *(split[k] for k in MOMENTS), weight, data.noise, data.theta
    )


def fit_stage_one(
    inputs: JointInputs, learner: phase_j_learner.Learner, mapper: Mapper
) -> StageOne:
    """Fit ``g``, ``g_w`` and ``h`` per profile, and ``h_A2``.

    ``g`` and ``g_w`` are the ``L_A`` and ``L_w`` allocation fits per horizon,
    and ``h`` is the three horizon quantiles. Each is cross-fitted on the
    training states.
    """
    jobs, folds = _stage_one_jobs(inputs, learner.n_folds)
    results = run_jobs(jobs, learner, mapper)
    weights, n_clipped = _allocation_weights(inputs, results, folds)
    quantiles, counts = _horizon_quantiles(inputs, results, folds)
    data = inputs.data
    g_full = full_grid_weight(
        weights[("g", "deployable", "train")], data.horizons, data.h_max
    )
    return StageOne(
        results=results,
        weights=weights,
        quantiles=quantiles,
        n_clipped=n_clipped,
        quantile_counts=counts,
        g_train=split_crossing(data, data.train, g_full),
    )


def _stage_one_jobs(inputs: JointInputs, n_folds: int) -> tuple[dict, dict]:
    """Return the stage 1 jobs and the cross-fitting folds of each model."""
    data = inputs.data
    jobs: dict = {}
    folds: dict = {}
    for kind, (x_tr, x_te) in inputs.profiles.items():
        for c, (tr, _) in inputs.targets.items():
            for name, unit in (("g", False), ("gw", True)):
                job = alloc_job(data, tr, x_tr, x_te, unit=unit)
                with_cross_fit(jobs, (name, kind, c), job, n_folds, folds)
        for tau in phase_j_jobs.TAUS:
            job = quantile_job(data, inputs.train_cross.y, tau, x_tr, x_te)
            with_cross_fit(jobs, ("h", kind, tau), job, n_folds, folds)
    for tau in phase_j_jobs.TAUS:
        jobs[("hA2", tau)] = quantile_job(
            data, inputs.a2_train.y[:, 0], tau, *inputs.profiles["deployable"]
        )
    return jobs, folds


def _allocation_weights(
    inputs: JointInputs, results: dict, folds: dict
) -> tuple[dict, dict[str, int]]:
    """Return the clipped ``g`` and ``g_w`` outputs, with the clip counts."""
    n_train = len(inputs.train_cross.y)
    weights: dict[tuple[str, str, str], np.ndarray] = {}
    n_clipped: dict[str, int] = {}
    for kind in inputs.profiles:
        for name in ("g", "gw"):
            outputs = {
                "test": [
                    results[(name, kind, c, "full")].pred
                    for c in inputs.targets
                ],
                "train": [
                    out_of_fold(results, (name, kind, c), folds, n_train)
                    for c in inputs.targets
                ],
            }
            for split, preds in outputs.items():
                raw = np.stack(preds, axis=-1)
                label = "train_oof" if split == "train" else split
                n_clipped[f"{name}_{kind}_{label}"] = int(
                    np.sum((raw < 0.0) | (raw > 1.0))
                )
                weights[(name, kind, split)] = np.clip(raw, 0.0, 1.0)
    return weights, n_clipped


def _horizon_quantiles(
    inputs: JointInputs, results: dict, folds: dict
) -> tuple[dict, dict[str, int]]:
    """Return the ``h`` quantiles per profile and split, with their counts."""
    n_train = len(inputs.train_cross.y)
    quantiles: dict[tuple[str, str], np.ndarray] = {}
    counts: dict[str, int] = {}
    for kind in inputs.profiles:
        outputs = {
            "test": [
                results[("h", kind, tau, "full")].pred
                for tau in phase_j_jobs.TAUS
            ],
            "train": [
                out_of_fold(results, ("h", kind, tau), folds, n_train)
                for tau in phase_j_jobs.TAUS
            ],
        }
        for split, preds in outputs.items():
            q, crossed, capped = quantile_triplet(preds, inputs.cap)
            quantiles[(kind, split)] = q
            counts[f"h_{kind}_{split}_crossed"] = crossed
            counts[f"h_{kind}_{split}_capped"] = capped
    return quantiles, counts
