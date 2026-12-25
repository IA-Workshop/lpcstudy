"""Prepare the first-stage fits that experiment C shares."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from lpcstudy.phase_j.allocation_scores import CURVATURE_FLOOR
from lpcstudy.phase_j.horizon_scores import Crossing
from lpcstudy.phase_j.jobs import (
    PROFILES,
    TAUS,
    alloc_job,
    profile_inputs,
    quantile_job,
)
from lpcstudy.phase_j.joint.cross_fit import out_of_fold, with_cross_fit
from lpcstudy.phase_j.joint.policies import (
    full_grid_weight,
    policy_crossing,
    pooled_weight,
    quantile_triplet,
)
from lpcstudy.phase_j.learner import (
    FitJob,
    FitResult,
    Learner,
    Mapper,
    run_jobs,
)
from lpcstudy.phase_j.system_data import SystemData
from lpcstudy.phase_j.targets import (
    HorizonTargets,
    MOMENTS,
    horizon_targets,
    oracle_crossing,
)


@dataclass(frozen=True)
class JointInputs:
    """Hold what both fitting stages of one system read.

    Attributes
    ----------
    data : SystemData
        Dump of the system.
    arrays : dict[str, np.ndarray]
        Raw dump, for the arrays that ``data`` does not have.
    targets : tuple[HorizonTargets, ...]
        Allocation targets of each evaluation horizon.
    train_cross, test_cross : Crossing
        Crossing times of the oracle hybrid.
    profiles : dict[str, tuple[np.ndarray, np.ndarray]]
        Training and test model inputs of each profile.
    a2_full : np.ndarray
        The A2 weight on ``1..H_max``.
    a2_train : Crossing
        Crossing times of the A2 hybrid on the training states.
    """

    data: SystemData
    arrays: dict[str, np.ndarray]
    targets: tuple[HorizonTargets, ...]
    train_cross: Crossing
    test_cross: Crossing
    profiles: dict[str, tuple[np.ndarray, np.ndarray]]
    a2_full: np.ndarray
    a2_train: Crossing


@dataclass(frozen=True)
class StageOne:
    """Hold the stage 1 fits, clipped and capped, with their counts.

    ``weights`` is keyed by (model, profile kind, split), ``quantiles`` by
    (profile kind, split). ``g_train`` holds the crossing times of the learned
    deployable hybrid on the training states.
    """

    results: dict[tuple, FitResult]
    weights: dict[tuple[str, str, str], np.ndarray]
    quantiles: dict[tuple[str, str], np.ndarray]
    n_clipped: dict[str, int]
    quantile_counts: dict[str, int]
    g_train: Crossing


@dataclass(frozen=True)
class JointFits:
    """Hold what the tables of experiment C share.

    ``one`` has the fits of stage 1, and ``two`` the fits of stage 2. ``index``
    has the shared bootstrap index sets ``(B, n_test)``.
    """

    inputs: JointInputs
    one: StageOne
    two: dict[tuple, FitResult]
    index: np.ndarray


def joint_inputs(
    data: SystemData, arrays: dict[str, np.ndarray]
) -> tuple[JointInputs, dict[str, int]]:
    """Return the shared inputs and the counts of the rebuilt A2 weight.

    Raises
    ------
    ValueError
        If the rebuilt A2 weight differs from the dumped one, or if the stored
        A4 weight depends on the horizon.
    """
    a2_full, a2_counts = _rebuilt_a2(data, arrays)
    a4_dumped = data.test["a4_weight"]
    if not np.all(a4_dumped == a4_dumped[:, :, :1]):
        raise ValueError("the stored A4 weight depends on the horizon")
    inputs = JointInputs(
        data=data,
        arrays=arrays,
        targets=horizon_targets(data),
        train_cross=oracle_crossing(data, data.train),
        test_cross=oracle_crossing(data, data.test),
        profiles={
            kind: tuple(
                profile_inputs(data, kind, s) for s in ("train", "test")
            )
            for kind in PROFILES
        },
        a2_full=a2_full,
        a2_train=split_crossing(data, data.train, a2_full),
    )
    return inputs, a2_counts


def _rebuilt_a2(
    data: SystemData, arrays: dict[str, np.ndarray]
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
            np.sum(np.sum(e_c + e_p - 2 * c, 0) < CURVATURE_FLOOR)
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


def split_crossing(
    data: SystemData,
    split: dict[str, np.ndarray],
    weight: np.ndarray,
) -> Crossing:
    """Return the crossing times of the hybrid with ``weight`` on one split."""
    return policy_crossing(
        *(split[k] for k in MOMENTS), weight, data.noise, data.theta
    )


def fit_stage_one(
    inputs: JointInputs, learner: Learner, mapper: Mapper
) -> StageOne:
    """Fit ``g``, ``g_w`` and ``h`` per profile, and ``h_A2``.

    ``g`` and ``g_w`` are the ``L_A`` and ``L_w`` allocation fits per horizon,
    and ``h`` is the three horizon quantiles. Each is cross-fitted on the
    training states.
    """
    jobs, folds = with_cross_fit(_stage_one_models(inputs), learner.n_folds)
    results = run_jobs(jobs | _a2_horizon_jobs(inputs), learner, mapper)
    weights, n_clipped = _allocation_weights(inputs, results, folds)
    quantiles, counts = _horizon_quantiles(inputs, results, folds)
    data = inputs.data
    g_full = full_grid_weight(
        weights["g", "deployable", "train"], data.horizons, data.h_max
    )
    return StageOne(
        results=results,
        weights=weights,
        quantiles=quantiles,
        n_clipped=n_clipped,
        quantile_counts=counts,
        g_train=split_crossing(data, data.train, g_full),
    )


def _stage_one_models(inputs: JointInputs) -> dict[tuple, FitJob]:
    """Return the cross-fitted models of stage 1: ``g``, ``g_w`` and ``h``."""
    data, y = inputs.data, inputs.train_cross.y
    models: dict[tuple, FitJob] = {}
    for kind, pair in inputs.profiles.items():
        for cell in inputs.targets:
            c, train = cell.column, cell.train
            models["g", kind, c] = alloc_job(data, train, pair)
            models["gw", kind, c] = alloc_job(data, train, pair, unit=True)
        for tau in TAUS:
            models["h", kind, tau] = quantile_job(data, y, pair, tau)
    return models


def _a2_horizon_jobs(inputs: JointInputs) -> dict[tuple, FitJob]:
    """Return the quantile models of the crossing time of the A2 hybrid."""
    y, pair = inputs.a2_train.y[:, 0], inputs.profiles["deployable"]
    return {
        ("hA2", tau): quantile_job(inputs.data, y, pair, tau) for tau in TAUS
    }


def _allocation_weights(
    inputs: JointInputs, results: dict, folds: dict
) -> tuple[dict, dict[str, int]]:
    """Return the clipped ``g`` and ``g_w`` outputs, with the clip counts."""
    columns = range(len(inputs.targets))
    weights: dict[tuple[str, str, str], np.ndarray] = {}
    n_clipped: dict[str, int] = {}
    for kind in inputs.profiles:
        for name in ("g", "gw"):
            models = [(name, kind, c) for c in columns]
            for split, preds in _split_outputs(results, models, folds).items():
                raw = np.stack(preds, axis=-1)
                label = "train_oof" if split == "train" else split
                n_clipped[f"{name}_{kind}_{label}"] = int(
                    np.sum((raw < 0.0) | (raw > 1.0))
                )
                weights[name, kind, split] = np.clip(raw, 0.0, 1.0)
    return weights, n_clipped


def _horizon_quantiles(
    inputs: JointInputs, results: dict, folds: dict
) -> tuple[dict, dict[str, int]]:
    """Return the ``h`` quantiles per profile and split, with their counts."""
    quantiles: dict[tuple[str, str], np.ndarray] = {}
    counts: dict[str, int] = {}
    for kind in inputs.profiles:
        models = [("h", kind, tau) for tau in TAUS]
        for split, preds in _split_outputs(results, models, folds).items():
            q, crossed, capped = quantile_triplet(preds, inputs.data.log_h_max)
            quantiles[kind, split] = q
            counts[f"h_{kind}_{split}_crossed"] = crossed
            counts[f"h_{kind}_{split}_capped"] = capped
    return quantiles, counts


def _split_outputs(
    results: dict, models: list[tuple], folds: dict
) -> dict[str, list[np.ndarray]]:
    """Return the outputs of some models on the test and training states.

    The training outputs are out of fold.
    """
    return {
        "test": [results[(*name, "full")].pred for name in models],
        "train": [out_of_fold(results, name, folds[name]) for name in models],
    }
