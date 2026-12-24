"""Run experiment C of phase J on one system."""

from __future__ import annotations

import numpy as np

from lpcstudy.phase_j import allocation_scores
from lpcstudy.phase_j import analysis
from lpcstudy.phase_j import jobs as phase_j_jobs
from lpcstudy.phase_j import learner as phase_j_learner
from lpcstudy.phase_j import system_data
from lpcstudy.phase_j.joint.cross_fit import (
    Mapper,
    alloc_job,
    quantile_job,
    run_jobs,
)
from lpcstudy.phase_j.joint.inputs import (
    JointInputs,
    StageOne,
    fit_stage_one,
    joint_inputs,
)
from lpcstudy.phase_j.joint.joint_policies import c3_record
from lpcstudy.phase_j.joint.retention import c2_record, horizon_score


def analyze_joint(
    data: system_data.SystemData,
    arrays: dict[str, np.ndarray],
    learner: phase_j_learner.Learner,
    index: np.ndarray,
    *,
    mapper: Mapper = map,
) -> dict:
    """Compute C2 and C3 for one system of one run.

    The module docstring gives the design.

    Parameters
    ----------
    data : SystemData
        Dump of the system (``system_data.SystemData``).
    arrays : dict[str, np.ndarray]
        Raw dump: the per-draw errors on the full grid, the verification
        noise, the leaves and the calibration split.
    learner : Learner
        Learner of ``lpcstudy.phase_j`` (``learner.Learner`` with
        the master seed of the run and ``GRID``). Thus each fit is the one
        that ``lpcstudy.phase_j`` makes.
    index : np.ndarray
        Shared moving-block index sets ``(B, n_test)`` of the system, for
        ``B`` resamples (``estimates.resample_indices`` of
        ``estimates.bootstrap_generator``, as in ``lpcstudy.phase_j``).
    mapper : callable, optional
        Executor of ``learner.run_job``, with the signature of ``map``.

    Raises
    ------
    ValueError
        If A2 rebuilt on ``1..H_max`` differs from ``split/test/a2_weight``,
        or if the stored A4 weight depends on the horizon.

    Returns
    -------
    dict
        ``label``, ``checks``, ``C2`` and ``C3``.
    """
    inputs, a2_counts = joint_inputs(data, arrays)
    one = fit_stage_one(inputs, learner, mapper)
    two = run_jobs(_stage_two_jobs(inputs, one), learner, mapper)
    c3, crossings = c3_record(inputs, arrays, one, two, index)
    return {
        "label": analysis.LABEL.format(seed_id=data.seed_id),
        "system": data.system,
        "checks": {
            "a2_full_grid_equals_dump": True,
            "a2_full_grid_counts": a2_counts,
            "a4_horizon_free": True,
            "crossing_counts": {
                name: [cross.n_first_step, cross.n_exact_theta]
                for name, cross in crossings.items()
            },
            **_reproduction_checks(inputs, one),
        },
        "C2": c2_record(inputs, one, two, index),
        "C3": c3,
    }


def _stage_two_jobs(inputs: JointInputs, one: StageOne) -> dict:
    """Return the bottleneck fits of both profiles and ``h`` of the hybrid."""
    data, y = inputs.data, inputs.train_cross.y
    jobs: dict = {}
    for kind in inputs.profiles:
        g_tr, g_te = (one.weights[("g", kind, s)] for s in ("train", "test"))
        gw = [one.weights[("gw", kind, s)] for s in ("train", "test")]
        h = [one.quantiles[(kind, s)] for s in ("train", "test")]
        for tau in phase_j_jobs.TAUS:
            jobs[("fwd", kind, tau)] = quantile_job(data, y, tau, g_tr, g_te)
            jobs[("fwdw", kind, tau)] = quantile_job(data, y, tau, *gw)
        for c, (tr, _) in inputs.targets.items():
            jobs[("fwd1", kind, c)] = quantile_job(
                data, y, 0.5, g_tr[..., c : c + 1], g_te[..., c : c + 1]
            )
            jobs[("rev", kind, c)] = alloc_job(data, tr, *h)
            jobs[("revw", kind, c)] = alloc_job(data, tr, *h, unit=True)
    for tau in phase_j_jobs.TAUS:
        jobs[("hg", tau)] = quantile_job(
            data, one.g_train.y, tau, *inputs.profiles["deployable"]
        )
    return jobs


def _reproduction_checks(inputs: JointInputs, one: StageOne) -> dict:
    """Return the WU-0048 ``A/ROIN`` and ``W/ROIN`` values of the same fits."""
    horizons = [str(int(h)) for h in inputs.data.horizons]

    def score(
        name: str, kind: str, c: int, realized: bool
    ) -> allocation_scores.AllocScore:
        """Score one allocation of stage 1 at this horizon."""
        pred = one.results[(name, kind, c, "full")].pred
        return horizon_score(inputs, pred, c, realized)

    return {
        "g_mse": {
            kind: {
                h: float(score("g", kind, c, kind != "oracle").mse.mean())
                for c, h in enumerate(horizons)
            }
            for kind in inputs.profiles
        },
        "gw_L_w": {
            kind: {
                h: float(score("gw", kind, c, False).excess_w.mean())
                for c, h in enumerate(horizons)
            }
            for kind in inputs.profiles
        },
        "n_pred_clipped": one.n_clipped,
        "settings": {
            f"g/{kind}/{h}": one.results[("g", kind, c, "full")].setting
            for kind in inputs.profiles
            for c, h in enumerate(horizons)
        },
    }
