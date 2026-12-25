"""Run experiment C of phase J on one system."""

from __future__ import annotations

import numpy as np

from lpcstudy.phase_j.analysis import LABEL
from lpcstudy.phase_j.jobs import TAUS, alloc_job, quantile_job
from lpcstudy.phase_j.joint.inputs import (
    JointFits,
    JointInputs,
    StageOne,
    fit_stage_one,
    joint_inputs,
)
from lpcstudy.phase_j.joint.joint_policies import c3_record
from lpcstudy.phase_j.joint.retention import c2_record, horizon_score
from lpcstudy.phase_j.learner import (
    FitJob,
    FitResult,
    Learner,
    Mapper,
    run_jobs,
)
from lpcstudy.phase_j.system_data import SystemData
from lpcstudy.phase_j.targets import HorizonTargets


def analyze_joint(
    data: SystemData,
    arrays: dict[str, np.ndarray],
    learner: Learner,
    index: np.ndarray,
    *,
    mapper: Mapper = map,
) -> dict:
    """Compute C2 and C3 for one system of one run.

    ``docs/phase_j.md`` gives the design. The learner and the index sets are
    those of experiments A, B and D, so the shared fits are the same.

    Parameters
    ----------
    arrays : dict[str, np.ndarray]
        Raw dump of the system, for the errors of each draw on ``1..H_max``,
        the verification noise, the leaves and the calibration split.
    index : np.ndarray
        Shared moving-block index sets ``(B, n_test)``.

    Raises
    ------
    ValueError
        If a stored weight disagrees with its definition (``joint_inputs``).
    """
    inputs, a2_counts = joint_inputs(data, arrays)
    one = fit_stage_one(inputs, learner, mapper)
    two = run_jobs(_stage_two_jobs(inputs, one), learner, mapper)
    fits = JointFits(inputs, one, two, index)
    c3, crossings = c3_record(fits)
    return {
        "label": LABEL.format(seed_id=data.seed_id),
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
        "C2": c2_record(fits),
        "C3": c3,
    }


def _stage_two_jobs(inputs: JointInputs, one: StageOne) -> dict[tuple, FitJob]:
    """Return the bottleneck fits of both profiles and ``h`` of the hybrid."""
    jobs: dict[tuple, FitJob] = {}
    for kind in inputs.profiles:
        jobs |= _forward_jobs(inputs, one, kind) | _reverse_jobs(
            inputs, one, kind
        )
    pair = inputs.profiles["deployable"]
    for tau in TAUS:
        jobs["hg", tau] = quantile_job(inputs.data, one.g_train.y, pair, tau)
    return jobs


def _forward_jobs(
    inputs: JointInputs, one: StageOne, kind: str
) -> dict[tuple, FitJob]:
    """Return the horizon models that see only the allocation outputs."""
    data, y = inputs.data, inputs.train_cross.y
    g, gw = (
        tuple(one.weights[name, kind, s] for s in ("train", "test"))
        for name in ("g", "gw")
    )
    jobs = {}
    for tau in TAUS:
        jobs["fwd", kind, tau] = quantile_job(data, y, g, tau)
        jobs["fwdw", kind, tau] = quantile_job(data, y, gw, tau)
    for c in range(len(inputs.targets)):
        single = tuple(x[..., c : c + 1] for x in g)
        jobs["fwd1", kind, c] = quantile_job(data, y, single, 0.5)
    return jobs


def _reverse_jobs(
    inputs: JointInputs, one: StageOne, kind: str
) -> dict[tuple, FitJob]:
    """Return the allocation models that see only the horizon outputs."""
    h = tuple(one.quantiles[kind, s] for s in ("train", "test"))
    jobs = {}
    for cell in inputs.targets:
        for name, unit in (("rev", False), ("revw", True)):
            jobs[name, kind, cell.column] = alloc_job(
                inputs.data, cell.train, h, unit=unit
            )
    return jobs


def _reproduction_checks(inputs: JointInputs, one: StageOne) -> dict:
    """Return the values that experiments A and D give for the same fits.

    They are the MSE of ``A/ROIN``, the ``L_w`` of ``W/ROIN``, the clip counts
    and the chosen settings.
    """
    horizons = {
        str(int(h)): cell
        for h, cell in zip(inputs.data.horizons, inputs.targets)
    }

    def fit(name: str, kind: str, cell: HorizonTargets) -> FitResult:
        """Return one allocation fit of stage 1."""
        return one.results[name, kind, cell.column, "full"]

    def score(name: str, kind: str, cell: HorizonTargets, realized: bool):
        """Score one allocation fit of stage 1 on the test states."""
        pred = fit(name, kind, cell).pred
        return horizon_score(inputs.data, cell, pred, realized=realized)

    return {
        "g_mse": {
            kind: {
                h: float(score("g", kind, cell, kind != "oracle").mse.mean())
                for h, cell in horizons.items()
            }
            for kind in inputs.profiles
        },
        "gw_L_w": {
            kind: {
                h: float(score("gw", kind, cell, False).excess_w.mean())
                for h, cell in horizons.items()
            }
            for kind in inputs.profiles
        },
        "n_pred_clipped": one.n_clipped,
        "settings": {
            f"g/{kind}/{h}": fit("g", kind, cell).setting
            for kind in inputs.profiles
            for h, cell in horizons.items()
        },
    }
