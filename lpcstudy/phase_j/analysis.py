"""Run experiments A, B and D of phase J on one system."""

from __future__ import annotations

from collections.abc import Callable, Iterable

import numpy as np

from lpcstudy.phase_j.allocation_scores import Allocation, allocation_targets
from lpcstudy.phase_j.allocation_tables import allocation_block, gap_block
from lpcstudy.phase_j.context import Context
from lpcstudy.phase_j.estimates import bootstrap_generator, resample_indices
from lpcstudy.phase_j.horizon_scores import Crossing, crossing_time, pinball
from lpcstudy.phase_j.horizon_tables import horizon_block, horizon_gap_block
from lpcstudy.phase_j.jobs import (
    PROFILES,
    allocation_jobs,
    horizon_jobs,
    horizon_pair_base,
    interaction_parts,
    pair_jobs,
)
from lpcstudy.phase_j.learner import (
    FitJob,
    FitResult,
    GRID,
    Learner,
    Setting,
    run_job,
)
from lpcstudy.phase_j.pair_tables import interaction_record, pair_rows
from lpcstudy.phase_j.system_data import SystemData, check_stored_scores

LABEL: str = "DEVELOPMENT ({seed_id}): exploratory, not a hypothesis test"
"""Label of every table and record (phase J plan, section 3.4)."""


# Analysis of one system.
Mapper = Callable[[Callable, Iterable], Iterable]
"""Type of a ``map``-like executor, such as the ``map`` of a process pool."""


def analyze_system(
    data: SystemData,
    seed: int,
    *,
    n_resamples: int,
    block: int,
    mapper: Mapper = map,
    grid: tuple[Setting, ...] = GRID,
    profiles: tuple[str, ...] = PROFILES,
) -> dict:
    """Compute experiments A, B and D for one system of one run.

    Parameters
    ----------
    data : SystemData
        The dump of the system.
    seed : int
        The master seed of the run (``config.seed``). It sets the bootstrap
        stream (:func:`bootstrap_generator`) and the scikit-learn seed.
    n_resamples, block : int
        Number of bootstrap resamples and block length, from the run.
    mapper : callable, optional
        ``map``-like executor of :func:`run_job`.
    grid : tuple[Setting, ...], optional
        Settings of the learner.
    profiles : tuple[str, ...], optional
        Profiles to analyze.

    Returns
    -------
    dict
        ``label``, ``checks``, ``allocation``, ``interactions``, ``gaps`` and
        ``horizon``. ``checks`` has the stored-score check and the ``T_c``
        counts.

    Raises
    ------
    ValueError
        If the recomputed horizon differs from ``split/T``, or if
        ``ceil(T_c)`` differs from ``T``.
    """
    learner = Learner(seed=seed, grid=grid)
    index = resample_indices(
        len(data.test["T"]),
        n_resamples,
        block,
        bootstrap_generator(seed, data.system),
    )
    ctx = Context(data, index)
    crossings = {
        part: _checked_crossing(data, part) for part in ("train", "test")
    }
    targets = {
        column: tuple(
            allocation_targets(
                *(split[k][:, h - 1] for k in ("E_C", "E_P", "C"))
            )
            for split in (data.train, data.test)
        )
        for column, h in enumerate(data.horizons)
    }
    jobs, parts_meta = _system_jobs(data, profiles, targets, crossings["train"])
    keys = list(jobs)
    results = dict(
        zip(keys, mapper(run_job, [(jobs[k], learner) for k in keys]))
    )
    decisions, checks = _decision_records(
        ctx, profiles, targets, results, parts_meta
    )
    return {
        "label": LABEL.format(seed_id=data.seed_id),
        "system": data.system,
        "seed_id": data.seed_id,
        "n_resamples": n_resamples,
        "block": block,
        "grid": [s.__dict__ for s in grid],
        "checks": {
            "f1_state_mse": check_stored_scores(data),
            "crossing_time": {
                **{
                    part: {
                        "n_first_step": cross.n_first_step,
                        "n_exact_theta": cross.n_exact_theta,
                    }
                    for part, cross in crossings.items()
                },
                "ceil_T_c_equals_T": True,
            },
            **checks,
        },
        **decisions,
        **_horizon_records(ctx, profiles, crossings, results),
    }


def _checked_crossing(data: SystemData, part: str) -> Crossing:
    """Return the oracle crossing times of one split, checked with the dump.

    Raises
    ------
    ValueError
        If the horizon differs from the dumped one, or ``ceil(T_c)`` from
        ``T`` where ``theta`` is not met exactly.
    """
    split = getattr(data, part)
    cross = crossing_time(
        split["E_C"], split["E_P"], split["C"], data.noise, data.theta
    )
    if not np.array_equal(cross.T, split["T"]) or not (
        np.array_equal(~cross.event, split["T_censored"])
    ):
        raise ValueError(f"{part}: the recomputed horizon differs from split/T")
    check = np.isfinite(cross.T_c) & ~cross.exact
    if np.any(np.ceil(cross.T_c[check]) != cross.T[check]):
        raise ValueError("ceil(T_c) differs from T")
    return cross


def _system_jobs(
    data: SystemData,
    profiles: tuple[str, ...],
    targets: dict[int, tuple[Allocation, Allocation]],
    train_cross: Crossing,
) -> tuple[dict[tuple, FitJob], dict[tuple, tuple[np.ndarray, str]]]:
    """Return every fit of one system, keyed by its place in the record.

    The second item gives the test mask and the loss of each interaction part.
    """
    jobs: dict[tuple, FitJob] = {}
    parts_meta: dict[tuple, tuple[np.ndarray, str]] = {}
    for column, (tr, te) in targets.items():
        for kind in profiles:
            for key, job in allocation_jobs(data, column, kind, tr).items():
                jobs[("alloc", column, kind, key)] = job
            for part, (base, mask, loss) in interaction_parts(
                data, column, kind, tr, te
            ).items():
                parts_meta[(column, kind, part)] = (mask, loss)
                variants = pair_jobs(base, full=part != "decision")
                for name, job in variants.items():
                    jobs[("pair", column, kind, part, name)] = job
    for kind in profiles:
        for key, job in horizon_jobs(data, kind, train_cross).items():
            jobs[("horizon", kind, key)] = job
        for name, job in pair_jobs(
            horizon_pair_base(data, kind, train_cross)
        ).items():
            jobs[("pair", "horizon", kind, "median", name)] = job
    return jobs, parts_meta


def _decision_records(
    ctx: Context,
    profiles: tuple[str, ...],
    targets: dict[int, tuple[Allocation, Allocation]],
    results: dict[tuple, FitResult],
    parts_meta: dict[tuple, tuple[np.ndarray, str]],
) -> tuple[dict[str, dict], dict[str, float]]:
    """Return the allocation, interaction and gap records per horizon.

    The second item holds the largest difference of the separation weight from the
    stored A4 weight at ``H_ref``, if the deployable profile is analyzed.
    """
    data = ctx.data
    out: dict[str, dict] = {"allocation": {}, "interactions": {}, "gaps": {}}
    checks: dict[str, float] = {}
    for column, (tr, te) in targets.items():
        label = str(int(data.horizons[column]))
        blocks = {}
        for kind in profiles:
            mine = {
                key[3]: res
                for key, res in results.items()
                if key[:3] == ("alloc", column, kind)
            }
            blocks[kind] = allocation_block(ctx, column, kind, mine, tr, te)
        out["interactions"][label] = {
            kind: interaction_record(ctx, results, column, kind, parts_meta, te)
            for kind in profiles
        }
        if set(profiles) == set(PROFILES):
            out["gaps"][label] = gap_block(
                ctx, blocks["oracle"], blocks["deployable"]
            )
        if column == data.ref_index and "deployable" in blocks:
            sep = blocks["deployable"]["_scores"]["separation"].weight
            stored = data.test["a4_weight"][:, :, column]
            checks["separation_vs_stored_A4_max_abs"] = float(
                np.max(np.abs(sep - stored))
            )
        for kind in profiles:
            blocks[kind].pop("_scores")
        out["allocation"][label] = blocks
    return out, checks


def _horizon_records(
    ctx: Context,
    profiles: tuple[str, ...],
    crossings: dict[str, Crossing],
    results: dict[tuple, FitResult],
) -> dict[str, dict]:
    """Return the horizon-decision record per profile, and their gaps."""
    cap = float(np.log(ctx.data.h_max))
    blocks = {}
    for kind in profiles:
        mine = {
            key[2]: res
            for key, res in results.items()
            if key[:2] == ("horizon", kind)
        }
        blocks[kind] = horizon_block(
            ctx, kind, mine, crossings["train"], crossings["test"]
        )
        pairs = {
            key[4]: res
            for key, res in results.items()
            if key[:4] == ("pair", "horizon", kind, "median")
        }
        losses = {
            name: pinball(crossings["test"].y, np.minimum(res.pred, cap), 0.5)
            for name, res in pairs.items()
        }
        blocks[kind]["interactions"] = {
            **pair_rows(losses, ctx.index),
            "friedman_h2_full": pairs["full"].h2,
        }
    out = {"horizon": blocks}
    if set(profiles) == set(PROFILES):
        out["horizon_gaps"] = horizon_gap_block(
            ctx, blocks["oracle"], blocks["deployable"]
        )
    for block in blocks.values():
        block.pop("_pinball")
    return out
