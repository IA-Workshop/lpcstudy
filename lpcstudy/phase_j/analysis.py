"""Run experiments A, B and D of phase J on one system."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from lpcstudy.phase_j.allocation_scores import AllocScore
from lpcstudy.phase_j.allocation_tables import allocation_block, gap_block
from lpcstudy.phase_j.context import Context, ProfileFits, select_fits
from lpcstudy.phase_j.estimates import bootstrap_generator, resample_indices
from lpcstudy.phase_j.horizon_scores import Crossing, pinball
from lpcstudy.phase_j.horizon_tables import horizon_block, horizon_gap_block
from lpcstudy.phase_j.jobs import (
    PROFILES,
    PairPart,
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
    Mapper,
    Setting,
    run_jobs,
)
from lpcstudy.phase_j.pair_tables import interaction_record, pair_rows
from lpcstudy.phase_j.system_data import SystemData, check_stored_scores
from lpcstudy.phase_j.targets import (
    HorizonTargets,
    checked_crossing,
    horizon_targets,
)

LABEL: str = "DEVELOPMENT ({seed_id}): exploratory, not a hypothesis test"
"""Label of every table and record (phase J plan, section 3.4)."""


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
    seed : int
        Master seed of the run, for the bootstrap and for scikit-learn.
    n_resamples, block : int
        Number of bootstrap resamples and block length (states).
    mapper : callable, optional
        ``map``-like executor of the fits.
    grid, profiles : tuple, optional
        Settings of the learner, and profiles to analyze.

    Raises
    ------
    ValueError
        If the recomputed horizon differs from the dumped one.
    """
    index = resample_indices(
        len(data.test["T"]),
        n_resamples,
        block,
        bootstrap_generator(seed, data.system),
    )
    ctx = Context(data, index)
    problem = _system_problem(data, profiles)
    results = run_jobs(_system_jobs(data, problem), Learner(seed, grid), mapper)
    decisions, separation_check = _decision_records(ctx, problem, results)
    return {
        "label": LABEL.format(seed_id=data.seed_id),
        "system": data.system,
        "seed_id": data.seed_id,
        "n_resamples": n_resamples,
        "block": block,
        "grid": [s.__dict__ for s in grid],
        "checks": {
            "f1_state_mse": check_stored_scores(data),
            "crossing_time": _crossing_counts(problem.crossings),
            **separation_check,
        },
        **decisions,
        **_horizon_records(ctx, problem, results),
    }


@dataclass(frozen=True)
class _Problem:
    """Hold what phase J fits and scores for one system.

    Attributes
    ----------
    profiles : tuple[str, ...]
        Profiles to analyze.
    targets : tuple[HorizonTargets, ...]
        Allocation targets of each evaluation horizon.
    crossings : dict[str, Crossing]
        Oracle crossing times of the splits ``train`` and ``test``.
    parts : dict[tuple[int, str], dict[str, PairPart]]
        Parts of the interaction test, by horizon column and profile.
    """

    profiles: tuple[str, ...]
    targets: tuple[HorizonTargets, ...]
    crossings: dict[str, Crossing]
    parts: dict[tuple[int, str], dict[str, PairPart]]


def _system_problem(data: SystemData, profiles: tuple[str, ...]) -> _Problem:
    """Return the targets of both decisions, and the parts of B."""
    crossings = {p: checked_crossing(data, p) for p in ("train", "test")}
    targets = horizon_targets(data)
    parts = {
        (cell.column, kind): interaction_parts(data, kind, cell)
        for cell in targets
        for kind in profiles
    }
    return _Problem(profiles, targets, crossings, parts)


def _system_jobs(data: SystemData, problem: _Problem) -> dict[tuple, FitJob]:
    """Return every fit of one system, keyed by its place in the record."""
    jobs: dict[tuple, FitJob] = {}
    for cell in problem.targets:
        for kind in problem.profiles:
            fits = allocation_jobs(data, kind, cell.train)
            jobs |= _prefixed(fits, "alloc", cell.column, kind)
            for name, part in problem.parts[cell.column, kind].items():
                variants = pair_jobs(part.job, full=name != "decision")
                jobs |= _prefixed(variants, "pair", cell.column, kind, name)
    crossing = problem.crossings["train"]
    for kind in problem.profiles:
        fits = horizon_jobs(data, kind, crossing)
        variants = pair_jobs(horizon_pair_base(data, kind, crossing))
        jobs |= _prefixed(fits, "horizon", kind)
        jobs |= _prefixed(variants, "horizon-pair", kind)
    return jobs


def _prefixed(jobs: dict[str, FitJob], *prefix) -> dict[tuple, FitJob]:
    """Return the jobs with the keys ``(*prefix, name)``."""
    return {(*prefix, name): job for name, job in jobs.items()}


def _crossing_counts(crossings: dict[str, Crossing]) -> dict:
    """Return the counts of the handled cases of ``T_c``.

    :func:`checked_crossing` raises an error if ``ceil(T_c)`` differs from
    ``T``, so the last entry is always True.
    """
    counts: dict = {
        part: {
            "n_first_step": cross.n_first_step,
            "n_exact_theta": cross.n_exact_theta,
        }
        for part, cross in crossings.items()
    }
    return {**counts, "ceil_T_c_equals_T": True}


def _decision_records(
    ctx: Context, problem: _Problem, results: dict[tuple, FitResult]
) -> tuple[dict[str, dict], dict[str, float]]:
    """Return the allocation, interaction and gap records per horizon.

    The second item is the check of :func:`_separation_check`, if the
    deployable profile is analyzed.
    """
    out: dict[str, dict] = {"allocation": {}, "interactions": {}, "gaps": {}}
    check: dict[str, float] = {}
    for cell in problem.targets:
        label = str(int(ctx.data.horizons[cell.column]))
        blocks, scores = {}, {}
        for kind in problem.profiles:
            fits = select_fits(results, "alloc", cell.column, kind)
            blocks[kind], scores[kind] = allocation_block(
                ctx, cell, ProfileFits(kind, fits)
            )
        out["allocation"][label] = blocks
        out["interactions"][label] = {
            kind: _interaction_records(
                ctx, problem, results, (cell.column, kind)
            )
            for kind in problem.profiles
        }
        if set(problem.profiles) == set(PROFILES):
            out["gaps"][label] = gap_block(
                scores["oracle"], scores["deployable"], ctx.index
            )
        if cell.column == ctx.data.ref_index and "deployable" in scores:
            check = _separation_check(ctx.data, scores["deployable"])
    return out, check


def _interaction_records(
    ctx: Context,
    problem: _Problem,
    results: dict[tuple, FitResult],
    place: tuple[int, str],
) -> dict[str, dict]:
    """Return the B results at one ``place``: horizon column and profile."""
    return {
        name: interaction_record(
            part, select_fits(results, "pair", *place, name), ctx.index
        )
        for name, part in problem.parts[place].items()
    }


def _separation_check(
    data: SystemData, scores: dict[str, AllocScore]
) -> dict[str, float]:
    """Compare the separation weight with the stored A4 weight at ``H_ref``."""
    stored = data.test["a4_weight"][:, :, data.ref_index]
    difference = np.abs(scores["separation"].weight - stored)
    return {"separation_vs_stored_A4_max_abs": float(np.max(difference))}


def _horizon_records(
    ctx: Context, problem: _Problem, results: dict[tuple, FitResult]
) -> dict[str, dict]:
    """Return the horizon-decision record per profile, and their gaps."""
    blocks, losses = {}, {}
    for kind in problem.profiles:
        fits = ProfileFits(kind, select_fits(results, "horizon", kind))
        blocks[kind], losses[kind] = horizon_block(ctx, problem.crossings, fits)
        blocks[kind]["interactions"] = _horizon_pairs(
            ctx,
            problem.crossings["test"].y,
            select_fits(results, "horizon-pair", kind),
        )
    out = {"horizon": blocks}
    if set(problem.profiles) == set(PROFILES):
        out["horizon_gaps"] = horizon_gap_block(
            losses["oracle"], losses["deployable"], ctx.index
        )
    return out


def _horizon_pairs(
    ctx: Context, y: np.ndarray, fits: dict[str, FitResult]
) -> dict:
    """Return the B results of the median horizon ``y`` (log steps)."""
    losses = {
        name: pinball(y, np.minimum(fit.pred, ctx.data.log_h_max), 0.5)
        for name, fit in fits.items()
    }
    return {**pair_rows(losses, ctx.index), "friedman_h2_full": fits["full"].h2}
