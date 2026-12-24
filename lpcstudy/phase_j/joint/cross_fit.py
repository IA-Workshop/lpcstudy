"""Fit models so that no state is predicted by a model that saw it."""

from __future__ import annotations

from collections.abc import Callable, Iterable

import numpy as np

from lpcstudy.phase_j import allocation_scores
from lpcstudy.phase_j import learner as phase_j_learner
from lpcstudy.phase_j import system_data


def subset_job(
    job: phase_j_learner.FitJob, keep: np.ndarray, held: np.ndarray
) -> phase_j_learner.FitJob:
    """Return the job that trains on ``keep`` and predicts the states ``held``.

    A sample weight is normalized again to mean 1 on ``keep``. This is the
    weight ``kappa / mean_train(kappa)`` of the specification on the smaller
    training set.

    Parameters
    ----------
    job : cb.FitJob
        Job on all training states.
    keep, held : np.ndarray
        Indices of the training states to fit on and to predict.

    Returns
    -------
    cb.FitJob
        The smaller job.
    """
    weight = None
    if job.weight is not None:
        weight = job.weight[keep] / job.weight[keep].mean()
    return phase_j_learner.FitJob(
        job.task,
        job.x_train[keep],
        job.y_train[keep],
        weight,
        job.domain[keep],
        job.order[keep],
        job.x_train[held],
        job.loss,
        {k: v[keep] for k, v in job.aux.items()},
        tau=job.tau,
        cap=job.cap,
    )


def cross_fit_jobs(
    job: phase_j_learner.FitJob, n_folds: int
) -> list[tuple[np.ndarray, phase_j_learner.FitJob]]:
    """Return one job per contiguous time block of the training states.

    Each job predicts its block from the other ``n_folds - 1`` blocks.

    Returns
    -------
    list[tuple[np.ndarray, cb.FitJob]]
        The indices of each block, with its job.
    """
    everything = np.arange(len(job.y_train))
    out = []
    for fold in phase_j_learner.time_folds(job.order, n_folds):
        keep = np.setdiff1d(everything, fold)
        out.append((fold, subset_job(job, keep, fold)))
    return out


def assemble(
    folds: list[np.ndarray], preds: list[np.ndarray], n: int
) -> np.ndarray:
    """Return the out-of-fold predictions ``(n, r)`` of all blocks."""
    out = np.full((n, preds[0].shape[1]), np.nan)
    for fold, pred in zip(folds, preds):
        out[fold] = pred
    return out


def alloc_job(
    data: system_data.SystemData,
    target: allocation_scores.Allocation,
    x_train: np.ndarray,
    x_test: np.ndarray,
    unit: bool = False,
) -> phase_j_learner.FitJob:
    """Return the allocation job ``A/<set>``, or its companion ``W/<set>``.

    The ``A/<set>`` job of ``lpcstudy.phase_j`` fits ``u`` with the
    sample weight ``kappa / mean kappa`` and the loss ``kappa_excess``. With
    ``unit``, the ``W/<set>`` job fits ``u`` with unit weights and the loss
    ``unit_excess``. This is the ``L_w`` fit of the specification.

    Parameters
    ----------
    data : cb.SystemData
        Dump of the system.
    target : cb.Allocation
        Allocation targets of the training states.
    x_train, x_test : np.ndarray
        Inputs of the training and test states.
    unit : bool, optional
        True for the unit-weight companion.

    Returns
    -------
    cb.FitJob
        The job.
    """
    return phase_j_learner.FitJob(
        "regression",
        x_train,
        target.u,
        None if unit else target.kappa / target.kappa.mean(),
        np.ones(len(target.u), bool),
        data.train["state_index"],
        x_test,
        "unit_excess" if unit else "kappa_excess",
        {"kappa": target.kappa, "u": target.u, "w_star": target.w_star},
    )


def quantile_job(
    data: system_data.SystemData,
    y: np.ndarray,
    tau: float,
    x_train: np.ndarray,
    x_test: np.ndarray,
) -> phase_j_learner.FitJob:
    """Return the quantile job ``Q<tau>/<set>`` on the target ``y``.

    The job is that of ``lpcstudy.phase_j``. The target has one value
    per state or per row, in log steps. The pinball loss scores it, and the
    cap is ``ln H_max``.
    """
    return phase_j_learner.FitJob(
        "quantile",
        x_train,
        y,
        None,
        np.ones(len(y), bool),
        data.train["state_index"],
        x_test,
        "pinball",
        {"y": y},
        tau=tau,
        cap=float(np.log(data.h_max)),
    )


# Executor with the signature of ``map``.
Mapper = Callable[[Callable, Iterable], Iterable]


def run_jobs(
    jobs: dict, learner: phase_j_learner.Learner, mapper: Mapper
) -> dict:
    """Run each job with ``learner`` through ``mapper``, keyed as ``jobs``."""
    keys = list(jobs)
    return dict(
        zip(
            keys,
            mapper(phase_j_learner.run_job, [(jobs[k], learner) for k in keys]),
        )
    )


def with_cross_fit(
    jobs: dict,
    name: tuple,
    job: phase_j_learner.FitJob,
    n_folds: int,
    folds_out: dict,
) -> None:
    """Add ``job`` and its cross-fit jobs to ``jobs``, and its blocks to a dict.

    The blocks go to ``folds_out[name]``.

    The full job has the key ``(*name, "full")``, and the job of block ``k``
    the key ``(*name, k)``. Both dictionaries change in place.
    """
    jobs[(*name, "full")] = job
    parts = cross_fit_jobs(job, n_folds)
    folds_out[name] = [fold for fold, _ in parts]
    for k, (_, sub) in enumerate(parts):
        jobs[(*name, k)] = sub


def out_of_fold(results: dict, name: tuple, folds: dict, n: int) -> np.ndarray:
    """Return the out-of-fold predictions ``(n, r)`` of the job ``name``."""
    preds = [results[(*name, k)].pred for k in range(len(folds[name]))]
    return assemble(folds[name], preds, n)
