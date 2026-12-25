"""Fit models so that no state is predicted by a model that saw it."""

from __future__ import annotations

import numpy as np

from lpcstudy.phase_j.learner import FitJob, FitResult, time_folds


def with_cross_fit(
    models: dict[tuple, FitJob], n_folds: int
) -> tuple[dict[tuple, FitJob], dict[tuple, list[np.ndarray]]]:
    """Return each model with its cross-fit jobs, and the blocks of each model.

    The full job of the model ``name`` has the key ``(*name, "full")``, and
    the job that predicts block ``k`` the key ``(*name, k)``.
    """
    jobs, folds = {}, {}
    for name, job in models.items():
        parts = cross_fit_jobs(job, n_folds)
        folds[name] = [fold for fold, _ in parts]
        jobs[(*name, "full")] = job
        jobs |= {(*name, k): part for k, (_, part) in enumerate(parts)}
    return jobs, folds


def cross_fit_jobs(
    job: FitJob, n_folds: int
) -> list[tuple[np.ndarray, FitJob]]:
    """Return one job per contiguous time block of the training states.

    Each job predicts its block from the other ``n_folds - 1`` blocks.

    Returns
    -------
    list[tuple[np.ndarray, FitJob]]
        The indices of each block, with its job.
    """
    everything = np.arange(len(job.y_train))
    out = []
    for fold in time_folds(job.order, n_folds):
        keep = np.setdiff1d(everything, fold)
        out.append((fold, subset_job(job, keep, fold)))
    return out


def subset_job(job: FitJob, keep: np.ndarray, held: np.ndarray) -> FitJob:
    """Return the job that trains on ``keep`` and predicts the states ``held``.

    A sample weight is normalized again to mean 1 on ``keep``. This is the
    weight ``kappa / mean_train(kappa)`` of the specification on the smaller
    training set.

    Parameters
    ----------
    job : FitJob
        Job on all training states.
    keep, held : np.ndarray
        Indices of the training states to fit on and to predict.

    Returns
    -------
    FitJob
        The smaller job.
    """
    weight = None
    if job.weight is not None:
        weight = job.weight[keep] / job.weight[keep].mean()
    return FitJob(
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


def out_of_fold(
    results: dict[tuple, FitResult], name: tuple, blocks: list[np.ndarray]
) -> np.ndarray:
    """Return the out-of-fold predictions ``(n, r)`` of the model ``name``.

    ``blocks`` are the blocks of the ``n`` training states.
    """
    preds = [results[(*name, k)].pred for k in range(len(blocks))]
    return assemble(blocks, preds, sum(map(len, blocks)))


def assemble(
    folds: list[np.ndarray], preds: list[np.ndarray], n: int
) -> np.ndarray:
    """Return the out-of-fold predictions ``(n, r)`` of all blocks."""
    out = np.full((n, preds[0].shape[1]), np.nan)
    for fold, pred in zip(folds, preds):
        out[fold] = pred
    return out
