"""Hold what the tables of one system share."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from lpcstudy.phase_j.learner import FitResult
from lpcstudy.phase_j.system_data import SystemData


@dataclass(frozen=True)
class Context:
    """Hold the shared state of the analysis of one system.

    Attributes
    ----------
    data : SystemData
        The dump of the system.
    index : np.ndarray
        The shared bootstrap index sets ``(B, n)``.
    """

    data: SystemData
    index: np.ndarray


@dataclass(frozen=True)
class ProfileFits:
    """Hold the fitted models of one decision on one profile.

    Attributes
    ----------
    kind : str
        Profile, ``"oracle"`` or ``"deployable"``.
    results : dict[str, FitResult]
        Fits, keyed as the jobs of ``jobs.allocation_jobs`` or
        ``jobs.horizon_jobs``.
    """

    kind: str
    results: dict[str, FitResult]


def select_fits(results: dict[tuple, FitResult], *prefix) -> dict:
    """Return the fits whose key is ``(*prefix, name)``, keyed by ``name``."""
    return {
        key[-1]: result for key, result in results.items() if key[:-1] == prefix
    }


def setting_record(result: FitResult) -> dict:
    """Return the record of the selection of a fit."""
    return {
        "setting": result.setting,
        "cv_loss": result.cv_loss,
        "n_cv_fold_failed": result.n_fold_failed,
        "fit_failed": result.failed,
    }
