"""Hold what the tables of one system share."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from lpcstudy.phase_j.learner import FitResult
from lpcstudy.phase_j.system_data import SystemData


# Result rows of A, B and D.
def setting_record(result: FitResult) -> dict:
    """Return the record of the selection of a fit."""
    return {
        "setting": result.setting,
        "cv_loss": result.cv_loss,
        "n_cv_fold_failed": result.n_fold_failed,
        "fit_failed": result.failed,
    }


@dataclass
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
