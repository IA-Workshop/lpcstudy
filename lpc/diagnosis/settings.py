"""Hold the settings of the long-window method."""

from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True)
class DiagnosisSettings:
    """Hold the tuning numbers of the long-window method.

    The two limits decide the verdict. Choose them before you see a result.
    ``fit_batch`` changes only the speed and the memory.
    """

    misfit_limit: float = 1.05
    """Largest misfit ratio of adequate equations (``misfit_ratio``)."""

    trust_level: float = 0.05
    """Probability that the equation horizon is below the trust horizon."""

    draws: int = 100
    """Number of parameter sets drawn from the covariance."""

    prior_scale: float = 0.3
    """Standard deviation of the weak prior on the relative changes.

    It only keeps the fit bounded along a direction that the data do not fix.
    The data of 10 000 samples outweigh it by many orders of magnitude
    otherwise."""

    max_iterations: int = 40
    """Largest number of joint Gauss-Newton iterations."""

    search_stride: int = 3
    """The search for start states compares every ``search_stride``-th
    sample."""

    fit_batch: int = 2000
    """Number of fits in one compiled call."""
