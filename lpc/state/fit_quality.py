"""Describe how well the fit of the hidden state went."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from scipy import stats

LATE_WINDOW: int = 3
"""Number of last LM iterations that ``late_progress`` examines."""

LATE_DECREASE: float = 1e-6
"""Relative cost decrease that makes a late accepted step *material*.

A *material* step lowers the cost by more than this fraction
(dimensionless).
"""

GOF_QUANTILE: float = 0.999
"""Level of the chi-square quantile ``gof_threshold`` (dimensionless)."""


def gof_threshold(dof: int) -> float:
    """Return the 0.999 quantile of chi-square with ``dof`` degrees of freedom.

    To first order in ``rho``, a converged estimate in the correct basin
    has ``c / rho^2 ~ chi2(D - m)``, with ``D`` readings and ``m`` fitted
    state components. ``D = 7`` and ``m = 3`` give 4. The robustness variants
    ``D = 5`` and ``D = 10`` have 2 and 7, so the threshold depends on the
    cell. The reports print the fraction of estimates above it as a
    goodness-of-fit diagnostic. It has no gate or verdict role.

    Raises
    ------
    ValueError
        If ``dof`` is not a positive integer.
    """
    if int(dof) != dof or dof < 1:
        raise ValueError(
            f"degrees of freedom must be a positive integer, got {dof}"
        )
    return float(stats.chi2.ppf(GOF_QUANTILE, int(dof)))


GOF_EXCEED: float = gof_threshold(4)
"""Threshold for ``D = 7`` (``dof = 4``): 18.4668 (dimensionless)."""


@dataclass(frozen=True)
class LMDiagnostics:
    """Hold the diagnostics of the LM fit, one value for each estimate.

    The fit stops after a fixed number of iterations, with no tolerance stop.
    These arrays give the achieved residual and the iteration count that the
    convergence-evidence rule NVVUQ.10 requires
    (docs/agent/governance/LVL1-profile-NVVUQ.md). No decision reads them.

    With several starts, the non-finite flags are the union over each run and
    stage of the estimate, also of a run that was not selected. The other
    values come from the selected run, which for the continuation start is its
    final fit on the full window.
    """

    residual: np.ndarray
    """Final cost ``c = ||X_t - G'(u_hat)||^2``, with ``sigma_x = 1``.

    It is ``inf`` if a cost was not finite and no step was accepted. With
    ``refine_steps = 0``, it is the cost at the network start."""

    accepted: np.ndarray
    """Iterations whose candidate cost was strictly lower than the carried cost.

    The count includes round-off accepts after convergence (*null steps*).
    Thus it is an upper bound on the productive steps."""

    nonfinite_cost: np.ndarray
    """True if the cost of the start or of a candidate was not finite."""

    nonfinite_jacobian: np.ndarray
    """True if the fit set a Jacobian entry to 0 at least once."""

    late_progress: np.ndarray
    """1 if an accepted step of the last ``LATE_WINDOW`` was material.

    A step from an infinite cost to a finite cost is also material. The flag
    is a fast screen for an estimate that still moved at the end of the
    iteration budget. Without noise, null steps lower the cost by large
    relative amounts, so there the flag has no meaning."""

    start_selected: np.ndarray | None = None
    """Index into ``StateEstimator.starts`` of the selected start.

    0 is the network. None for a single start."""

    start_material: np.ndarray | None = None
    """True if the fit switched its start for a material decrease.

    The final cost is lower than the network cost by more than
    ``START_DECREASE`` relative, or the network cost is infinite. None for a
    single start."""


def lm_summary(
    residual: np.ndarray,
    accepted: np.ndarray,
    late_progress: np.ndarray,
    noise: float,
    dof: int,
) -> dict:
    """Summarize the LM diagnostics of a set of estimates.

    The first three arrays are those of ``LMDiagnostics``. ``noise`` is the
    noise level ``rho`` (fraction of sigma_x), and ``dof`` the degrees of
    freedom of ``c / rho^2``. The keys are the schema of the convergence
    evidence of rule NVVUQ.10. With no estimates, the counts are 0 and each
    statistic is None.

    The values are not bitwise equal across hosts. See DEF-0023 (thread
    count) and DEF-0024 (whitening matrices) in
    docs/agent/records/defects.md.

    Raises
    ------
    ValueError
        If the sizes differ, ``noise`` is not positive, ``dof`` is not a
        positive integer, or a residual is NaN.
    """
    residual = np.asarray(residual, dtype=np.float64).ravel()
    accepted = np.asarray(accepted).ravel()
    late = np.asarray(late_progress).ravel()
    _check_summary_inputs(residual, (accepted, late), noise)
    limit = gof_threshold(dof) * noise**2
    some = residual.size > 0
    return {
        "n_estimates": int(residual.size),
        "noise": float(noise),
        "gof_dof": int(dof),
        **_residual_statistics(residual),
        # An upper bound on the productive steps, because it counts null steps.
        "median_iterations": float(np.median(accepted)) if some else None,
        # With a fixed budget, this is a failure, not convergence: a non-finite
        # cost, a corrupted gradient, or a start that is already stationary.
        "fraction_no_decrease": _mean_or_none(accepted == 0),
        "nonfinite_residuals": int(np.isinf(residual).sum()),
        "fraction_late_progress": _mean_or_none(late),
        # About 0.001, plus the unconverged and wrong-basin estimates.
        "fraction_above_chi2": _mean_or_none(residual > limit),
    }


def _check_summary_inputs(
    residual: np.ndarray, others: tuple[np.ndarray, ...], noise: float
) -> None:
    """Refuse different sizes, a noise level of 0 and a NaN residual.

    The fit maps each non-finite cost to ``inf``, so a NaN is a bug.
    """
    sizes = [residual.size, *(values.size for values in others)]
    if len(set(sizes)) > 1:
        raise ValueError(f"sizes differ: {', '.join(map(str, sizes))}")
    if not noise > 0.0:
        raise ValueError(f"noise must be positive, got {noise}")
    if np.isnan(residual).any():
        raise ValueError(
            "a residual is NaN; the refinement maps non-finite costs to inf"
        )


def _residual_statistics(residual: np.ndarray) -> dict[str, float | None]:
    """Return the median and the 95th percentile. An ``inf`` becomes None.

    The percentile is the order statistic ``x_(ceil(0.95 n))``. The linear
    method returns NaN for a finite quantile next to an ``inf``.
    """
    if not residual.size:
        return {"median_residual": None, "p95_residual": None}
    values = {
        "median_residual": np.median(residual),
        "p95_residual": np.quantile(residual, 0.95, method="inverted_cdf"),
    }
    return {k: float(v) if np.isfinite(v) else None for k, v in values.items()}


def _mean_or_none(values: np.ndarray) -> float | None:
    """Return the mean, or None if there are no values."""
    return float(np.mean(values)) if values.size else None
