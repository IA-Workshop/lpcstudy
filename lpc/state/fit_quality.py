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
    has ``c / rho^2 ~ chi2(D - m)``. ``D`` is the number of delay
    coordinates and ``m`` the number of fitted state components. Thus
    ``D = 7`` and ``m = 3`` give 4. The robustness variants ``D = 5`` and
    ``D = 10`` have 2 and 7 degrees of freedom, so the threshold depends on
    the cell. The value for 4 is 18.4668 (18.47 to four digits). The
    reports print the fraction of estimates above it as a goodness-of-fit
    diagnostic. It has no gate or verdict role.

    Parameters
    ----------
    dof : int
        Degrees of freedom ``D - m``, at least 1.

    Returns
    -------
    float
        The quantile (dimensionless).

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

    The fit stops after a fixed ``refine_steps``, with no tolerance stop.
    These arrays give the achieved residual and the iteration count that
    the convergence-evidence rule NVVUQ.10 requires
    (docs/agent/governance/LVL1-profile-NVVUQ.md). They are for reports
    only: no decision reads them. ``n`` is the number of estimates.

    Attributes
    ----------
    residual : np.ndarray
        Final carried cost ``c = ||X_t - G'(u_hat)||^2``, float64 ``(n,)``,
        in normalized observation units (``sigma_x = 1``). It is ``inf`` if
        a cost was not finite and no step was accepted. With
        ``refine_steps = 0``, it is the cost at the network start.
    accepted : np.ndarray
        Integer ``(n,)``: the iterations whose candidate cost was strictly
        lower than the carried cost. The count includes round-off accepts
        after convergence (*null steps*). Thus it is an upper bound on the
        productive steps, not the iterations to convergence.
    nonfinite_cost : np.ndarray
        Bool ``(n,)``: at least one of the ``1 + refine_steps`` costs (the
        start and each candidate) was not finite. ``cost`` maps it to
        ``inf``.
    nonfinite_jacobian : np.ndarray
        Bool ``(n,)``: in at least one iteration, the fit set a Jacobian
        entry to 0.
    late_progress : np.ndarray
        Integer ``(n,)``, 0 or 1: 1 if an accepted step in the last
        ``LATE_WINDOW`` iterations was material (``LATE_DECREASE``). A step
        from an infinite cost (a non-finite start) to a finite cost is also
        material. The flag is a fast screen for an estimate that still
        moved at the end of the iteration budget. Without noise, the cost
        is at the round-off floor, where null steps lower it by large
        relative amounts. There the flag has no meaning.
    start_selected : np.ndarray or None
        Integer ``(n,)``: the index into ``StateEstimator.starts`` of the
        selected start (0 is the network). None for a single start.
    start_material : np.ndarray or None
        Bool ``(n,)``: True if the fit kept a start other than the network
        start and its final cost is lower than the network cost by more
        than ``START_DECREASE`` relative, or if the network cost is
        infinite. None for a single start.

    Notes
    -----
    With several starts, ``residual``, ``accepted`` and ``late_progress``
    come from the selected run. For the continuation start, they come from
    its final fit on the full window. ``nonfinite_cost`` and
    ``nonfinite_jacobian`` are the union over each run and stage of the
    estimate. Thus a run that was not selected still counts its events.
    """

    residual: np.ndarray
    accepted: np.ndarray
    nonfinite_cost: np.ndarray
    nonfinite_jacobian: np.ndarray
    late_progress: np.ndarray
    start_selected: np.ndarray | None = None
    start_material: np.ndarray | None = None


def lm_summary(
    residual: np.ndarray,
    accepted: np.ndarray,
    late_progress: np.ndarray,
    noise: float,
    dof: int,
) -> dict:
    """Summarize the LM diagnostics of a set of estimates.

    The keys of the result are the schema of the convergence evidence that
    rule NVVUQ.10 requires (docs/agent/governance/LVL1-profile-NVVUQ.md).

    Parameters
    ----------
    residual : np.ndarray
        Final cost ``c`` of each estimate (normalized observation units).
        ``inf`` is permitted, NaN is not.
    accepted : np.ndarray
        Accepted iterations of each estimate, same size as ``residual``.
    late_progress : np.ndarray
        ``LMDiagnostics.late_progress`` (0 or 1), same size.
    noise : float
        Noise level ``rho`` (fraction of ``sigma_x``), positive. It scales
        the goodness-of-fit value ``c / rho^2``.
    dof : int
        Degrees of freedom ``D - m`` of the first-order chi-square
        reference of ``c / rho^2``, with ``D`` delay coordinates and ``m``
        state components. It is 4 for the main systems. It sets the
        threshold of ``fraction_above_chi2``, and the result stores it as
        ``gof_dof``.

    Returns
    -------
    dict
        The keys are listed in the Notes section.

    Raises
    ------
    ValueError
        If the sizes differ, ``noise`` is not positive, ``dof`` is not a
        positive integer, or a residual is NaN. The loop maps each
        non-finite cost to ``inf``, so a NaN is a bug, and the function
        does not summarize it.

    Notes
    -----
    The keys of the result:

    * ``n_estimates``, ``noise`` and ``gof_dof``.
    * ``median_residual`` (``np.median``) and ``p95_residual``
      (``np.quantile`` with ``method="inverted_cdf"``). The second is the
      order statistic ``x_(ceil(0.95 n))``, so it is finite if that order
      statistic is finite. The linear method returns NaN for a finite
      quantile next to an ``inf``. An ``inf`` value is reported as None.
    * ``median_iterations``: the median of ``accepted``. It counts accepted
      steps, with the round-off accepts after the cost has converged (null
      steps whose candidate cost is one ulp lower). Thus it is an upper
      bound on the productive steps, not the iterations to convergence.
    * ``fraction_no_decrease``: the mean of ``accepted == 0``. With a fixed
      budget, it indicates a failure, not convergence: a non-finite cost, a
      corrupted gradient, or a start that is already stationary.
    * ``nonfinite_residuals``: the count of ``inf`` residuals.
    * ``fraction_late_progress``: the mean of ``late_progress``.
    * ``fraction_above_chi2``: the fraction with ``c / rho^2`` above the
      0.999 quantile of chi-square with ``dof`` degrees of freedom (18.47
      for 4, ``gof_threshold``). It is a diagnostic, with no gate or
      verdict role. To first order, a converged estimate in the correct
      basin has ``c / rho^2 ~ chi2(dof)`` (for 4: median 3.36, p95 9.49).
      Thus the fraction is about 0.001 plus the unconverged and wrong-basin
      estimates.

    With no estimates, ``n_estimates`` and ``nonfinite_residuals`` are 0,
    and each other value is None.

    The values are not bitwise equal across hosts. See DEF-0023 (thread
    count) and DEF-0024 (whitening matrices) in
    docs/agent/records/defects.md.
    """
    residual = np.asarray(residual, dtype=np.float64).ravel()
    accepted = np.asarray(accepted).ravel()
    late = np.asarray(late_progress).ravel()
    if not (residual.size == accepted.size == late.size):
        raise ValueError(
            f"sizes differ: {residual.size}, {accepted.size}, {late.size}"
        )
    if not noise > 0.0:
        raise ValueError(f"noise must be positive, got {noise}")
    if np.isnan(residual).any():
        raise ValueError(
            "a residual is NaN; the refinement maps non-finite costs to inf"
        )

    def finite_or_none(value: float) -> float | None:
        """Return ``value`` as a float, or None if it is not finite."""
        return float(value) if np.isfinite(value) else None

    threshold = gof_threshold(dof)
    out: dict = {
        "n_estimates": int(residual.size),
        "noise": float(noise),
        "gof_dof": int(dof),
        "median_residual": None,
        "p95_residual": None,
        "median_iterations": None,
        "fraction_no_decrease": None,
        "nonfinite_residuals": int(np.isinf(residual).sum()),
        "fraction_late_progress": None,
        "fraction_above_chi2": None,
    }
    if residual.size:
        out["median_residual"] = finite_or_none(np.median(residual))
        out["p95_residual"] = finite_or_none(
            np.quantile(residual, 0.95, method="inverted_cdf")
        )
        out["median_iterations"] = float(np.median(accepted))
        out["fraction_no_decrease"] = float(np.mean(accepted == 0))
        out["fraction_late_progress"] = float(np.mean(late))
        out["fraction_above_chi2"] = float(
            np.mean(residual > threshold * noise**2)
        )
    return out
