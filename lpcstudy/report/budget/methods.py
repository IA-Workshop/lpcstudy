"""Tell how each size of the budget was estimated."""

from __future__ import annotations

from lpcstudy.config import StudyConfig
from lpcstudy.report.budget.cells import ROUNDOFF_RELATIVE
from lpcstudy.report.coverage import coverage_how


def method_texts(
    qoi: str, config: StudyConfig, level: float
) -> tuple[str, ...]:
    """Return the "How estimated" texts of the nine rows, in table order.

    ``qoi`` is the quantity of interest, and ``level`` the level of its
    interval (dimensionless).
    """
    resamples = config.bootstrap_resamples
    return (
        "V4 convergence check (core cell, ρ = 1%, N_lib = 10⁴, H_ref only); "
        "the finite-M bias is stated, not sized; F1 and F2 are indicative "
        "formulas (WU-0008 M3); whether the M-draw variance is inside the "
        "interval is in the 'Included in the reported interval?' column",
        "moving-block bootstrap percentile interval (label below); size = "
        "half-width (hi − lo)/2",
        "binomial error of the percentile index, converted to the statistic's "
        "scale: SE = (Q(q + d) − Q(q − d))/2, d = √(q(1 − q)/B), B = "
        f"{resamples} (statistics.endpoint_mc_error); the larger endpoint is "
        "compared",
        "step halving (V6); the QoI is defined on the discrete map (LPC.NV.1)",
        "WU-0005.4 residual and iteration summary: does not convert to the QoI "
        "scale (M4)",
        f"empirical cross-platform perturbation, {ROUNDOFF_RELATIVE:g} × "
        "max(|lo|, |hi|) (DEVELOPMENT (DEV-0) against the v1 pilot, M5); "
        "excludes a discrete flip (one state's share in a median or a K "
        "choice)",
        (
            "not applicable to the oracle-defined QoI: no deployable proxy "
            "enters"
            if qoi != "H3c"
            else "A4 against A4o and A5 against A*, and the H1d proxy-oracle "
            "correlations (M8)"
        ),
        "not estimated; stated as a limitation (v3 section 8)",
        coverage_how(qoi, level),
    )
