"""Test H2e: the library size changes how the two forecast errors correlate."""

from __future__ import annotations

import numpy as np

from lpcstudy.config import StudyConfig
from lpcstudy.hypotheses.criteria import combined_decision, criterion_decision
from lpcstudy.hypotheses.h2.paired_changes import (
    missing_cells,
    paired_change,
    unavailable,
)
from lpcstudy.records import Cell

H2E_NOISES = (0.01, 0.02)
"""Noise levels of H2e, as fractions of sigma_x. Both levels must pass."""


H2E_LIBRARY_SIZES = (1_000, 100_000)
"""Library sizes of H2e, in points.

H2e uses the change of the error correlation from 10^3 to 10^5.
"""


def h2e_noise_matching(
    library_cells: dict[tuple[float, int], Cell], config: StudyConfig
) -> dict:
    """Test H2e: the CP-PLP error correlation changes with library size.

    H2e is "Noise matching: CP and PLP errors become correlated as the library
    grows" (v3, section 2). The correlation ``r_i(rho, n_lib)`` of each state
    is over the oracle noise draws, of the CP and PLP errors at ``H_ref``
    (``moments.draw_correlation``, two-pass Pearson). At each ``rho`` of
    ``H2E_NOISES``, the statistic is the median over states of
    ``r_i(rho, 10^5) - r_i(rho, 10^3)``. Its 95 % interval uses one block
    index array for both cells. ``pass`` needs the lower bound above 0
    (strict) at 1 % and at 2 %.

    A state with a constant CP or PLP error over the draws has the
    correlation 0 exactly in both cells (Methods v2, section M11). The result
    gives the count of such states in each cell (``zero_variance_corr``, for
    CP constant, PLP constant and both). It also gives the count of states
    with a change of exactly 0 (``n_zero_difference``). A median with an atom
    at 0 can put the lower bound at exactly 0, which is inconclusive. This is
    intended.

    The generator is ``make_rng(config.seed, system, "h2e", f"{rho:g}")``. A
    missing cell for a ``rho`` gives ``median_change = None`` and a reason
    that names the cell. The smoke preset has neither 10^5 nor 2 %. No NaN is
    invented. Non-finite correlations are not dropped. They make the estimate
    or a resample non-finite, so they are counted and widen the interval.

    Parameters
    ----------
    library_cells : dict[tuple[float, int], Cell]
        Library sweep, keyed ``(rho, n_lib)``, with ``err_corr`` moments.
    config : StudyConfig
        Study configuration.

    Returns
    -------
    dict
        ``by_noise``: for each ``rho``, ``median_change``, ``ci``, ``level``,
        ``n_states``, ``n_failed_resamples``, ``n_zero_difference``,
        ``verdict``, ``reason`` and ``pass``. Also ``corr_curve[rho][n_lib]``
        (median correlation of each available cell),
        ``zero_variance_corr[rho][n_lib]``, ``threshold``, ``verdict``,
        ``reason`` and ``pass``.

    Raises
    ------
    ValueError
        If the moments of a cell have no ``err_corr``, ``cp_constant`` or
        ``plp_constant``.
    """
    ref = config.reference_horizon
    corr: dict[tuple[float, int], np.ndarray] = {}
    out: dict = {"corr_curve": {}, "zero_variance_corr": {}}
    for rho, n in sorted(library_cells):
        cell = library_cells[(rho, n)]
        m = cell.splits["test"].moments
        if (
            m.err_corr is None
            or m.cp_constant is None
            or m.plp_constant is None
        ):
            raise ValueError(
                f"cell (rho={rho:g}, n_lib={n}) has no err_corr; H2e needs "
                "moments from ensemble_moments"
            )
        col = m.at(ref)
        corr[(rho, n)] = m.err_corr[:, col]
        cp_const, plp_const = m.cp_constant[:, col], m.plp_constant[:, col]
        out["corr_curve"].setdefault(f"{rho:g}", {})[str(n)] = float(
            np.median(corr[(rho, n)])
        )
        out["zero_variance_corr"].setdefault(f"{rho:g}", {})[str(n)] = {
            "cp_constant": int(cp_const.sum()),
            "plp_constant": int(plp_const.sum()),
            "both_constant": int((cp_const & plp_const).sum()),
            "n_nonfinite": int((~np.isfinite(corr[(rho, n)])).sum()),
            "n_states": int(len(cp_const)),
        }
    parts: dict[str, tuple[str, str | None]] = {}
    by_noise: dict = {}
    for rho in H2E_NOISES:
        wanted = [(rho, n) for n in H2E_LIBRARY_SIZES]
        missing = missing_cells(library_cells, wanted)
        fields, verdict, reason = (
            unavailable(0.95, missing, "median_change")
            if missing
            else paired_change(
                corr[wanted[0]],
                corr[wanted[1]],
                config,
                0.95,
                (library_cells[wanted[0]].system, "h2e", f"{rho:g}"),
                "median_change",
                "median",
            )
        )
        by_noise[f"{rho:g}"] = {**fields, **criterion_decision(verdict, reason)}
        parts[f"rho={rho:g}"] = (verdict, reason)
    out["by_noise"] = by_noise
    out["threshold"] = (
        "median per-state change in CP-PLP error correlation at H_ref, n_lib "
        "10^3 to 10^5: 95% CI lower bound > 0 at rho = 1% and 2%"
    )
    out.update(combined_decision(parts))
    return out
