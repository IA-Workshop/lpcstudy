"""Test H2e: the library size changes how the two forecast errors correlate.

The correlation of a state is over the oracle noise draws, between the errors
of the analog forecaster (CP) and of the physics-based forecaster (PLP) at
``H_ref`` (``moments.draw_correlation``). A state with a constant CP or PLP
error over the draws has the correlation 0 exactly (Methods v2, section M11).
Such states can put the lower bound of a median at exactly 0, which is
inconclusive. This is intended.
"""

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
    grows" (v3, section 2). The correlation must rise at each noise level of
    ``H2E_NOISES``. ``corr_curve`` and ``zero_variance_corr`` describe each
    available cell and have no verdict.

    Parameters
    ----------
    library_cells : dict[tuple[float, int], Cell]
        Library sweep, keyed ``(rho, n_lib)``, with ``err_corr`` moments.
    config : StudyConfig
        Study configuration.

    Raises
    ------
    ValueError
        If the moments of a cell have no error correlation.
    """
    columns = {
        key: _correlation_column(library_cells[key], key, config)
        for key in sorted(library_cells)
    }
    out: dict = {"corr_curve": {}, "zero_variance_corr": {}}
    for (rho, n), column in columns.items():
        curve = out["corr_curve"].setdefault(f"{rho:g}", {})
        curve[str(n)] = float(np.median(column[0]))
        counts = out["zero_variance_corr"].setdefault(f"{rho:g}", {})
        counts[str(n)] = _constant_counts(*column)
    corr = {key: column[0] for key, column in columns.items()}
    out["by_noise"] = {
        f"{rho:g}": _correlation_change(library_cells, corr, rho, config)
        for rho in H2E_NOISES
    }
    return {
        **out,
        "threshold": (
            "median per-state change in CP-PLP error correlation at H_ref, "
            "n_lib 10^3 to 10^5: 95% CI lower bound > 0 at rho = 1% and 2%"
        ),
        **combined_decision(
            {
                f"rho={rho}": (part["verdict"], part["reason"])
                for rho, part in out["by_noise"].items()
            }
        ),
    }


def _correlation_column(
    cell: Cell, key: tuple[float, int], config: StudyConfig
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Return the error correlation of each state at ``H_ref``.

    Two masks follow: the states with a constant CP error, and those with a
    constant PLP error.
    """
    m = cell.splits["test"].moments
    arrays = (m.err_corr, m.cp_constant, m.plp_constant)
    if any(a is None for a in arrays):
        raise ValueError(
            f"cell (rho={key[0]:g}, n_lib={key[1]}) has no err_corr; H2e needs "
            "moments from ensemble_moments"
        )
    col = m.at(config.reference_horizon)
    corr, cp_constant, plp_constant = (a[:, col] for a in arrays)
    return corr, cp_constant, plp_constant


def _constant_counts(
    corr: np.ndarray, cp_constant: np.ndarray, plp_constant: np.ndarray
) -> dict[str, int]:
    """Count the states with a constant error or a non-finite correlation."""
    return {
        "cp_constant": int(cp_constant.sum()),
        "plp_constant": int(plp_constant.sum()),
        "both_constant": int((cp_constant & plp_constant).sum()),
        "n_nonfinite": int((~np.isfinite(corr)).sum()),
        "n_states": int(len(cp_constant)),
    }


def _correlation_change(
    library_cells: dict[tuple[float, int], Cell],
    corr: dict[tuple[float, int], np.ndarray],
    rho: float,
    config: StudyConfig,
) -> dict:
    """Return the median change of the correlation at one noise level.

    The lower bound of the 95 % interval must be above 0 (strict). A missing
    cell gives None and a reason: the smoke preset has neither 10^5 nor 2 %.
    Non-finite correlations are not dropped. They make a resample fail, so
    they are counted and widen the interval.
    """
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
    return {**fields, **criterion_decision(verdict, reason)}
