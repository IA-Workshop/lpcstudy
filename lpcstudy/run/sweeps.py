"""Compute the cells of the noise sweep and of the library sweep."""

from __future__ import annotations

import numpy as np

from lpcstudy.cells.study import Study
from lpcstudy.config import StudyConfig
from lpcstudy.evaluation.moments import CORRELATION_FIELDS
from lpcstudy.records import Cell, SplitData

_MOMENT_FIELDS = (
    "mean_cp",
    "mean_plp",
    "sq_cp",
    "sq_plp",
    "cross",
    *CORRELATION_FIELDS,
)
"""Moment fields with one column for each horizon."""

_EVAL_FIELDS = ("cp_err", "plp_err", "verify_noise", "gain_proxy")
"""Evaluation fields with the horizons on the last axis."""


def sweep_cells(
    study: Study, core: Cell
) -> tuple[dict[float, Cell], dict[tuple[float, int], Cell]]:
    """Return the noise sweep and the library sweep.

    The levels share random numbers: the same noise draws are reused at every
    level, so that differences come from the knob, not luck. A cell that both
    sweeps contain is computed once.
    """
    cfg = study.config

    def one_cell(rho: float, size: int) -> Cell:
        """Run one cell of the sweeps, with no evaluation draws."""
        return study.run_cell(
            core.system, rho, size, core=False, with_evals=False
        )

    noise_cells = {cfg.core_noise: sweep_subset(core, cfg)}
    for rho in cfg.noise_levels:
        if rho != cfg.core_noise:
            noise_cells[rho] = one_cell(rho, cfg.core_library)
    library_cells = {}
    for rho in cfg.library_sweep_noises:
        for size in cfg.library_sizes:
            shared = size == cfg.core_library and rho in noise_cells
            library_cells[(rho, size)] = (
                noise_cells[rho] if shared else one_cell(rho, size)
            )
    return noise_cells, library_cells


def sweep_subset(cell: Cell, config: StudyConfig) -> Cell:
    """Return the core cell on the test-sweep states and evaluation horizons.

    The sweeps use the test split of the core cell again. They use only its
    first ``n_test_sweep`` states and only the evaluation horizons, so all
    sweep cells have the same shape.
    """
    rows = np.arange(config.n_test_sweep)
    horizons = np.array(config.eval_horizons)
    test = cell.splits["test"]
    moments, evals = test.moments.subset(rows), test.evals.subset(rows)
    _keep_horizons(moments, _MOMENT_FIELDS, horizons)
    _keep_horizons(evals, _EVAL_FIELDS, horizons)
    return Cell(
        system=cell.system,
        noise=cell.noise,
        library_size=cell.library_size,
        label=cell.label,
        setup=cell.setup,
        splits={"test": SplitData(moments, evals)},
        oracles={"test": cell.oracles["test"].subset(rows)},
        horizons=horizons,
    )


def _keep_horizons(
    part: object, fields: tuple[str, ...], horizons: np.ndarray
) -> None:
    """Keep only the columns of ``horizons`` in the fields of ``part``.

    The function changes ``part`` in place. The horizons are the last axis,
    and column ``h - 1`` holds horizon ``h``.
    """
    for name in fields:
        values = getattr(part, name)
        if values is not None:  # The correlation fields are optional.
            setattr(part, name, values[..., horizons - 1])
    part.horizons = np.array(horizons)
