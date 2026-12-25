"""Run the test of the error law on one system."""

from __future__ import annotations

from dataclasses import replace

import numpy as np

from lpc.randomness import make_rng
from lpcstudy.systems.starts import F1_STARTS
from lpcstudy.cells.study import Study
from lpcstudy.error_law.judge import judge_law, law_predictions
from lpcstudy.error_law.measure import measure_law


def run_law(
    study: Study, system: str, horizons: tuple[int, ...]
) -> tuple[dict, dict[str, np.ndarray]]:
    """Measure and judge the law for one system.

    Parameters
    ----------
    study : Study
        The study.
    system : str
        System name.
    horizons : tuple[int, ...]
        Forecast horizons (steps).

    Returns
    -------
    tuple[dict, dict[str, np.ndarray]]
        The scores and the arrays for each state.
    """
    config = study.config
    ctx = study.context(system)
    setup = study.setup(ctx, config.core_noise)
    # A fit from the network alone sometimes ends in a wrong minimum. The law
    # describes the error of a fit that finds the right one, so version 4 uses
    # the two starts on every system.
    setup = replace(setup, estimator=replace(setup.estimator, starts=F1_STARTS))
    arrays, counts = measure_law(study, setup, horizons)
    cells = {}
    for column, horizon in enumerate(horizons):
        predictions = law_predictions(arrays, column, horizon, setup.noise)
        rng = make_rng(config.seed, ctx.spec.name, "bootstrap", "error-law")
        cells[str(horizon)] = judge_law(
            predictions,
            arrays["curvature"][:, column],
            rng,
            config.bootstrap_resamples,
            config.bootstrap_block,
        )
    return {"system": system, "counts": counts, "horizons": cells}, arrays
