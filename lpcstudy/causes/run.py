"""Name the causes of one system, then measure and judge them."""

from __future__ import annotations

from dataclasses import replace
from functools import partial
from pathlib import Path

import numpy as np

from lpc.alignment.kernels import check_device
from lpc.randomness import make_rng
from lpcstudy.causes.judge import judge_causes
from lpcstudy.causes.measure import (
    Bench,
    RepairSizes,
    measure_errors,
    predict_errors,
)
from lpcstudy.cells.study import Study
from lpcstudy.systems.starts import F1_STARTS


def run_causes(
    study: Study,
    system: str,
    horizon: int,
    names_path: Path,
    sizes: RepairSizes | None = None,
) -> tuple[dict, dict[str, np.ndarray]]:
    """Name, measure and judge the causes for one system.

    The predictions go to ``names_path`` before the program computes any
    forecast error.

    Parameters
    ----------
    study : Study
        The study. Its configuration sets the moments, draws and seed. The
        longest record must hold ``sizes.record`` moments.
    system : str
        System name.
    horizon : int
        Forecast horizon (steps).
    names_path : Path
        File for the predictions (``.npz``). It must not exist.
    sizes : RepairSizes, optional
        The sizes of the repairs. None selects the planned sizes.

    Returns
    -------
    tuple[dict, dict[str, np.ndarray]]
        The scores and the arrays for each moment.

    Raises
    ------
    FileExistsError
        If ``names_path`` exists.
    RuntimeError
        If the compiler gives wrong least-squares solutions
        (``check_device``).
    """
    if names_path.exists():
        raise FileExistsError(f"{names_path} exists; it is never overwritten")
    # A faulty compiler makes every fit return its first guess, with no error.
    check_device()
    config = study.config

    def rng(purpose: str) -> np.random.Generator:
        """Return a new generator for one purpose."""
        return make_rng(config.seed, system, "causes", purpose)

    setup = study.setup(study.context(system), config.core_noise)
    setup = replace(setup, estimator=replace(setup.estimator, starts=F1_STARTS))
    bench = Bench(setup, sizes or RepairSizes(), horizon, rng)
    predictions = predict_errors(bench)
    np.savez(names_path, **predictions)
    errors, counts = measure_errors(bench, config.n_oracle_draws)
    arrays = predictions | errors
    cells = judge_causes(
        arrays,
        partial(rng, "bootstrap"),
        config.bootstrap_resamples,
        config.bootstrap_block,
    )
    return {"system": system, "counts": counts, "claims": cells}, arrays
