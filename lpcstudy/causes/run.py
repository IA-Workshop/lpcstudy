"""Name the causes of one system, then measure and judge them.

``run_causes`` is the check with the right equations (stage 1).
``run_equations`` is the check with wrong equations (stage 2).
``run_lengths`` is the check of the window length (stage 3).
"""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import replace
from functools import partial
from pathlib import Path

import numpy as np

from lpc.alignment.kernels import check_device
from lpc.randomness import make_rng
from lpcstudy.causes.baselines import compare_baselines
from lpcstudy.causes.equations import (
    EquationTest,
    measure_repairs,
    predict_repairs,
)
from lpcstudy.causes.judge import judge_causes
from lpcstudy.causes.judge_equations import (
    EQUATIONS,
    columns,
    judge_equations,
)
from lpcstudy.causes.lengths import (
    LengthTest,
    judge_lengths,
    measure_lengths,
    predict_lengths,
)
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
    make_bench = prepare(study, system, horizon, names_path, sizes)
    bench = make_bench(0.0)
    predictions = predict_errors(bench)
    np.savez(names_path, **predictions)
    config = study.config
    errors, counts = measure_errors(bench, config.n_oracle_draws)
    arrays = predictions | errors
    cells = judge_causes(
        arrays,
        partial(bench.rng, "bootstrap"),
        config.bootstrap_resamples,
        config.bootstrap_block,
    )
    return {"system": system, "counts": counts, "claims": cells}, arrays


def run_equations(
    study: Study,
    system: str,
    horizon: int,
    names_path: Path,
    test: EquationTest,
    sizes: RepairSizes | None = None,
) -> tuple[dict, dict[str, np.ndarray]]:
    """Do the same for the physics forecast with wrong equations.

    The parameters are those of ``run_causes``, and ``test`` gives the levels
    of the equation error. The record must hold ``sizes.library`` moments. The
    predictions of all levels go to ``names_path`` first. The arrays have the
    shape ``(n, levels)``.

    Raises
    ------
    FileExistsError, RuntimeError
        As in ``run_causes``.
    """
    make_bench = prepare(study, system, horizon, names_path, sizes)
    benches = [make_bench(level) for level in test.levels]
    predictions = predict_repairs(benches, test)
    np.savez(names_path, **predictions)
    config = study.config
    errors, counts = measure_repairs(benches, config.n_oracle_draws)
    arrays = predictions | errors
    cells = judge_equations(
        arrays,
        partial(benches[0].rng, "bootstrap"),
        config.bootstrap_resamples,
        config.bootstrap_block,
    )
    limited = np.argmin(columns(arrays, "error"), axis=2) == EQUATIONS
    scores = {
        "system": system,
        "counts": counts,
        "claims": cells,
        "baselines": compare_baselines(arrays, limited),
    }
    return scores, arrays


def run_lengths(
    study: Study,
    system: str,
    horizon: int,
    names_path: Path,
    test: EquationTest,
    lengths: LengthTest,
    sizes: RepairSizes | None = None,
) -> tuple[dict, dict[str, np.ndarray]]:
    """Choose the window length, then measure and judge the choices.

    The parameters are those of ``run_equations``, and ``lengths`` gives the
    lengths. The choices go to ``names_path`` first.

    Raises
    ------
    FileExistsError, RuntimeError
        As in ``run_causes``.
    """
    make_bench = prepare(study, system, horizon, names_path, sizes)
    benches = [make_bench(level) for level in test.levels]
    choices = predict_lengths(benches, lengths, test)
    np.savez(names_path, **choices)
    config = study.config
    error = measure_lengths(benches, lengths, config.n_oracle_draws)
    arrays = choices | {"error": error}
    cells = judge_lengths(
        arrays,
        partial(benches[0].rng, "bootstrap"),
        config.bootstrap_resamples,
        config.bootstrap_block,
    )
    counts = {
        "forecasts": int(error.size) * config.n_oracle_draws,
        "bad_moments": int(np.sum(~np.isfinite(error))),
    }
    return {"system": system, "counts": counts, "claims": cells}, arrays


def prepare(
    study: Study,
    system: str,
    horizon: int,
    names_path: Path,
    sizes: RepairSizes | None,
) -> Callable[[float], Bench]:
    """Check the names file and the device, and return a maker of benches.

    The maker takes the relative error of each parameter of the equations. All
    its benches share the moments and the noise.
    """
    if names_path.exists():
        raise FileExistsError(f"{names_path} exists; it is never overwritten")
    # A faulty compiler makes every fit return its first guess, with no error.
    check_device()
    config, context = study.config, study.context(system)

    def rng(purpose: str) -> np.random.Generator:
        """Return a new generator for one purpose."""
        return make_rng(config.seed, system, "causes", purpose)

    def make_bench(level: float) -> Bench:
        """Return the bench with equations that are wrong by ``level``."""
        setup = study.setup(context, config.core_noise, misspec=level)
        estimator = replace(setup.estimator, starts=F1_STARTS)
        setup = replace(setup, estimator=estimator)
        return Bench(setup, sizes or RepairSizes(), horizon, rng)

    return make_bench
