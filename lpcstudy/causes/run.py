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
from lpc.systems.orbits import make_flow_step
from lpcstudy.causes.baselines import compare_baselines
from lpcstudy.causes.equations import (
    EquationCase,
    EquationTest,
    measure_repairs,
    predict_repairs,
    with_missing_term,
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
from lpcstudy.data.context import SystemContext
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
    bench = make_bench(EquationCase())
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

    The parameters are those of ``run_causes``, and ``test`` gives the cases
    of wrong equations. The record must hold ``sizes.library`` moments. The
    predictions of all cases go to ``names_path`` first. The arrays have the
    shape ``(n, cases)``.

    Raises
    ------
    FileExistsError, RuntimeError
        As in ``run_causes``.
    """
    make_bench = prepare(study, system, horizon, names_path, sizes)
    benches = [make_bench(case) for case in test.cases()]
    predictions = predict_repairs(benches, test)
    np.savez(names_path, **predictions)
    errors, counts = measure_repairs(benches, study.config.n_oracle_draws)
    arrays = predictions | errors
    return score_equations(study, system, arrays, test, counts), arrays


def score_equations(
    study: Study,
    system: str,
    arrays: dict[str, np.ndarray],
    test: EquationTest,
    counts: list[dict[str, int]] | None = None,
) -> dict:
    """Judge the arrays of ``run_equations``, also those of an earlier run.

    ``counts`` is None if the earlier run did not store them.

    Raises
    ------
    ValueError
        If the arrays do not have the shape of this design.
    """
    config, shape = study.config, arrays["error_base"].shape
    if shape != (config.n_test, len(test.cases())):
        raise ValueError(f"{system}: arrays {shape} are from another design")
    cells = judge_equations(
        arrays,
        partial(cause_rng, study, system, "bootstrap"),
        config.bootstrap_resamples,
        config.bootstrap_block,
        test.groups(),
    )
    limited = np.argmin(columns(arrays, "error"), axis=2) == EQUATIONS
    return {
        "system": system,
        "counts": counts,
        "claims": cells,
        "groups": test.groups(),
        "unnamed": np.sum(~np.isfinite(arrays["guess_window"]), 0).tolist(),
        "baselines": compare_baselines(arrays, limited),
    }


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
    benches = [make_bench(EquationCase(level)) for level in test.levels]
    choices = predict_lengths(benches, lengths, test)
    np.savez(names_path, **choices)
    config = study.config
    arrays = choices | measure_lengths(benches, lengths, config.n_oracle_draws)
    cells = judge_lengths(
        arrays,
        partial(benches[0].rng, "bootstrap"),
        config.bootstrap_resamples,
        config.bootstrap_block,
    )
    counts = {
        "forecasts": int(arrays["error"].size) * config.n_oracle_draws,
        "lost": arrays["lost"].tolist(),
        "lost_past": arrays["lost_past"].tolist(),
    }
    return {"system": system, "counts": counts, "claims": cells}, arrays


def prepare(
    study: Study,
    system: str,
    horizon: int,
    names_path: Path,
    sizes: RepairSizes | None,
) -> Callable[[EquationCase], Bench]:
    """Check the names file and the device, and return a maker of benches.

    The maker takes the way in which the equations are wrong. All its benches
    share the moments and the noise.
    """
    if names_path.exists():
        raise FileExistsError(f"{names_path} exists; it is never overwritten")
    # A faulty compiler makes every fit return its first guess, with no error.
    check_device()
    config, context = study.config, study.context(system)

    rng = partial(cause_rng, study, system)
    believed = study.believed_parameters(context.spec, 1.0)
    first = np.array(
        [1.0 if believed[k] else -1.0 for k in context.spec.params]
    )

    def make_bench(case: EquationCase) -> Bench:
        """Return the bench whose equations are wrong as ``case`` says."""
        level = 0.0 if case.draw or case.term else case.level
        setup = study.setup(context, config.core_noise, misspec=level)
        estimator = replace(setup.estimator, starts=F1_STARTS)
        if case.level != level:
            step = wrong_step(context, case, first, rng)
            estimator = replace(estimator, model_step=step)
            setup = replace(setup, model_step=step)
        setup = replace(setup, estimator=estimator)
        return Bench(setup, sizes or RepairSizes(), horizon, rng)

    return make_bench


def cause_rng(study: Study, system: str, purpose: str) -> np.random.Generator:
    """Return a new generator for one purpose of this check."""
    return make_rng(study.config.seed, system, "causes", purpose)


def wrong_step(
    context: SystemContext,
    case: EquationCase,
    first: np.ndarray,
    rng: Callable[[str], np.random.Generator],
) -> Callable:
    """Return the flow map over one step for equations with an error.

    The study itself makes draw 0 of the parameter errors. This function makes
    the other draws and the missing terms. ``first`` has the signs of draw 0.
    """
    spec = context.spec
    if case.term:
        draw = rng(f"term-{case.draw}")
        wrong = with_missing_term(spec, context.eval_states, case.level, draw)
        return make_flow_step(wrong, wrong.params, context.interval)
    signs = draw_signs(first, case.draw, rng)
    params = {
        name: value * (1.0 + case.level * sign)
        for (name, value), sign in zip(spec.params.items(), signs, strict=True)
    }
    return make_flow_step(spec, params, context.interval)


def draw_signs(
    first: np.ndarray, draw: int, rng: Callable[[str], np.random.Generator]
) -> np.ndarray:
    """Return the signs of the parameter errors of one draw, 1 or later.

    A few parameters have few sign sets, so a random set is often equal to an
    earlier one. It would add no new wrong model, so the function draws again.

    Parameters
    ----------
    first : np.ndarray
        Signs of draw 0, one for each parameter.
    draw : int
        Number of the draw.
    rng : Callable
        Returns the generator of a purpose.

    Raises
    ------
    ValueError
        If there are fewer sign sets than draws.
    """
    if draw >= 2 ** len(first):
        raise ValueError(f"no {draw + 1} sign sets for {len(first)} parameters")
    signs, used = first, set()
    for k in range(1, draw + 1):
        used.add(tuple(signs))
        generator = rng(f"signs-{k}")
        signs = generator.choice([-1.0, 1.0], len(first))
        while tuple(signs) in used:
            signs = generator.choice([-1.0, 1.0], len(first))
    return signs
