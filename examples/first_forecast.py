"""Measure the four conditions and compare the two forecasts on one system.

This is the first example to read. It takes one chaotic system, looks at many
moments of its noisy signal, and answers three questions for each moment:

1. How predictable is this moment? The four conditions answer this.
2. How far does each forecast stay close to the truth?
3. Which mix of the two forecasts would have been best?

docs/method.md explains the ideas behind each step. Run the example from the
root folder of the repository::

    python examples/first_forecast.py
    python examples/first_forecast.py --system chua

It uses a development seed and few moments, so it finishes in less than a minute.
Its numbers show how the method works. They are not results of the study.
"""

import argparse
import tempfile
from dataclasses import dataclass, replace
from pathlib import Path

import numpy as np

from lpc.forecast.analog import AnalogLibrary, retrieval_spread
from lpc.horizon.crossing import realized_horizon
from lpc.signal.delay_vectors import delay_vectors
from lpcstudy.cells.study import Study
from lpcstudy.config import FULL
from lpcstudy.data.context import SystemContext
from lpcstudy.evaluation.draws import forecast_draws
from lpcstudy.evaluation.library import build_library
from lpcstudy.seeds import (
    REGISTRY_PATH,
    load_registry,
    resolve_dev_seed,
    with_seed,
)

SEED_ID = "DEV-0"
GROUP_NAMES = (
    "calm and familiar",
    "calm but unfamiliar",
    "sensitive but clear",
    "sensitive and unclear",
)


@dataclass(frozen=True)
class Conditions:
    """Hold the four conditions of each moment, all dimensionless.

    A low value is good for the forecast. Each array has shape ``(n,)``.

    Attributes
    ----------
    recurrence : np.ndarray
        ``R``: distance to the best past match. Have we been here before?
    observability : np.ndarray
        ``nu``: error of the state for each unit of noise. Do we know exactly
        where we are?
    instability : np.ndarray
        Growth rate of a small error over one Lyapunov time, relative to the
        average rate of the system. How fast do small errors grow?
    noise_sensitivity : np.ndarray
        ``N``: scatter of the past match under noise. Can a little noise fool
        us?
    """

    recurrence: np.ndarray
    observability: np.ndarray
    instability: np.ndarray
    noise_sensitivity: np.ndarray


@dataclass(frozen=True)
class ForecastSummary:
    """Hold what the two forecasts did at each moment.

    Each array has shape ``(n,)``.

    Attributes
    ----------
    match_lasts, equations_lasts : np.ndarray
        Median time until the error passes the tolerance (Lyapunov times).
    match_error, equations_error, mix_error : np.ndarray
        Root-mean-square error one Lyapunov time ahead (fractions of
        ``sigma_x``, the typical spread of the signal).
    best_weight : np.ndarray
        Weight of the past match in the best mix, from 0 to 1. It needs the
        true errors, so nobody can know it at the time of the forecast.
    """

    match_lasts: np.ndarray
    equations_lasts: np.ndarray
    match_error: np.ndarray
    equations_error: np.ndarray
    mix_error: np.ndarray
    best_weight: np.ndarray


def small_study(n_moments: int, folder: Path) -> Study:
    """Return a small version of the study on a development seed.

    Parameters
    ----------
    n_moments : int
        Number of moments (test states) to examine.
    folder : Path
        Folder for the cache of the study.

    Returns
    -------
    Study
        The study, with one record of 10,000 past states. The network that
        guesses the state is smaller than in the full study.
    """
    seed = resolve_dev_seed(SEED_ID, load_registry(REGISTRY_PATH))
    config = replace(
        with_seed(FULL, SEED_ID, seed),
        library_sizes=(FULL.core_library,),
        n_construction=1,
        n_calibration=1,
        n_test=n_moments,
        n_test_sweep=n_moments,
        n_oracle_draws=50,
        estimator_pairs=40_000,
        estimator_widths=(128,),
        estimator_epochs=25,
    )
    return Study(config, folder)


def measure_conditions(
    study: Study, ctx: SystemContext, library: AnalogLibrary
) -> Conditions:
    """Measure the four conditions at each moment.

    Observability and instability use the true state and the exact equations
    here. In practice, both come from the estimated state.

    Parameters
    ----------
    study : Study
        The study that holds the settings and the random numbers.
    ctx : SystemContext
        The system, its signal and its units.
    library : AnalogLibrary
        The record of the past.

    Returns
    -------
    Conditions
        The four conditions.
    """
    noise, draws = study.config.core_noise, study.config.n_oracle_draws
    now = ctx.split_indices["test"]
    # Each moment is a list of 7 signal values, seen many times with new noise.
    clean = delay_vectors(ctx.eval_clean, now, ctx.delay, ctx.embed_dim)
    unit = study.unit_noise(ctx, "test", "oracle", draws, ctx.embed_dim)
    noisy = clean[:, None] + noise * unit
    found, distance = library.query(noisy.reshape(-1, ctx.embed_dim), 1)
    matches = library.analog_vectors(found).reshape(noisy.shape)
    exact = study.state_oracles(ctx, "test")
    return Conditions(
        recurrence=distance.reshape(-1, draws).mean(axis=1),
        observability=exact.nu,
        instability=exact.growth * study.config.steps_per_lyapunov,
        noise_sensitivity=retrieval_spread(matches, noise),
    )


def best_mix(
    match_errors: np.ndarray, equation_errors: np.ndarray
) -> np.ndarray:
    """Return the weight of the past match that minimizes the squared error.

    The mix is ``w * match + (1 - w) * equations``. Its mean squared error is
    a parabola in ``w``, so the best weight has a formula (Theorem P1).

    Parameters
    ----------
    match_errors, equation_errors : np.ndarray
        Errors of the two forecasts, shape ``(n, draws)``.

    Returns
    -------
    np.ndarray
        Best weight for each moment, shape ``(n,)``, limited to 0 to 1.
    """
    gap = equation_errors - match_errors
    weight = (equation_errors * gap).mean(axis=1) / (gap**2).mean(axis=1)
    return np.clip(weight, 0.0, 1.0)


def compare_forecasts(
    study: Study, ctx: SystemContext, library: AnalogLibrary
) -> ForecastSummary:
    """Run both forecasts from each moment and compare them with the truth.

    Parameters
    ----------
    study : Study
        The study that holds the settings and the random numbers.
    ctx : SystemContext
        The system, its signal and its units.
    library : AnalogLibrary
        The record of the past.

    Returns
    -------
    ForecastSummary
        How long each forecast lasts, and the errors one Lyapunov time ahead.
    """
    config = study.config
    noise, draws = config.core_noise, config.n_oracle_draws
    horizons = np.arange(1, config.horizon_max + 1)
    moments = np.arange(len(ctx.split_indices["test"]))
    unit = study.unit_noise(ctx, "test", "oracle", draws, ctx.embed_dim)
    batch = forecast_draws(
        study.setup(ctx, noise), library, "test", moments, unit, horizons
    )

    def lasts(errors: np.ndarray) -> np.ndarray:
        """Return the median time until the error is too large."""
        steps, _ = realized_horizon(errors, horizons, config.primary_threshold)
        return np.median(steps, axis=1) / config.steps_per_lyapunov

    ahead = config.reference_horizon - 1
    match, equations = batch.cp_err[..., ahead], batch.plp_err[..., ahead]
    weight = best_mix(match, equations)
    mix = weight[:, None] * match + (1 - weight[:, None]) * equations
    match_rms, equations_rms, mix_rms = (
        np.sqrt((errors**2).mean(axis=1)) for errors in (match, equations, mix)
    )
    return ForecastSummary(
        match_lasts=lasts(batch.cp_err),
        equations_lasts=lasts(batch.plp_err),
        match_error=match_rms,
        equations_error=equations_rms,
        mix_error=mix_rms,
        best_weight=weight,
    )


def group_moments(conditions: Conditions) -> np.ndarray:
    """Sort the moments into the four groups of ``GROUP_NAMES``.

    Instability splits the moments first. Then recurrence splits the calm
    half, and observability splits the sensitive half. Each split is at the
    median.

    Parameters
    ----------
    conditions : Conditions
        The four conditions.

    Returns
    -------
    np.ndarray
        Position in ``GROUP_NAMES`` for each moment, shape ``(n,)``.
    """
    sensitive, unfamiliar, unclear = (
        values >= np.median(values)
        for values in (
            conditions.instability,
            conditions.recurrence,
            conditions.observability,
        )
    )
    return np.where(sensitive, 2 + unclear, unfamiliar.astype(int))


def print_table(
    title: str, columns: dict[str, np.ndarray], group: np.ndarray
) -> None:
    """Print the median of each column in each group.

    Parameters
    ----------
    title : str
        Line above the table.
    columns : dict[str, np.ndarray]
        Name and values of each column, one value for each moment.
    group : np.ndarray
        Position in ``GROUP_NAMES`` for each moment.
    """
    print(f"\n{title}\n{'':<24}" + "".join(f"{name:>17}" for name in columns))
    for number, name in enumerate(GROUP_NAMES):
        members = group == number
        cells = (
            (
                f"{np.median(values[members]):>17.2f}"
                if members.any()
                else f"{'-':>17}"
            )
            for values in columns.values()
        )
        print(f"{name:<24}" + "".join(cells))


def main() -> None:
    """Run the example and print two tables."""
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument(
        "--system", choices=FULL.core_systems, default="lorenz63"
    )
    parser.add_argument("--moments", type=int, default=400)
    args = parser.parse_args()

    with tempfile.TemporaryDirectory() as folder:
        study = small_study(args.moments, Path(folder))
        ctx = study.context(args.system)
        config = study.config
        library = build_library(
            ctx, config.core_noise, config.core_library, config.horizon_max
        )
        conditions = measure_conditions(study, ctx, library)
        forecasts = compare_forecasts(study, ctx, library)

    group = group_moments(conditions)
    print(
        f"{args.system}, development seed {SEED_ID}, {args.moments} moments, "
        f"noise {config.core_noise:.0%}. An example, not a result of the study."
    )
    print_table(
        "The four conditions (median in each group, low is good)",
        {
            "recurrence": conditions.recurrence,
            "observability": conditions.observability,
            "instability": conditions.instability,
            "noise sens.": conditions.noise_sensitivity,
        },
        group,
    )
    print_table(
        "The two forecasts (median in each group)",
        {
            "match lasts": forecasts.match_lasts,
            "equations last": forecasts.equations_lasts,
            "match error": forecasts.match_error,
            "equations error": forecasts.equations_error,
            "mix error": forecasts.mix_error,
            "best weight": forecasts.best_weight,
        },
        group,
    )
    print(
        "\nTimes are in Lyapunov times: in 1 Lyapunov time, a small error grows "
        "by a factor of about 2.7 on average.\nErrors are 1 Lyapunov time ahead, "
        "as fractions of the typical spread of the signal.\nThe best weight is "
        "the share of the past match in the best mix. It needs the true errors, "
        "so it is known only afterward."
    )


if __name__ == "__main__":
    main()
