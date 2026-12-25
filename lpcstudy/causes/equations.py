"""Predict and measure the errors of the physics forecast if it is wrong.

The method gets equations whose parameters may be wrong, and it is not told by
how much. From one noisy record it estimates the miss of the equations near the
present state (``lpc.causes.hindcast``). The predicted error after a repair of
the readings holds that miss and the noise that remains. The predicted error
after a repair of the equations holds the noise alone.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from lpc.causes.hindcast import PastMisses, mean_miss, systematic_square
from lpc.causes.windows import physics_error
from lpc.signal.delay_vectors import delay_vectors
from lpcstudy.causes.baselines import predict_baselines
from lpcstudy.causes.measure import (
    PHYSICS_REPAIRS,
    Bench,
    fit_history,
    in_batches,
    measure_physics,
)

EQUATION_REPAIRS: tuple[str, ...] = (*PHYSICS_REPAIRS, "equations")


@dataclass(frozen=True)
class EquationTest:
    """Hold the design of the check with wrong equations."""

    levels: tuple[float, ...] = (0.0, 0.01, 0.05)
    """Relative error of each parameter, with a random sign. The first level
    is 0, the right equations."""

    neighbors: int = 20
    """Stored moments in each mean miss."""

    threshold: float = 3.0
    """Standard errors above which a mean miss counts."""

    def __post_init__(self) -> None:
        """Check the levels.

        Raises
        ------
        ValueError
            If the first level is not 0, or if no level is above 0.
        """
        if self.levels[0] != 0.0 or not all(v > 0 for v in self.levels[1:]):
            raise ValueError(f"need 0 and then positive levels: {self.levels}")
        if len(self.levels) < 2:
            raise ValueError("need at least one level above 0")


def fit_window(
    bench: Bench, readings: np.ndarray
) -> tuple[np.ndarray, np.ndarray]:
    """Fit one delay window, ``(n, D)``.

    Returns
    -------
    tuple[np.ndarray, np.ndarray]
        The whitened states at the start and at the end of the window.
    """
    start = fit_history(bench, readings, 1)
    return start, in_batches(bench.window(1).advance, start)


def rehearse_forecasts(
    bench: Bench, windows: int = 1, skipped: int = 1
) -> PastMisses:
    """Repeat the physics forecast at each stored moment of the record.

    ``windows`` is the length of each fit in delay windows. The function
    leaves out the moments with fewer than ``skipped`` delay windows before
    them, so that fits of different lengths can use the same moments.
    """
    ctx, noise = bench.ctx, bench.setup.noise
    series = ctx.library_clean + noise * ctx.library_unit_noise
    indices = ctx.library_admissible(bench.sizes.library, bench.horizon)
    indices = indices[indices >= max(windows, skipped) * ctx.history]
    kernels = bench.window(windows)
    count = windows * (ctx.embed_dim - 1) + 1
    readings = delay_vectors(series, indices, ctx.delay, count)
    start = fit_history(bench, readings, windows)
    end = in_batches(kernels.advance, start)
    ahead = in_batches(bench.lead[0], end)
    gradient = in_batches(bench.lead[1], end)
    # The reading that came next has its own noise.
    spread = noise * physics_error(gradient, in_batches(kernels.error, start))
    return PastMisses(
        states=end,
        misses=ahead - series[indices + bench.horizon],
        variances=spread**2 + noise**2,
    )


def predict_level(bench: Bench, test: EquationTest) -> dict[str, np.ndarray]:
    """Predict the error after each repair at one level of equation error.

    Returns
    -------
    dict[str, np.ndarray]
        ``guess_<repair>``, the prediction of the method, and
        ``plain_<repair>``, a simple baseline that takes the mean miss without
        the test against the noise. Each is ``(n,)``. ``miss`` is the mean
        miss and ``miss_error`` its standard error. The rest are the arrays
        of ``predict_baselines``.
    """
    ctx, noise = bench.ctx, bench.setup.noise
    clean = bench.readings(bench.times, 2)
    unit = bench.rng("diagnosis").standard_normal(clean.shape)
    seen = clean + noise * unit
    size = ctx.embed_dim
    start, now = fit_window(bench, seen[:, :size])
    early, _ = fit_window(bench, seen[:, size - 1 :])
    gradient = in_batches(bench.lead[1], now)

    def noise_part(windows: int, second: bool, state: np.ndarray) -> np.ndarray:
        """Return the error from the noise after a fit of one window."""
        error = in_batches(bench.window(windows, second).error, state)
        return noise * physics_error(gradient, error)

    base = noise_part(1, False, start)
    parts = {
        "window": noise_part(2, False, early),
        "sensor": noise_part(1, True, start),
        "quiet": bench.sizes.quieter * base,
    }
    record = rehearse_forecasts(bench)
    mean, variance = mean_miss(record, now, test.neighbors)
    arrays = {"miss": mean, "miss_error": np.sqrt(variance)}
    squares = {
        "guess": systematic_square(mean, variance, test.threshold),
        "plain": mean**2,
    }
    for label, square in squares.items():
        for repair, part in parts.items():
            arrays[f"{label}_{repair}"] = np.sqrt(square + part**2)
        arrays[f"{label}_equations"] = base
    return arrays | predict_baselines(
        bench, seen[:, :size], record, test.neighbors, test.threshold
    )


def predict_repairs(
    benches: list[Bench], test: EquationTest
) -> dict[str, np.ndarray]:
    """Return the arrays of ``predict_level`` with one column per level."""
    found = [predict_level(bench, test) for bench in benches]
    return {k: np.stack([part[k] for part in found], 1) for k in found[0]}


def measure_repairs(
    benches: list[Bench], draws: int
) -> tuple[dict[str, np.ndarray], list[dict[str, int]]]:
    """Measure the error after each repair at each level.

    The first bench has the right equations. All benches share the noise, so
    its error before a repair is the error after the repair of the equations.

    Returns
    -------
    tuple[dict[str, np.ndarray], list[dict[str, int]]]
        ``error_<repair>`` and ``error_base``, each ``(n, levels)``, and the
        counts of ``measure_physics`` for each level.
    """
    found, counts = zip(*(measure_physics(b, draws) for b in benches))
    arrays = {
        f"error_{name}": np.stack(
            [f[f"physics_error_{name}"] for f in found], 1
        )
        for name in ("base", *PHYSICS_REPAIRS)
    }
    right = arrays["error_base"][:, :1]
    arrays["error_equations"] = np.repeat(right, len(benches), axis=1)
    return arrays, list(counts)
