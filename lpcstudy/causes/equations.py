"""Predict and measure the errors of the physics forecast if it is wrong.

The method gets equations whose parameters may be wrong, and it is not told by
how much. From one noisy record it estimates the miss of the equations near the
present state (``lpc.causes.local_miss``). The predicted error after a repair of
the readings holds that miss and the noise that remains. The predicted error
after a repair of the equations holds the noise alone.

A longer window changes the miss, and with wrong equations it often makes it
larger. Thus the method repeats the past forecasts with the longer window too,
and does not assume that this repair helps.
"""

from __future__ import annotations

from dataclasses import dataclass, replace

import jax
import jax.numpy as jnp
import numpy as np

from lpc.causes.hindcast import (
    PastMisses,
    excess_spread,
    expected_square,
    mean_miss,
    systematic_square,
)
from lpc.causes.local_miss import LocalMiss, estimate_miss
from lpc.causes.windows import physics_error
from lpc.signal.delay_vectors import delay_vectors
from lpc.systems.spec import SystemSpec
from lpcstudy.causes.baselines import predict_baselines
from lpcstudy.causes.measure import (
    PHYSICS_REPAIRS,
    Bench,
    fit_history,
    in_batches,
    measure_physics,
)
from lpcstudy.progress import follow

EQUATION_REPAIRS: tuple[str, ...] = (*PHYSICS_REPAIRS, "equations")


@dataclass(frozen=True)
class EquationCase:
    """Say in which way the equations are wrong."""

    level: float = 0.0
    """Relative size of the error. 0 gives the right equations."""

    draw: int = 0
    """Number of the random draw of the error."""

    term: bool = False
    """False changes each parameter. True leaves out a term of nature."""


@dataclass(frozen=True)
class EquationTest:
    """Hold the design of the check with wrong equations."""

    levels: tuple[float, ...] = (0.0, 0.01, 0.05)
    """Relative error of the equations. The first level is 0, the right
    equations."""

    draws: int = 1
    """Random sign sets of the parameter errors at each level."""

    terms: int = 0
    """Random missing terms at each level."""

    neighbors: int = 20
    """Stored moments in each mean miss."""

    threshold: float = 3.0
    """Standard errors above which a mean miss counts (variant ``tested``)."""

    def __post_init__(self) -> None:
        """Check the levels and the numbers of draws.

        Raises
        ------
        ValueError
            If the first level is not 0, if no level is above 0, or if there
            is no draw.
        """
        if self.levels[0] != 0.0 or not all(v > 0 for v in self.levels[1:]):
            raise ValueError(f"need 0 and then positive levels: {self.levels}")
        if len(self.levels) < 2:
            raise ValueError("need at least one level above 0")
        if self.draws < 1 or self.terms < 0:
            raise ValueError(f"bad numbers of draws: {self}")

    def cases(self) -> list[EquationCase]:
        """Return all cases. The first has the right equations."""
        return [EquationCase()] + [
            EquationCase(level, draw, term)
            for level in self.levels[1:]
            for term, count in ((False, self.draws), (True, self.terms))
            for draw in range(count)
        ]

    def groups(self) -> list[str]:
        """Return the group of each case, for the scores."""
        return [
            (
                f"{'term' if case.term else 'parameters'} {case.level:g}"
                if case.level
                else "right"
            )
            for case in self.cases()
        ]


def with_missing_term(
    spec: SystemSpec, states: np.ndarray, level: float, rng: np.random.Generator
) -> SystemSpec:
    """Return equations that differ from nature by one term.

    The term is ``sin(2 z)`` of one standardized state variable, in the rate of
    change of one variable. No value of the parameters can replace it. Its
    amplitude is ``level`` times the standard deviation of that rate. To leave
    out a term of nature or to add a wrong one is the same error with the other
    sign, so the data stay the same in all cases. The changed equations can
    lack an attractor. Then every orbit runs off to infinity.

    Parameters
    ----------
    spec : SystemSpec
        The right equations.
    states : np.ndarray
        States on the attractor, ``(k, m)``, which give the sizes.
    level : float
        Relative size of the term.
    rng : np.random.Generator
        Draws the two variables and the sign.
    """
    into, source = rng.integers(0, spec.dim, 2)
    rates = np.asarray(
        jax.vmap(lambda s: spec.field_fn(s, spec.params))(jnp.asarray(states))
    )
    size = level * rng.choice([-1.0, 1.0]) * rates[:, into].std()
    center, scale = states[:, source].mean(), states[:, source].std()
    right = spec.field_fn

    def field(state: jnp.ndarray, params: dict[str, float]) -> jnp.ndarray:
        """Return the rate of change with the extra term."""
        extra = size * jnp.sin(2.0 * (state[source] - center) / scale)
        return right(state, params).at[into].add(extra)

    return replace(spec, field_fn=field)


def fit_window(
    bench: Bench, readings: np.ndarray, windows: int = 1
) -> tuple[np.ndarray, np.ndarray]:
    """Fit all readings of one or more delay windows together.

    ``readings`` are newest first, ``(n, windows (D - 1) + 1)``.

    Returns
    -------
    tuple[np.ndarray, np.ndarray]
        The whitened states at the start and at the end of the readings.
    """
    start = fit_history(bench, readings, windows)
    return start, in_batches(bench.window(windows).advance, start)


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
    start, end = fit_window(bench, readings, windows)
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
    """Predict the error after each repair in one case.

    Returns
    -------
    dict[str, np.ndarray]
        ``guess_<repair>``, the prediction of the method
        (``predict_from_past``). Three variants use the mean miss of the
        nearest stored moments, and assume that a longer window does not change
        it: ``nearest_<repair>`` is the method of stage 3 (empirical Bayes),
        ``tested_<repair>`` drops a mean miss within the noise, and
        ``plain_<repair>`` never does. ``noise_<repair>`` ignores the error of
        the equations. ``excess`` is that of the whole record
        (``excess_spread``). A ``guess`` that is not finite gives no name
        (``best_repair``). Each is ``(n,)``.
        ``miss`` is the mean miss and ``miss_error`` its standard error. The
        rest are the arrays of ``predict_baselines``.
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
    excess = excess_spread(record)
    arrays["excess"] = np.full(len(mean), excess)
    squares = {
        "nearest": expected_square(mean, variance, excess, test.neighbors),
        "tested": systematic_square(mean, variance, test.threshold),
        "plain": mean**2,
        "noise": np.zeros(len(mean)),
    }
    for label, square in squares.items():
        for repair, part in parts.items():
            arrays[f"{label}_{repair}"] = np.sqrt(square + part**2)
        arrays[f"{label}_equations"] = base
    arrays |= predict_from_past(bench, record, now, seen, parts, base)
    return arrays | predict_baselines(
        bench, seen[:, :size], record, test.neighbors
    )


def predict_from_past(
    bench: Bench,
    record: PastMisses,
    now: np.ndarray,
    seen: np.ndarray,
    parts: dict[str, np.ndarray],
    base: np.ndarray,
) -> dict[str, np.ndarray]:
    """Predict the error after each repair from the past misses.

    The short and the long window have their own past misses. If the whole
    record fits the noise, the equations count as right, and the prediction is
    the noise part alone.

    Parameters
    ----------
    record : PastMisses
        The past forecasts with one window.
    now : np.ndarray
        The present states from a fit of one window, ``(n, m)``.
    seen : np.ndarray
        The present readings of two windows, newest first. The fit of the
        long window uses all of them, as in the past forecasts.
    parts : dict[str, np.ndarray]
        The error from the noise after each repair of the readings.
    base : np.ndarray
        The error from the noise without a repair.

    Returns
    -------
    dict[str, np.ndarray]
        ``guess_<repair>``, and ``local_miss_<repair>``, the estimated miss,
        for one window (``quiet``, also used for ``sensor``) and for two
        (``window``). Each is ``(n,)``.
    """
    guess = {**parts, "equations": base}
    local = {name: np.zeros(len(base)) for name in ("quiet", "window")}
    if excess_spread(record) > 0.0:
        noise, kernels = bench.setup.noise, bench.window(2)
        early, late = fit_window(bench, seen, 2)
        spread = noise * physics_error(
            in_batches(bench.lead[1], late), in_batches(kernels.error, early)
        )
        # The misses are in units of the noise of the forecast and a reading.
        unit = np.sqrt(base**2 + noise**2)
        long_unit = np.sqrt(spread**2 + noise**2)
        gap = 2 * bench.horizon
        short = estimate_miss(record, now, gap)
        long = estimate_miss(rehearse_forecasts(bench, 2, 2), late, gap)

        def total(
            found: LocalMiss, unit: np.ndarray, part: np.ndarray
        ) -> np.ndarray:
            """Return the error from the miss and the noise together."""
            return np.sqrt(found.square * unit**2 + part**2)

        guess["window"] = total(long, long_unit, spread)
        for name in ("sensor", "quiet"):
            guess[name] = total(short, unit, parts[name])
        local = {"quiet": short.mean * unit, "window": long.mean * long_unit}
    return {f"guess_{name}": values for name, values in guess.items()} | {
        f"local_miss_{name}": values for name, values in local.items()
    }


def predict_repairs(
    benches: list[Bench], test: EquationTest
) -> dict[str, np.ndarray]:
    """Return the arrays of ``predict_level`` with one column per case."""
    found = [
        predict_level(bench, test)
        for bench in follow(benches, "prediction by case")
    ]
    return {k: np.stack([part[k] for part in found], 1) for k in found[0]}


def measure_repairs(
    benches: list[Bench], draws: int
) -> tuple[dict[str, np.ndarray], list[dict[str, int]]]:
    """Measure the error after each repair in each case.

    The first bench has the right equations. All benches share the noise, so
    its error before a repair is the error after the repair of the equations.

    Returns
    -------
    tuple[dict[str, np.ndarray], list[dict[str, int]]]
        ``error_<repair>`` and ``error_base``, each ``(n, cases)``, and the
        counts of ``measure_physics`` for each case.
    """
    found, counts = zip(
        *(measure_physics(b, draws) for b in follow(benches, "repairs by case"))
    )
    arrays = {
        f"error_{name}": np.stack(
            [f[f"physics_error_{name}"] for f in found], 1
        )
        for name in ("base", *PHYSICS_REPAIRS)
    }
    right = arrays["error_base"][:, :1]
    arrays["error_equations"] = np.repeat(right, len(benches), axis=1)
    return arrays, list(counts)
