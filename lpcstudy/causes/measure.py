"""Predict the forecast error after each repair, and measure it."""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass, field

import jax.numpy as jnp
import numpy as np

from lpc.causes.rehearsal import (
    Neighborhood,
    find_neighborhood,
    rehearse_search,
)
from lpc.causes.windows import (
    WindowKernels,
    make_lead,
    make_window_kernels,
    physics_error,
    window_readings,
)
from lpc.forecast.analog import AnalogLibrary
from lpc.forecast.setup import ForecastSetup
from lpc.signal.delay_vectors import delay_vectors
from lpc.state.fit_quality import gof_threshold
from lpcstudy.data.context import SystemContext
from lpcstudy.error_law.measure import make_window_starts
from lpcstudy.progress import follow

PHYSICS_REPAIRS: tuple[str, ...] = ("window", "sensor", "quiet")
DATA_REPAIRS: tuple[str, ...] = ("more", "quiet")

FIT_BATCH: int = 20_000
"""Number of fits in one call. It limits the memory use only."""


@dataclass(frozen=True)
class RepairSizes:
    """Hold the size of each repair and of the diagnosis."""

    library: int = 10_000
    """Number of stored moments before a repair."""

    growth: int = 10
    """Length of the longer record, relative to ``library``."""

    quieter: float = 0.5
    """Noise after the repair, relative to the noise before."""

    present_windows: int = 4
    """Delay windows of the fit that finds the present state."""

    stored_windows: int = 2
    """Delay windows before, and also after, each stored moment in its fit."""

    @property
    def record(self) -> int:
        """Return the stored moments that a run needs, with the control."""
        return (self.growth + 1) * self.library


@dataclass
class Bench:
    """Hold one system, its moments and the compiled functions."""

    setup: ForecastSetup
    """The forecasters. Their estimator gives the first guess of each fit."""

    sizes: RepairSizes
    """The sizes of the repairs."""

    horizon: int
    """Forecast horizon (steps)."""

    rng: Callable[[str], np.random.Generator]
    """Returns a new generator for one purpose."""

    times: np.ndarray = field(init=False)
    """Test times in the evaluation orbit, ``(n,)``."""

    second: tuple[int, float, float] = field(init=False)
    """The second sensor: state variable, mean, standard deviation."""

    starts: Callable = field(init=False)
    """Delay vectors to window-start states (``make_window_starts``)."""

    lead: tuple[Callable, Callable] = field(init=False)
    """The forecast and its gradient (``make_lead``)."""

    _kernels: dict[tuple[int, bool], WindowKernels] = field(
        init=False, default_factory=dict
    )

    def __post_init__(self) -> None:
        """Choose the second sensor and compile the shared functions.

        Raises
        ------
        ValueError
            If a test time has too few readings before it, or if the fit of
            the present state uses fewer than three delay windows.
        """
        ctx = self.ctx
        if self.sizes.present_windows < 3 or self.sizes.stored_windows < 1:
            raise ValueError(f"too few windows in {self.sizes}")
        self.times = ctx.split_indices["test"]
        if self.times.min() < self.sizes.present_windows * ctx.history:
            raise ValueError("a test time has too short a history")
        other = next(
            i for i in range(ctx.spec.dim) if i != ctx.spec.observed_index
        )
        column = ctx.eval_states[:, other]
        self.second = (other, float(column.mean()), float(column.std()))
        self.starts = make_window_starts(self.setup.estimator)
        self.lead = make_lead(ctx, self.setup.model_step, self.horizon)

    @property
    def ctx(self) -> SystemContext:
        """Return the system context."""
        return self.setup.ctx

    def window(self, windows: int, second: bool = False) -> WindowKernels:
        """Return the compiled functions of one window."""
        key = (windows, second)
        if key not in self._kernels:
            plan = window_readings(
                self.ctx, windows, self.second if second else None
            )
            self._kernels[key] = make_window_kernels(
                self.ctx, self.setup.model_step, plan
            )
        return self._kernels[key]

    def readings(self, times: np.ndarray, windows: int) -> np.ndarray:
        """Return noise-free readings of the evaluation orbit, newest first."""
        count = windows * (self.ctx.embed_dim - 1) + 1
        return delay_vectors(self.ctx.eval_clean, times, self.ctx.delay, count)

    def guess(self, inputs: np.ndarray) -> np.ndarray:
        """Return whitened window-start states of delay vectors ``(n, D)``."""
        return self.ctx.whiten_states(in_batches(self.starts, inputs))


def in_batches(function: Callable, *inputs: np.ndarray) -> np.ndarray:
    """Call a batch function on parts of its inputs, and join the results."""
    return np.concatenate(
        [
            np.asarray(function(*(v[k : k + FIT_BATCH] for v in inputs)))
            for k in range(0, len(inputs[0]), FIT_BATCH)
        ]
    )


def fit_history(bench: Bench, readings: np.ndarray, windows: int) -> np.ndarray:
    """Fit the state at the start of several delay windows.

    The first fit uses the oldest window only. Each later fit adds the next
    window and starts from the fit before it. Thus the longest fit starts near
    its minimum, although the error of a long forecast grows fast.

    ``readings`` are newest first, ``(n, windows (D - 1) + 1)``. The result is
    whitened, ``(n, m)``.
    """
    step = bench.ctx.embed_dim - 1
    state = bench.guess(readings[:, (windows - 1) * step :])
    for used in range(1, windows + 1):
        kernels = bench.window(used)
        part = readings[:, (windows - used) * step :]
        state = in_batches(lambda x, u: kernels.fit(x, u)[0], part, state)
    return state


def predict_errors(bench: Bench) -> dict[str, np.ndarray]:
    """Predict the error of both forecasts after each repair.

    The ``guess`` predictions use one noisy record and the equations. Their
    noise is independent of the noise of the measured forecasts. The ``exact``
    predictions use the true states, as a reference. The ``random`` predictions
    are the control that gives each starting error a random direction.

    Returns
    -------
    dict[str, np.ndarray]
        ``physics_<kind>_<repair>`` and ``data_<kind>_<repair>``, each
        ``(n,)``. The repair ``base`` is the forecast before a repair.
    """
    ctx, sizes, times = bench.ctx, bench.sizes, bench.times
    noise, span = bench.setup.noise, ctx.history
    windows = sizes.present_windows
    clean = bench.readings(times, windows)
    unit = bench.rng("diagnosis").standard_normal(clean.shape)
    oldest = fit_history(bench, clean + noise * unit, windows)
    before = in_batches(bench.window(windows - 2).advance, oldest)
    first = in_batches(bench.window(windows - 1).advance, oldest)
    truth = {
        "before": ctx.whiten_states(ctx.eval_states[times - 2 * span]),
        "first": ctx.whiten_states(ctx.eval_states[times - span]),
        "now": ctx.whiten_states(ctx.eval_states[times]),
    }
    now = in_batches(bench.window(1).advance, first)
    indices = ctx.library_admissible(sizes.library, bench.horizon)
    exact_store = (
        delay_vectors(ctx.library_clean, indices, ctx.delay, ctx.embed_dim),
        ctx.whiten_states(ctx.library_states[indices]),
    )
    kinds = {
        "guess": (before, first, now, clean_stored(bench, indices)),
        "exact": (truth["before"], truth["first"], truth["now"], exact_store),
    }
    arrays = {"state_error": np.linalg.norm(now - truth["now"], axis=1)}
    steps = follow(list(kinds.items()), "prediction by kind", list(kinds))
    for kind, (early, start, present, store) in steps:
        gradient = in_batches(bench.lead[1], present)
        vectors = in_batches(bench.window(1).readings, start)
        for directed in (True, False):
            if not directed and kind == "exact":
                continue
            label = kind if directed else "random"
            physics = predict_physics(bench, early, start, gradient, directed)
            near = find_neighborhood(
                store, (vectors, present), gradient, directed=directed
            )
            data = predict_data(bench, near, label)
            arrays |= {f"physics_{label}_{k}": v for k, v in physics.items()}
            arrays |= {f"data_{label}_{k}": v for k, v in data.items()}
    return arrays


def clean_stored(
    bench: Bench, indices: np.ndarray
) -> tuple[np.ndarray, np.ndarray]:
    """Fit the equations to the noisy record around each stored moment.

    A stored moment lies in the past, so the fit also uses the readings after
    it. A moment near the start of the record moves later, to the first moment
    that has enough readings before it.

    Returns
    -------
    tuple[np.ndarray, np.ndarray]
        Noise-free delay vectors ``(L, D)`` and whitened states ``(L, m)`` of
        the fits.
    """
    ctx, side = bench.ctx, bench.sizes.stored_windows
    series = ctx.library_clean + bench.setup.noise * ctx.library_unit_noise
    moments = np.maximum(indices, side * ctx.history)
    count = 2 * side * (ctx.embed_dim - 1) + 1
    readings = delay_vectors(
        series, moments + side * ctx.history, ctx.delay, count
    )
    oldest = fit_history(bench, readings, 2 * side)
    start = oldest
    if side > 1:
        start = in_batches(bench.window(side - 1).advance, oldest)
    kernels = bench.window(1)
    return (
        in_batches(kernels.readings, start),
        in_batches(kernels.advance, start),
    )


def predict_physics(
    bench: Bench,
    early: np.ndarray,
    start: np.ndarray,
    gradient: np.ndarray,
    directed: bool,
) -> dict[str, np.ndarray]:
    """Return the first-order error of PLP before and after each repair.

    ``early`` and ``start`` are the whitened states at two delay windows and at
    one delay window before the present.
    """

    def predict(kernels: WindowKernels, state: np.ndarray) -> np.ndarray:
        """Return the error of one window at the noise of the study."""
        error = in_batches(kernels.error, state)
        return bench.setup.noise * physics_error(gradient, error, directed)

    base = predict(bench.window(1), start)
    return {
        "base": base,
        "window": predict(bench.window(2), early),
        "sensor": predict(bench.window(1, second=True), start),
        "quiet": bench.sizes.quieter * base,
    }


def predict_data(
    bench: Bench, near: Neighborhood, label: str
) -> dict[str, np.ndarray]:
    """Return the rehearsed error of CP before and after each repair."""
    noise, sizes = bench.setup.noise, bench.sizes
    plans = {
        "base": (noise, 1.0),
        "more": (noise, float(sizes.growth)),
        "quiet": (sizes.quieter * noise, 1.0),
    }
    return {
        repair: rehearse_search(
            near, level, bench.rng(f"rehearsal-{label}-{repair}"), growth
        )
        for repair, (level, growth) in plans.items()
    }


def measure_errors(
    bench: Bench, draws: int
) -> tuple[dict[str, np.ndarray], dict[str, int]]:
    """Apply every repair and measure the error of both forecasts.

    All repairs share the noise of the readings that they have in common. The
    results are those of ``measure_physics`` and ``measure_data`` together.
    """
    physics, counts = measure_physics(bench, draws)
    return physics | measure_data(bench, draws), counts


def noisy_queries(bench: Bench, draws: int) -> tuple[np.ndarray, np.ndarray]:
    """Return two windows of clean readings and their unit noise.

    The shapes are ``(n, 1, R)`` and ``(n, draws, R)``. Each call returns the
    same noise, so all forecasts and repairs share it.
    """
    clean = bench.readings(bench.times, 2)[:, None]
    shape = (len(clean), draws, clean.shape[2])
    return clean, bench.rng("forecast").standard_normal(shape)


def score_draws(bench: Bench, forecast: np.ndarray) -> np.ndarray:
    """Return the root-mean-square error of each moment over the draws.

    Wrong equations can carry a badly fitted state to infinity. The mean of the
    signal, 0 in its normalized units, replaces such a forecast, because nobody
    would use it. The callers count these forecasts.
    """
    forecast = np.where(np.isfinite(forecast), forecast, 0.0)
    truth = bench.ctx.eval_clean[bench.times + bench.horizon]
    gap = forecast.reshape(len(truth), -1) - truth[:, None]
    with np.errstate(over="ignore"):
        error = np.sqrt(np.mean(gap**2, axis=1))
    # A finite forecast can be too large to square. Scale those rows first.
    huge = np.isinf(error)
    scale = np.abs(gap[huge]).max(axis=1)
    part = gap[huge] / scale[:, None]
    error[huge] = scale * np.sqrt(np.mean(part**2, axis=1))
    return error


def measure_physics(
    bench: Bench, draws: int
) -> tuple[dict[str, np.ndarray], dict[str, int]]:
    """Measure the error of PLP before and after each repair.

    Returns
    -------
    tuple[dict[str, np.ndarray], dict[str, int]]
        ``physics_error_<repair>``, the root-mean-square error over the draws,
        each ``(n,)``. The counts are those of the fits before a repair: all
        fits and the poor ones. The last count has the forecasts that are not
        finite, over all repairs.
    """
    ctx, noise = bench.ctx, bench.setup.noise
    size = ctx.embed_dim
    clean, unit = noisy_queries(bench, draws)
    count = len(clean)
    index, mean, scale = bench.second
    offsets = bench.times[:, None] - ctx.delay * np.arange(size)
    other = (ctx.eval_states[offsets, index] - mean) / scale
    other_unit = bench.rng("sensor").standard_normal((count, draws, size))

    def physics(
        windows: int, second: bool, readings: np.ndarray, guess: np.ndarray
    ) -> tuple[np.ndarray, np.ndarray]:
        """Fit, forecast, and return the error and the cost of the fits."""
        kernels = bench.window(windows, second)
        flat = readings.reshape(count * draws, -1)

        def forecast(x: jnp.ndarray, u: jnp.ndarray) -> np.ndarray:
            """Return the forecast and the cost of some fits, ``(b, 2)``."""
            state, cost = kernels.fit(x, u)
            ahead = bench.lead[0](kernels.advance(state))
            return np.column_stack([ahead, cost])

        found = in_batches(forecast, flat, guess)
        lost.append(np.sum(~np.isfinite(found[:, 0])))
        return score_draws(bench, found[:, 0]), found

    base = clean + noise * unit
    calm = (clean + bench.sizes.quieter * noise * unit)[:, :, :size]
    flat = base.reshape(count * draws, -1)
    newest = bench.guess(flat[:, :size])
    both = np.concatenate(
        [base[:, :, :size], other[:, None] + noise * other_unit], axis=2
    )
    errors, lost = {}, []
    errors["base"], found = physics(1, False, base[:, :, :size], newest)
    errors["window"], _ = physics(
        2, False, base, bench.guess(flat[:, size - 1 :])
    )
    errors["sensor"], _ = physics(1, True, both, newest)
    errors["quiet"], _ = physics(
        1, False, calm, bench.guess(calm.reshape(count * draws, -1))
    )
    limit = noise**2 * gof_threshold(size - ctx.spec.dim)
    counts = {
        "fits": len(found),
        "poor_fits": int(np.sum(~(found[:, 1] <= limit))),
        "bad_forecasts": int(np.sum(lost)),
    }
    return {f"physics_error_{k}": v for k, v in errors.items()}, counts


def measure_data(bench: Bench, draws: int) -> dict[str, np.ndarray]:
    """Measure the error of CP before and after each repair.

    Returns
    -------
    dict[str, np.ndarray]
        ``data_error_<repair>``, the root-mean-square error over the draws,
        each ``(n,)``. The repair ``other`` is the control: a different record
        of the same length.
    """
    ctx, noise, sizes = bench.ctx, bench.setup.noise, bench.sizes
    size = ctx.embed_dim
    clean, unit = noisy_queries(bench, draws)
    longest = sizes.growth * sizes.library
    record = ctx.library_admissible(sizes.record, bench.horizon)
    plans = {
        "base": (record[: sizes.library], noise),
        "more": (record[:longest], noise),
        "quiet": (record[: sizes.library], sizes.quieter * noise),
        "other": (record[longest:], noise),
    }
    arrays = {}
    steps = follow(list(plans.items()), "analog repairs", list(plans))
    for repair, (indices, level) in steps:
        series = ctx.library_clean + level * ctx.library_unit_noise
        library = AnalogLibrary.from_series(series, indices, ctx)
        query = (clean + level * unit)[:, :, :size].reshape(-1, size)
        copied = library.query(query, 1)[0][:, 0]
        arrays[f"data_error_{repair}"] = score_draws(
            bench, series[copied + bench.horizon]
        )
    return arrays
