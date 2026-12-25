"""Choose the length of the window of readings, and measure if it is right.

With right equations a longer window lowers the error from the noise. With
wrong equations it can raise the error, because the fit must follow equations
that drift away from the system. The method decides from past forecasts, and
it is not told whether the equations are wrong.

* ``past``: one length for all moments, the one whose past forecasts missed
  least.
* ``moment``: a length for each moment. The method leaves the past choice only
  if it predicts a clearly smaller error.
"""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass

import numpy as np

from lpc.causes.hindcast import (
    adapt_setting,
    best_on_past,
    mean_miss,
    systematic_square,
)
from lpc.causes.windows import physics_error
from lpcstudy.causes.equations import EquationTest, rehearse_forecasts
from lpcstudy.causes.judge import MARGIN, decide
from lpcstudy.causes.measure import (
    Bench,
    fit_history,
    in_batches,
    score_draws,
)
from lpcstudy.progress import follow
from lpcstudy.statistics.bootstrap import bootstrap_values
from lpcstudy.statistics.verdicts import combine_verdicts


@dataclass(frozen=True)
class LengthTest:
    """Hold the design of the check of the window length."""

    windows: tuple[int, ...] = (1, 2, 3, 4)
    """Lengths, in delay windows, in increasing order."""

    def __post_init__(self) -> None:
        """Refuse a list that is too short or not in order.

        Raises
        ------
        ValueError
            If there are fewer than two lengths, or if they do not increase.
        """
        ordered = tuple(sorted(set(self.windows)))
        if len(ordered) < 2 or ordered != self.windows or ordered[0] < 1:
            raise ValueError(f"need increasing lengths, got {self.windows}")


def read_windows(bench: Bench, longest: int, purpose: str, draws: int):
    """Return noisy readings of the present moments, ``(n, draws, R)``."""
    clean = bench.readings(bench.times, longest)[:, None]
    shape = (len(clean), draws, clean.shape[2])
    unit = bench.rng(purpose).standard_normal(shape)
    return clean + bench.setup.noise * unit


def predict_lengths(
    benches: list[Bench], test: LengthTest, equations: EquationTest
) -> dict[str, np.ndarray]:
    """Predict the error of each length, and choose one.

    Returns
    -------
    dict[str, np.ndarray]
        ``predicted``, ``(n, levels, k)``. ``past``, ``(levels,)``, and
        ``moment``, ``(n, levels)``, are columns of the chosen lengths.
        ``lost_past``, ``(levels, k)``, counts the stored moments whose
        forecast is not finite (``PastMisses``).
    """
    predicted, past, moment, lost = [], [], [], []
    longest = test.windows[-1]
    for bench in follow(benches, "prediction by level"):
        noise, step = bench.setup.noise, bench.ctx.embed_dim - 1
        seen = read_windows(bench, longest, "diagnosis", 1)[:, 0]
        columns, misses, failed = [], [], []
        for windows in test.windows:
            kernels = bench.window(windows)
            part = seen[:, : windows * step + 1]
            start = fit_history(bench, part, windows)
            now = in_batches(kernels.advance, start)
            gradient = in_batches(bench.lead[1], now)
            error = in_batches(kernels.error, start)
            record = rehearse_forecasts(bench, windows, longest)
            mean, variance = mean_miss(record, now, equations.neighbors)
            square = systematic_square(mean, variance, equations.threshold)
            spread = noise * physics_error(gradient, error)
            columns.append(np.sqrt(square + spread**2))
            misses.append(record.misses)
            failed.append(np.sum(~record.usable))
        predicted.append(np.stack(columns, axis=1))
        lost.append(failed)
        past.append(best_on_past(np.stack(misses, axis=1)))
        moment.append(adapt_setting(predicted[-1], past[-1], MARGIN))
    return {
        "predicted": np.stack(predicted, axis=1),
        "past": np.array(past),
        "moment": np.stack(moment, axis=1),
        "lost_past": np.array(lost),
    }


def measure_lengths(
    benches: list[Bench], test: LengthTest, draws: int
) -> dict[str, np.ndarray]:
    """Measure the error of each length.

    Returns
    -------
    dict[str, np.ndarray]
        ``error``, the root-mean-square error over the draws,
        ``(n, levels, k)``, and ``lost``, the number of forecasts that are
        not finite (``score_draws`` replaces them), ``(levels, k)``.
    """
    levels, lost = [], []
    for bench in follow(benches, "forecasts by level"):
        seen = read_windows(bench, test.windows[-1], "forecast", draws)
        columns, failed = [], []
        for windows in test.windows:
            count = windows * (bench.ctx.embed_dim - 1) + 1
            flat = seen[:, :, :count].reshape(-1, count)
            start = fit_history(bench, flat, windows)
            now = in_batches(bench.window(windows).advance, start)
            ahead = in_batches(bench.lead[0], now)
            failed.append(np.sum(~np.isfinite(ahead)))
            columns.append(score_draws(bench, ahead))
        levels.append(np.stack(columns, axis=1))
        lost.append(failed)
    return {"error": np.stack(levels, axis=1), "lost": np.array(lost)}


def judge_lengths(
    arrays: dict[str, np.ndarray],
    seed_rng: Callable[[], np.random.Generator],
    resamples: int,
    block: int,
    level: float = 0.95,
) -> dict:
    """Judge both choices of the length for one system and seed.

    All values are the mean over the moments of the logarithm of an error
    ratio, and below 0 the choice is better.

    * ``moment_length`` (claim W5): the choice for each moment against the past
      choice, over the levels with wrong equations.
    * ``past_length`` (claim W6): the past choice against always the longest
      and always the shortest length, over all levels. Both must be better.

    Parameters
    ----------
    arrays : dict[str, np.ndarray]
        Output of ``predict_lengths``, and ``error`` from ``measure_lengths``.
        The first level has the right equations.
    seed_rng, resamples, block, level
        As in ``judge_causes``.
    """
    logs = np.log(arrays["error"])
    total, levels, count = logs.shape
    past = np.stack([logs[:, k, arrays["past"][k]] for k in range(levels)], 1)
    chosen = np.take_along_axis(logs, arrays["moment"][:, :, None], 2)[:, :, 0]
    gaps = np.column_stack(
        [
            np.mean(chosen[:, 1:] - past[:, 1:], axis=1),
            np.mean(past - logs[:, :, -1], axis=1),
            np.mean(past - logs[:, :, 0], axis=1),
        ]
    )
    point, draws = bootstrap_values(
        lambda index: gaps[index].mean(axis=0),
        total,
        resamples,
        block,
        seed_rng(),
    )
    parts = [
        decide("log_length_ratio", point[k], draws[:, k], total, level)
        for k in range(3)
    ]
    return {
        "moment_length": parts[0],
        "past_length": {
            "verdict": combine_verdicts(p["verdict"] for p in parts[1:]),
            "against_longest": parts[1],
            "against_shortest": parts[2],
            "past": arrays["past"].tolist(),
            "hindsight": np.argmin(logs.mean(axis=0), axis=1).tolist(),
            "geometric_mean_error": np.exp(logs.mean(axis=0)).tolist(),
        },
    }
