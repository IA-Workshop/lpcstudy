"""Judge how often the named cause is the right one."""

from __future__ import annotations

from collections.abc import Callable

import numpy as np

from lpc.causes.naming import CANNOT_TELL, best_repair
from lpcstudy.causes.measure import DATA_REPAIRS, PHYSICS_REPAIRS
from lpcstudy.statistics.bootstrap import bootstrap_values
from lpcstudy.statistics.intervals import percentile_interval
from lpcstudy.statistics.verdicts import combine_verdicts, criterion_verdict

INF = float("inf")
MARGIN: float = 1.25
"""The second best repair must be worse by more than this factor."""

LEAST_ANSWERED: float = 0.25
"""Least share of the moments at which the method must give an answer."""

BANDS: dict[str, tuple[float, float]] = {
    "accuracy": (0.75, INF),
    "gain_over_single": (0.0, INF),
    "gain_over_random": (0.0, INF),
    "log_more_over_other": (-INF, 0.0),
    "false_alarm": (-INF, 0.10),
    "gain_over_rule": (0.0, INF),
    "log_error_over_rule": (-INF, 0.0),
    "names_kept": (-0.01, INF),
    "log_error_kept": (-INF, float(np.log(1.02))),
    "log_length_ratio": (-INF, 0.0),
}
"""The band in which each statistic passes."""

REPAIRS: dict[str, tuple[str, ...]] = {
    "physics": PHYSICS_REPAIRS,
    "data": DATA_REPAIRS,
}


def judge_causes(
    arrays: dict[str, np.ndarray],
    seed_rng: Callable[[], np.random.Generator],
    resamples: int,
    block: int,
    level: float = 0.95,
) -> dict:
    """Judge the names of one system and seed.

    * ``physics`` and ``data`` are the claims. A claim passes if the accuracy
      is above 0.75, if it is above the accuracy of the best single name, and
      if at least a quarter of the moments get an answer. The best single name
      is chosen after the results are known, which makes the test harder.
    * ``physics_direction`` and ``data_direction`` are controls: at the same
      moments, the names are right more often than names from a starting error
      with a random direction.
    * ``other_record`` is a control: at the moments named *more*, the longer
      record lowers the error more than a different record of the old length.

    Parameters
    ----------
    arrays : dict[str, np.ndarray]
        Output of ``predict_errors`` and ``measure_errors``.
    seed_rng : Callable[[], np.random.Generator]
        Makes a new generator with the same state, so that all statistics
        share the resamples.
    resamples, block : int
        Number of bootstrap resamples and block length (moments).
    level : float, optional
        Confidence level.
    """
    cells: dict[str, dict] = {}
    for side, repairs in REPAIRS.items():
        measured = stack(arrays, f"{side}_error", repairs)
        names = best_repair(stack(arrays, f"{side}_guess", repairs), MARGIN)
        # The control must answer where the names do, so it needs no margin.
        random = best_repair(stack(arrays, f"{side}_random", repairs), 1.0)
        exact = best_repair(stack(arrays, f"{side}_exact", repairs), MARGIN)
        right = np.argmin(measured, axis=1)

        def statistics(
            index: np.ndarray, names=names, random=random, right=right
        ) -> np.ndarray:
            """Return the accuracy and its two differences."""
            told = names[index] != CANNOT_TELL
            if not told.any():
                return np.full(3, np.nan)
            truth = right[index][told]
            accuracy = np.mean(names[index][told] == truth)
            single = np.bincount(truth).max() / len(truth)
            control = np.mean(random[index][told] == truth)
            return np.array([accuracy, accuracy - single, accuracy - control])

        total = len(names)
        point, draws = bootstrap_values(
            statistics, total, resamples, block, seed_rng()
        )
        labels = ("accuracy", "gain_over_single", "gain_over_random")
        parts = {
            label: decide(label, point[k], draws[:, k], total, level)
            for k, label in enumerate(labels)
        }
        answered = float(np.mean(names != CANNOT_TELL))
        verdict = combine_verdicts(
            parts[label]["verdict"] for label in labels[:2]
        )
        cells[side] = {
            "verdict": verdict if answered >= LEAST_ANSWERED else "fail",
            "answered": answered,
            "accuracy": parts["accuracy"],
            "gain_over_single": parts["gain_over_single"],
            "accuracy_exact": accuracy_of(exact, right),
            "named": count_names(names, repairs),
            "right": count_names(right[names != CANNOT_TELL], repairs),
        }
        cells[f"{side}_direction"] = parts["gain_over_random"]
        if side == "data":
            cells["other_record"] = judge_other(
                arrays, names, seed_rng(), resamples, block, level
            )
    return cells


def judge_other(
    arrays: dict[str, np.ndarray],
    names: np.ndarray,
    rng: np.random.Generator,
    resamples: int,
    block: int,
    level: float,
) -> dict:
    """Compare the longer record with a different record of the old length."""
    ratio = np.log(arrays["data_error_more"] / arrays["data_error_other"])
    chosen = names == DATA_REPAIRS.index("more")

    def statistic(index: np.ndarray) -> float:
        """Return the mean log ratio over the moments named *more*."""
        part = ratio[index][chosen[index]]
        return float(np.mean(part)) if len(part) else np.nan

    point, draws = bootstrap_values(
        statistic, len(names), resamples, block, rng
    )
    return decide("log_more_over_other", point, draws, int(chosen.sum()), level)


def decide(
    label: str, point: float, draws: np.ndarray, count: int, level: float
) -> dict:
    """Return the verdict, the estimate and the interval of one statistic."""
    lower, upper, failed = percentile_interval(draws, level)
    verdict, reason = criterion_verdict(
        point, lower, upper, BANDS[label], (False, False), n_states=count
    )
    return {
        "verdict": verdict,
        "reason": reason,
        "estimate": float(point),
        "interval": [lower, upper],
        "failed_resamples": failed,
    }


def stack(
    arrays: dict[str, np.ndarray], label: str, repairs: tuple[str, ...]
) -> np.ndarray:
    """Return the arrays of some repairs as columns, ``(n, k)``."""
    return np.column_stack([arrays[f"{label}_{name}"] for name in repairs])


def accuracy_of(names: np.ndarray, right: np.ndarray) -> float | None:
    """Return the share of right names among the answers."""
    told = names != CANNOT_TELL
    return float(np.mean(names[told] == right[told])) if told.any() else None


def count_names(names: np.ndarray, repairs: tuple[str, ...]) -> dict[str, int]:
    """Count each name, and the moments without an answer."""
    counts = {name: int(np.sum(names == k)) for k, name in enumerate(repairs)}
    return counts | {"cannot_tell": int(np.sum(names == CANNOT_TELL))}
