"""Judge how often the method blames the equations, and if it is right."""

from __future__ import annotations

from collections.abc import Callable

import numpy as np

from lpc.causes.naming import CANNOT_TELL, best_repair
from lpcstudy.causes.equations import EQUATION_REPAIRS
from lpcstudy.causes.judge import (
    LEAST_ANSWERED,
    MARGIN,
    accuracy_of,
    count_names,
    decide,
)
from lpcstudy.statistics.bootstrap import bootstrap_values
from lpcstudy.statistics.verdicts import combine_verdicts

EQUATIONS: int = EQUATION_REPAIRS.index("equations")
"""Column of the repair of the equations."""


def judge_equations(
    arrays: dict[str, np.ndarray],
    seed_rng: Callable[[], np.random.Generator],
    resamples: int,
    block: int,
    level: float = 0.95,
) -> dict:
    """Judge the names of one system and seed with wrong equations.

    * ``wrong_equations`` (claim E1) pools all levels with equal weight. It has
      the rules of the claims in ``judge_causes``.
    * ``false_alarm`` (claim E2) passes if, with the right equations, less than
      a tenth of the answers blame the equations.

    The resamples draw moments, so the levels of a moment stay together. The
    first claim also reports values without a verdict: ``accuracy_plain`` of
    the baseline without the noise test, ``equations_or_readings`` for the
    simpler question, and for each level the accuracy, that of the best single
    name, and the share of the moments limited by the equations that the
    answers find.

    Parameters
    ----------
    arrays : dict[str, np.ndarray]
        Output of ``predict_repairs`` and ``measure_repairs``. The first
        column has the right equations.
    seed_rng, resamples, block, level
        As in ``judge_causes``.
    """
    right = np.argmin(columns(arrays, "error"), axis=2)
    names = name_levels(arrays, "guess")
    plain = name_levels(arrays, "plain")

    def statistics(index: np.ndarray) -> np.ndarray:
        """Return the accuracy, its gain, and the share of false alarms."""
        chosen, truth = names[index], right[index]
        first = chosen[:, 0][chosen[:, 0] != CANNOT_TELL]
        alarm = np.mean(first == EQUATIONS) if len(first) else np.nan
        return np.array([*score_names(chosen, truth), alarm])

    total = len(names)
    point, draws = bootstrap_values(
        statistics, total, resamples, block, seed_rng()
    )
    labels = ("accuracy", "gain_over_single", "false_alarm")
    parts = {
        label: decide(label, point[k], draws[:, k], total, level)
        for k, label in enumerate(labels)
    }
    told = names != CANNOT_TELL
    answered = float(np.mean(told))
    verdict = combine_verdicts(parts[label]["verdict"] for label in labels[:2])
    simple = (names == EQUATIONS) == (right == EQUATIONS)
    return {
        "wrong_equations": {
            "verdict": verdict if answered >= LEAST_ANSWERED else "fail",
            "answered": answered,
            "accuracy": parts["accuracy"],
            "gain_over_single": parts["gain_over_single"],
            "accuracy_plain": accuracy_of(plain, right),
            "equations_or_readings": share(simple, told),
            "levels": [
                describe_level(names[:, k], right[:, k])
                for k in range(names.shape[1])
            ],
        },
        "false_alarm": parts["false_alarm"],
    }


def columns(arrays: dict[str, np.ndarray], label: str) -> np.ndarray:
    """Return the arrays of all repairs, ``(n, levels, repairs)``."""
    return np.stack([arrays[f"{label}_{k}"] for k in EQUATION_REPAIRS], axis=2)


def name_levels(arrays: dict[str, np.ndarray], label: str) -> np.ndarray:
    """Return the name of each moment and level, ``(n, levels)``."""
    table = columns(arrays, label)
    flat = table.reshape(-1, table.shape[2])
    return best_repair(flat, MARGIN).reshape(table.shape[:2])


def score_names(names: np.ndarray, right: np.ndarray) -> tuple[float, float]:
    """Return the accuracy, and its gain over the best single name."""
    told = names != CANNOT_TELL
    if not told.any():
        return np.nan, np.nan
    truth = right[told]
    accuracy = float(np.mean(names[told] == truth))
    return accuracy, accuracy - np.bincount(truth).max() / len(truth)


def describe_level(names: np.ndarray, right: np.ndarray) -> dict:
    """Return the scores of one level, without a verdict."""
    told = names != CANNOT_TELL
    accuracy, gain = score_names(names, right)
    return {
        "accuracy": accuracy if told.any() else None,
        "best_single": accuracy - gain if told.any() else None,
        "detected": share(names == EQUATIONS, told & (right == EQUATIONS)),
        "named": count_names(names, EQUATION_REPAIRS),
        "right": count_names(right[told], EQUATION_REPAIRS),
    }


def share(values: np.ndarray, chosen: np.ndarray) -> float | None:
    """Return the share of true values among the chosen, or None."""
    return float(np.mean(values[chosen])) if chosen.any() else None
