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


ALARM_EXCESS: float = 0.4
"""Excess spread of a record above which the two-step rule blames the
equations. The review of 2026-12-25 used the median 0.8 of the standardized
miss, which is an excess of 0.41."""

WORST_SHARE: float = 0.25
"""Share of the moments with the largest errors in the score of the worst."""


def judge_equations(
    arrays: dict[str, np.ndarray],
    seed_rng: Callable[[], np.random.Generator],
    resamples: int,
    block: int,
    groups: list[str],
    level: float = 0.95,
    alarm: float = ALARM_EXCESS,
) -> dict:
    """Judge the names of one system and seed with wrong equations.

    Each group of cases has the same weight, and so does each answer in it.

    * ``wrong_equations`` (claim E1): the accuracy is above 0.75 and above that
      of the best single name for all cases, and at least a quarter of the
      moments get an answer.
    * ``false_alarm`` (claim E2): with the right equations, less than a tenth
      of the answers blame the equations.
    * ``two_step_names`` and ``two_step_error`` (claim E3): the names are right
      more often than those of the two-step rule, and the error after the named
      repair is smaller (mean log ratio), at the moments with an answer. The
      rule tests the whole record one time. It always blames the equations if
      they fail, and otherwise uses the names from the noise alone.

    * ``never_worse`` (claim N1): against the same rule, the names lose less
      than 1 percentage point, and the error grows by less than 2%. The owner
      chose this claim on 2026-12-26, before a run on a new seed. Claim N2,
      better names, is ``two_step_names``.

    ``groups`` in the first claim reports each group without a verdict
    (``describe_group``). The resamples draw moments, so the cases of a moment
    stay together.

    Parameters
    ----------
    arrays : dict[str, np.ndarray]
        Output of ``predict_repairs`` and ``measure_repairs``. The first
        column has the right equations.
    seed_rng, resamples, block, level
        As in ``judge_causes``.
    groups : list[str]
        Group of each column.
    alarm : float, optional
        Excess above which the two-step rule blames the equations. The verdicts
        use the default. Other values show how much they depend on it.
    """
    logs = np.log(columns(arrays, "error"))
    right = np.argmin(logs, axis=2)
    names, rule = name_cases(arrays, "guess"), two_step_names(arrays, alarm)
    told = names != CANNOT_TELL
    kinds = list(dict.fromkeys(groups))
    member = [np.array(groups) == kind for kind in kinds]
    gap = error_after(logs, names) - error_after(logs, rule)

    def statistics(index: np.ndarray) -> np.ndarray:
        """Return the values of the claims."""
        rows = np.zeros((len(kinds), 3))
        shares = np.zeros((len(kinds), len(EQUATION_REPAIRS)))
        for k, chosen in enumerate(member):
            use = told[index][:, chosen]
            if not use.any():
                return np.full(5, np.nan)
            truth = right[index][:, chosen][use]
            hit = names[index][:, chosen][use] == truth
            other = rule[index][:, chosen][use] == truth
            rows[k] = (
                hit.mean(),
                hit.mean() - other.mean(),
                gap[index][:, chosen][use].mean(),
            )
            shares[k] = np.bincount(truth, minlength=shares.shape[1])
            shares[k] /= len(truth)
        accuracy, gain, error = rows.mean(axis=0)
        first = names[index][:, 0][told[index][:, 0]]
        alarm = np.mean(first == EQUATIONS)
        single = shares.mean(axis=0).max()
        return np.array([accuracy, accuracy - single, alarm, gain, error])

    total = len(names)
    point, draws = bootstrap_values(
        statistics, total, resamples, block, seed_rng()
    )
    labels = (
        "accuracy",
        "gain_over_single",
        "false_alarm",
        "gain_over_rule",
        "log_error_over_rule",
    )
    parts = {
        label: decide(label, point[k], draws[:, k], total, level)
        for k, label in enumerate(labels)
    }
    kept = {
        "names": decide("names_kept", point[3], draws[:, 3], total, level),
        "error": decide("log_error_kept", point[4], draws[:, 4], total, level),
    }
    answered = float(np.mean([told[:, chosen].mean() for chosen in member]))
    verdict = combine_verdicts(parts[label]["verdict"] for label in labels[:2])
    simple = (names == EQUATIONS) == (right == EQUATIONS)
    return {
        "wrong_equations": {
            "verdict": verdict if answered >= LEAST_ANSWERED else "fail",
            "answered": answered,
            "accuracy": parts["accuracy"],
            "gain_over_single": parts["gain_over_single"],
            **{
                f"accuracy_{label}": accuracy_of(
                    name_cases(arrays, label), right
                )
                for label in ("nearest", "tested", "plain")
                if f"{label}_equations" in arrays
            },
            "equations_or_readings": share(simple, told),
            "groups": {
                kind: describe_group(
                    names[:, chosen],
                    rule[:, chosen],
                    logs[:, chosen],
                    np.log(arrays["error_base"][:, chosen]),
                )
                for kind, chosen in zip(kinds, member, strict=True)
            },
        },
        "false_alarm": parts["false_alarm"],
        "two_step_names": parts["gain_over_rule"],
        "two_step_error": parts["log_error_over_rule"],
        "never_worse": {
            "verdict": combine_verdicts(p["verdict"] for p in kept.values()),
            **kept,
        },
    }


def columns(arrays: dict[str, np.ndarray], label: str) -> np.ndarray:
    """Return the arrays of all repairs, ``(n, cases, repairs)``."""
    return np.stack([arrays[f"{label}_{k}"] for k in EQUATION_REPAIRS], axis=2)


def name_cases(arrays: dict[str, np.ndarray], label: str) -> np.ndarray:
    """Return the name of each moment and case, ``(n, cases)``."""
    table = columns(arrays, label)
    flat = table.reshape(-1, table.shape[2])
    return best_repair(flat, MARGIN).reshape(table.shape[:2])


def two_step_names(
    arrays: dict[str, np.ndarray], alarm: float = ALARM_EXCESS
) -> np.ndarray:
    """Return the names of the two-step rule, ``(n, cases)``.

    The rule always gives an answer. Without an alarm it chooses among the
    repairs of the readings.
    """
    quiet = np.argmin(columns(arrays, "noise")[:, :, :EQUATIONS], axis=2)
    return np.where(arrays["excess"] > alarm, EQUATIONS, quiet)


def error_after(logs: np.ndarray, names: np.ndarray) -> np.ndarray:
    """Return the log error after the named repair. Without a name use 0."""
    chosen = np.maximum(names, 0)[:, :, None]
    return np.take_along_axis(logs, chosen, axis=2)[:, :, 0]


def score_names(names: np.ndarray, right: np.ndarray) -> tuple[float, float]:
    """Return the accuracy, and its gain over the best single name."""
    told = names != CANNOT_TELL
    if not told.any():
        return np.nan, np.nan
    truth = right[told]
    accuracy = float(np.mean(names[told] == truth))
    return accuracy, accuracy - np.bincount(truth).max() / len(truth)


def describe_group(
    names: np.ndarray, rule: np.ndarray, logs: np.ndarray, base: np.ndarray
) -> dict:
    """Return the scores of one group of cases, without a verdict.

    All shares are over the moments with an answer. ``best_single`` is the
    accuracy of the best single name in this group alone. ``regret`` is the
    mean log ratio of the error after the named repair and after the best one,
    with the same value for the two-step rule. ``worst`` repeats the first
    three scores for the quarter of the moments with the largest error before
    a repair, ``base`` (log).
    """
    told = names != CANNOT_TELL
    if not told.any():
        return {"answered": 0.0}
    right, least = np.argmin(logs, axis=2), np.min(logs, axis=2)
    large = base >= np.quantile(base, 1.0 - WORST_SHARE, axis=0)

    def score(use: np.ndarray) -> dict:
        """Return the accuracy of the method and of its two opponents."""
        if not use.any():
            return {"answers": 0}
        accuracy, gain = score_names(names[use], right[use])
        return {
            "answers": int(use.sum()),
            "accuracy": accuracy,
            "best_single": accuracy - gain,
            "two_step": float(np.mean(rule[use] == right[use])),
        }

    return score(told) | {
        "answered": float(told.mean()),
        "regret": float(np.mean((error_after(logs, names) - least)[told])),
        "regret_two_step": float(
            np.mean((error_after(logs, rule) - least)[told])
        ),
        "detected": share(names == EQUATIONS, told & (right == EQUATIONS)),
        "worst": score(told & large),
        "named": count_names(names, EQUATION_REPAIRS),
        "right": count_names(right[told], EQUATION_REPAIRS),
    }


def share(values: np.ndarray, chosen: np.ndarray) -> float | None:
    """Return the share of true values among the chosen, or None."""
    return float(np.mean(values[chosen])) if chosen.any() else None
