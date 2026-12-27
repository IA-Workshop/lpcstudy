"""Test a naming rule that blames the equations less readily.

The present rule considers an error of the equations as soon as the excess
spread of the record is above 0 (``excess_spread``). In some development runs
the excess was small, the equations were wrong by 1%, and the rule blamed them
at almost every moment, although the noise was the larger part of the error.
The corrected rule considers the equations only above the alarm limit of the
two-step rule. At or below it, the rule compares the noise parts alone.

Both rules give the same names in every other case. Thus only the cases with a
small excess can decide between them.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from lpc.causes.naming import CANNOT_TELL
from lpcstudy.causes.equations import EQUATION_REPAIRS
from lpcstudy.causes.judge_equations import (
    ALARM_EXCESS,
    columns,
    error_after,
)
from lpcstudy.causes.worth import WORTH, decide_band, tabulate_cases
from lpcstudy.statistics.bootstrap import block_resample_indices

INF = float("inf")


@dataclass(frozen=True)
class RuleChange:
    """Hold what the correction changes in the cases with a small excess.

    ``n`` counts the moments and ``c`` these cases, of one system and seed.
    """

    system: str
    seed_id: str
    cases: np.ndarray
    """Column of each case in the run, ``(c,)``."""

    excess: np.ndarray
    """Excess spread of the record of each case, ``(c,)``."""

    change: np.ndarray
    """Log error after the corrected names minus that after the present ones,
    ``(n, c)``. Below 0 the correction is better."""

    accuracy: np.ndarray
    """Share of right answers of the present and the corrected rule, over the
    moments where each one answers, ``(2, c)``. NaN without an answer."""


def correct_predictions(
    arrays: dict[str, np.ndarray], limit: float = ALARM_EXCESS
) -> dict[str, np.ndarray]:
    """Return the arrays of a run with the predictions of the corrected rule.

    ``guess_<repair>`` becomes ``noise_<repair>`` in the cases whose excess is
    at most ``limit``. The inputs do not change.
    """
    quiet = arrays["excess"] <= limit
    return arrays | {
        f"guess_{name}": np.where(
            quiet, arrays[f"noise_{name}"], arrays[f"guess_{name}"]
        )
        for name in EQUATION_REPAIRS
    }


def choose_repairs(arrays: dict[str, np.ndarray]) -> np.ndarray:
    """Return the repair that a user of the rule applies, ``(n, cases)``.

    It is the name of the moment. Where the rule cannot tell, it is the fixed
    answer: the repair with the smallest mean predicted log error of the case.

    Raises
    ------
    ValueError
        If a case has no prediction at all.
    """
    table = tabulate_cases(arrays)
    if np.isnan(table.guess).all(axis=(0, 2)).any():
        raise ValueError("a case has no prediction")
    fixed = np.argmin(np.nanmean(table.guess, axis=0), axis=1)
    return np.where(table.names == CANNOT_TELL, fixed, table.names)


def compare_rules(
    arrays: dict[str, np.ndarray],
    system: str,
    seed_id: str,
    keep: np.ndarray,
    limit: float = ALARM_EXCESS,
) -> RuleChange:
    """Compare both rules in the cases with a small excess.

    ``keep`` is False for the cases to leave out, such as repeats, ``(cases,)``.
    """
    excess = arrays["excess"][0]
    cases = np.flatnonzero(keep & (excess > 0.0) & (excess <= limit))
    part = {
        name: values[:, cases]
        for name, values in arrays.items()
        if name == "excess" or name.startswith(("guess_", "noise_", "error_"))
    }
    new = correct_predictions(part, limit)
    logs = np.log(columns(part, "error"))
    right = np.argmin(logs, axis=2)
    errors, accuracy = [], np.full((2, len(cases)), np.nan)
    for k, rule in enumerate((part, new)):
        if not len(cases):
            errors.append(np.zeros(right.shape))
            continue
        errors.append(error_after(logs, choose_repairs(rule)))
        names = tabulate_cases(rule).names
        told = names != CANNOT_TELL
        hits = np.sum(told & (names == right), axis=0)
        count = told.sum(axis=0)
        accuracy[k, count > 0] = hits[count > 0] / count[count > 0]
    return RuleChange(
        system, seed_id, cases, excess[cases], errors[1] - errors[0], accuracy
    )


def judge_correction(
    runs: list[RuleChange],
    resamples: int,
    block: int,
    rng: np.random.Generator,
    level: float = 0.95,
) -> dict:
    """Judge the correction. All cases have the same weight.

    * ``helps`` (claim C1): the mean change over the cases of all systems is
      below 0.
    * ``no_harm`` (claim C2), for each system: the mean change over its cases
      is below ``WORTH``, an error that is 2% larger.

    A resample draws blocks of moments of each run, and then the cases. Thus
    the interval also covers the choice of the wrong models.

    Returns
    -------
    dict
        ``helps``, ``no_harm`` by system, and ``result``: "use the correction"
        if C1 passes and C2 fails nowhere, "keep the present rule" if a claim
        fails, and otherwise "undecided". A claim without cases is
        "inconclusive".

    Raises
    ------
    ValueError
        If there is no run, or if two runs have the same system and seed.
    """
    keys = [(run.system, run.seed_id) for run in runs]
    if not runs or len(set(keys)) < len(keys):
        raise ValueError(f"need runs with distinct system and seed: {keys}")
    owner = np.concatenate([[run.system] * len(run.cases) for run in runs])
    point = np.concatenate([run.change.mean(axis=0) for run in runs])
    means = np.concatenate(
        [
            np.stack(
                [
                    run.change[index].mean(axis=0)
                    for index in block_resample_indices(
                        len(run.change), resamples, block, rng
                    )
                ]
            )
            for run in runs
        ],
        axis=1,
    )

    def decide(chosen: np.ndarray, upper: float) -> dict:
        """Return the verdict on the mean of some cases."""
        places = np.flatnonzero(chosen)
        if not len(places):
            return {
                "verdict": "inconclusive",
                "reason": "no cases",
                "cases": 0,
            }
        drawn = places[rng.integers(0, len(places), (resamples, len(places)))]
        draws = np.take_along_axis(means, drawn, axis=1).mean(axis=1)
        moments = min(len(run.change) for run in runs)
        return {"cases": len(places)} | decide_band(
            point[places].mean(), draws, (-INF, upper), moments, level
        )

    helps = decide(np.ones(len(point), bool), 0.0)
    no_harm = {
        system: decide(owner == system, WORTH)
        for system in dict.fromkeys(run.system for run in runs)
    }
    verdicts = [helps["verdict"], *(c["verdict"] for c in no_harm.values())]
    result = "undecided"
    if "fail" in verdicts:
        result = "keep the present rule"
    elif helps["verdict"] == "pass":
        result = "use the correction"
    return {"helps": helps, "no_harm": no_harm, "result": result}
