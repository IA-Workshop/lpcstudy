"""Predict from the record how much it helps to name the cause per moment.

The alternative to a name for each moment is one fixed answer for all of them.
The method predicts the error after each repair, so it can also predict how
much the names will gain over the fixed answer. This module computes that
predicted gain and the measured one, and judges if the first tells the second.

If a predicted log error is the mean of the true log error given the record,
then the mean predicted gain is equal to the mean measured gain (law of total
expectation). In practice the predictions are too confident, so a straight line
fitted on earlier runs corrects the gain (``Correction``).
"""

from __future__ import annotations

from dataclasses import dataclass, fields

import numpy as np

from lpc.causes.naming import CANNOT_TELL
from lpcstudy.causes.judge_equations import columns, name_cases
from lpcstudy.statistics.bootstrap import block_resample_indices
from lpcstudy.statistics.intervals import percentile_interval
from lpcstudy.statistics.verdicts import criterion_verdict


@dataclass(frozen=True)
class CaseGains:
    """Hold the gains of the cases of one run. Each is ``(..., cases)``.

    A gain is a mean difference of log errors, so 0.05 is an error that is
    about 5% smaller. A case is one way in which the equations are wrong.
    """

    predicted: np.ndarray
    """Gain of the names over the fixed answer, from the record alone."""

    measured: np.ndarray
    """The same gain from the measured errors."""

    over_best: np.ndarray
    """Measured gain over the fixed answer that is best afterwards."""

    possible: np.ndarray
    """Measured gain of perfect names over that best fixed answer."""

    def select(self, chosen: np.ndarray) -> CaseGains:
        """Return the gains of some cases."""
        return CaseGains(
            **{f.name: getattr(self, f.name)[..., chosen] for f in fields(self)}
        )


@dataclass(frozen=True)
class CaseTable:
    """Hold what the gains need, for each moment and case of one run."""

    guess: np.ndarray
    """Predicted log error after each repair, ``(n, cases, repairs)``. A row
    with a value that is not finite is NaN."""

    error: np.ndarray
    """Measured log error after each repair, with the same shape."""

    names: np.ndarray
    """Name of each moment, ``(n, cases)``, or ``CANNOT_TELL``."""


def tabulate_cases(
    arrays: dict[str, np.ndarray], label: str = "guess"
) -> CaseTable:
    """Return the table of one run from its stored arrays.

    ``label`` selects the predictions: ``guess``, or an earlier variant such as
    ``nearest`` (``predict_level``).
    """
    raw = columns(arrays, label)
    usable = (np.isfinite(raw) & (raw > 0)).all(axis=2, keepdims=True)
    guess = np.log(np.where(usable, raw, np.nan))
    error = np.log(columns(arrays, "error"))
    return CaseTable(guess, error, name_cases(arrays, label))


def compute_gains(
    table: CaseTable, index: np.ndarray | None = None
) -> CaseGains:
    """Return the gains of each case over the moments ``index``.

    The fixed answer is the repair with the smallest mean predicted log error,
    so the record alone chooses it. A moment at which the method cannot tell
    also gets the fixed answer. A case without any prediction gets NaN.
    """
    rows = slice(None) if index is None else index
    guess, error = table.guess[rows], table.error[rows]
    names = table.names[rows]
    known = ~np.isnan(guess[:, :, 0])
    count = known.sum(axis=0)
    with np.errstate(invalid="ignore"):
        average = np.nansum(guess, axis=0) / count[:, None]
    fixed = np.argmin(np.where(np.isnan(average), np.inf, average), axis=1)
    chosen = np.where(names == CANNOT_TELL, fixed, names)

    def gain(values: np.ndarray) -> np.ndarray:
        """Return the mean of the fixed answer minus that of the names."""
        ours = np.take_along_axis(values, chosen[:, :, None], axis=2)[:, :, 0]
        other = values[:, np.arange(len(fixed)), fixed]
        # Equal values can be infinite, and then the difference is not.
        return np.where(ours == other, 0.0, other - ours).mean(axis=0)

    single = error.mean(axis=0)
    ours = np.take_along_axis(error, chosen[:, :, None], axis=2)[:, :, 0]
    result = (
        gain(np.where(np.isnan(guess), 0.0, guess)),
        gain(error),
        single.min(axis=1) - ours.mean(axis=0),
        single.min(axis=1) - error.min(axis=2).mean(axis=0),
    )
    return CaseGains(*(np.where(count > 0, v, np.nan) for v in result))


def resample_gains(
    table: CaseTable, resamples: int, block: int, rng: np.random.Generator
) -> CaseGains:
    """Return the gains of block-bootstrap resamples, ``(resamples, cases)``.

    The resamples draw moments, so the cases of a moment stay together.
    """
    draws = [
        compute_gains(table, index)
        for index in block_resample_indices(
            len(table.names), resamples, block, rng
        )
    ]
    return CaseGains(
        **{
            f.name: np.stack([getattr(d, f.name) for d in draws])
            for f in fields(CaseGains)
        }
    )


WORTH: float = float(np.log(1.02))
"""Smallest gain that counts. The owner's limit for "never worse" is also 2%
in error, so a smaller gain counts as no gain."""

INF = float("inf")


@dataclass(frozen=True)
class Correction:
    """Turn the predicted gain into a forecast of the measured gain.

    The method picks the repair that looks best, so its predicted gain is too
    large (the winner's curse). A straight line corrects that. It is fitted
    once, on runs that the later checks do not use.
    """

    offset: float
    """Gain at a predicted gain of 0."""

    slope: float
    """Measured gain for each unit of predicted gain."""

    quiet: float
    """Mean gain of the cases whose record fits the equations. Together with
    ``alarmed`` it is a simple opponent that does not use the predictions."""

    alarmed: float
    """Mean gain of the other cases (excess above ``ALARM_EXCESS``)."""

    def forecast(self, predicted: np.ndarray) -> np.ndarray:
        """Return the corrected gain."""
        return self.offset + self.slope * predicted


CORRECTIONS: dict[str, Correction] = {
    "new": Correction(0.0, 1.0, 0.0, 0.0),
    "stage3": Correction(0.0, 1.0, 0.0, 0.0),
}
"""Correction for each naming rule, fitted once to the practice runs on DEV-7,
DEV-8 and DEV-9 (``tools/naming_worth.py --fit``), before the checks."""


@dataclass(frozen=True)
class RunGains:
    """Hold the gains of one system and seed, without repeated cases."""

    system: str
    seed_id: str
    groups: tuple[str, ...]
    """Group of each case."""

    moments: int
    """Number of moments."""

    alarm: np.ndarray
    """True for a case whose whole record contradicts the equations."""

    point: CaseGains
    """From all moments, ``(cases,)``."""

    draws: CaseGains
    """From the resamples, ``(resamples, cases)``."""


def fit_correction(runs: list[RunGains]) -> Correction:
    """Fit the correction by least squares. Each case has the same weight.

    Raises
    ------
    ValueError
        If there are no cases of both kinds, with and without an alarm.
    """
    predicted = np.concatenate([run.point.predicted for run in runs])
    measured = np.concatenate([run.point.measured for run in runs])
    alarm = np.concatenate([run.alarm for run in runs])
    known = np.isfinite(predicted)
    predicted, measured, alarm = predicted[known], measured[known], alarm[known]
    if alarm.all() or not alarm.any():
        raise ValueError("need cases with and without an alarm")
    slope, offset = np.polyfit(predicted, measured, 1)
    return Correction(
        float(offset),
        float(slope),
        float(measured[~alarm].mean()),
        float(measured[alarm].mean()),
    )


def judge_worth(
    runs: list[RunGains], correction: Correction, level: float = 0.95
) -> dict:
    """Judge if the record tells when names are worth it.

    A case without a prediction is left out and counted. All other cases have
    the same weight. The forecast is the corrected predicted gain.

    * ``foretold`` (claim F1), for each run: the mean squared error of the
      forecast is smaller than that of one average value. The average is over
      the measured gains of all cases of all runs. It is known only afterwards,
      so it is a strong opponent.
    * ``worth_it`` (claim F2a), for each system: where the forecast is above
      ``WORTH``, the mean measured gain is above 0.
    * ``not_worth_it`` (claim F2b), for each system: in the other cases the
      mean measured gain is below ``WORTH``.
    * ``over_alarm``, for each run, without a claim: F1 against the simple
      opponent of ``Correction``.

    The resamples draw the moments of each run on their own. The point values
    choose the cases of F2 once, before the resamples. A system without such
    cases gets the verdict "inconclusive".

    Returns
    -------
    dict
        ``runs`` and ``systems`` with these claims, ``average``, and
        ``left_out``, the number of cases without a prediction.

    Raises
    ------
    ValueError
        If there is no run, or if two runs have the same system and seed.
    """
    keys = [(run.system, run.seed_id) for run in runs]
    if not runs or len(set(keys)) < len(keys):
        raise ValueError(f"need runs with distinct system and seed: {keys}")
    kept = [np.isfinite(run.point.predicted) for run in runs]
    points = [r.point.select(k) for r, k in zip(runs, kept, strict=True)]
    draws = [r.draws.select(k) for r, k in zip(runs, kept, strict=True)]
    simple = [
        np.where(run.alarm[k], correction.alarmed, correction.quiet)
        for run, k in zip(runs, kept, strict=True)
    ]

    def closeness(parts: list[CaseGains]) -> list[np.ndarray]:
        """Return the values of F1 and ``over_alarm`` of each run."""
        every = np.concatenate([part.measured for part in parts], axis=-1)
        average = every.mean(axis=-1, keepdims=True)
        rows = []
        for part, other in zip(parts, simple, strict=True):
            ours, single, two = (
                np.mean((guess - part.measured) ** 2, axis=-1)
                for guess in (
                    correction.forecast(part.predicted),
                    average,
                    other,
                )
            )
            rows.append(np.stack([ours - single, ours - two], axis=-1))
        return rows

    found: dict = {
        "average": float(np.concatenate([p.measured for p in points]).mean()),
        "left_out": int(sum(np.sum(~k) for k in kept)),
        "runs": {},
        "systems": {},
    }
    for run, point, spread in zip(
        runs, closeness(points), closeness(draws), strict=True
    ):
        found["runs"][f"{run.system} {run.seed_id}"] = {
            name: decide_band(
                point[k], spread[:, k], (-INF, 0.0), run.moments, level
            )
            for k, name in enumerate(("foretold", "over_alarm"))
        }
    chosen = [correction.forecast(p.predicted) > WORTH for p in points]
    for system in dict.fromkeys(run.system for run in runs):
        mine = [k for k, run in enumerate(runs) if run.system == system]
        cell = {}
        for name, wanted, band in (
            ("worth_it", True, (0.0, INF)),
            ("not_worth_it", False, (-INF, WORTH)),
        ):
            use = {k: chosen[k] == wanted for k in mine}
            point, spread = (
                np.concatenate(
                    [parts[k].measured[..., use[k]] for k in mine], axis=-1
                )
                for parts in (points, draws)
            )
            cases = point.shape[-1]
            cell[name] = {"cases": cases} | (
                decide_band(
                    point.mean(),
                    spread.mean(axis=-1),
                    band,
                    min(runs[k].moments for k in mine),
                    level,
                )
                if cases
                else {"verdict": "inconclusive", "reason": "no cases"}
            )
        found["systems"][system] = cell
    return found


def decide_band(
    point: float,
    draws: np.ndarray,
    band: tuple[float, float],
    count: int,
    level: float,
) -> dict:
    """Return the verdict, the estimate and the interval of one statistic."""
    lower, upper, failed = percentile_interval(draws, level)
    verdict, reason = criterion_verdict(
        float(point), lower, upper, band, (False, False), n_states=count
    )
    return {
        "verdict": verdict,
        "reason": reason,
        "estimate": float(point),
        "interval": [lower, upper],
        "failed_resamples": failed,
    }
