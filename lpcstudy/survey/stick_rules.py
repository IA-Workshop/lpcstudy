"""Judge the swinging-stick test with the approved rules.

The rules are in ``docs/agent/notes/2026-12-25-stick-test-rules.md``.
"""

from __future__ import annotations

from collections.abc import Callable, Sequence
from dataclasses import dataclass

import numpy as np

from lpc.randomness import make_rng
from lpcstudy.survey.pendulum_rules import (
    MISFIT_LIMIT,
    RESAMPLES,
    SHARE_LIMIT,
    SLOPE_BAND,
    explained_share,
    warning_verdict,
)
from lpcstudy.survey.stick_forecast import ClipResult
from lpcstudy.survey.stick_theory import equation_odds

SURE = 0.75
"""Lowest probability at which a source gets a name."""

CONFIRMED = 0.75
FEWEST = 40
"""Fewer named moments than this give no verdict."""

CLOSE = 0.2
"""Two factors closer than this (natural logarithm) are not told apart."""

CANNOT_TELL = -1
NOT_ASKED = -2


@dataclass(frozen=True, slots=True)
class Reference:
    """Hold what the open clips say about usual moments at one noise level.

    ``strength`` is the size of the pushes that stand for wrong equations.
    ``factors`` are the median size, gain and alignment, and ``law`` is the
    median predicted error (rad).
    """

    strength: float
    factors: np.ndarray
    law: float


def resample_clips(clips: int, seed: int) -> np.ndarray:
    """Draw whole clips with replacement, one row for each resample.

    All rules use the same rows.
    """
    rng = make_rng(seed, "stick", "bootstrap")
    return rng.integers(0, clips, (RESAMPLES, clips))


def judge_law(results: Sequence[ClipResult], order: np.ndarray) -> dict:
    """Return the statistics and verdicts of rules P1 to P4."""
    misfit = float(np.median([x.misfit for x in results]))
    size = np.stack([x.size() for x in results])
    law = np.stack([x.law for x in results])
    plain = np.stack([x.factors[:, :2].prod(axis=1) for x in results])
    growth = np.stack([x.growth for x in results])
    ratio = float(np.median(size / law))

    def measure(statistic: Callable, *series: np.ndarray) -> dict:
        """Return a statistic of the logarithms with its 95% interval."""
        logs = [np.log(x) for x in series]
        draws = [statistic(*(x[i].ravel() for x in logs)) for i in order]
        low, high = np.quantile(draws, [0.025, 0.975])
        value = statistic(*(x.ravel() for x in logs))
        return {"value": float(value), "low": float(low), "high": float(high)}

    share = measure(explained_share, size, law)
    slope = measure(_slope, size, law)
    gain = measure(_share_difference, size, plain, growth)
    verdicts = {
        "P1": warning_verdict(misfit, ratio),
        "P2": _verdict(share, SHARE_LIMIT, np.inf),
        "P3": _verdict(slope, *SLOPE_BAND),
        "P4": _verdict(gain, 0.0, np.inf),
    }
    if misfit > MISFIT_LIMIT:
        verdicts |= dict.fromkeys(("P2", "P3", "P4"), "cannot tell")
    return {
        "misfit": misfit,
        "error_over_prediction": ratio,
        "explained_share": share,
        "slope": slope,
        "gain_minus_growth": gain,
        "alignment": measure(_share_difference, size, law, plain),
        "median_error": float(np.median(size)),
        "verdicts": verdicts,
        "law_holds": all(verdicts[x] == "pass" for x in ("P1", "P2", "P3")),
    }


def judge_source(
    runs: Sequence[tuple[Sequence[ClipResult], Sequence[Reference]]],
    order: np.ndarray,
) -> dict:
    """Judge rule C1. Each run holds the clips at one noise level.

    Name 0 is the readings and name 1 is the equations.
    """
    names, truths = [], []
    for results, references in runs:
        odds = np.stack(
            [
                equation_odds(x.law, x.push, y.strength)
                for x, y in zip(results, references, strict=True)
            ]
        )
        name = np.where(odds >= SURE, 1, CANNOT_TELL)
        names.append(np.where(odds <= 1 - SURE, 0, name))
        clean = np.stack([x.clean_error for x in results])
        exact = np.stack([x.exact_size() for x in results])
        truths.append((exact < clean).astype(int))
    return _confirm(np.hstack(names), np.hstack(truths), order)


def judge_amplifier(
    results: Sequence[ClipResult],
    references: Sequence[Reference],
    order: np.ndarray,
) -> dict:
    """Judge rule C2. The names are 0 size, 1 gain and 2 alignment."""
    names, truths = [], []
    for result, usual in zip(results, references, strict=True):
        excess = np.log(result.factors / usual.factors)
        ranked = np.sort(excess, axis=1)
        clear = ranked[:, 2] - ranked[:, 1] > CLOSE
        name = np.where(clear, excess.argmax(axis=1), CANNOT_TELL)
        names.append(np.where(result.law > usual.law, name, NOT_ASKED))
        truths.append(result.amplified[:, 1:].argmin(axis=1))
    return _confirm(np.stack(names), np.stack(truths), order)


def _confirm(names: np.ndarray, truths: np.ndarray, order: np.ndarray) -> dict:
    """Return how often a name was confirmed, one row for each clip."""
    named = names >= 0
    right = named & (names == truths)
    count = int(named.sum())
    kinds = range(int(truths.max()) + 1)
    summary = {
        "named": count,
        "cannot_tell": int((names == CANNOT_TELL).sum()),
        "each_name": [int((names == kind).sum()) for kind in kinds],
        "each_name_confirmed": [
            int((right & (names == kind)).sum()) for kind in kinds
        ],
    }
    if count == 0:
        return summary | {"verdict": "no verdict"}
    rate = right.sum() / count
    commonest = max(float((truths[named] == kind).mean()) for kind in kinds)
    draws = [right[i].sum() / max(named[i].sum(), 1) for i in order]
    low, high = np.quantile(draws, [0.025, 0.975])
    holds = rate >= CONFIRMED and rate > commonest
    verdict = "pass" if holds else "fail"
    return summary | {
        "confirmed": float(rate),
        "low": float(low),
        "high": float(high),
        "commonest": commonest,
        "verdict": verdict if count >= FEWEST else "no verdict",
    }


def _share_difference(error, first, second) -> float:
    """Return the explained share of one prediction less another."""
    return explained_share(error, first) - explained_share(error, second)


def _slope(error: np.ndarray, prediction: np.ndarray) -> float:
    """Return the least-squares slope of log error on log prediction."""
    centered = prediction - prediction.mean()
    return float(centered @ error / (centered @ centered))


def _verdict(statistic: dict, low: float, high: float) -> str:
    """Compare a 95% interval with the band that passes."""
    if statistic["low"] > low and statistic["high"] < high:
        return "pass"
    if statistic["high"] < low or statistic["low"] > high:
        return "fail"
    return "inconclusive"
