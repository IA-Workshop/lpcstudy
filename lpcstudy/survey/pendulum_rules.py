"""Judge the pendulum test with the approved rules P1 to P4.

The rules are in ``docs/agent/notes/2026-12-24-pendulum-test-rules.md``.
"""

from __future__ import annotations

from collections.abc import Callable, Sequence

import numpy as np

from lpc.randomness import make_rng
from lpcstudy.survey.pendulum_forecast import LaunchResult

MISFIT_LIMIT = 1.10
RATIO_BAND = (0.8, 1.25)
SHARE_LIMIT = 0.5
SLOPE_BAND = (0.8, 1.2)
RESAMPLES = 2000
BLOCK = 5


def judge(results: Sequence[LaunchResult], seed: int) -> dict:
    """Return the statistics, intervals and verdicts of all launches."""
    misfit = float(np.median([x.misfit for x in results]))
    error = _join(results, "physics_error")
    law = _join(results, "law")
    plain = _join(results, "without_direction")
    growth = _join(results, "growth_rate")
    ratio = float(np.median(error / law))
    rng = make_rng(seed, "pendulum", "bootstrap")
    order = _resamples([len(x.law) for x in results], rng)

    def measure(statistic: Callable, *series: np.ndarray) -> dict:
        """Return a statistic and its 95% bootstrap interval."""
        logs = [np.log(x) for x in series]
        draws = [statistic(*(x[index] for x in logs)) for index in order]
        low, high = np.quantile(draws, [0.025, 0.975])
        return {
            "value": float(statistic(*logs)),
            "low": float(low),
            "high": float(high),
        }

    share = measure(explained_share, error, law)
    slope = measure(_slope, error, law)
    gain = measure(_share_difference, error, plain, growth)
    verdicts = {
        "P1": warning_verdict(misfit, ratio),
        "P2": _band_verdict(share, SHARE_LIMIT, np.inf),
        "P3": _band_verdict(slope, *SLOPE_BAND),
        "P4": _band_verdict(gain, 0.0, np.inf),
    }
    if misfit > MISFIT_LIMIT:
        verdicts |= dict.fromkeys(("P2", "P3", "P4"), "cannot tell")
    return {
        "misfit": misfit,
        "error_over_prediction": ratio,
        "explained_share": share,
        "slope": slope,
        "gain_minus_growth": gain,
        "alignment": measure(_share_difference, error, law, plain),
        "verdicts": verdicts,
        "law_holds": all(verdicts[x] == "pass" for x in ("P1", "P2", "P3")),
    }


def warning_verdict(misfit: float, ratio: float) -> str:
    """Apply rule P1 to the median misfit and error / prediction."""
    low, high = RATIO_BAND
    adequate = misfit <= MISFIT_LIMIT
    right = low <= ratio <= high if adequate else ratio > high
    return "pass" if right else "fail"


def explained_share(error: np.ndarray, prediction: np.ndarray) -> float:
    """Return the share of the log error that a log prediction explains."""
    return 1 - np.var(error - prediction) / np.var(error)


def _share_difference(error, first, second) -> float:
    """Return the explained share of one prediction less another."""
    return explained_share(error, first) - explained_share(error, second)


def _slope(error: np.ndarray, prediction: np.ndarray) -> float:
    """Return the least-squares slope of log error on log prediction."""
    centered = prediction - prediction.mean()
    return float(centered @ error / (centered @ centered))


def _band_verdict(statistic: dict, low: float, high: float) -> str:
    """Compare a 95% interval with the band that passes."""
    if statistic["low"] > low and statistic["high"] < high:
        return "pass"
    if statistic["high"] < low or statistic["low"] > high:
        return "fail"
    return "inconclusive"


def _join(results: Sequence[LaunchResult], name: str) -> np.ndarray:
    """Return one field of all launches as one array."""
    return np.concatenate([getattr(x, name) for x in results])


def _resamples(
    sizes: Sequence[int], rng: np.random.Generator
) -> list[np.ndarray]:
    """Draw blocks of neighboring states within each launch."""
    offsets = np.r_[0, np.cumsum(sizes)[:-1]]
    order = []
    for _ in range(RESAMPLES):
        parts = []
        for offset, size in zip(offsets, sizes, strict=True):
            first = rng.integers(0, size - BLOCK + 1, -(-size // BLOCK))
            block = (first[:, None] + np.arange(BLOCK)).ravel()[:size]
            parts.append(offset + block)
        order.append(np.concatenate(parts))
    return order
