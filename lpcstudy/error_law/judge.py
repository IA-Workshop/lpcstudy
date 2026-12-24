"""Judge the hypotheses G1 to G6 from the measured arrays."""

from __future__ import annotations

from collections.abc import Iterable

import numpy as np

from lpc.alignment.shares import explained_share
from lpcstudy.statistics.bootstrap import bootstrap_values
from lpcstudy.statistics.correlation import ols_slope
from lpcstudy.statistics.intervals import percentile_interval
from lpcstudy.statistics.verdicts import (
    Verdict,
    combine_verdicts,
    criterion_verdict,
)

INF = float("inf")
CRITERIA: dict[str, dict[str, tuple[float, float]]] = {
    "G1": {"gain_physics": (0.0, INF), "gain_analog": (0.0, INF)},
    "G2": {"alignment_physics": (0.05, INF), "alignment_analog": (0.05, INF)},
    "G3": {"slope": (0.8, 1.2)},
    "G4": {"blend": (0.0, INF)},
    "G5": {"at_estimate": (0.5, INF)},
    "G6": {"noise_start": (0.0, INF), "noise_analog": (0.0, INF)},
}
"""The statistics of each hypothesis and the band where each one passes."""

REPORTED = (
    "share_physics_growth",
    "share_physics_gain",
    "share_physics_law",
    "share_analog_growth",
    "share_analog_gain",
    "share_analog_law",
    "share_blend_starts",
    "share_blend_law",
    "slope_without_alignment",
    "slope_growth",
)
"""Statistics with an interval and no verdict."""

CURVATURE_WARNING = 1.0
SEEDS_NEEDED = 4


def law_predictions(
    arrays: dict[str, np.ndarray], column: int, horizon: int, noise: float
) -> dict[str, np.ndarray]:
    """Return the measured and the predicted errors at one horizon.

    Parameters
    ----------
    arrays : dict[str, np.ndarray]
        Output of ``measure_law``.
    column : int
        Column of the horizon in the arrays.
    horizon : int
        The horizon (steps).
    noise : float
        Noise level ``rho``.
    """
    gain = arrays["gain"][:, column]
    implied = np.exp(arrays["growth"] * horizon)
    start, seen = arrays["start"], noise * arrays["observability"]
    quiet = arrays["quiet_aligned"][:, column]
    spread = arrays["spread_aligned"][:, column]
    # The copied analog value carries the noise of its own reading.
    return {
        "physics": arrays["physics_error"][:, column],
        "analog": arrays["analog_error"][:, column],
        "physics_start": seen,
        "physics_growth": seen * implied,
        "physics_gain": seen * gain,
        "physics_law": arrays["physics_law"][:, column],
        "physics_guess": arrays["physics_at_estimate"][:, column],
        "start": start,
        "start_quiet": arrays["quiet_start"],
        "start_noisy": np.hypot(
            arrays["quiet_start"], seen * arrays["noise_sensitivity"]
        ),
        "analog_growth": np.hypot(start * implied, noise),
        "analog_gain": np.hypot(start * gain, noise),
        "analog_law": np.hypot(arrays["analog_aligned"][:, column], noise),
        "analog_quiet": np.hypot(quiet, noise),
        "analog_noisy": np.sqrt(quiet**2 + spread**2 + noise**2),
    }


def law_statistics(logs: dict[str, np.ndarray]) -> dict[str, float]:
    """Return the statistics of G1 to G6 and the reported ones.

    ``logs`` holds the logarithms of the output of ``law_predictions``.
    """

    def share(name: str, target: str) -> float:
        """Return the explained share of a target."""
        return explained_share(logs[name], logs[target])

    def ratio(physics: str, analog: str) -> float:
        """Return the explained share of the log ratio of the errors."""
        return explained_share(
            logs[physics] - logs[analog], logs["physics"] - logs["analog"]
        )

    physics = {
        k: share(f"physics_{k}", "physics") for k in ("growth", "gain", "law")
    }
    analog = {
        k: share(f"analog_{k}", "analog") for k in ("growth", "gain", "law")
    }
    starts = ratio("physics_start", "start")
    aligned = ratio("physics_law", "analog_law")
    return {
        "gain_physics": physics["gain"] - physics["growth"],
        "gain_analog": analog["gain"] - analog["growth"],
        "alignment_physics": physics["law"] - physics["gain"],
        "alignment_analog": analog["law"] - analog["gain"],
        "slope": ols_slope(logs["physics_law"], logs["physics"]),
        "blend": aligned - starts,
        "at_estimate": share("physics_guess", "physics"),
        "noise_start": share("start_noisy", "start")
        - share("start_quiet", "start"),
        "noise_analog": share("analog_noisy", "analog")
        - share("analog_quiet", "analog"),
        **{f"share_physics_{k}": v for k, v in physics.items()},
        **{f"share_analog_{k}": v for k, v in analog.items()},
        "share_blend_starts": starts,
        "share_blend_law": aligned,
        "slope_without_alignment": ols_slope(
            logs["physics_gain"], logs["physics"]
        ),
        "slope_growth": ols_slope(logs["physics_growth"], logs["physics"]),
    }


def judge_law(
    predictions: dict[str, np.ndarray],
    curvature: np.ndarray,
    rng: np.random.Generator,
    resamples: int,
    block: int,
    level: float = 0.95,
) -> dict:
    """Read the hypotheses for one system, seed and horizon.

    Parameters
    ----------
    predictions : dict[str, np.ndarray]
        Output of ``law_predictions``.
    curvature : np.ndarray
        Curvature of each state at the horizon.
    rng : np.random.Generator
        Generator of the bootstrap. All statistics share the resamples.
    resamples, block : int
        Number of resamples and block length (states).
    level : float, optional
        Confidence level.

    Returns
    -------
    dict
        The verdict of each hypothesis, the estimate and interval of each
        statistic, the number of dropped states, and the curvature warning.
        A state is dropped if a value is not finite or not positive.
    """
    table = np.column_stack(list(predictions.values()))
    keep = (np.isfinite(table) & (table > 0)).all(axis=1)
    logs = {k: np.log(v[keep]) for k, v in predictions.items()}
    kept = int(keep.sum())
    names = [n for parts in CRITERIA.values() for n in parts] + list(REPORTED)

    def values(index: np.ndarray) -> np.ndarray:
        """Return all statistics of a resample."""
        with np.errstate(divide="ignore", invalid="ignore"):
            found = law_statistics({k: v[index] for k, v in logs.items()})
        return np.array([found[n] for n in names])

    if kept < 2:
        raise ValueError(f"only {kept} states have finite positive values")
    point, draws = bootstrap_values(values, kept, resamples, block, rng)
    statistics = {}
    for k, name in enumerate(names):
        lower, upper, failed = percentile_interval(draws[:, k], level)
        statistics[name] = {
            "estimate": float(point[k]),
            "interval": [lower, upper],
            "failed_resamples": failed,
        }
    parts: dict[str, dict] = {}
    for hypothesis, bands in CRITERIA.items():
        found = {}
        for name, band in bands.items():
            entry = statistics[name]
            closed = (hypothesis == "G3",) * 2
            verdict, reason = criterion_verdict(
                entry["estimate"],
                *entry["interval"],
                band,
                closed,
                n_states=kept,
            )
            found[name] = {"verdict": verdict, "reason": reason}
        parts[hypothesis] = {
            "verdict": combine_verdicts(p["verdict"] for p in found.values()),
            "parts": found,
        }
    return {
        "states": kept,
        "dropped": int((~keep).sum()),
        "hypotheses": parts,
        "statistics": statistics,
        "curvature": curvature_warning(logs, curvature[keep]),
    }


def curvature_warning(
    logs: dict[str, np.ndarray], curvature: np.ndarray
) -> dict:
    """Compare the law in the states with and without the warning.

    The miss of a state is ``|log(measured / predicted)|`` of PLP, after the
    median over all states is removed.
    """
    gap = logs["physics"] - logs["physics_law"]
    miss = np.abs(gap - np.median(gap))
    # A curvature that is not finite also raises the warning.
    flagged = ~(curvature <= CURVATURE_WARNING)
    return {
        "flagged": int(flagged.sum()),
        "miss_flagged": (
            float(np.median(miss[flagged])) if flagged.any() else None
        ),
        "miss_other": (
            float(np.median(miss[~flagged])) if (~flagged).any() else None
        ),
    }


def combine_seeds(verdicts: Iterable[Verdict]) -> Verdict:
    """Combine the verdicts of one system over the seeds.

    The system passes if at least ``SEEDS_NEEDED`` seeds pass and none fails.
    It fails if at least ``SEEDS_NEEDED`` seeds fail and none passes.
    """
    listed = list(verdicts)
    passed, failed = listed.count("pass"), listed.count("fail")
    if passed >= SEEDS_NEEDED and not failed:
        return "pass"
    if failed >= SEEDS_NEEDED and not passed:
        return "fail"
    return "inconclusive"
