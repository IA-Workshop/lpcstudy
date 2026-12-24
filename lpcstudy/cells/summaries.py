"""Reported summaries of the rule scores, with no hypothesis attached."""

from __future__ import annotations

import numpy as np

from lpc.blend.weight import oracle_weight
from lpc.horizon.survival import kaplan_meier
from lpcstudy.config import StudyConfig
from lpcstudy.records import Cell, RuleScores


# Reported results with no verdict: oracle recovery, score summaries and
# the data of the figures.
def oracle_recovery(scores: dict[str, RuleScores], config: StudyConfig) -> dict:
    """Return the fraction of the oracle gain over A2 that a rule keeps.

    The value 1 means that the deployable rule equals the oracle. The value 0
    means that it is not better than A2. The value is NaN if the oracle has no
    gain.

    Parameters
    ----------
    scores : dict[str, RuleScores]
        Scores of each rule.
    config : StudyConfig
        Study configuration: the reference horizon.

    Returns
    -------
    dict
        ``A4_vs_A4o``, ``A5_vs_Astar``, ``A4_vs_Astar`` (dimensionless) and
        ``mse_at_href``, the MSE of each rule at ``H_ref``.
    """
    ref = config.reference_horizon - 1
    mse = {k: float(v.mse[ref]) for k, v in scores.items()}

    def gain(rule: str, oracle: str) -> float:
        """Return the fraction of ``rule`` against ``oracle``, or NaN."""
        denom = mse["A2"] - mse[oracle]
        return (mse["A2"] - mse[rule]) / denom if denom > 0 else float("nan")

    return {
        "A4_vs_A4o": gain("A4", "A4o"),
        "A5_vs_Astar": gain("A5", "A*"),
        "A4_vs_Astar": gain("A4", "A*"),
        "mse_at_href": mse,
    }


def summarize_scores(
    scores: dict[str, RuleScores], horizons: np.ndarray, config: StudyConfig
) -> dict:
    """Return a JSON summary of the rule scores at the evaluation horizons.

    Parameters
    ----------
    scores : dict[str, RuleScores]
        Scores of each rule.
    horizons : np.ndarray
        Horizons of the score arrays (steps).
    config : StudyConfig
        Study configuration: the evaluation horizons.

    Returns
    -------
    dict
        For each rule: ``mse``, ``regret`` (keyed by horizon in LT),
        ``agreement_href``, ``km_median_lyapunov``, ``rmst_lyapunov`` and
        ``mse_href``.
    """
    cols = [
        int(np.nonzero(horizons == h)[0][0])
        for h in config.eval_horizons
        if h in horizons
    ]
    labels = [
        f"{lt:g}LT"
        for h, lt in zip(config.eval_horizons, config.eval_horizons_lyapunov)
        if h in horizons
    ]
    ref = int(np.nonzero(horizons == config.reference_horizon)[0][0])
    return {
        k: {
            "mse": dict(zip(labels, v.mse[cols].tolist())),
            "regret": dict(zip(labels, v.regret[cols].tolist())),
            "agreement_href": v.agreement,
            "km_median_lyapunov": v.km_median,
            "rmst_lyapunov": v.rmst,
            "mse_href": float(v.mse[ref]),
        }
        for k, v in scores.items()
    }


def weight_profiles(cell: Cell, config: StudyConfig) -> dict:
    """Return the median and quartiles of the oracle weight at each horizon.

    The figures use these values.

    Parameters
    ----------
    cell : Cell
        Cell of the test states.
    config : StudyConfig
        Study configuration.

    Returns
    -------
    dict
        ``horizons`` (steps), ``median``, ``q25`` and ``q75`` (dimensionless).
    """
    m = cell.splits["test"].moments
    w = oracle_weight(m)
    return {
        "horizons": m.horizons.tolist(),
        "median": np.median(w, axis=0).tolist(),
        "q25": np.percentile(w, 25, axis=0).tolist(),
        "q75": np.percentile(w, 75, axis=0).tolist(),
    }


def km_curves(scores: dict[str, RuleScores], horizon_max: int) -> dict:
    """Return the Kaplan-Meier survival curve of the horizons of each rule.

    A Kaplan-Meier curve estimates the fraction of forecasts that are still
    accurate at each horizon, with censored runs. The figures use these
    curves.

    Parameters
    ----------
    scores : dict[str, RuleScores]
        Scores of each rule. A rule with no durations is left out.
    horizon_max : int
        Last horizon of the curves (steps).

    Returns
    -------
    dict
        The survival values of each rule (dimensionless).
    """
    return {
        k: kaplan_meier(v.durations, v.events, horizon_max).survival.tolist()
        for k, v in scores.items()
        if v.durations.size
    }
