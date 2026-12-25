"""Test H2c: a weight for each state beats one weight for all states.

The rules are A0 (the analog forecaster CP alone), A1 (the physics-based
forecaster PLP alone), A2 (one global weight) and A4 (the closed form for each
state). A4o is A4 with the exact conditions. See DEC-0008 A4 (definitions) in
docs/agent/records/decisions.md.
"""

from __future__ import annotations

import numpy as np

from lpc.randomness import make_rng
from lpcstudy.config import StudyConfig
from lpcstudy.hypotheses.criteria import (
    combined_decision,
    counted_interval,
    criterion_decision,
)
from lpcstudy.records import RuleScores, SplitData
from lpcstudy.statistics.bootstrap import BootstrapInterval
from lpcstudy.statistics.verdicts import criterion_verdict

# H2c band: the upper bound must be less than 0. The edge 0 is open
# (squared error units).
H2C_BAND = (float("-inf"), 0.0)


# Which edges of H2C_BAND are closed, (lower, upper).
H2C_CLOSED = (True, False)


def h2c_state_dependence(
    scores: dict[str, RuleScores],
    calibration: SplitData,
    config: StudyConfig,
    system: str,
) -> dict:
    """Test H2c: A4 beats A2 and the better single forecaster at ``H_ref``.

    H2c is "The closed-form allocator beats a global weight and the better
    single forecaster" (v3, section 2). The calibration split selects the
    better single forecaster, not the test data of the differences. Both parts
    must pass (v3, section 7). Each difference has an equal new generator, so
    all of them use the same resamples. ``n_failed_resamples`` is the larger
    count of the two parts. ``A4o_minus_A2`` is only reported.

    Parameters
    ----------
    scores : dict[str, RuleScores]
        Scores of the test split.
    calibration : SplitData
        Calibration split of the core cell, with evaluation draws.
    """
    calibration_mse = _single_errors(calibration, config)
    best = "A0" if calibration_mse["A0"] <= calibration_mse["A1"] else "A1"
    parts = {}
    for other in ("A2", best):
        rng = make_rng(config.seed, system, "bootstrap", "H2c")
        reference = scores[other].state_mse_ref
        parts[f"A4_minus_{other}"] = _decided_difference(
            _mean(scores["A4"].state_mse_ref - reference, config, rng),
            reference,
        )
    rng = make_rng(config.seed, system, "bootstrap", "H2c")
    reference = scores["A2"].state_mse_ref
    return {
        "best_single": best,
        "calibration_mse": calibration_mse,
        **parts,
        **combined_decision(
            {name: (p["verdict"], p["reason"]) for name, p in parts.items()}
        ),
        "n_failed_resamples": max(
            p["n_failed_resamples"] for p in parts.values()
        ),
        "A4o_minus_A2": _reported_difference(
            _mean(scores["A4o"].state_mse_ref - reference, config, rng),
            reference,
        ),
    }


def _single_errors(calibration: SplitData, config: StudyConfig) -> dict:
    """Return the realized MSE of A0 and A1 at ``H_ref`` on the calibration.

    The errors are against the noise-free truth, as on the test split.

    Raises
    ------
    ValueError
        If the split has no evaluation draws, does not include ``H_ref``, or
        has an MSE that is not finite.
    """
    evals = calibration.evals
    if evals is None or config.reference_horizon not in evals.horizons:
        raise ValueError(
            "H2c needs calibration evaluation draws that include H_ref"
        )
    col = int(np.nonzero(evals.horizons == config.reference_horizon)[0][0])
    mse = {
        "A0": float(np.mean(evals.cp_err[:, :, col] ** 2)),
        "A1": float(np.mean(evals.plp_err[:, :, col] ** 2)),
    }
    if not all(np.isfinite(v) for v in mse.values()):
        raise ValueError(f"calibration MSE at H_ref is not finite: {mse}")
    return mse


def _decided_difference(boot: BootstrapInterval, reference: np.ndarray) -> dict:
    """Return the mean paired difference of two rules, with its verdict.

    The band is ``(-inf, 0)`` with an open upper edge. Thus a difference with
    the upper bound 0 is not below 0, and it does not pass. ``reference`` is
    the squared error of each state for the rule that A4 must beat.
    """
    verdict, reason = criterion_verdict(
        boot.estimate,
        boot.lower,
        boot.upper,
        H2C_BAND,
        H2C_CLOSED,
        n_states=len(reference),
    )
    return {
        "mean": boot.estimate,
        "ci": [boot.lower, boot.upper],
        "relative": boot.estimate / float(reference.mean()),
        "n_failed_resamples": boot.n_failed,
        **criterion_decision(verdict, reason),
    }


def _reported_difference(
    boot: BootstrapInterval, reference: np.ndarray
) -> dict:
    """Return the mean paired difference of two rules, with no verdict."""
    return {
        "mean": boot.estimate,
        "ci": [boot.lower, boot.upper],
        "level": boot.level,
        "n_failed_resamples": boot.n_failed,
        "relative": boot.estimate / float(reference.mean()),
        "role": "reported",
    }


def _mean(
    differences: np.ndarray, config: StudyConfig, rng: np.random.Generator
) -> BootstrapInterval:
    """Return the mean over states of paired differences, with its interval."""
    return counted_interval(
        config,
        lambda idx: float(np.mean(differences[idx])),
        len(differences),
        rng,
    )
