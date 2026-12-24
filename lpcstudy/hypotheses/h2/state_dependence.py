"""Test H2c: a weight for each state beats one weight for all states."""

from __future__ import annotations

import numpy as np

from lpc.randomness import make_rng
from lpcstudy.config import StudyConfig
from lpcstudy.hypotheses.criteria import (
    H1_LEVEL,
    combined_decision,
    criterion_decision,
)
from lpcstudy.records import RuleScores, SplitData
from lpcstudy.statistics.bootstrap import block_bootstrap_counted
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
    single forecaster" (v3, section 2). A0 is CP alone and A1 is PLP alone.
    The calibration split selects the better single forecaster, not the test
    data of the differences. See DEC-0008 A4 (definitions) in
    docs/agent/records/decisions.md. It is the one of A0 and A1 with the
    smaller realized MSE at ``H_ref`` on the evaluation draws of the
    calibration split, against the noise-free truth, as on the test split. A
    tie goes to A0. The result gives the two values as ``calibration_mse``.

    Each decided part uses ``block_bootstrap_counted`` with a new
    ``make_rng(config.seed, system, "bootstrap", "H2c")``. Each part has its
    own new generator, so the index arrays of the parts are identical. A
    shared generator would advance. The failure rule applies. The verdict of
    a part is ``criterion_verdict`` for the band ``(-inf, 0)``, with the upper
    edge open, at 95 % and with the 50-state minimum. Thus a difference with
    the upper bound 0 is not below 0, and it fails. The criterion is
    ``combine_verdicts`` of the two parts (v3, section 7). The top-level
    ``n_failed_resamples`` is the larger count of the two parts.

    ``A4o_minus_A2`` is only reported, with no pass. It is the paired mean
    difference of the squared errors at ``H_ref``, at 95 %, on the same
    states and resamples as the other differences. It uses
    ``block_bootstrap_counted``, so it gives ``n_failed_resamples``. If no
    resample fails, it is bit for bit equal to ``block_bootstrap``.

    Parameters
    ----------
    scores : dict[str, RuleScores]
        Scores of the test split.
    calibration : SplitData
        Calibration split of the core cell, with evaluation draws. Only
        ``evals.cp_err`` and ``evals.plp_err`` at ``H_ref`` are read.
    config : StudyConfig
        Study configuration.
    system : str
        System name, a label of the bootstrap generator.

    Returns
    -------
    dict
        ``best_single``, ``calibration_mse``, and the mean paired differences
        with intervals. ``A4_minus_A2`` and ``A4_minus_<best>`` each have
        ``mean``, ``ci``, ``relative``, ``n_failed_resamples``, ``verdict``,
        ``reason`` and ``pass``. ``A4o_minus_A2`` is only reported. Also the
        ``verdict``, ``reason``, ``pass`` and ``n_failed_resamples`` of the
        criterion.

    Raises
    ------
    ValueError
        If the calibration split has no evaluation draws, does not include
        ``H_ref``, or has a calibration MSE that is not finite.
    """
    evals = calibration.evals
    if evals is None or config.reference_horizon not in evals.horizons:
        raise ValueError(
            "H2c needs calibration evaluation draws that include H_ref"
        )
    col = int(np.nonzero(evals.horizons == config.reference_horizon)[0][0])
    calibration_mse = {
        "A0": float(np.mean(evals.cp_err[:, :, col] ** 2)),
        "A1": float(np.mean(evals.plp_err[:, :, col] ** 2)),
    }
    if not all(np.isfinite(v) for v in calibration_mse.values()):
        raise ValueError(
            f"calibration MSE at H_ref is not finite: {calibration_mse}"
        )
    a4 = scores["A4"].state_mse_ref
    best_single = (
        "A0" if calibration_mse["A0"] <= calibration_mse["A1"] else "A1"
    )
    out = {"best_single": best_single, "calibration_mse": calibration_mse}
    for other in ("A2", best_single):
        diff = a4 - scores[other].state_mse_ref
        boot = block_bootstrap_counted(
            lambda idx: float(np.mean(diff[idx])),
            len(diff),
            config.bootstrap_resamples,
            config.bootstrap_block,
            make_rng(config.seed, system, "bootstrap", "H2c"),
            H1_LEVEL,
        )
        verdict, reason = criterion_verdict(
            boot.estimate,
            boot.lower,
            boot.upper,
            H2C_BAND,
            H2C_CLOSED,
            n_states=len(diff),
        )
        out[f"A4_minus_{other}"] = {
            "mean": boot.estimate,
            "ci": [boot.lower, boot.upper],
            "relative": boot.estimate
            / float(scores[other].state_mse_ref.mean()),
            "n_failed_resamples": boot.n_failed,
            **criterion_decision(verdict, reason),
        }
    parts = {
        name: out[name] for name in ("A4_minus_A2", f"A4_minus_{best_single}")
    }
    out.update(
        combined_decision(
            {
                name: (part["verdict"], part["reason"])
                for name, part in parts.items()
            }
        )
    )
    out["n_failed_resamples"] = max(
        part["n_failed_resamples"] for part in parts.values()
    )
    diff_o = scores["A4o"].state_mse_ref - scores["A2"].state_mse_ref
    boot = block_bootstrap_counted(
        lambda idx: float(np.mean(diff_o[idx])),
        len(diff_o),
        config.bootstrap_resamples,
        config.bootstrap_block,
        make_rng(config.seed, system, "bootstrap", "H2c"),
        0.95,
    )
    out["A4o_minus_A2"] = {
        "mean": boot.estimate,
        "ci": [boot.lower, boot.upper],
        "level": 0.95,
        "n_failed_resamples": boot.n_failed,
        "relative": boot.estimate / float(scores["A2"].state_mse_ref.mean()),
        "role": "reported",
    }
    return out
