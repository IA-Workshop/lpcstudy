"""Test H3c: a few regimes cost little compared with the formula."""

from __future__ import annotations

import numpy as np

from lpc.randomness import make_rng
from lpcstudy.config import StudyConfig
from lpcstudy.hypotheses.criteria import (
    PRIMARY_LEVEL,
    criterion_decision,
    finite_or_none,
)
from lpcstudy.statistics.bootstrap import bootstrap_values
from lpcstudy.statistics.intervals import endpoint_mc_error, percentile_interval
from lpcstudy.statistics.verdicts import criterion_verdict

H3C_BOUND = 1.05
"""Bound on the upper end of the H3c MSE ratio (closed, dimensionless)."""


def h3c_ratio(
    a5_state_mse: np.ndarray,
    a4_state_mse: np.ndarray,
    config: StudyConfig,
    system: str,
) -> dict:
    """Test H3c (primary): the cost of regimes, ``mean(A5) / mean(A4)``.

    H3c is "A few regimes cost almost nothing against the closed form" (v3,
    section 2). A5 uses the discrete regimes, and A4 uses the closed-form
    weights. One resample of the states serves both means. The upper bound must
    be at most 1.05 (closed). The interval takes the fitted A4 and A5 as fixed.

    Parameters
    ----------
    a5_state_mse, a4_state_mse : np.ndarray
        Realized squared error of each state at ``H_ref``, shape ``(n,)``
        (squared error units).

    Raises
    ------
    ValueError
        If the two arrays are not 1-D with the same shape.
    """
    if a5_state_mse.shape != a4_state_mse.shape or a5_state_mse.ndim != 1:
        raise ValueError(
            "need two (n,) arrays; "
            f"got {a5_state_mse.shape}, {a4_state_mse.shape}"
        )
    # The body of block_bootstrap_counted (same seed, bit for bit the same),
    # to keep the resample values for ci_mc_se.
    point, values = bootstrap_values(
        lambda idx: float(a5_state_mse[idx].mean() / a4_state_mse[idx].mean()),
        len(a5_state_mse),
        config.bootstrap_resamples,
        config.bootstrap_block,
        make_rng(config.seed, system, "h3c-ratio"),
    )
    lower, upper, n_failed = percentile_interval(values, PRIMARY_LEVEL)
    verdict, reason = criterion_verdict(
        float(point),
        lower,
        upper,
        (-np.inf, H3C_BOUND),
        (True, True),
        n_states=len(a5_state_mse),
    )
    return {
        "A5_over_A4_mse": finite_or_none(float(point)),
        "ci": [lower, upper],
        "ci_mc_se": list(endpoint_mc_error(values, PRIMARY_LEVEL)),
        "level": PRIMARY_LEVEL,
        "n_states": int(len(a5_state_mse)),
        "n_failed_resamples": n_failed,
        "threshold": H3C_BOUND,
        **criterion_decision(verdict, reason),
    }
