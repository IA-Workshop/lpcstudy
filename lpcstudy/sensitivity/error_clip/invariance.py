"""State which results the error clip cannot change (tier D).

The code checks the hypotheses of each argument at run time, as NVVUQ.14
("theorem hypotheses", docs/agent/governance/LVL1-profile-NVVUQ.md)
requires.
"""

from __future__ import annotations

from lpcstudy.config import StudyConfig
from lpcstudy.evaluation.clipping import ERROR_CLIP

# Words of the tier-D statements of ``invariance``. "not_computed" is the
# word of a block that the code cannot compute.
INVARIANCE_EXACT = "exact"
INVARIANCE_NOT_GUARANTEED = "not guaranteed"
INVARIANCE_OUTSIDE = "outside the invariance hypothesis"
INVARIANCE_NOT_COMPUTED = "not_computed"


# The inputs of H3a, by key: their name in a statement, and what they feed.
H3A_INPUTS = {
    "test_eval": ("test evaluation", ""),
    "calibration_eval": (
        "calibration evaluation",
        "; Kaplan-Meier regime order",
    ),
    "calibration_oracle": (
        "calibration oracle",
        "; A5 weights, A5_max shift {a5_shift:.3g}",
    ),
    "construction_oracle": (
        "construction oracle",
        "; A2 fallback of an empty regime",
    ),
}


def _threshold_statement(config: StudyConfig) -> str:
    """Return the statement for H1c and H2a(i).

    Both read only the test oracle, never a fitted weight. A horizon where
    the doubled clip changes a value has a clipped draw, so its mean square
    is at least ``L^2 / M``. Let ``theta_max`` be the largest error tolerance
    and ``r_lin`` the error limit of the small-error regime (units of
    sigma_x). If ``L^2 / M > max(theta_max, r_lin)^2``, the statistic is
    already above the threshold, or not small, at ``L``. Then it does not
    change.
    """
    holds = ERROR_CLIP**2 / config.n_oracle_draws > max(
        max(config.thresholds) ** 2, config.linear_regime_rms**2
    )
    return INVARIANCE_EXACT if holds else INVARIANCE_OUTSIDE


def _h3a_statement(
    counts: dict[str, tuple[int, int]],
    a5_shift: float,
    empty_regime_used: bool,
) -> str:
    """Return the statement for H3a: "exact", or the causes against it.

    H3a reads the A5 weights and the Kaplan-Meier regime order, from the
    calibration oracle, and the test and calibration evaluation errors. A
    regime with no calibration member gets its weight from the construction
    oracle, which counts only if a test draw is in such a regime. H3a is
    "exact" only if none of these inputs has a clipped entry at a horizon.
    "Not guaranteed" does not mean "changed".
    """
    causes = []
    for key, (label, feeds) in H3A_INPUTS.items():
        total, at_ref = counts[key]
        if total and (key != "construction_oracle" or empty_regime_used):
            causes.append(
                f"{label}: {total} clipped entries ({at_ref} at H_ref"
                f"{feeds.format(a5_shift=a5_shift)})"
            )
    if not causes:
        return INVARIANCE_EXACT
    return INVARIANCE_NOT_GUARANTEED + ": " + "; ".join(causes)


def invariance(
    config: StudyConfig,
    counts: dict[str, tuple[int, int]],
    a5_shift: float = 0.0,
    empty_regime_used: bool = False,
) -> dict[str, str]:
    """Return the statements for ``H1c``, ``H2a_i`` and ``H3a``.

    Parameters
    ----------
    config : StudyConfig
        Configuration: the thresholds and the number of oracle draws.
    counts : dict[str, tuple[int, int]]
        For each input of H3a: the clipped PLP entries at all horizons, and
        the clipped draws at ``H_ref``. A clipped entry is finite and beyond
        the clip, or not finite.
    a5_shift : float, optional
        ``max_k |A5'_k - A5_k|`` at ``H_ref`` (dimensionless).
    empty_regime_used : bool, optional
        True if a test draw is in a regime with no calibration member.
    """
    threshold = _threshold_statement(config)
    return {
        "H1c": threshold,
        "H2a_i": threshold,
        "H3a": _h3a_statement(counts, a5_shift, empty_regime_used),
    }
