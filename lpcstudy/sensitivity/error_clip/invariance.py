"""State which results the error clip cannot change."""

from __future__ import annotations

from lpc.forecast.clipping import ERROR_CLIP
from lpcstudy.config import StudyConfig

# Words of the tier-D statements of ``invariance``. "not_computed" is the
# word of a block that the code cannot compute.
INVARIANCE_EXACT = "exact"
INVARIANCE_NOT_GUARANTEED = "not guaranteed"
INVARIANCE_OUTSIDE = "outside the invariance hypothesis"
INVARIANCE_NOT_COMPUTED = "not_computed"


def invariance(
    config: StudyConfig,
    counts: dict[str, tuple[int, int]],
    a5_shift: float = 0.0,
    empty_regime_used: bool = False,
) -> dict[str, str]:
    """Return the tier-D statements, checked at run time.

    The code checks the hypotheses of each argument, as NVVUQ.14 ("theorem
    hypotheses", docs/agent/governance/LVL1-profile-NVVUQ.md) requires.
    H1c and H2a(i) read only the test oracle, never a fitted weight. A
    horizon where the doubled clip changes a value has a clipped draw, so
    its mean square is at least ``L^2 / M``. Let ``theta_max`` be the
    largest error tolerance and ``r_lin`` the error limit of the small-error
    regime (units of sigma_x). If ``L^2 / M > max(theta_max, r_lin)^2``, the
    statistic is already above the threshold, or not small, at ``L``. Then
    it does not change. If the inequality fails, the statement is "outside
    the invariance hypothesis".

    H3a reads the A5 weights and the Kaplan-Meier regime order, from the
    calibration oracle. A regime with no calibration member gets its weight
    from the construction oracle. H3a also reads the test and calibration
    evaluation errors. H3a is "exact" only if none of these inputs has a
    clipped entry at a horizon. The construction oracle counts only if a
    test draw is in an empty regime. Otherwise the statement is
    ``"not guaranteed: " + "; ".join(causes)``. Each cause gives the source,
    its total, its count at ``H_ref`` and what it feeds. "Not guaranteed"
    does not mean "changed".

    Parameters
    ----------
    config : StudyConfig
        Configuration: ``thresholds``, ``linear_regime_rms`` and
        ``n_oracle_draws``.
    counts : dict[str, tuple[int, int]]
        For ``test_eval``, ``calibration_eval``, ``calibration_oracle`` and
        ``construction_oracle``: the clipped PLP entries at all horizons,
        and the clipped draws at ``H_ref``. A clipped entry is finite and
        beyond the clip, or not finite.
    a5_shift : float, optional
        ``max_k |A5'_k - A5_k|`` at ``H_ref``, for the calibration-oracle
        cause (dimensionless).
    empty_regime_used : bool, optional
        True if a test draw is in a regime with no calibration member.

    Returns
    -------
    dict[str, str]
        ``H1c`` and ``H2a_i`` ("exact" or "outside the invariance
        hypothesis"), and ``H3a`` ("exact" or "not guaranteed: <causes>").
    """
    holds = ERROR_CLIP**2 / config.n_oracle_draws > max(
        max(config.thresholds) ** 2, config.linear_regime_rms**2
    )
    note = {
        "test_eval": ("test evaluation", ""),
        "calibration_eval": (
            "calibration evaluation",
            "; Kaplan-Meier regime order",
        ),
        "calibration_oracle": (
            "calibration oracle",
            f"; A5 weights, A5_max shift {a5_shift:.3g}",
        ),
        "construction_oracle": (
            "construction oracle",
            "; A2 fallback of an empty regime",
        ),
    }
    causes = []
    for key, (label, what) in note.items():
        total, at_ref = counts[key]
        if total and (key != "construction_oracle" or empty_regime_used):
            causes.append(
                f"{label}: {total} clipped entries ({at_ref} at H_ref{what})"
            )
    return {
        "H1c": INVARIANCE_EXACT if holds else INVARIANCE_OUTSIDE,
        "H2a_i": INVARIANCE_EXACT if holds else INVARIANCE_OUTSIDE,
        "H3a": (
            INVARIANCE_EXACT
            if not causes
            else INVARIANCE_NOT_GUARANTEED + ": " + "; ".join(causes)
        ),
    }
