"""Test H2d: the formula is as good as a learned rule."""

from __future__ import annotations

from lpc.randomness import make_rng
from lpcstudy.config import StudyConfig
from lpcstudy.hypotheses.criteria import H1_LEVEL, criterion_decision
from lpcstudy.records import RuleScores
from lpcstudy.statistics.bootstrap import block_bootstrap_counted
from lpcstudy.statistics.verdicts import criterion_verdict

# H2d band: the upper bound must be at most 0.10. The edge is closed
# (dimensionless).
H2D_BAND = (float("-inf"), 0.10)


def h2d_empirical_comparison(
    scores: dict[str, RuleScores], config: StudyConfig, system: str
) -> dict:
    """Test H2d: the MSE of A4 is within 10 % of the MSE of A3.

    H2d is "The closed form is within 10% of a learned allocator" (v3,
    section 2). Its part (ii) is removed in v3. The statistic is
    ``mean(A4) / mean(A3) - 1`` over states. The verdict uses the 95 %
    interval (``make_rng(config.seed, system, "bootstrap", "H2d")``) for the
    band ``(-inf, 0.10]``, closed at 0.10 (v3: "upper bound <= 0.10"). It
    passes if the upper bound is at most 0.10. It fails if the lower bound is
    above 0.10, and else it is inconclusive, with the 50-state minimum. The
    failure rule applies.

    No single resample value can be equal to 0.10. Near 0.1, the subtraction
    is exact on a multiple of ``2**-52``, and 0.1 is not such a multiple. But
    the interpolated percentile bound can be equal to 0.10, so the code must
    handle the edge.

    Parameters
    ----------
    scores : dict[str, RuleScores]
        Scores of the core test split.
    config : StudyConfig
        Study configuration.
    system : str
        System name, a label of the bootstrap generator.

    Returns
    -------
    dict
        ``in_distribution_excess``, ``ci``, ``n_failed_resamples``,
        ``verdict``, ``reason`` and ``pass``.
    """
    a3, a4 = scores["A3"].state_mse_ref, scores["A4"].state_mse_ref
    boot = block_bootstrap_counted(
        lambda idx: float(a4[idx].mean() / a3[idx].mean() - 1.0),
        len(a3),
        config.bootstrap_resamples,
        config.bootstrap_block,
        make_rng(config.seed, system, "bootstrap", "H2d"),
        H1_LEVEL,
    )
    verdict, reason = criterion_verdict(
        boot.estimate,
        boot.lower,
        boot.upper,
        H2D_BAND,
        (True, True),
        n_states=len(a3),
    )
    return {
        "in_distribution_excess": boot.estimate,
        "ci": [boot.lower, boot.upper],
        "n_failed_resamples": boot.n_failed,
        **criterion_decision(verdict, reason),
    }
