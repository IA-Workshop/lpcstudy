"""Test H2d: the formula is as good as a learned rule."""

from __future__ import annotations

from lpc.randomness import make_rng
from lpcstudy.acceptance import H2D_BAND
from lpcstudy.config import StudyConfig
from lpcstudy.hypotheses.criteria import counted_interval, criterion_decision
from lpcstudy.records import RuleScores
from lpcstudy.statistics.verdicts import criterion_verdict


def h2d_empirical_comparison(
    scores: dict[str, RuleScores], config: StudyConfig, system: str
) -> dict:
    """Test H2d: the MSE of A4 is within 10 % of the MSE of A3.

    H2d is "The closed form is within 10% of a learned allocator" (v3, section
    2). Its part (ii) is removed in v3. The statistic is ``mean(A4) / mean(A3)
    - 1`` over states. The band is ``(-inf, 0.10]``, closed (v3: "upper bound
    <= 0.10"), with the 50-state minimum.

    Parameters
    ----------
    scores : dict[str, RuleScores]
        Scores of the core test split.
    system : str
        System name, a label of the bootstrap generator.
    """
    a3, a4 = scores["A3"].state_mse_ref, scores["A4"].state_mse_ref
    boot = counted_interval(
        config,
        lambda idx: float(a4[idx].mean() / a3[idx].mean() - 1.0),
        len(a3),
        make_rng(config.seed, system, "bootstrap", "H2d"),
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
