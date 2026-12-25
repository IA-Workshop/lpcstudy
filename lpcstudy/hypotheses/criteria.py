"""Levels and result helpers that the hypothesis modules share.

Each hypothesis function returns a ``dict`` for JSON: the point estimate, a
block-bootstrap interval and the pre-registered threshold. A *block
bootstrap* redraws runs of consecutive states with replacement, so that it
respects the time order of neighboring states.

* A criterion has the ``verdict`` ``pass``, ``fail`` or ``inconclusive``,
  and a ``reason`` for the last one (DEC-0008 A1 and A3, DEC-0012; v3,
  section 7). ``pass`` is ``verdict == "pass"``.
* A result is inconclusive if it cannot be computed, or if its interval
  touches a band edge.
* The *failure rule*: a resample with no finite value is counted in
  ``n_failed_resamples`` and widens the interval. It is never dropped.
* Only the owner can change a band, a bound, or a branch that encodes them:
  closed or open edges, the 50-state minimum, the order of the guards.
"""

from __future__ import annotations

import numpy as np

from lpcstudy.config import StudyConfig
from lpcstudy.statistics.bootstrap import (
    BootstrapInterval,
    block_bootstrap_counted,
    block_bootstrap_dropped,
)
from lpcstudy.statistics.intervals import percentile_interval
from lpcstudy.statistics.verdicts import combine_verdicts

# Confidence level of the primary endpoints (H2a, H2b, H3c): the 5% error rate
# is split over three endpoints (Bonferroni).
PRIMARY_LEVEL = 1.0 - 0.05 / 3.0


# Confidence level of every other interval (dimensionless).
H1_LEVEL = 0.95


# Names of the four columns of the deployable LPC profile, in column order:
# recurrence, observability, instability and noise sensitivity.
PROFILE_NAMES = (
    "log_eps_tilde",
    "log_nu_tilde",
    "lambda_tilde",
    "log_noise_sens",
)


def bootstrap_statistic(
    config: StudyConfig,
    stat,
    n_items: int,
    rng: np.random.Generator,
    level: float = 0.95,
) -> tuple[float, float, float, int]:
    """Return a block-bootstrap estimate, interval and dropped count.

    The bootstrap drops a resample with a NaN value. The callers, V7 and the
    CP part of H1b, give the count as ``n_dropped_resamples``. The call
    consumes the generator, so each call needs its own.

    Parameters
    ----------
    config : StudyConfig
        Study configuration: number of resamples and block length.
    stat : callable
        Statistic of an index array of resampled states.
    n_items : int
        Number of states.
    rng : np.random.Generator
        Generator of the resample indices.
    level : float
        Confidence level (dimensionless).
    """
    return block_bootstrap_dropped(
        stat,
        n_items,
        config.bootstrap_resamples,
        config.bootstrap_block,
        rng,
        level,
    )


def counted_interval(
    config: StudyConfig,
    stat,
    n_items: int,
    rng: np.random.Generator,
    level: float = H1_LEVEL,
) -> BootstrapInterval:
    """Return a block-bootstrap interval that applies the failure rule.

    The arguments are those of :func:`bootstrap_statistic`. The call consumes
    the generator. Two calls with equal new generators and equal ``n_items``
    use the same resamples, so their statistics are paired.
    """
    return block_bootstrap_counted(
        stat,
        n_items,
        config.bootstrap_resamples,
        config.bootstrap_block,
        rng,
        level,
    )


def masked_logit(weight: np.ndarray, rows: np.ndarray) -> np.ndarray:
    """Return the logit ``ln(w / (1 - w))`` of ``weight`` on ``rows``, else 0.

    Outside ``rows``, the placeholder weight 0.5 (logit 0) keeps the logarithm
    defined. The code never reads the placeholder.

    Parameters
    ----------
    weight : np.ndarray
        Weights in ``[0, 1]`` (dimensionless).
    rows : np.ndarray
        Boolean mask of the rows to transform.

    Returns
    -------
    np.ndarray
        Logits (dimensionless).
    """
    inner = np.where(rows, weight, 0.5)
    return np.log(inner / (1.0 - inner))


def interval_block(values: np.ndarray, level: float) -> tuple[list[float], int]:
    """Return ``[lower, upper]`` and the failed count of a column of values."""
    lo, hi, n_failed = percentile_interval(values, level)
    return [lo, hi], n_failed


def criterion_decision(verdict: str, reason: str | None) -> dict:
    """Return the ``verdict``, ``reason`` and ``pass`` keys of a result.

    Parameters
    ----------
    verdict : str
        "pass", "fail" or "inconclusive".
    reason : str or None
        The reason of an inconclusive verdict, else None.
    """
    return {"verdict": verdict, "reason": reason, "pass": verdict == "pass"}


def combined_decision(parts: dict[str, tuple[str, str | None]]) -> dict:
    """Return ``verdict``, ``reason`` and ``pass`` of a criterion with parts.

    All parts must pass, and one fail makes a fail (v3, section 7). The reason
    lists the inconclusive parts. It is None if the combined verdict is not
    inconclusive.

    Parameters
    ----------
    parts : dict[str, tuple[str, str or None]]
        Verdict and reason of each part, keyed by part name.

    Returns
    -------
    dict
        The keys of :func:`criterion_decision`.
    """
    verdict = combine_verdicts(v for v, _ in parts.values())
    reason = (
        "; ".join(
            f"{name}: {why}"
            for name, (v, why) in parts.items()
            if v == "inconclusive"
        )
        if verdict == "inconclusive"
        else None
    )
    return criterion_decision(verdict, reason)


# Research question 3 (RQ3, "compression", v3, section 2): can a few
# regimes of the four conditions carry the weight and the horizon?
def finite_or_none(value: float) -> float | None:
    """Return ``value`` as a float, or None if it is not finite.

    A degenerate fit is not a number, and JSON writes None as null.
    """
    return float(value) if np.isfinite(value) else None
