"""Apply the Holm step to the two RQ5 hypotheses H5a and H5b.

Hypothesis H5a says that the normalized mean squared error of the hybrid
is at most 20 % above that of the next-generation reservoir computing
(NGRC) forecaster. The hybrid takes its weights from the profile of the
four local predictability conditions (LPC). Hypothesis H5b says that the
*LPC model* diagnoses the cause of a forecast failure better than the
*empirical model*. The first classifier reads the LPC profile, the second
the raw noisy history. The H5b outcome is the system-averaged difference
of the *macro-F1*, the mean of the F1 scores of the classes. See tests T5a
and T5b in docs/agent/notes/rq5/plan-t5a.md and plan-t5bde.md.

The *Holm step* adjusts the p-values of a family of hypotheses so that the
family-wise error rate stays at ``alpha``. The family stage applies
``holm_family`` once, to the two bootstrap p-values. The unadjusted
readings are in the result beside the adjusted readings.
"""

from __future__ import annotations

import math
from collections.abc import Sequence
from dataclasses import dataclass

from lpcstudy.phase_j.analysis import LABEL
from lpcstudy.statistics.multiple_tests import holm_adjust

# Family-wise level of the Holm step (dimensionless).
ALPHA = 0.05
# Smallest meaningful system-averaged macro-F1 difference of H5b
# (dimensionless).
PRACTICAL_MARGIN = 0.05
# Fewest estimable systems for a conclusive H5b.
MIN_SYSTEMS = 2


@dataclass(frozen=True)
class FamilyResult:
    """Hold the outcome of the Holm step.

    Attributes
    ----------
    p_a, p_b : float
        Unadjusted p-values. ``p_b`` is 1 if H5b is inconclusive.
    adjusted_a, adjusted_b : float
        Holm-adjusted p-values.
    h5a_holds, h5b_holds : bool
        Readings from the adjusted p-values. H5b also needs the practical
        margin and at least two estimable systems.
    h5a_unadjusted, h5b_unadjusted : bool
        The same readings from the unadjusted p-values.
    h5b_inconclusive : bool
        True if ``p_b`` was set to 1.
    label : str
        The development label: ``analysis.LABEL`` plus "provisional
        thresholds".
    """

    p_a: float
    p_b: float
    adjusted_a: float
    adjusted_b: float
    h5a_holds: bool
    h5b_holds: bool
    h5a_unadjusted: bool
    h5b_unadjusted: bool
    h5b_inconclusive: bool
    label: str


def _check_p(value: float, name: str) -> None:
    """Make sure that the p-value ``value`` is in (0, 1].

    Raises
    ------
    ValueError
        If ``value`` is outside (0, 1] or is NaN. ``name`` names it.
    """
    if not (0.0 < value <= 1.0) or math.isnan(value):
        raise ValueError(f"{name} must lie in (0, 1], got {value}")


def holm_levels(
    p_a: float, p_b: float, alpha: float = ALPHA
) -> tuple[float, float]:
    """Return the one-sided levels of the Holm step for H5a and H5b.

    The one-sided level of rank ``r`` of ``m`` hypotheses is
    ``1 - alpha / (m - r + 1)``. With two hypotheses, the smaller p-value is
    tested at ``alpha / 2`` and the larger at ``alpha``. On a tie, H5a goes
    first, as in the stable sort of ``multiple_tests.holm_adjust``. Give the
    p-values after the inconclusive rule: ``p_b`` = 1 if H5b is
    inconclusive.

    Returns
    -------
    tuple[float, float]
        ``(level_a, level_b)``. At ``alpha`` = 0.05, the hypothesis with
        the smaller p-value gets 0.975 and the other gets 0.95.

    Raises
    ------
    ValueError
        For a p-value outside (0, 1].
    """
    _check_p(p_a, "p_a")
    _check_p(p_b, "p_b")
    first, second = 1.0 - alpha / 2.0, 1.0 - alpha
    return (first, second) if p_a <= p_b else (second, first)


def _seed_text(seed_id: str | Sequence[str]) -> str:
    """Return one seed id, or the pooled seeds joined by ``/``."""
    return seed_id if isinstance(seed_id, str) else "/".join(seed_id)


def holm_family(
    p_a: float,
    p_b: float,
    delta_avg: float,
    n_estimable: int,
    seed_id: str | Sequence[str],
    alpha: float = ALPHA,
    practical: float = PRACTICAL_MARGIN,
) -> FamilyResult:
    """Apply ``multiple_tests.holm_adjust`` to ``[p_a, p_b]``.

    H5b is inconclusive if fewer than ``MIN_SYSTEMS`` systems are
    estimable, or if ``delta_avg`` is not finite. Then ``p_b`` is set to 1
    before the step. H5a holds if the adjusted ``p_a`` is at most
    ``alpha``. H5b holds if all of these conditions are true: the adjusted
    ``p_b`` is at most ``alpha``, ``delta_avg >= practical``, and H5b is
    not inconclusive.

    Parameters
    ----------
    p_a : float
        Intersection-union p-value of H5a: the maximum p-value over the
        systems.
    p_b : float
        Bootstrap p-value of H5b, ``(1 + #{dF1* <= 0}) / (B + 1)``. Here
        ``dF1*`` is a resampled difference and ``B`` the resample count.
    delta_avg : float
        System-averaged macro-F1 difference (dimensionless).
    n_estimable : int
        Number of estimable systems.
    seed_id : str or sequence of str
        Seed id for the label. A pooled reading gives all of its seeds.
    alpha : float
        Family-wise level (dimensionless).
    practical : float
        Smallest meaningful ``delta_avg`` (dimensionless).

    Returns
    -------
    FamilyResult
        The p-values, the readings and the label.

    Raises
    ------
    ValueError
        For a p-value outside (0, 1].
    """
    _check_p(p_a, "p_a")
    inconclusive = n_estimable < MIN_SYSTEMS or not math.isfinite(delta_avg)
    used_b = 1.0 if inconclusive else p_b
    _check_p(used_b, "p_b")
    adjusted_a, adjusted_b = holm_adjust([p_a, used_b])
    practical_met = (not inconclusive) and delta_avg >= practical
    return FamilyResult(
        p_a=p_a,
        p_b=used_b,
        adjusted_a=adjusted_a,
        adjusted_b=adjusted_b,
        h5a_holds=adjusted_a <= alpha,
        h5b_holds=adjusted_b <= alpha and practical_met,
        h5a_unadjusted=p_a <= alpha,
        h5b_unadjusted=used_b <= alpha and practical_met,
        h5b_inconclusive=inconclusive,
        label=f"{LABEL.format(seed_id=_seed_text(seed_id))}; provisional thresholds",
    )


__all__ = ["FamilyResult", "holm_family", "holm_levels"]
