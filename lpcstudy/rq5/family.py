"""The Holm step over H5a and H5b (AM-8).

**Needs owner review before freeze** (statistics code).

``holm_family`` is applied once, in RQ5-19, to the two bootstrap p-values.
The unadjusted readings are returned beside the adjusted ones.
"""

from __future__ import annotations

import math
from collections.abc import Sequence
from dataclasses import dataclass

from lpcstudy.contribution import LABEL
from lpcstudy.statistics import holm_adjust

ALPHA = 0.05
PRACTICAL_MARGIN = 0.05
MIN_SYSTEMS = 2


@dataclass(frozen=True)
class FamilyResult:
    """The family outcome.

    Attributes
    ----------
    p_a, p_b : float
        Raw p-values; ``p_b`` is 1 if H5b is inconclusive.
    adjusted_a, adjusted_b : float
        Holm-adjusted p-values.
    h5a_holds, h5b_holds : bool
        Readings from the adjusted p-values (H5b also needs the practical
        margin and at least two estimable systems).
    h5a_unadjusted, h5b_unadjusted : bool
        The same readings from the raw p-values.
    h5b_inconclusive : bool
        ``p_b`` was set to 1.
    label : str
        The AM-5 label.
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
    if not (0.0 < value <= 1.0) or math.isnan(value):
        raise ValueError(f"{name} must lie in (0, 1], got {value}")


def holm_levels(
    p_a: float, p_b: float, alpha: float = ALPHA
) -> tuple[float, float]:
    """Return the one-sided levels Holm used for H5a and H5b (AM-43).

    With two hypotheses the smaller p-value is tested at ``alpha / 2``, the
    larger at ``alpha``; the one-sided level is ``1 - alpha / (m - rank + 1)``.
    On a tie H5a goes first, as with the stable sort of
    ``statistics.holm_adjust``. Pass the p-values after the inconclusive
    branch (``p_b`` = 1 if H5b is inconclusive).

    Returns
    -------
    tuple[float, float]
        ``(level_a, level_b)``: 0.975 and 0.95 at ``alpha`` = 0.05.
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
    """Apply ``statistics.holm_adjust`` to ``[p_a, p_b]`` (AM-8).

    If fewer than ``MIN_SYSTEMS`` systems are estimable, or ``delta_avg`` is
    not finite, H5b is inconclusive and ``p_b`` is set to 1 before the step.
    H5a holds if the adjusted ``p_a`` is at most ``alpha``. H5b holds if the
    adjusted ``p_b`` is at most ``alpha``, ``delta_avg >= practical`` and the
    systems suffice.

    Parameters
    ----------
    p_a : float
        Intersection-union p-value of H5a.
    p_b : float
        ``(1 + #{dF1* <= 0}) / (B + 1)``.
    delta_avg : float
        System-averaged macro-F1 difference.
    n_estimable : int
        Number of estimable systems.
    seed_id : str or sequence of str
        Id for the label; a pooled reading passes all its seeds.
    alpha : float
        Family-wise level.
    practical : float
        Smallest meaningful ``delta_avg``.

    Returns
    -------
    FamilyResult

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
