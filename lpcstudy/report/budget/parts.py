"""Read the stored intervals of a quantity of interest (QoI)."""

from __future__ import annotations

import math
from dataclasses import dataclass

from lpcstudy.report.budget.wording import QOI_KEYS


@dataclass(frozen=True)
class IntervalPart:
    """Hold the stored interval of one part of a QoI in one system.

    Attributes
    ----------
    label : str
        Name of the part, or the empty string for a QoI with one part.
    ci : list or None
        Stored interval ``[lo, hi]``, in the units of the QoI.
    se : list or None
        Monte Carlo standard errors of the two endpoints, in the same units.
    n_failed : int or None
        Number of failed bootstrap resamples.
    n_states : int or None
        Number of states in the statistic.
    """

    label: str
    ci: list | None
    se: list | None
    n_failed: int | None
    n_states: int | None = None

    @property
    def half_width(self) -> float | None:
        """Half the width of the interval, or None if there is no pair."""
        ci = self.ci
        if not isinstance(ci, (list, tuple)) or len(ci) != 2 or None in ci:
            return None
        return (float(ci[1]) - float(ci[0])) / 2.0

    @property
    def bounded(self) -> bool:
        """True if the interval exists and both bounds are finite."""
        width = self.half_width
        return width is not None and math.isfinite(width)


def _stored_part(label: str, block: dict) -> IntervalPart:
    """Return the part that a result block stores under the common keys."""
    return IntervalPart(
        label,
        block.get("ci"),
        block.get("ci_mc_se"),
        block.get("n_failed_resamples"),
        block.get("n_states"),
    )


def _range_part(result: dict) -> IntervalPart:
    """Return the part of H2a(i), which has its own keys."""
    return IntervalPart(
        "",
        result.get("range_ci"),
        result.get("ci_mc_se"),
        result.get("range_n_failed_resamples"),
        result.get("n_eligible_states"),
    )


def interval_parts(qoi: str, system: dict) -> list[IntervalPart] | None:
    """Return the stored interval parts of a QoI, or None if they are absent.

    ``system`` is the results of one system. A part is a piece of the
    criterion with its own interval. Only H2a(ii) has more than one.
    """
    result = system.get(QOI_KEYS[qoi])
    if not isinstance(result, dict):
        return None
    if qoi == "H2a(i)":
        return [_range_part(result)]
    if qoi == "H2a(ii)":
        parts = result.get("part_ii")
        if not isinstance(parts, dict):
            return None
        return [_stored_part(name, block) for name, block in parts.items()]
    block = {
        "H2b(i)": result.get("noise"),
        "H2b(ii)": result.get("library_change"),
        "H3c": result,
    }[qoi]
    return [_stored_part("", block)] if isinstance(block, dict) else None
