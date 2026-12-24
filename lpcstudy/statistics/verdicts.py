"""Turn an interval and a fixed bound into a verdict."""

from __future__ import annotations

from collections.abc import Iterable
from typing import Literal

import numpy as np

MIN_STATES: int = 50
"""Fewest states that a bootstrap statistic can use: 10 blocks of 5 states.

With fewer states, a verdict is inconclusive. See DEC-0008 A3 (verdict
guards) in docs/agent/records/decisions.md.
"""

# The three verdict words of one criterion.
Verdict = Literal["pass", "fail", "inconclusive"]

# The same words, for the check of a verdict label at run time.
_VERDICTS: tuple[str, ...] = ("pass", "fail", "inconclusive")

V3_SYSTEMS: tuple[str, ...] = ("lorenz63", "rossler", "chua")
"""The three systems of v3, section 7. The overall verdict covers these."""


def interval_verdict(
    lower: float,
    upper: float,
    band: tuple[float, float],
    closed: tuple[bool, bool] = (True, True),
) -> Verdict:
    """Compare an interval with a target band, for the bands of v3 section 2.

    The verdict is "pass" if the interval is inside the band, and "fail" if
    it is fully outside the band. Otherwise it is "inconclusive". A band
    ``(a, b)`` with ``a = -inf`` or ``b = +inf`` is one-sided, and its
    infinite edge is always satisfied. ``closed`` tells if each finite edge
    is in the band. The comparison uses the unrounded float64 values. See
    DEC-0008 A1 (boundary rule) in docs/agent/records/decisions.md.

    Parameters
    ----------
    lower, upper : float
        Interval bounds, ``lower <= upper``. A NaN bound gives
        "inconclusive".
    band : tuple[float, float]
        Band edges ``a < b``.
    closed : tuple[bool, bool], optional
        Whether the lower and upper edges are in the band.

    Returns
    -------
    Verdict
        "pass", "fail" or "inconclusive".

    Raises
    ------
    ValueError
        If the band does not have ``a < b``, or if ``lower > upper``.
    """
    edge_a, edge_b = band
    if not edge_a < edge_b:
        raise ValueError(f"band edges must satisfy a < b; got {band}")
    if lower > upper:
        raise ValueError(
            f"interval needs lower <= upper; got ({lower}, {upper})"
        )
    if np.isnan(lower) or np.isnan(upper):
        return "inconclusive"
    closed_a, closed_b = closed
    inside_a = edge_a == -np.inf or (
        lower >= edge_a if closed_a else lower > edge_a
    )
    inside_b = edge_b == np.inf or (
        upper <= edge_b if closed_b else upper < edge_b
    )
    if inside_a and inside_b:
        return "pass"
    below = edge_a > -np.inf and (
        upper < edge_a if closed_a else upper <= edge_a
    )
    above = edge_b < np.inf and (
        lower > edge_b if closed_b else lower >= edge_b
    )
    return "fail" if below or above else "inconclusive"


def _check_labels(labels: Iterable[object]) -> None:
    """Make sure that each label is one of the three verdict words.

    Raises
    ------
    ValueError
        If a label is not "pass", "fail" or "inconclusive".
    """
    unknown = [label for label in labels if label not in _VERDICTS]
    if unknown:
        raise ValueError(f"unknown verdict(s) {unknown}")


def combine_verdicts(parts: Iterable[Verdict]) -> Verdict:
    """Combine the verdicts of the parts of one criterion (v3, section 7).

    Parameters
    ----------
    parts : Iterable[Verdict]
        One or more verdicts.

    Returns
    -------
    Verdict
        "fail" if a part fails. Otherwise "pass" if all parts pass.
        Otherwise "inconclusive".

    Raises
    ------
    ValueError
        If ``parts`` is empty or has a string that is not a verdict.
    """
    listed = list(parts)
    if not listed:
        raise ValueError("combine_verdicts needs at least one part")
    _check_labels(listed)
    if "fail" in listed:
        return "fail"
    return "pass" if all(part == "pass" for part in listed) else "inconclusive"


def overall_verdict(
    by_system: dict[str, Verdict], required: tuple[str, ...] = V3_SYSTEMS
) -> tuple[str, list[str]]:
    """Combine the verdicts of the systems into one (v3, section 7).

    The result is "supported" if each system in ``required`` is present and
    passes. It is "not supported" if a present system fails, whatever is
    missing. Otherwise it is "inconclusive". A missing system has no pass.
    So a smoke or development run with fewer than the three v3 systems can
    never read "supported". ``required`` is the constant ``V3_SYSTEMS``,
    never the systems of the run configuration. The rule gives a result for
    each mix of the three verdicts and missing systems. Only an empty input
    and bad labels raise an error (see Raises). The intersection-union argument
    of v3 section 7 controls the error rate of "supported" only. "Not
    supported" is a union over the systems. See DEC-0016 (overall verdict
    and its error rate) in docs/agent/records/decisions.md.

    Parameters
    ----------
    by_system : dict[str, Verdict]
        Verdict of each system that was run.
    required : tuple[str, ...], optional
        Systems that must all pass. The default is the three v3 systems.

    Returns
    -------
    tuple[str, list[str]]
        The overall verdict and the systems of ``required`` that are absent,
        in the order of ``required``.

    Raises
    ------
    ValueError
        If ``by_system`` is empty, or has a system that is not in
        ``required`` (a system outside v3 must not decide "not supported"),
        or has a value that is not "pass", "fail" or "inconclusive".
    """
    if not by_system:
        raise ValueError(
            "overall_verdict needs at least one system with a verdict"
        )
    outside = [name for name in by_system if name not in required]
    if outside:
        raise ValueError(
            f"system(s) {outside} are not in required {list(required)}"
        )
    _check_labels(by_system.values())
    missing = [name for name in required if name not in by_system]
    values = list(by_system.values())
    if "fail" in values:
        return "not supported", missing
    if not missing and all(v == "pass" for v in values):
        return "supported", missing
    return "inconclusive", missing


def criterion_verdict(
    estimate: float,
    lower: float,
    upper: float,
    band: tuple[float, float],
    closed: tuple[bool, bool] = (True, True),
    *,
    n_states: int,
) -> tuple[Verdict, str | None]:
    """Return the verdict of one criterion and its reason.

    The verdict guards apply in this order (see ``MIN_STATES``):

    1. If ``n_states < MIN_STATES``: inconclusive, reason "n_states < 50".
    2. If the estimate is not finite, or a bound is NaN: inconclusive,
       reason "not computable".
    3. Otherwise ``interval_verdict``. The reason is None for pass and
       fail. For inconclusive, it is "failed resamples >= threshold" if a
       bound is infinite, and "interval meets band edge" if not.

    Parameters
    ----------
    estimate : float
        Point estimate on all states.
    lower, upper : float
        Interval bounds (see ``percentile_interval``).
    band, closed
        As in ``interval_verdict``.
    n_states : int
        Number of states in the full sample, after the removal of the states
        with a value that is not finite.

    Returns
    -------
    tuple[Verdict, str | None]
        The verdict and the reason.
    """
    if n_states < MIN_STATES:
        return "inconclusive", f"n_states < {MIN_STATES}"
    if not np.isfinite(estimate) or np.isnan(lower) or np.isnan(upper):
        return "inconclusive", "not computable"
    verdict = interval_verdict(lower, upper, band, closed)
    if verdict != "inconclusive":
        return verdict, None
    if np.isinf(lower) or np.isinf(upper):
        return verdict, "failed resamples >= threshold"
    return verdict, "interval meets band edge"
