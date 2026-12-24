"""Compute the indicative sizes and the 10% flag of the budget."""

from __future__ import annotations

import math
from dataclasses import dataclass
from statistics import NormalDist

from lpcstudy.report.budget.parts import IntervalPart
from lpcstudy.report.budget.wording import INTERVAL_UNBOUNDED

# A numerical row is small against the sampling half-width if and only if
# its size is strictly below this fraction of the half-width
# (dimensionless). The words "at least 10 times smaller" of the
# ``uq-budget`` skill differ only at equality.
FLAG_FRACTION = 0.1


@dataclass(frozen=True)
class DrawCheck:
    """Hold the result of check V4: does the number of draws matter?

    An *oracle draw* is one noise draw that gives one oracle estimate of the
    best weight ``w*``. V4 repeats the estimate with several numbers of
    draws. All weights are dimensionless.

    Attributes
    ----------
    half_width : float
        Median half-width of the 95% interval of ``w*`` at H_ref.
    mean_deviation : float
        Mean absolute deviation from the weight at the largest number of
        draws. NaN if absent.
    used_draws : int
        Number of draws ``M`` that the study uses.
    max_draws : int
        Largest number of draws in the check.
    """

    half_width: float
    mean_deviation: float
    used_draws: int
    max_draws: int


def below_tenth(size: float | None, half_width: float | None) -> str:
    """Flag a numerical row: "yes" if ``size < 0.1 * half_width``.

    The comparison is strict. Otherwise the result is "no".

    Returns
    -------
    str
        "yes" or "no". "not estimated" if ``size`` is None. "not estimated:
        interval unbounded" if ``half_width`` is None or not finite.
    """
    if size is None:
        return "not estimated"
    if half_width is None or not math.isfinite(half_width):
        return INTERVAL_UNBOUNDED
    return "yes" if size < FLAG_FRACTION * half_width else "no"


def oracle_range_bound(v4_half_width: float, horizons: int = 3) -> float:
    """Return F1: the indicative bias of the H2a(i) median range.

    F1 is the bias of a state with a true range of zero, from a finite
    number of oracle draws. The expected range of ``k`` independent
    ``N(0, s^2)`` values is ``k s / sqrt(pi)`` for ``k = horizons`` of 2 or
    3. Here ``s = v4_half_width / z_0.975`` is the standard deviation of the
    weight at H_ref. The draw noise is taken as independent across the
    horizons. F1 and ``v4_half_width`` are dimensionless.

    F1 is not a bound on the bias of the median range. A synthetic case
    reaches 1.38 F1 (section M5 of
    ``docs/archive/notes/2026-10-14-math-wu0003.md``). See DEC-0024 addendum
    A3 (F1 is an indicative value) in docs/agent/records/decisions.md.

    Raises
    ------
    ValueError
        If ``horizons`` is not 2 or 3.
    """
    if horizons not in (2, 3):
        raise ValueError(
            "the expected range is tabulated for 2 or 3 horizons; got "
            f"{horizons}"
        )
    return (
        horizons
        / math.sqrt(math.pi)
        * v4_half_width
        / NormalDist().inv_cdf(0.975)
    )


def oracle_change_share(check: DrawCheck, n_states: int, level: float) -> float:
    """Return F2: the oracle-draw share of the H2b(ii) half-width.

    F2 is an upper bound (dimensionless). For nested draws,
    ``Var(w_M - w_Mmax) = (1 - M/M_max) s^2``. A Gaussian has
    ``E|X| = sqrt(2/pi) sigma``. Thus the mean deviation ``a`` gives
    ``s_mean = a / (sqrt(2/pi) sqrt(1 - M/M_max))``, and
    ``F2 = z_L sqrt(2) s_mean / sqrt(n)``. Here ``z_L`` is the normal
    quantile of the level. The formula assumes that the draw noise has zero
    correlation across the two library sizes. It also assumes that the V4
    standard deviation at 10^4 is equal to that at 10^3.

    Raises
    ------
    ValueError
        If V4 has no larger number of draws, or ``n_states < 1``.
    """
    if check.used_draws >= check.max_draws or n_states < 1:
        raise ValueError(
            "F2 needs V4 at a larger M than the one used, and at least one "
            "state"
        )
    s_mean = check.mean_deviation / (
        math.sqrt(2.0 / math.pi)
        * math.sqrt(1.0 - check.used_draws / check.max_draws)
    )
    z_level = NormalDist().inv_cdf((1.0 + level) / 2.0)
    return z_level * math.sqrt(2.0) * s_mean / math.sqrt(n_states)


def mc_error_reason(part: IntervalPart, n_resamples: int, level: float) -> str:
    """Explain why ``intervals.endpoint_mc_error`` returned None.

    The function tests
    the conditions of that helper in the same order:

    1. A bound is infinite by the failure rule.
    2. The binomial window is not inside (0, 1) at this number of
       resamples B (condition 3 of the helper).
    3. Failed resamples reach the window (condition 2 of the helper).
    """
    if part.ci is not None and any(
        not math.isfinite(float(bound)) for bound in part.ci
    ):
        return "bound infinite (A3)"
    alpha = (1.0 - level) / 2.0
    spread = math.sqrt(alpha * (1.0 - alpha) / n_resamples)
    if alpha - spread <= 0.0 or (1.0 - alpha) + spread >= 1.0:
        return f"B = {n_resamples} too small for the binomial window"
    if part.n_failed:
        return (
            f"failed resamples (F = {part.n_failed}) within one binomial SE of the "
            "endpoint"
        )
    return "the endpoint error is undefined for these inputs"
