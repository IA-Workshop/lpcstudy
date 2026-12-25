"""Hold the levels and limits that decide if a result passes.

These numbers were fixed before the results were seen, and only the owner can
change them. They are constants, not settings of ``config.StudyConfig``: an
option that moves a limit would make it possible to move it after a result. The
source is docs/study/proposal_and_methods_v3.md (v3, sections 2, 6 and 7).

A *band* is the pair (lower edge, upper edge). An interval passes if it is
inside the band. An edge is *closed* if a value on the edge passes. The study of
the error law has its own table, ``error_law.judge.CRITERIA``, and the screens
have theirs, ``screens.rules``.
"""

from __future__ import annotations

UNBOUNDED: float = float("inf")
"""Edge of a band that is open to one side."""

# Levels and sample sizes.
PRIMARY_LEVEL: float = 1.0 - 0.05 / 3.0
"""Confidence level of the primary endpoints (H2a, H2b, H3c).

The 5% error rate is split over three endpoints (Bonferroni)."""

SECONDARY_LEVEL: float = 0.95
"""Confidence level of every other interval (dimensionless)."""

MIN_STATES: int = 50
"""Fewest states that a bootstrap statistic can use: 10 blocks of 5 states.

With fewer states, a verdict is inconclusive. See DEC-0008 A3 (verdict
guards) in docs/agent/records/decisions.md."""

V3_SYSTEMS: tuple[str, ...] = ("lorenz63", "rossler", "chua")
"""The three systems of v3, section 7. The overall verdict covers these."""

# Checks of the numerical methods.
V4_MAX_HALF_WIDTH: float = 0.05
"""V4: largest median half-width of the oracle weight (dimensionless)."""

V7_BAND: tuple[float, float] = (0.9, 1.1)
"""V7: band on the slope and on each efficiency, closed (v3, section 6;
Methods v2, section M10; dimensionless)."""

# H1: the errors of the two forecasts.
H1A_BAND: tuple[float, float] = (0.75, 1.25)
"""H1a: band on the ratio (1/d_fit) / (1/d_LB), closed (dimensionless)."""

H1B_BAND: tuple[float, float] = (0.8, 1.2)
"""H1b: band on the slope, closed (dimensionless)."""

H1C_BAND: tuple[float, float] = (0.8, 1.25)
"""H1c: band on the PLP horizon ratio, closed (dimensionless)."""

H1D_BAND: tuple[float, float] = (0.7, UNBOUNDED)
"""H1d: band on each Spearman correlation, closed (dimensionless)."""

# H2: the weight between the two forecasts.
H2A_RANGE_BAND: tuple[float, float] = (-UNBOUNDED, 0.1)
"""H2a part (i): the interval must be below 0.1, open edge.

The statistic is the median range of ``w*`` (dimensionless)."""

H2A_PARTIAL_BAND: tuple[float, float] = (-0.1, 0.1)
"""H2a part (ii): each interval must be inside this open band.

The statistic is a partial correlation (dimensionless).
"""

H2C_BAND: tuple[float, float] = (-UNBOUNDED, 0.0)
"""H2c: the upper bound must be less than 0 (squared error units)."""

H2C_CLOSED: tuple[bool, bool] = (True, False)
"""H2c: which edges of ``H2C_BAND`` are closed, (lower, upper)."""

H2D_BAND: tuple[float, float] = (-UNBOUNDED, 0.10)
"""H2d: the upper bound must be at most 0.10, closed (dimensionless).

No single resample value can be equal to 0.10: near 0.1, the subtraction is
exact on a multiple of 2**-52, and 0.1 is not one. But the interpolated
percentile bound can be equal to 0.10, so the edge matters."""

# H3: the groups of states.
H3A_ALPHA: float = 0.01
"""H3a: bound on each Holm-adjusted log-rank p (v3, section 2).

Each adjusted p must be less than this value (dimensionless).
"""

H3B_WEIGHT_BAND: tuple[float, float] = (0.0, 0.2)
"""H3b: band of the weight importance, ``[0, 0.2)`` (dimensionless)."""

H3C_BOUND: float = 1.05
"""H3c: bound on the upper end of the MSE ratio (closed, dimensionless)."""

# Estimates with a reading but no verdict.
QN_SMALL: float = 0.05
"""Q-N: bound between a small and a substantial gain (v3, section 7).

The gain is ``Delta R^2`` (dimensionless).
"""
