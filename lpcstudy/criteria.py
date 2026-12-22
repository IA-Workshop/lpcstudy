"""Hold the pre-registered criteria of the study, each with its source.

A *criterion* is a level, band, bound or margin that was fixed before the
results were seen. Each constant has the citation of the document that fixes
it. Do not change a value here without the approval of the owner.

The modules that use a criterion import it under its old name, so the old
attribute (for example ``analysis.H3A_ALPHA``) stays available.

Sources:

* v3: docs/study/proposal_and_methods_v3.md.
* procedure: docs/study/procedure_conf1.md.
* DEC-0008: docs/agent/records/decisions.md.
* phase J plan: docs/agent/notes/2026-10-26-phase-j-lpc-contribution-plan.md.
* math spec: docs/agent/notes/2026-10-26-phase-j-math-spec.md.
* draft: the ablation draft that ``ablation`` cites.
"""

from __future__ import annotations

import numpy as np

# Interval levels (dimensionless).

# Primary endpoints H2a, H2b and H3c: 5 % split over three (Bonferroni);
# v3, section 7.
PRIMARY_LEVEL = 1.0 - 0.05 / 3.0
# Every other interval, with no multiplicity adjustment; v3, section 7.
SECONDARY_LEVEL = 0.95
# The H1 intervals use the secondary level; v3, section 7.
H1_LEVEL = SECONDARY_LEVEL

# Verdict guard: fewest states for a bootstrap statistic, 10 blocks of 5;
# DEC-0008 A3.
MIN_STATES: int = 50

# Bands of the secondary statistics; v3, section 7, and procedure, section
# 6.5. Each band is (lower, upper) for the interval of a statistic. If an
# edge is closed, an interval that touches it is inside. The closed or open
# edges are part of the rule.

# H1a: ratio (1/d_fit) / (1/d_LB), closed (dimensionless).
H1A_BAND = (0.75, 1.25)
# H1b: slope, closed (dimensionless).
H1B_BAND = (0.8, 1.2)
# H1d: [0.7, inf) on each Spearman correlation, closed (dimensionless).
H1D_BAND = (0.7, float("inf"))
# H1c: PLP horizon ratio, closed (dimensionless).
H1C_BAND = (0.8, 1.25)
# H2c: the upper bound must be less than 0; the edge 0 is open (squared
# error units).
H2C_BAND = (float("-inf"), 0.0)
# Which edges of H2C_BAND are closed, (lower, upper).
H2C_CLOSED = (True, False)
# H2d: the upper bound must be at most 0.10; closed (dimensionless).
H2D_BAND = (float("-inf"), 0.10)
# H2a (i): the median range of w* must be below 0.1, open edge; v3,
# section 7.
H2A_RANGE_BAND = (-np.inf, 0.1)
# H2a (ii): each partial correlation inside this open band; v3, section 7.
H2A_PARTIAL_BAND = (-0.1, 0.1)
# H3a: bound on each Holm-adjusted log-rank p, strict; v3, section 2.
H3A_ALPHA = 0.01
# H3b: the Lambda_tilde importance of the weight tree inside [0, 0.2);
# procedure, section 6.5.
H3B_WEIGHT_BAND = (0.0, 0.2)
# Which edges of H3B_WEIGHT_BAND are closed, (lower, upper).
H3B_WEIGHT_CLOSED = (True, False)
# H3c: bound on the upper end of the MSE ratio A5/A4, closed; v3, section 7.
H3C_BOUND = 1.05
# Q-N: Delta R^2 between a small and a substantial gain; v3, section 7.
QN_SMALL = 0.05

# Validation gate E0; v3, section 6, and procedure, section 3.3.

# V1: relative error of the Jacobians and of the gain, strict.
V1_REL_ERR = 1e-4
# V2: closed band on the median Cramer-Rao ratio.
V2_BAND = (0.8, 1.2)
# V4: median bootstrap half-width of w* at the used M, closed.
V4_HALF_WIDTH = 0.05
# V5: largest Kaplan-Meier deviation, strict.
V5_MAX_DEV = 0.01
# V6: largest RK4 half-step difference over 1 LT, strict (units of sigma_x).
V6_MAX_DEV = 1e-3
# V7: closed band on the median efficiency and the median slope.
V7_BAND = (0.9, 1.1)

# Ablation readings; draft sections 6.1 and 7.2.

# Interval level of ablation (a); draft section 6.1.
A4_LEVEL: float = 1.0 - 0.05 / 3.0
# Interval level of row (b3), A5 without X; draft section 7.2.
A5_LEVEL: float = 1.0 - 0.05 / 3.0
# Interval level of rows (b1) and (b2). It must stay equal to the Q-N level,
# so that the row that drops N reproduces Q-N bit for bit.
PROFILE_LEVEL: float = 0.95
# Margin of the MSE-ratio reading table: the H3c band, with closed
# comparisons as in H3c.
RATIO_MARGIN: float = 1.05
# Boundary rule: largest test-weight change of a coefficient that counts as
# fitted at its bound 0. See ``ablation`` for the development evidence.
IDENTIFIABLE_CHANGE: float = 1e-6

# Phase J contribution and joint decisions.

# Family-wise error rate of the Holm families A, B and D, and the base of
# the levels 1 - 0.05/m; phase J plan, section 3.4.
FAMILY_ALPHA: float = 0.05
# Smallest Kish effective size for a determined ratio reading; math spec,
# section M-2, rule 1.
MIN_EFFECTIVE: int = MIN_STATES
# Share of test states above which B fits the w* = 1 part; math spec,
# M-3.
INDICATOR_SHARE: float = 0.05
# Level of the Shapley rows and the reference columns (estimates without a
# reading).
SHAPLEY_LEVEL: float = 0.95
# |z| above which a dependence-bias row is examined; math spec, addendum R3.
Z_OUTLIER: float = 4.0
# Retained skill between "keeps most" and "loses most"; phase J plan,
# section 4 C.
RETAIN_LEVEL: float = 0.5
# Quantile level of the trusted horizon and the false-trust target; phase J
# plan, section 4 C.
TRUST_LEVEL: float = 0.1
