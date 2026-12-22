"""Hold the shared names and the numerical floor of the study code.

The modules that used a copy of a name import it from here under the old
name. A random-stream label is not here: each label tuple stays where it is
used, with its own text and order.
"""

from __future__ import annotations

# The three core systems of v3, section 7. The overall verdict covers them.
CORE_SYSTEMS: tuple[str, ...] = ("lorenz63", "rossler", "chua")

# Label of every development table and record (phase J plan, section 3.4).
DEVELOPMENT_LABEL: str = (
    "DEVELOPMENT ({seed_id}): exploratory, not a hypothesis test"
)

# The three splits of a trajectory, in time order.
SPLITS: tuple[str, ...] = ("construction", "calibration", "test")

# The two kinds of LPC profile: exact (oracle) and estimated (deployable).
PROFILES: tuple[str, ...] = ("oracle", "deployable")

# The sources of the counts of a cell record, and the kinds of estimate in
# its ``lm`` block: the oracle draws, the evaluation draws, and a validation
# check (V3 or V4) that makes its own forecasts.
LM_KINDS: tuple[str, ...] = ("oracle", "eval", "check")

# Floor of a denominator, a logarithm argument or a distance. It is near
# the smallest normal float64 (2.2e-308) but not at it. Each site keeps its
# own comparison, ``<`` or ``<=``.
TINY: float = 1e-300
