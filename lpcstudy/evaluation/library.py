"""Build the analog library of a simulated system at one noise level."""

from __future__ import annotations

from lpc.forecast.analog import AnalogLibrary
from lpcstudy.data.context import SystemContext


def build_library(
    ctx: SystemContext, noise: float, size: int, horizon_max: int
) -> AnalogLibrary:
    """Build a library of ``size`` analogs at noise level ``noise``.

    The library holds the first ``size`` admissible points, so a smaller
    library is a part of each larger library. ``horizon_max`` is the largest
    forecast horizon (steps).
    """
    noisy = ctx.library_clean + noise * ctx.library_unit_noise
    indices = ctx.library_admissible(size, horizon_max)
    return AnalogLibrary.from_series(noisy, indices, ctx)
