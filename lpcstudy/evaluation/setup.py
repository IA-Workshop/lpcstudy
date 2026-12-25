"""Hold what the scored forecasts need, with the clip of their errors."""

from __future__ import annotations

from dataclasses import dataclass

from lpc.forecast.setup import ForecastSetup
from lpcstudy.config import StudyConfig


@dataclass
class ScoringSetup(ForecastSetup):
    """Hold the inputs of both forecasts and the clip level of their errors."""

    error_clip: float = StudyConfig.error_clip
    """Clip level of a forecast error (units of sigma_x)."""
