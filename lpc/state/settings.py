"""Hold the settings of the fit of the hidden state."""

from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True)
class FitSettings:
    """Hold the tuning numbers of the Levenberg-Marquardt (LM) fit.

    The defaults fit a signal whose standard deviation is 1. The first two
    change the estimates. The last three change only the diagnostics.
    """

    start_damping: float = 1e-3
    """Damping of the first iteration (dimensionless)."""

    continuation_steps: int = 5
    """Number of LM iterations in each stage of the ``continuation`` start."""

    late_window: int = 3
    """Number of last LM iterations that ``late_progress`` examines."""

    late_decrease: float = 1e-6
    """Relative cost decrease that makes a late accepted step *material*.

    A *material* step lowers the cost by more than this fraction
    (dimensionless)."""

    switch_decrease: float = 1e-6
    """Relative cost decrease that makes a switch of start *material*.

    The fit keeps a start other than the network start if its final cost is
    strictly lower. Round-off between two fits of the same minimum often
    causes this. Only a decrease of more than this fraction of the network
    cost counts as a change of basin (dimensionless)."""
