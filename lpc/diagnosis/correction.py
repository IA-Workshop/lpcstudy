"""Decide if the equations are right, or what change makes them right.

This is the decision of the *long-window method*. ``window_fit`` says how that
method differs from the blend method. ``diagnose`` gives one of three verdicts:

* ``ADEQUATE``: the believed equations explain the recent signal.
* ``CORRECTED``: they do not, but equations with changed parameters do. The
  change of each parameter is then the explanation.
* ``CANNOT_TELL``: no change of the parameters explains the signal. The
  fitted parameters are then not an explanation, because something else is
  wrong.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from lpc.diagnosis.parameter_fit import ParameterFit, correct_parameters
from lpc.diagnosis.settings import DiagnosisSettings
from lpc.diagnosis.window_fit import (
    WindowFit,
    fit_windows,
    make_window_fit,
    misfit_ratio,
    model_orbit,
)
from lpc.signal.model import SignalModel

ADEQUATE: str = "adequate"
CORRECTED: str = "parameters corrected"
CANNOT_TELL: str = "cannot tell"


@dataclass(frozen=True)
class Diagnosis:
    """Hold the verdict on the believed equations."""

    verdict: str
    """``ADEQUATE``, ``CORRECTED`` or ``CANNOT_TELL``."""

    ratio_before: float
    """Misfit ratio of the calibration windows with the believed equations."""

    ratio_after: float | None = None
    """The same with the corrected parameters. None if no correction ran."""

    correction: ParameterFit | None = None
    """The parameter fit. None if no correction ran."""

    windows: WindowFit | None = None
    """The fit of the calibration windows with the final parameters.

    None if the corrected equations have no bounded orbit."""


def library_segments(
    series: np.ndarray, first: int, size: int, *, length: int
) -> np.ndarray:
    """Cut ``size`` samples from ``first`` on into segments without overlap.

    ``length`` is the number of samples of one segment. The method was tested
    with 1.5 Lyapunov times. The last samples that do not fill a segment are
    left out.
    """
    count = size // length
    return series[first : first + count * length].reshape(count, length)


def diagnose(
    ctx: SignalModel,
    params: dict[str, float],
    windows: np.ndarray,
    segments: np.ndarray,
    noise: float,
    settings: DiagnosisSettings = DiagnosisSettings(),
) -> Diagnosis:
    """Test the believed equations, and correct their parameters if needed.

    ``params`` are the believed parameters, and ``ctx.spec`` holds the
    believed vector field. ``windows`` are noisy calibration windows,
    ``(n, length)``, and ``segments`` come from ``library_segments``. The two
    must not share samples. ``noise`` is the noise level ``rho``.
    """
    fit = make_window_fit(ctx, windows.shape[1])

    def refit(values: dict[str, float], orbit: np.ndarray) -> WindowFit:
        """Fit the windows with the given parameters."""
        return fit_windows(
            ctx, values, windows, orbit, fit=fit, settings=settings
        )

    orbit = model_orbit(ctx, params)
    found = refit(params, orbit)
    before = misfit_ratio(found, noise)
    if before <= settings.misfit_limit:
        return Diagnosis(ADEQUATE, before, windows=found)
    correction = correct_parameters(
        ctx, params, segments, noise, orbit, settings
    )
    try:
        orbit = model_orbit(ctx, correction.params)
    except ValueError:
        # Equations without a bounded orbit cannot explain a bounded signal.
        return Diagnosis(CANNOT_TELL, before, float("inf"), correction)
    found = refit(correction.params, orbit)
    after = misfit_ratio(found, noise)
    verdict = CORRECTED if after <= settings.misfit_limit else CANNOT_TELL
    return Diagnosis(verdict, before, after, correction, found)
