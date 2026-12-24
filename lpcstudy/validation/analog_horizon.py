"""Report how long the analog forecast stays good, as a reference."""

from __future__ import annotations

import numpy as np

from lpc.forecast.analog import AnalogLibrary
from lpc.forecast.draws import ForecastSetup
from lpc.horizon.crossing import realized_horizon
from lpc.horizon.survival import kaplan_meier


def check_cp_horizon(
    setup: ForecastSetup,
    library: AnalogLibrary,
    unit_noise: np.ndarray,
    verify_unit: np.ndarray,
    horizon_max: int,
    theta: float,
    steps_per_lyapunov: int,
    reference_horizon: int | None = None,
) -> dict:
    """Report the valid-prediction time of CP, as a reference (V3).

    The valid-prediction time is the time that the forecast stays within
    the tolerance ``theta``, measured against the noisy verifying
    observation. It is a reference against Zhang and Gilpin (2026, v3
    references). The study reports it and does not gate it.

    Parameters
    ----------
    setup : ForecastSetup
        Forecasters at the core noise level.
    library : AnalogLibrary
        Core library.
    unit_noise : np.ndarray
        Standard-normal query noise, shape ``(n, 1, D)`` for ``n`` states
        and ``D`` delay coordinates.
    verify_unit : np.ndarray
        Standard-normal verification noise, shape ``(n, 1, H_max)``.
    horizon_max : int
        Largest horizon ``H_max`` (steps).
    theta : float
        Tolerance (units of ``sigma_x``).
    steps_per_lyapunov : int
        Number of steps in one Lyapunov time.
    reference_horizon : int, optional
        ``H_ref`` (steps), for the ``H_ref`` columns of the handling counts.

    Returns
    -------
    dict
        * ``cp_median_vpt_lyapunov``: the Kaplan-Meier median CP horizon,
          in Lyapunov times.
        * ``handling``: the counts of the forecasts (column sums of
          ``handled``, ``clip_entries``, sizes, the noise level, ``D - m``
          and the Levenberg-Marquardt arrays of the estimates). The caller
          records and removes it, so the validation result gets no new
          leaf. Only the CP clip can change this check. PLP is computed but
          not used, so the PLP counters of the record have no effect.
    """
    # Import here: only this check uses these names.
    from lpc.forecast.clipping import DRAW_COLUMN, DRAW_COUNTERS
    from lpc.forecast.draws import forecast_draws

    horizons = np.arange(1, horizon_max + 1)
    rows = np.arange(len(unit_noise))
    batch = forecast_draws(
        setup, library, "test", rows, unit_noise, horizons, reference_horizon
    )
    err = batch.cp_err[:, 0] - setup.noise * verify_unit[:, 0]
    dur, ev = realized_horizon(err, horizons, theta)
    return {
        "cp_median_vpt_lyapunov": kaplan_meier(dur, ev, horizon_max).median()
        / steps_per_lyapunov,
        "handling": {
            "handled": {
                name: int(batch.handled[:, DRAW_COLUMN[name]].sum())
                for name in DRAW_COUNTERS
            },
            "clip_entries": dict(batch.clip_entries),
            "n_states": len(rows),
            "n_draws": unit_noise.shape[1],
            "n_horizons": len(horizons),
            "noise": setup.noise,
            "dof": setup.ctx.embed_dim - setup.ctx.spec.dim,
            "lm": (batch.lm_residual, batch.lm_accepted, batch.lm_late),
        },
    }
