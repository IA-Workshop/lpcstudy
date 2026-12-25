"""Report how long the analog forecast stays good, as a reference (V3).

The *valid-prediction time* of the analog forecaster (CP) is the time that its
forecast stays within the tolerance, measured against the noisy verifying
observation. It is a reference against Zhang and Gilpin (2026, v3 references).
The study reports it and does not gate it.
"""

from __future__ import annotations

import numpy as np

from lpc.forecast.analog import AnalogLibrary
from lpc.forecast.setup import ForecastSetup
from lpc.horizon.crossing import realized_horizon
from lpc.horizon.survival import kaplan_meier
from lpcstudy.evaluation.clipping import DRAW_COLUMN, DRAW_COUNTERS
from lpcstudy.evaluation.draws import DrawBatch, forecast_draws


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
    """Return the median valid-prediction time of CP and the handling counts.

    The caller records and removes ``handling``, so the validation result gets
    no new leaf.

    Parameters
    ----------
    unit_noise, verify_unit : np.ndarray
        Standard-normal query noise ``(n, 1, D)`` and verification noise ``(n,
        1, H_max)`` for ``n`` states and ``D`` delay coordinates.
    horizon_max, reference_horizon, steps_per_lyapunov : int
        Largest horizon and ``H_ref`` (steps), and steps per Lyapunov time.
    theta : float
        Tolerance (units of ``sigma_x``).
    """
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
            **_handling(batch, setup),
            "n_states": len(rows),
            "n_draws": unit_noise.shape[1],
            "n_horizons": len(horizons),
        },
    }


def _handling(batch: DrawBatch, setup: ForecastSetup) -> dict:
    """Return the counts and fit arrays of the forecasts for the record.

    Only the CP clip can change this check. The physics-based forecast is
    computed but not used, so its counters have no effect.
    """
    return {
        "handled": {
            name: int(batch.handled[:, DRAW_COLUMN[name]].sum())
            for name in DRAW_COUNTERS
        },
        "clip_entries": dict(batch.clip_entries),
        "noise": setup.noise,
        "dof": setup.ctx.embed_dim - setup.ctx.spec.dim,
        "lm": (batch.lm_residual, batch.lm_accepted, batch.lm_late),
    }
