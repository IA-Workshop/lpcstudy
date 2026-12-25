"""Make the draws that score a blend, with the estimated conditions."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from lpc.blend.errors import ForecastErrors
from lpc.forecast.analog import AnalogLibrary
from lpc.forecast.estimates import (
    ConditionEstimates,
    model_growth,
    noise_sensitivity,
)
from lpcstudy.evaluation.clipping import DRAW_COLUMN, sum_entries
from lpcstudy.evaluation.draws import (
    LM_FIELDS,
    DrawBatch,
    chunk_rows,
    forecast_draws,
    stack_fields,
)
from lpcstudy.evaluation.setup import (
    ScoringSetup,
)


@dataclass
class EvaluationDraws(ForecastErrors, ConditionEstimates):
    """Hold the evaluation draws and their deployable features.

    The evaluation draws are independent of the oracle draws. They copy what
    a real forecaster sees, so each feature uses only the observations.
    Shapes use ``n`` states, ``E`` draws, ``nH`` horizons and the embedding
    dimension ``D``. A field with the default None is absent in draws that a
    test builds by hand.
    """

    gain_proxy: np.ndarray
    """Model amplification ``g_H(s_hat)`` at ``horizons``, ``(n, E, nH)``."""

    inputs: np.ndarray
    """Noisy delay vectors, ``(n, E, D)``."""

    handled: np.ndarray | None = None
    """Handling counts, one column for each ``DRAW_COUNTERS`` entry.

    The ``gain_*`` columns are included. The shape is ``(n, columns)``."""

    clip_entries: dict[str, int] | None = None
    """``ENTRY_COUNTERS`` totals. A subset sets it to None."""

    lm_residual: np.ndarray | None = None
    """Final Levenberg-Marquardt cost of each estimate, ``(n, E)``."""

    lm_accepted: np.ndarray | None = None
    """Accepted Levenberg-Marquardt iterations, ``(n, E)``."""

    lm_late: np.ndarray | None = None
    """The ``late_progress`` flag of each estimate, ``(n, E)``."""

    clip_sign_ref: np.ndarray | None = None
    """Sign of each clipped PLP error at ``H_ref``, as in ``DrawBatch``.

    It is only for ``H_ref``, so a row subset slices it and the horizon slices
    of the sweep views keep it."""

    def subset(self, rows: np.ndarray) -> "EvaluationDraws":
        """Return the draws of a subset of states.

        ``clip_entries`` becomes None, and a field that is None stays None.
        """

        views = {
            k: None if k == "clip_entries" or v is None else v[rows]
            for k, v in self.__dict__.items()
            if k != "horizons"
        }
        return EvaluationDraws(horizons=self.horizons, **views)


def evaluation_draws(
    setup: ScoringSetup,
    library: AnalogLibrary,
    split: str,
    unit_noise: np.ndarray,
    verify_unit: np.ndarray,
    horizons: np.ndarray,
    growth_window: int,
    synth_unit: np.ndarray,
    chunk_traj: int = 6000,
    reference_horizon: int | None = None,
) -> EvaluationDraws:
    """Compute the forecast errors and deployable features of evaluation draws.

    The noise arrays are standard normal. ``unit_noise`` perturbs the queries,
    ``(n, E, D)``, independent of the oracle draws. ``verify_unit`` perturbs
    the verifying observations, ``(n, E, H_max)``. ``synth_unit`` gives the
    ``K`` perturbations of each query for the noise sensitivity,
    ``(n, E, K, D)``. ``growth_window`` is the window of the growth exponent
    (steps). ``chunk_traj`` is the number of trajectories in each chunk, and
    no value depends on it. ``reference_horizon`` is as in
    ``forecast_draws``.
    """
    n_states, n_draws, _ = unit_noise.shape
    parts, entries = [], []
    for rows in chunk_rows(n_states, n_draws, chunk_traj):
        batch = forecast_draws(
            setup,
            library,
            split,
            rows,
            unit_noise[rows],
            horizons,
            reference_horizon,
        )
        entries.append(batch.clip_entries)
        parts.append(
            {name: getattr(batch, name) for name in COPIED_FIELDS}
            | _growth_features(setup, batch, horizons, window=growth_window)
            | {
                "noise_sens": noise_sensitivity(
                    setup, library, batch.inputs, synth_unit[rows]
                )
            }
        )
    return EvaluationDraws(
        horizons=np.asarray(horizons),
        verify_noise=setup.noise * verify_unit[:, :, horizons - 1],
        clip_entries=sum_entries(entries),
        **stack_fields(parts),
    )


COPIED_FIELDS: tuple[str, ...] = (
    "cp_err",
    "plp_err",
    "distance",
    "est_nu",
    "inputs",
    "clip_sign_ref",
    *LM_FIELDS,
)
"""Fields that ``EvaluationDraws`` takes from ``DrawBatch`` without change."""


def _growth_features(
    setup: ScoringSetup,
    batch: DrawBatch,
    horizons: np.ndarray,
    *,
    window: int,
) -> dict[str, np.ndarray]:
    """Return the growth rate and the gains of the model at each estimate.

    The third field, ``handled``, is that of the batch with the ``gain_*``
    columns filled.
    """
    shape = batch.est_states.shape[:2]
    states = batch.est_states.reshape(-1, batch.est_states.shape[-1])
    growth = model_growth(setup, states, int(horizons[-1]), window)
    handled = batch.handled.copy()
    for name, flags in (
        ("gain_replacements", growth.replaced),
        ("gain_floor", growth.floored),
    ):
        handled[:, DRAW_COLUMN[name]] = flags.reshape(shape).sum(axis=1)
    return {
        "growth_proxy": growth.rate.reshape(shape),
        "gain_proxy": growth.gains[:, horizons - 1].reshape(*shape, -1),
        "handled": handled,
    }
