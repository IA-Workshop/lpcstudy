"""Make the draws that score a blend, with the estimated conditions."""

from __future__ import annotations

from dataclasses import dataclass

import jax.numpy as jnp
import numpy as np

from lpc.conditions.instability import growth_exponent
from lpc.forecast.analog import AnalogLibrary, retrieval_spread
from lpc.forecast.clipping import DRAW_COLUMN, sum_entries
from lpc.forecast.draws import (
    LM_FIELDS,
    DrawBatch,
    ForecastSetup,
    chunk_rows,
    forecast_draws,
    stack_fields,
)


@dataclass
class EvaluationDraws:
    """Hold the evaluation draws and their deployable features.

    The evaluation draws are independent of the oracle draws. They copy what
    a real forecaster sees, so each feature uses only the observations.
    Shapes use ``n`` states, ``E`` draws, ``nH`` horizons and the embedding
    dimension ``D``. A field with the default None is absent in draws that a
    test builds by hand.
    """

    horizons: np.ndarray
    """Horizons (steps)."""

    cp_err: np.ndarray
    """CP errors against the noise-free truth, ``(n, E, nH)`` (sigma_x)."""

    plp_err: np.ndarray
    """PLP errors against the noise-free truth, ``(n, E, nH)`` (sigma_x)."""

    verify_noise: np.ndarray
    """Noise ``rho * z`` of the verifying observation, ``(n, E, nH)``."""

    distance: np.ndarray
    """Recurrence distance ``R``, ``(n, E)``."""

    est_nu: np.ndarray
    """Observability factor ``nu(s_hat)`` at the estimate, ``(n, E)``."""

    growth_proxy: np.ndarray
    """Growth rate ``Lambda_hat`` of the model at ``s_hat`` (1/step)."""

    gain_proxy: np.ndarray
    """Model amplification ``g_H(s_hat)`` at ``horizons``, ``(n, E, nH)``."""

    inputs: np.ndarray
    """Noisy delay vectors, ``(n, E, D)``."""

    noise_sens: np.ndarray
    """Deployable noise sensitivity ``N_hat``, ``(n, E)``."""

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


def sanitize_gains(
    gains: np.ndarray, window: int
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Replace the non-finite gains of the evaluation draws and flag them.

    ``gains`` holds ``g_H`` of ``N`` draws, ``(N, amp_steps)``. NaN and
    ``+inf`` become ``1e300``.

    Returns
    -------
    clean : np.ndarray
        Gains after the replacement.
    replaced : np.ndarray
        Boolean, ``(N,)``: a gain of the draw is not finite. The counter is
        ``gain_replacements``.
    floored : np.ndarray
        Boolean, ``(N,)``: after the replacement, a gain of the first
        ``window`` horizons is below ``1e-300``, the floor under the
        logarithm in ``growth_exponent``. The counter is ``gain_floor``.
    """
    replaced = ~np.isfinite(gains).all(axis=1)
    clean = np.nan_to_num(gains, nan=1e300, posinf=1e300)
    floored = (clean[:, :window] < 1e-300).any(axis=1)
    return clean, replaced, floored


def evaluation_draws(
    setup: ForecastSetup,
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
                "noise_sens": _noise_sensitivity(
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
    setup: ForecastSetup,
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
    amplify = setup.amplification(max(int(horizons[-1]), window))
    gains, replaced, floored = sanitize_gains(
        np.asarray(amplify(jnp.asarray(states))), window
    )
    handled = batch.handled.copy()
    for name, flags in (
        ("gain_replacements", replaced),
        ("gain_floor", floored),
    ):
        handled[:, DRAW_COLUMN[name]] = flags.reshape(shape).sum(axis=1)
    return {
        "growth_proxy": growth_exponent(gains, window).reshape(shape),
        "gain_proxy": gains[:, horizons - 1].reshape(*shape, -1),
        "handled": handled,
    }


def _noise_sensitivity(
    setup: ForecastSetup,
    library: AnalogLibrary,
    inputs: np.ndarray,
    unit: np.ndarray,
) -> np.ndarray:
    """Return the deployable noise sensitivity ``N_hat``, ``(n, E)``.

    This is a parametric bootstrap. It adds new noise to each observed delay
    vector and repeats the search for its analog.
    """
    perturbed = inputs[:, :, None, :] + setup.noise * unit
    found, _ = library.query(
        perturbed.reshape(-1, perturbed.shape[-1]), setup.n_analogs
    )
    vectors = library.analog_vectors(found).reshape(perturbed.shape)
    return retrieval_spread(vectors, setup.noise)
