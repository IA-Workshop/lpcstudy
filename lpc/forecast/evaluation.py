"""Make the draws that score a blend, with the estimated conditions."""

from __future__ import annotations

from dataclasses import dataclass

import jax.numpy as jnp
import numpy as np

from lpc.conditions.instability import growth_exponent
from lpc.forecast.analog import AnalogLibrary, retrieval_spread
from lpc.forecast.clipping import DRAW_COLUMN, ENTRY_COUNTERS
from lpc.forecast.draws import (
    ForecastSetup,
    LM_FIELDS,
    forecast_draws,
    stack_optional,
)


@dataclass
class EvaluationDraws:
    """Hold the evaluation draws and their deployable features.

    The evaluation draws are independent of the oracle draws. They copy what
    a real forecaster sees, so each feature uses only the observations.
    Shapes use ``n`` states, ``E`` draws, ``nH`` horizons and the embedding
    dimension ``D``. A field with the default None is absent in draws that a
    test builds by hand.

    Attributes
    ----------
    horizons : np.ndarray
        Horizons (steps).
    cp_err, plp_err : np.ndarray
        Errors against the noise-free truth, ``(n, E, nH)`` (sigma_x).
    verify_noise : np.ndarray
        Noise ``rho * z`` of the verifying observation, ``(n, E, nH)``.
    distance : np.ndarray
        Recurrence distance ``R``, ``(n, E)``.
    est_nu : np.ndarray
        Observability factor ``nu(s_hat)`` at the estimate, ``(n, E)``.
    growth_proxy : np.ndarray
        Growth rate ``Lambda_hat`` of the model at ``s_hat``, ``(n, E)``
        (1/step).
    gain_proxy : np.ndarray
        Model amplification ``g_H(s_hat)`` at ``horizons``, ``(n, E, nH)``.
    inputs : np.ndarray
        Noisy delay vectors, ``(n, E, D)``.
    noise_sens : np.ndarray
        Deployable noise sensitivity ``N_hat``, ``(n, E)``: a parametric
        bootstrap of the retrieval around the observed delay vector.
    handled : np.ndarray or None
        Handling counts of each state, ``(n, len(DRAW_COUNTERS))``, int64,
        with the ``gain_*`` columns.
    clip_entries : dict[str, int] or None
        ``ENTRY_COUNTERS`` totals. A subset sets it to None.
    lm_residual, lm_accepted, lm_late : np.ndarray or None
        Levenberg-Marquardt diagnostics of each estimate, ``(n, E)``.
    clip_sign_ref : np.ndarray or None
        Sign of each clipped PLP error at ``H_ref``, ``(n, E)``, int8, as in
        ``DrawBatch``. It is only for ``H_ref``, so a row subset slices it
        and the horizon slices of the sweep views keep it.
    """

    horizons: np.ndarray
    cp_err: np.ndarray
    plp_err: np.ndarray
    verify_noise: np.ndarray
    distance: np.ndarray
    est_nu: np.ndarray
    growth_proxy: np.ndarray
    gain_proxy: np.ndarray
    inputs: np.ndarray
    noise_sens: np.ndarray
    handled: np.ndarray | None = None
    clip_entries: dict[str, int] | None = None
    lm_residual: np.ndarray | None = None
    lm_accepted: np.ndarray | None = None
    lm_late: np.ndarray | None = None
    clip_sign_ref: np.ndarray | None = None

    def subset(self, rows: np.ndarray) -> "EvaluationDraws":
        """Return the draws of a subset of states.

        ``clip_entries`` becomes None, and a field that is None stays None.
        """

        def pick(name: str, value):
            """Return the subset of one field."""
            if name == "horizons":
                return value
            return (
                None if name == "clip_entries" or value is None else value[rows]
            )

        return EvaluationDraws(
            **{k: pick(k, v) for k, v in self.__dict__.items()}
        )


def sanitize_gains(
    gains: np.ndarray, window: int
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Replace the non-finite gains of the evaluation draws and flag them.

    The values are ``np.nan_to_num(gains, nan=1e300, posinf=1e300)``. A draw
    is *replaced* if a gain of the draw is not finite. A draw is *floored*
    if, after the replacement, a gain of the first ``window`` horizons is
    below ``1e-300``. ``growth_exponent`` takes the logarithm of these gains,
    with ``1e-300`` as its floor.

    Parameters
    ----------
    gains : np.ndarray
        Amplification ``g_H`` of each draw, shape ``(N, amp_steps)`` for
        ``N`` draws (dimensionless).
    window : int
        Growth window (steps).

    Returns
    -------
    clean : np.ndarray
        Gains after the replacement.
    replaced, floored : np.ndarray
        Boolean, ``(N,)``. The counters ``gain_replacements`` and
        ``gain_floor`` count these draws.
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

    Parameters
    ----------
    setup : ForecastSetup
        Forecasters.
    library : AnalogLibrary
        Analog library.
    split : str
        Split name.
    unit_noise : np.ndarray
        Standard-normal query noise, shape ``(n, E, D)``, independent of the
        oracle draws.
    verify_unit : np.ndarray
        Standard-normal noise of the verifying observations, shape
        ``(n, E, H_max)``.
    horizons : np.ndarray
        Horizons (steps).
    growth_window : int
        Window of the deployable growth exponent (steps).
    synth_unit : np.ndarray
        Standard-normal synthetic perturbations, shape ``(n, E, K, D)``,
        for ``K`` perturbations. They give the deployable noise
        sensitivity: a parametric bootstrap around each observed delay
        vector.
    chunk_traj : int, optional
        Trajectories in each chunk.
    reference_horizon : int, optional
        ``H_ref`` (steps), for the ``H_ref`` clip columns of ``handled``, as
        in ``forecast_draws``.

    Returns
    -------
    EvaluationDraws
        Errors, deployable features and the handling counts. The values do
        not depend on ``chunk_traj``.
    """
    n_states, n_draws, _ = unit_noise.shape
    per_chunk = max(1, chunk_traj // n_draws)
    parts: dict[str, list[np.ndarray]] = {
        k: []
        for k in (
            "cp_err",
            "plp_err",
            "distance",
            "est_nu",
            "growth_proxy",
            "gain_proxy",
            "inputs",
            "noise_sens",
            "handled",
        )
    }
    lm_parts: dict[str, list[np.ndarray | None]] = {k: [] for k in LM_FIELDS}
    clip_entries = dict.fromkeys(ENTRY_COUNTERS, 0)
    sign_parts: list[np.ndarray | None] = []
    amp_steps = max(int(horizons[-1]), growth_window)
    amp_fn = setup.amplification(amp_steps)
    for start in range(0, n_states, per_chunk):
        rows = np.arange(start, min(n_states, start + per_chunk))
        batch = forecast_draws(
            setup,
            library,
            split,
            rows,
            unit_noise[rows],
            horizons,
            reference_horizon,
        )
        flat_states = batch.est_states.reshape(-1, batch.est_states.shape[-1])
        gains = np.asarray(amp_fn(jnp.asarray(flat_states)))
        gains, gain_replaced, gain_floored = sanitize_gains(
            gains, growth_window
        )
        shape = (len(rows), n_draws)
        chunk_handled = batch.handled.copy()
        chunk_handled[:, DRAW_COLUMN["gain_replacements"]] = (
            gain_replaced.reshape(shape).sum(1)
        )
        chunk_handled[:, DRAW_COLUMN["gain_floor"]] = gain_floored.reshape(
            shape
        ).sum(1)
        parts["handled"].append(chunk_handled)
        sign_parts.append(batch.clip_sign_ref)
        for name in LM_FIELDS:
            lm_parts[name].append(getattr(batch, name))
        for name in ENTRY_COUNTERS:
            clip_entries[name] += batch.clip_entries[name]
        parts["cp_err"].append(batch.cp_err)
        parts["plp_err"].append(batch.plp_err)
        parts["distance"].append(batch.distance)
        parts["est_nu"].append(batch.est_nu)
        parts["growth_proxy"].append(
            growth_exponent(gains, growth_window).reshape(shape)
        )
        parts["gain_proxy"].append(gains[:, horizons - 1].reshape(*shape, -1))
        parts["inputs"].append(batch.inputs)
        perturbed = batch.inputs[:, :, None, :] + setup.noise * synth_unit[rows]
        flat_pert = perturbed.reshape(-1, perturbed.shape[-1])
        pert_idx, _ = library.query(flat_pert, setup.n_analogs)
        vecs = library.analog_vectors(pert_idx).reshape(perturbed.shape)
        parts["noise_sens"].append(retrieval_spread(vecs, setup.noise))
    merged = {k: np.concatenate(v) for k, v in parts.items()}
    verify = setup.noise * verify_unit[:, :, horizons - 1]
    return EvaluationDraws(
        horizons=np.asarray(horizons),
        verify_noise=verify,
        clip_entries=clip_entries,
        clip_sign_ref=stack_optional(sign_parts),
        **{k: stack_optional(v) for k, v in lm_parts.items()},
        **merged,
    )
