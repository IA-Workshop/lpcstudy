"""Make both forecasts of each state, for many draws of the noise."""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass, field

import jax.numpy as jnp
import numpy as np

from lpc.conditions.instability import make_amplification
from lpc.forecast.analog import AnalogLibrary
from lpc.forecast.clipping import (
    DRAW_COLUMN,
    DRAW_COUNTERS,
    ENTRY_COUNTERS,
    clip_errors,
)
from lpc.forecast.paths import make_observation_paths
from lpc.signal.context import SystemContext
from lpc.signal.delay_vectors import delay_vectors
from lpc.state.estimator import StateEstimator


@dataclass
class ForecastSetup:
    """Hold the inputs of the CP and PLP forecasts at one noise level.

    The two private fields cache the compiled functions by step count.

    Attributes
    ----------
    ctx : SystemContext
        System context.
    noise : float
        Observation-noise level ``rho`` (fraction of sigma_x).
    estimator : StateEstimator
        State estimator ``psi``: a learned initial guess, then a refinement
        with the model.
    model_step : Callable
        Flow map of PLP: the nominal model or a misspecified model.
    n_analogs : int
        Number ``k`` of analogs that CP averages.
    """

    ctx: SystemContext
    noise: float
    estimator: StateEstimator
    model_step: Callable
    n_analogs: int = 1
    _paths: dict[int, Callable] = field(default_factory=dict, repr=False)
    _amp: dict[int, Callable] = field(default_factory=dict, repr=False)

    def paths(self, n_steps: int) -> Callable:
        """Return the compiled function of the PLP observation path.

        The path has ``n_steps`` steps. The function is compiled at the
        first call and cached.
        """
        if n_steps not in self._paths:
            self._paths[n_steps] = make_observation_paths(
                self.model_step,
                self.ctx.spec.observed_index,
                self.ctx.obs_mean,
                self.ctx.obs_scale,
                n_steps,
            )
        return self._paths[n_steps]

    def amplification(self, n_steps: int) -> Callable:
        """Return the compiled function of the model amplification ``g_H``.

        The amplification is the factor by which the model stretches a small
        error in the state over ``H`` steps (dimensionless). It gives the
        deployable growth proxies. The function covers ``n_steps`` steps and
        is cached.
        """
        if n_steps not in self._amp:
            self._amp[n_steps] = make_amplification(
                self.model_step,
                self.ctx.spec.observed_index,
                self.ctx.obs_scale,
                self.ctx.unwhiten,
                n_steps,
            )
        return self._amp[n_steps]


@dataclass
class DrawBatch:
    """Hold the forecasts of each draw for a chunk of states.

    Shapes use ``n`` states, ``M`` draws, ``nH`` horizons, the embedding
    dimension ``D`` and the state dimension ``m``. *Whitened* coordinates
    give each state component unit variance.

    Attributes
    ----------
    cp_err, plp_err : np.ndarray
        Errors against the noise-free truth, ``(n, M, nH)`` (sigma_x).
    analog_seed_sq, est_seed_sq : np.ndarray
        Squared whitened seed errors ``||a - s||^2`` and ``||s_hat - s||^2``,
        ``(n, M)`` (dimensionless).
    distance : np.ndarray
        Recurrence distance ``R`` to the nearest analog, ``(n, M)``.
    inputs, analog_vecs : np.ndarray
        Noisy query delay vectors and delay vectors of the retrieved
        analogs, ``(n, M, D)``.
    est_states : np.ndarray
        Estimated physical states ``s_hat``, ``(n, M, m)``.
    est_nu : np.ndarray
        Observability factor ``nu`` at the estimate, ``(n, M)``.
    handled : np.ndarray or None
        Counts of handled draws of each state, ``(n, len(DRAW_COUNTERS))``,
        int64. The ``gain_*`` columns are 0 here. ``evaluation_draws``
        fills them.
    clip_entries : dict[str, int] or None
        The ``ENTRY_COUNTERS`` totals of this batch.
    lm_residual, lm_accepted, lm_late : np.ndarray or None
        Levenberg-Marquardt diagnostics of each estimate, ``(n, M)``: the
        final cost, the accepted iterations and the ``late_progress`` flag.
    clip_sign_ref : np.ndarray or None
        Sign of each clipped PLP error at ``H_ref``, ``(n, M)``, int8: +1 or
        -1 where the stored error is ``+clip`` or ``-clip``, else 0. A
        clipped error is finite and past the clip, or not finite.

    A field with the default None is not computed: the batch was built by
    hand, or (``clip_sign_ref``) no reference horizon was given.
    """

    cp_err: np.ndarray
    plp_err: np.ndarray
    analog_seed_sq: np.ndarray
    est_seed_sq: np.ndarray
    distance: np.ndarray
    inputs: np.ndarray
    est_states: np.ndarray
    est_nu: np.ndarray
    analog_vecs: np.ndarray
    handled: np.ndarray | None = None
    clip_entries: dict[str, int] | None = None
    lm_residual: np.ndarray | None = None
    lm_accepted: np.ndarray | None = None
    lm_late: np.ndarray | None = None
    clip_sign_ref: np.ndarray | None = None


LM_FIELDS: tuple[str, ...] = ("lm_residual", "lm_accepted", "lm_late")
"""Names of the Levenberg-Marquardt arrays, one value for each estimate.

Batches, moments and evaluation draws carry these arrays.
"""


def stack_optional(parts: list[np.ndarray | None]) -> np.ndarray | None:
    """Concatenate the parts if all are arrays, or return None if none is.

    Parameters
    ----------
    parts : list
        Arrays or None, in row order.

    Returns
    -------
    np.ndarray or None
        The concatenation, or None if each part is None.

    Raises
    ------
    ValueError
        If only some parts are None. A partial stack is not made.
    """
    present = [p is not None for p in parts]
    if any(present) and not all(present):
        raise ValueError("cannot stack: only some parts carry the array")
    return np.concatenate(parts) if parts and all(present) else None


def reference_column(
    horizons: np.ndarray, reference_horizon: int | None
) -> int | None:
    """Return the column of ``H_ref`` in ``horizons``, or None if not given.

    Raises
    ------
    ValueError
        If ``reference_horizon`` is given and is not one of ``horizons``.
    """
    if reference_horizon is None:
        return None
    where = np.nonzero(np.asarray(horizons) == reference_horizon)[0]
    if where.size == 0:
        raise ValueError(
            f"reference_horizon {reference_horizon} is not in the horizons"
        )
    return int(where[0])


def forecast_draws(
    setup: ForecastSetup,
    library: AnalogLibrary,
    split: str,
    states_idx: np.ndarray,
    unit_noise: np.ndarray,
    horizons: np.ndarray,
    reference_horizon: int | None = None,
) -> DrawBatch:
    """Issue CP and PLP forecasts for a chunk of states and many draws.

    Parameters
    ----------
    setup : ForecastSetup
        Forecasters at one noise level.
    library : AnalogLibrary
        Analog library.
    split : str
        Split name. It selects the time indices.
    states_idx : np.ndarray
        Positions in the split, shape ``(n,)``.
    unit_noise : np.ndarray
        Standard-normal query noise, shape ``(n, M, D)``.
    horizons : np.ndarray
        Forecast horizons, sorted and ``>= 1`` (steps).
    reference_horizon : int, optional
        ``H_ref`` (steps), for the two ``error_clips_*_href`` columns of
        ``handled``. If None, those columns are 0, which means "not
        computed". Each pipeline caller gives the value.

    Returns
    -------
    DrawBatch
        Errors, seed errors and inputs of each draw, and the counts.

    Raises
    ------
    ValueError
        If ``reference_horizon`` is given and is not one of ``horizons``.
    """
    ref_col = reference_column(horizons, reference_horizon)
    ctx = setup.ctx
    times = ctx.split_indices[split][states_idx]
    n_states, n_draws, dim = unit_noise.shape
    clean = delay_vectors(ctx.eval_clean, times, ctx.delay, ctx.embed_dim)
    noisy = clean[:, None, :] + setup.noise * unit_noise
    flat = noisy.reshape(-1, dim)
    truth = ctx.eval_clean[times[:, None] + horizons[None, :]]  # (n, nH)
    s_true_w = ctx.whiten_states(ctx.eval_states[times])  # (n, m)

    # Context parroting (CP).
    lib_idx, dist = library.query(flat, setup.n_analogs)
    futures = library.noisy_series[
        lib_idx[:, :, None] + horizons[None, None, :]
    ]
    cp = futures.mean(axis=1).reshape(n_states, n_draws, -1)
    analog_w = ctx.whiten_states(ctx.library_states[lib_idx].mean(axis=1))
    analog_seed = np.sum(
        (analog_w.reshape(n_states, n_draws, -1) - s_true_w[:, None, :]) ** 2,
        axis=-1,
    )

    # Physics-based latent-state propagation (PLP).
    est_phys, est_nu, state_bad, nu_bad, lm = setup.estimator.estimate_counted(
        flat
    )
    est_w = ctx.whiten_states(est_phys)
    path = np.asarray(setup.paths(int(horizons[-1]))(jnp.asarray(est_phys)))
    plp = path[:, horizons - 1].reshape(n_states, n_draws, -1)
    est_seed = np.sum(
        (est_w.reshape(n_states, n_draws, -1) - s_true_w[:, None, :]) ** 2,
        axis=-1,
    )

    cp_err, plp_err, masks = clip_errors(cp, plp, truth[:, None, :])
    handled = np.zeros((n_states, len(DRAW_COUNTERS)), dtype=np.int64)

    def per_state(flags: np.ndarray) -> np.ndarray:
        """Return the number of flagged draws of each state."""
        return flags.reshape(n_states, n_draws).sum(axis=1)

    handled[:, DRAW_COLUMN["invariant_mean_replacements"]] = per_state(
        state_bad
    )
    handled[:, DRAW_COLUMN["nu_replacements"]] = per_state(nu_bad)
    handled[:, DRAW_COLUMN["lm_nonfinite_cost"]] = per_state(lm.nonfinite_cost)
    handled[:, DRAW_COLUMN["lm_nonfinite_jacobian"]] = per_state(
        lm.nonfinite_jacobian
    )
    clip_sign = None
    if ref_col is not None:
        handled[:, DRAW_COLUMN["error_clips_plp_href"]] = masks.plp[
            :, :, ref_col
        ].sum(axis=1)
        handled[:, DRAW_COLUMN["error_clips_nonfinite_href"]] = masks.nonfinite[
            :, :, ref_col
        ].sum(axis=1)
        # The sign of each clipped PLP error at H_ref (the stored +-clip),
        # for the clip-sensitivity block.
        clipped_ref = masks.plp[:, :, ref_col] | masks.nonfinite[:, :, ref_col]
        clip_sign = np.where(
            clipped_ref, np.sign(plp_err[:, :, ref_col]), 0.0
        ).astype(np.int8)
    entries = masks.counts()
    return DrawBatch(
        cp_err=cp_err,
        plp_err=plp_err,
        analog_seed_sq=analog_seed,
        est_seed_sq=est_seed,
        distance=dist[:, 0].reshape(n_states, n_draws),
        inputs=noisy,
        est_states=est_phys.reshape(n_states, n_draws, -1),
        est_nu=est_nu.reshape(n_states, n_draws),
        analog_vecs=library.analog_vectors(lib_idx).reshape(
            n_states, n_draws, dim
        ),
        handled=handled,
        clip_entries={k: entries[k] for k in ENTRY_COUNTERS},
        lm_residual=lm.residual.reshape(n_states, n_draws),
        lm_accepted=lm.accepted.reshape(n_states, n_draws),
        lm_late=lm.late_progress.reshape(n_states, n_draws),
        clip_sign_ref=clip_sign,
    )
