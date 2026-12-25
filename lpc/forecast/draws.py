"""Make both forecasts of each state, for many draws of the noise."""

from __future__ import annotations

from collections.abc import Callable, Iterator
from dataclasses import dataclass, field

import jax.numpy as jnp
import numpy as np

from lpc.conditions.instability import make_amplification
from lpc.forecast.analog import AnalogLibrary
from lpc.forecast.clipping import (
    DRAW_COLUMN,
    DRAW_COUNTERS,
    ENTRY_COUNTERS,
    ClipMasks,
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
    """

    ctx: SystemContext
    """The system."""

    noise: float
    """Observation-noise level ``rho`` (fraction of sigma_x)."""

    estimator: StateEstimator
    """State estimator ``psi``.

    It makes a learned initial guess, then refines it with the model."""

    model_step: Callable
    """Flow map of PLP: the nominal model or a misspecified model."""

    n_analogs: int = 1
    """Number ``k`` of analogs that CP averages."""

    _paths: dict[int, Callable] = field(default_factory=dict, repr=False)
    """Compiled observation paths, by number of steps."""

    _amp: dict[int, Callable] = field(default_factory=dict, repr=False)
    """Compiled amplification functions, by number of steps."""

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
    give each state component unit variance. A field with the default None is
    not computed: the batch was built by hand, or (``clip_sign_ref``) no
    reference horizon was given.
    """

    cp_err: np.ndarray
    """CP errors against the noise-free truth, ``(n, M, nH)`` (sigma_x)."""

    plp_err: np.ndarray
    """PLP errors against the noise-free truth, ``(n, M, nH)`` (sigma_x)."""

    analog_seed_sq: np.ndarray
    """Squared whitened seed error ``||a - s||^2``, ``(n, M)``."""

    est_seed_sq: np.ndarray
    """Squared whitened seed error ``||s_hat - s||^2``, ``(n, M)``."""

    distance: np.ndarray
    """Recurrence distance ``R`` to the nearest analog, ``(n, M)``."""

    inputs: np.ndarray
    """Noisy query delay vectors, ``(n, M, D)``."""

    est_states: np.ndarray
    """Estimated physical states ``s_hat``, ``(n, M, m)``."""

    est_nu: np.ndarray
    """Observability factor ``nu`` at the estimate, ``(n, M)``."""

    analog_vecs: np.ndarray
    """Delay vectors of the retrieved analogs, ``(n, M, D)``."""

    handled: np.ndarray | None = None
    """Counts of handled draws, ``(n, len(DRAW_COUNTERS))``, int64.

    The ``gain_*`` columns are 0 here. ``evaluation_draws`` fills them."""

    clip_entries: dict[str, int] | None = None
    """The ``ENTRY_COUNTERS`` totals of this batch."""

    lm_residual: np.ndarray | None = None
    """Final Levenberg-Marquardt cost of each estimate, ``(n, M)``."""

    lm_accepted: np.ndarray | None = None
    """Accepted Levenberg-Marquardt iterations, ``(n, M)``."""

    lm_late: np.ndarray | None = None
    """The ``late_progress`` flag of each estimate, ``(n, M)``."""

    clip_sign_ref: np.ndarray | None = None
    """Sign of each clipped PLP error at ``H_ref``, ``(n, M)``, int8.

    It is +1 or -1 where the stored error is ``+clip`` or ``-clip``, else 0. A
    clipped error is finite and past the clip, or not finite."""


LM_FIELDS: tuple[str, ...] = ("lm_residual", "lm_accepted", "lm_late")
"""Names of the Levenberg-Marquardt arrays, one value for each estimate.

Batches, moments and evaluation draws carry these arrays.
"""


def stack_optional(parts: list[np.ndarray | None]) -> np.ndarray | None:
    """Concatenate the rows if all parts are arrays, or return None if none is.

    Raises
    ------
    ValueError
        If only some parts are None. A partial stack is not made.
    """
    present = [p is not None for p in parts]
    if any(present) and not all(present):
        raise ValueError("cannot stack: only some parts carry the array")
    return np.concatenate(parts) if parts and all(present) else None


def stack_fields(
    parts: list[dict[str, np.ndarray | None]],
) -> dict[str, np.ndarray | None]:
    """Concatenate each field of the chunks, as in ``stack_optional``."""
    return {k: stack_optional([p[k] for p in parts]) for k in parts[0]}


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


def chunk_rows(
    n_states: int, n_draws: int, chunk_traj: int
) -> Iterator[np.ndarray]:
    """Yield the state rows of each chunk of at most ``chunk_traj`` forecasts.

    A chunk has at least one state.
    """
    per_chunk = max(1, chunk_traj // n_draws)
    for start in range(0, n_states, per_chunk):
        yield np.arange(start, min(n_states, start + per_chunk))


@dataclass(frozen=True)
class _Chunk:
    """Hold the noisy readings of ``n`` states and ``M`` draws.

    ``times`` holds the time index of each state, ``noisy`` the delay vectors
    ``(n, M, D)``, and ``horizons`` the forecast horizons (steps).
    """

    ctx: SystemContext
    times: np.ndarray
    noisy: np.ndarray
    horizons: np.ndarray

    @property
    def queries(self) -> np.ndarray:
        """Return the delay vectors of all draws, ``(n M, D)``."""
        return self.noisy.reshape(-1, self.noisy.shape[-1])

    def by_draw(self, values: np.ndarray) -> np.ndarray:
        """Reshape values of ``n M`` draws to ``(n, M, ...)``."""
        return values.reshape(*self.noisy.shape[:2], *values.shape[1:])

    def seed_error(self, states: np.ndarray) -> np.ndarray:
        """Return the squared whitened distance to the true states, (n, M)."""
        ctx = self.ctx
        truth = ctx.whiten_states(ctx.eval_states[self.times])
        seeds = self.by_draw(ctx.whiten_states(states))
        return np.sum((seeds - truth[:, None, :]) ** 2, axis=-1)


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

    ``states_idx`` holds the positions of the ``n`` states in ``split``, and
    ``unit_noise`` the standard-normal query noise, ``(n, M, D)``. The
    ``horizons`` are sorted and ``>= 1`` (steps). ``reference_horizon`` is
    ``H_ref`` (steps), for the two ``error_clips_*_href`` columns of
    ``handled``. If None, those columns are 0, which means "not computed".
    Each pipeline caller gives the value.

    Raises
    ------
    ValueError
        If ``reference_horizon`` is given and is not one of ``horizons``.
    """
    ref_col = reference_column(horizons, reference_horizon)
    ctx = setup.ctx
    times = ctx.split_indices[split][states_idx]
    clean = delay_vectors(ctx.eval_clean, times, ctx.delay, ctx.embed_dim)
    noisy = clean[:, None, :] + setup.noise * unit_noise
    chunk = _Chunk(ctx, times, noisy, horizons)
    cp, analog = _forecast_analog(setup, library, chunk)
    plp, physics, counts = _forecast_physics(setup, chunk)
    truth = ctx.eval_clean[times[:, None] + horizons[None, :]]  # (n, nH)
    cp_err, plp_err, masks = clip_errors(cp, plp, truth[:, None, :])
    clip_sign = None
    if ref_col is not None:
        counts |= _count_reference_clips(masks, ref_col)
        clip_sign = _clip_signs(plp_err, masks, ref_col)
    entries = masks.counts()
    return DrawBatch(
        cp_err=cp_err,
        plp_err=plp_err,
        inputs=noisy,
        handled=_handled_table(counts, len(times)),
        clip_entries={k: entries[k] for k in ENTRY_COUNTERS},
        clip_sign_ref=clip_sign,
        **analog,
        **physics,
    )


def _forecast_analog(
    setup: ForecastSetup, library: AnalogLibrary, chunk: _Chunk
) -> tuple[np.ndarray, dict[str, np.ndarray]]:
    """Forecast by context parroting (CP).

    Returns the forecasts, ``(n, M, nH)``, and the fields of ``DrawBatch``
    that describe the analogs.
    """
    found, dist = library.query(chunk.queries, setup.n_analogs)
    futures = library.noisy_series[
        found[:, :, None] + chunk.horizons[None, None, :]
    ]
    states = chunk.ctx.library_states[found].mean(axis=1)
    return chunk.by_draw(futures.mean(axis=1)), {
        "analog_seed_sq": chunk.seed_error(states),
        "distance": chunk.by_draw(dist[:, 0]),
        "analog_vecs": chunk.by_draw(library.analog_vectors(found)),
    }


def _forecast_physics(
    setup: ForecastSetup, chunk: _Chunk
) -> tuple[np.ndarray, dict[str, np.ndarray], dict[str, np.ndarray]]:
    """Forecast by latent-state propagation (PLP).

    Returns the forecasts, ``(n, M, nH)``, the fields of ``DrawBatch`` that
    describe the estimates, and the handled draws of each state by counter.
    """
    states, nu, state_bad, nu_bad, lm = setup.estimator.estimate_counted(
        chunk.queries
    )
    follow = setup.paths(int(chunk.horizons[-1]))
    path = np.asarray(follow(jnp.asarray(states)))
    flags = {
        "invariant_mean_replacements": state_bad,
        "nu_replacements": nu_bad,
        "lm_nonfinite_cost": lm.nonfinite_cost,
        "lm_nonfinite_jacobian": lm.nonfinite_jacobian,
    }
    fields = {
        "est_seed_sq": chunk.seed_error(states),
        "est_states": chunk.by_draw(states),
        "est_nu": chunk.by_draw(nu),
        "lm_residual": chunk.by_draw(lm.residual),
        "lm_accepted": chunk.by_draw(lm.accepted),
        "lm_late": chunk.by_draw(lm.late_progress),
    }
    counts = {k: chunk.by_draw(v).sum(axis=1) for k, v in flags.items()}
    return chunk.by_draw(path[:, chunk.horizons - 1]), fields, counts


def _count_reference_clips(
    masks: ClipMasks, ref_col: int
) -> dict[str, np.ndarray]:
    """Count the clipped PLP errors of each state at ``H_ref``."""
    return {
        "error_clips_plp_href": masks.plp[:, :, ref_col].sum(axis=1),
        "error_clips_nonfinite_href": masks.nonfinite[:, :, ref_col].sum(
            axis=1
        ),
    }


def _clip_signs(
    plp_err: np.ndarray, masks: ClipMasks, ref_col: int
) -> np.ndarray:
    """Return the sign of each clipped PLP error at ``H_ref``, or 0.

    The clip-sensitivity block uses it.
    """
    clipped = masks.plp[:, :, ref_col] | masks.nonfinite[:, :, ref_col]
    signs = np.where(clipped, np.sign(plp_err[:, :, ref_col]), 0.0)
    return signs.astype(np.int8)


def _handled_table(counts: dict[str, np.ndarray], n_states: int) -> np.ndarray:
    """Put the counts in the columns ``DRAW_COUNTERS``. A missing one is 0."""
    handled = np.zeros((n_states, len(DRAW_COUNTERS)), dtype=np.int64)
    for name, values in counts.items():
        handled[:, DRAW_COLUMN[name]] = values
    return handled
