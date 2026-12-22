"""Issue CP and PLP forecasts over many draws of the observation noise.

The study design is docs/study/proposal_and_methods_v3.md (v3). *CP* is the
analog forecaster (context parroting). It copies the future of the nearest
past delay vector. *PLP* is the physics-based forecaster (latent-state
propagation). It estimates the hidden state, then integrates the known
equations. A *state* ``s_t`` is a start point of a forecast on the
trajectory. A *draw* ``r`` is one realization of the observation noise.

A *delay vector* is a short window of past observations. The noisy query
of draw ``r`` is ``X_t^(r) = G(s_t) + rho * z^(r)``. Here ``G(s_t)`` is the
clean delay vector, ``rho`` is the noise level (fraction of sigma_x), and
``z`` is standard normal. CP finds the nearest analog ``i*`` in the library
and copies its noisy future. Its latent state is ``a^(r) = s_(i*)``. PLP
estimates the state ``s_hat^(r) = psi(X_t^(r))`` and integrates the model.

The CP and PLP errors ``e_C`` and ``e_P`` are against the noise-free truth.
They are clipped at ``ERROR_CLIP``, and each clip or replacement is counted
and reported. The oracle needs only the first and second moments of each
state over the draws, which this module sums chunk by chunk. The callers
are ``pipeline``, ``oracle``, ``allocation``, ``validation`` and
``clip_sensitivity``.
"""

from __future__ import annotations

import os
import re
from collections.abc import Callable
from dataclasses import dataclass, field

import jax.numpy as jnp
import numpy as np
from scipy.spatial import cKDTree

from .data import SystemContext
from .dynamics import (
    growth_exponent,
    make_amplification,
    make_observation_paths,
)
from .embedding import delay_vectors
from .estimation import StateEstimator
from .vocabulary import TINY

ERROR_CLIP: float = 10.0
"""Clip level of a forecast error (units of sigma_x).

The clip keeps a rare blow-up of an off-attractor estimate from dominating
a second moment. The clip is part of the estimand (v3, section 4).
"""

THREADS_DEFAULT: int = 4
"""Worker threads of a k-d tree query when ``LPC_THREADS`` is not set."""


def worker_count() -> int:
    """Return the number of worker threads for k-d tree queries.

    The number comes from the environment variable ``LPC_THREADS``. The
    wrappers ``tools/run_tests.sh`` and ``tools/run_preset.sh`` export the
    same thread cap. The function reads the variable at each call. If it is
    not set or empty, the count is 4, as ``${LPC_THREADS:-4}`` in the
    wrappers. The count changes the speed of a query, not its values.

    Returns
    -------
    int
        The worker count.

    Raises
    ------
    ValueError
        If ``LPC_THREADS`` is set and is not an integer from 1 to 99. There
        is no fallback value.
    """
    text = os.environ.get("LPC_THREADS", "")
    if text == "":
        return THREADS_DEFAULT
    if re.fullmatch(r"[1-9][0-9]?", text) is None:
        raise ValueError(
            f"LPC_THREADS must be an integer from 1 to 99, got {text!r}"
        )
    return int(text)


DRAW_COUNTERS: tuple[str, ...] = (
    "invariant_mean_replacements",
    "nu_replacements",
    "gain_replacements",
    "gain_floor",
    "error_clips_plp_href",
    "error_clips_nonfinite_href",
    "lm_nonfinite_cost",
    "lm_nonfinite_jacobian",
)
"""Names of the columns of the ``handled`` array, one row for each state.

Each column counts (state, draw) pairs. A column does not change when a
caller keeps only some states or only some horizons. The first four columns
do not depend on the horizon: they count events of an estimate or of its
gains. The next two are taken at the reference horizon ``H_ref``, which
every horizon set contains. Only ``evaluation_draws`` fills the ``gain_*``
columns. The last two do not depend on the horizon. They count the
estimates where the Levenberg-Marquardt refinement of the state estimate
met a non-finite cost, or set a non-finite Jacobian entry to zero, at least
one time.
"""

ENTRY_COUNTERS: tuple[str, ...] = (
    "error_clips_cp",
    "error_clips_plp",
    "error_clips_nonfinite",
)
"""Names of the totals over the (state, draw, horizon) error entries.

The totals depend on the horizon set, so they are not columns of
``handled``. Each subset of states or horizons drops them
(``clip_entries``).
"""

DRAW_COLUMN: dict[str, int] = {name: i for i, name in enumerate(DRAW_COUNTERS)}
"""Column index in ``handled`` of each name in ``DRAW_COUNTERS``."""


@dataclass(frozen=True)
class ClipMasks:
    """Hold the error entries that ``clip_errors`` clipped.

    The masks use the errors before the clip.

    Attributes
    ----------
    cp, plp, nonfinite : np.ndarray
        Boolean arrays with the shape of the errors. ``cp`` marks a CP error
        with ``|e| > clip``. ``plp`` marks a finite PLP error with
        ``|e| > clip``. ``nonfinite`` marks a PLP error that is NaN or
        infinite. NaN and +inf become ``+clip``, -inf becomes ``-clip``. The
        three masks are disjoint. An error of exactly ``+-clip`` is in none.
    """

    cp: np.ndarray
    plp: np.ndarray
    nonfinite: np.ndarray

    def counts(self) -> dict[str, int]:
        """Return the entry counts and their sum ``error_clips``."""
        out = {
            "error_clips_cp": int(self.cp.sum()),
            "error_clips_plp": int(self.plp.sum()),
            "error_clips_nonfinite": int(self.nonfinite.sum()),
        }
        out["error_clips"] = sum(out.values())
        return out


def clip_errors(
    cp: np.ndarray,
    plp: np.ndarray,
    truth: np.ndarray,
    clip: float = ERROR_CLIP,
) -> tuple[np.ndarray, np.ndarray, ClipMasks]:
    """Return the errors against the noise-free truth, clipped and counted.

    The CP error is ``np.clip`` of ``cp - truth``. For the PLP error,
    ``nan_to_num`` first sets NaN and +inf to ``+clip`` and -inf to
    ``-clip``, then ``np.clip`` applies. ``np.clip`` keeps a NaN CP error,
    so it is not counted and stays visible downstream. The clip is part of
    the estimand (v3, section 4), so the counts are reported only.

    Parameters
    ----------
    cp, plp : np.ndarray
        Forecasts, shape ``(n, M, nH)``: ``n`` states, ``M`` draws and
        ``nH`` horizons (units of sigma_x).
    truth : np.ndarray
        Noise-free truth, with a shape that broadcasts to the forecasts,
        such as ``(n, 1, nH)`` (units of sigma_x).
    clip : float, optional
        Clip level (units of sigma_x).

    Returns
    -------
    cp_err, plp_err : np.ndarray
        Clipped errors (units of sigma_x).
    masks : ClipMasks
        The clipped entries, found from the errors before the clip.
    """
    cp_raw = cp - truth
    plp_raw = plp - truth
    cp_err = np.clip(cp_raw, -clip, clip)
    plp_err = np.nan_to_num(plp_raw, nan=clip, posinf=clip, neginf=-clip)
    plp_err = np.clip(plp_err, -clip, clip)
    finite = np.isfinite(plp_raw)
    masks = ClipMasks(
        cp=np.abs(cp_raw) > clip,
        plp=finite & (np.abs(plp_raw) > clip),
        nonfinite=~finite,
    )
    return cp_err, plp_err, masks


@dataclass
class AnalogLibrary:
    """Hold the nearest-neighbor search over the library delay vectors.

    The library is a long noisy trajectory. CP finds the library vector
    nearest to the query and copies the observations after it.

    Attributes
    ----------
    indices : np.ndarray
        Admissible library time indices (steps).
    noisy_series : np.ndarray
        Noisy normalized library observations (units of sigma_x).
    tree : cKDTree
        Search tree over the admissible delay vectors.
    """

    indices: np.ndarray
    noisy_series: np.ndarray
    tree: cKDTree

    @classmethod
    def build(
        cls, ctx: SystemContext, noise: float, size: int, horizon_max: int
    ) -> "AnalogLibrary":
        """Build a library of ``size`` analogs at noise level ``noise``.

        Parameters
        ----------
        ctx : SystemContext
            System context.
        noise : float
            Observation-noise level (fraction of sigma_x).
        size : int
            Library size ``n_lib``: the first ``n_lib`` admissible points.
            So a smaller library is a part of each larger library.
        horizon_max : int
            Largest forecast horizon (steps).

        Returns
        -------
        AnalogLibrary
            The library.
        """
        noisy = ctx.library_clean + noise * ctx.library_unit_noise
        indices = ctx.library_admissible(size, horizon_max)
        vectors = delay_vectors(noisy, indices, ctx.delay, ctx.embed_dim)
        return cls(indices=indices, noisy_series=noisy, tree=cKDTree(vectors))

    def analog_vectors(self, lib_idx: np.ndarray) -> np.ndarray:
        """Return the delay vectors of the selected analogs.

        Parameters
        ----------
        lib_idx : np.ndarray
            Library time indices, shape ``(n, k)``: ``n`` queries and ``k``
            analogs.

        Returns
        -------
        np.ndarray
            Mean delay vector of the ``k`` analogs of each query, shape
            ``(n, D)`` for the embedding dimension ``D``.
        """
        return self.tree.data[lib_idx - self.indices[0]].mean(axis=1)

    def query(
        self, vectors: np.ndarray, n_analogs: int
    ) -> tuple[np.ndarray, np.ndarray]:
        """Return library time indices and distances of the nearest analogs.

        Parameters
        ----------
        vectors : np.ndarray
            Query delay vectors, shape ``(n, D)``: ``n`` queries, embedding
            dimension ``D``.
        n_analogs : int
            Number of analogs ``k``.

        Returns
        -------
        tuple[np.ndarray, np.ndarray]
            Time indices (steps) and distances (units of sigma_x), each of
            shape ``(n, k)``.
        """
        dist, pos = self.tree.query(
            vectors, k=n_analogs, workers=worker_count()
        )
        dist = dist.reshape(len(vectors), n_analogs)
        pos = pos.reshape(len(vectors), n_analogs)
        return self.indices[pos], dist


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


def _reference_column(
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
    ref_col = _reference_column(horizons, reference_horizon)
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


def retrieval_spread(analog_vecs: np.ndarray, noise: float) -> np.ndarray:
    """Return the noise sensitivity ``N`` of the analog retrieval.

    ``N`` is the fourth local predictability condition (Theorem P2(c),
    v3). The formula is ``N = sqrt(mean_r ||V_r - mean_r V_r||^2 / D) / rho``.
    Here ``V_r`` is the delay vector of the analog retrieved in draw ``r``.
    ``N = 0`` if the noise never changes the retrieved analog. ``N`` is
    about 1 if the analog moves by about one noise standard deviation in
    each coordinate.

    Parameters
    ----------
    analog_vecs : np.ndarray
        Retrieved analog delay vectors, shape ``(..., R, D)``, for ``R``
        draws.
    noise : float
        Noise level ``rho`` (fraction of sigma_x).

    Returns
    -------
    np.ndarray
        Noise sensitivity, shape ``(...)`` (dimensionless).
    """
    centered = analog_vecs - analog_vecs.mean(axis=-2, keepdims=True)
    dim = analog_vecs.shape[-1]
    return np.sqrt(np.mean(np.sum(centered**2, axis=-1), axis=-1) / dim) / noise


def draw_correlation(
    cp_err: np.ndarray, plp_err: np.ndarray
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Return the correlation of the CP and PLP errors over the draws.

    The correlation of each state and horizon is the input of H2e, "CP and
    PLP errors become correlated as the library grows" (v3, section 2).
    It is a two-pass Pearson correlation over the draws. Each error is first
    centered on its mean, then ``corr = sum(c p) / (sqrt(sum c^2)
    sqrt(sum p^2))``. The one-pass formula ``(E[cp] - E[c]E[p]) / (sd_c sd_p)``
    loses almost all digits for a nearly constant error.

    An error that is constant over the draws has no correlation. For CP,
    this occurs when each draw retrieves the same analog. Then the value is
    exactly 0.0, and ``cp_constant`` or ``plp_constant`` flags the state
    (Methods v2, section M11, in methods_experimental_procedures_v2.md).
    The test is ``np.ptp(err, axis=1) == 0``. A variance that is not zero
    but underflows gives NaN. The caller counts each NaN and keeps it.

    Parameters
    ----------
    cp_err, plp_err : np.ndarray
        Errors against the noise-free truth, shape ``(n, M, nH)``, with
        ``M >= 2`` draws (units of sigma_x).

    Returns
    -------
    corr : np.ndarray
        Correlation, ``(n, nH)``, 0.0 where an error is constant.
    cp_constant, plp_constant : np.ndarray
        Boolean, ``(n, nH)``: the CP or PLP error is constant over the draws.

    Raises
    ------
    ValueError
        If the shapes differ, are not 3-D, or there are fewer than 2 draws.
    """
    if cp_err.shape != plp_err.shape or cp_err.ndim != 3 or cp_err.shape[1] < 2:
        raise ValueError(
            f"need two (n, M >= 2, nH) arrays of one shape; got {cp_err.shape} "
            f"and {plp_err.shape}"
        )
    cp_constant = np.ptp(cp_err, axis=1) == 0.0
    plp_constant = np.ptp(plp_err, axis=1) == 0.0
    cp_c = cp_err - cp_err.mean(axis=1, keepdims=True)
    plp_c = plp_err - plp_err.mean(axis=1, keepdims=True)
    with np.errstate(divide="ignore", invalid="ignore"):
        corr = np.sum(cp_c * plp_c, axis=1) / (
            np.sqrt(np.sum(cp_c**2, axis=1)) * np.sqrt(np.sum(plp_c**2, axis=1))
        )
    return (
        np.where(cp_constant | plp_constant, 0.0, corr),
        cp_constant,
        plp_constant,
    )


CORRELATION_FIELDS: tuple[str, ...] = (
    "err_corr",
    "cp_constant",
    "plp_constant",
)
"""Names of the ``(n, nH)`` moment fields that ``draw_correlation`` sets."""


@dataclass
class EnsembleMoments:
    """Hold the moments of each state over the oracle noise draws.

    A moment is a mean over the draws. The *oracle* draws give the exact
    best weight of each state, which the study uses as a reference. Shapes
    use ``n`` states, ``M`` draws and ``nH`` horizons. A field with the
    default None was not computed, as in moments that a test builds by hand.

    Attributes
    ----------
    horizons : np.ndarray
        Horizons, ``(nH,)`` (steps).
    mean_cp, mean_plp, sq_cp, sq_plp, cross : np.ndarray
        ``E[e_C]``, ``E[e_P]`` (sigma_x) and ``E_C``, ``E_P``, ``C``
        (squared error units), each ``(n, nH)``.
    analog_seed, est_seed : np.ndarray
        Root-mean-square whitened analog mismatch ``epsilon_s`` and
        estimation error ``delta``, ``(n,)`` (dimensionless).
    noise_sens : np.ndarray
        Oracle noise sensitivity ``N(s)``, ``(n,)``: the root-mean-square
        spread of the retrieved analog delay vector over the draws, in each
        coordinate, in units of ``rho`` (dimensionless).
    kept : dict[str, np.ndarray]
        Arrays of each draw kept for the learned allocator. It can be empty.
    err_corr : np.ndarray or None
        Correlation of the CP and PLP errors over the draws, ``(n, nH)``,
        from ``draw_correlation`` (dimensionless).
    cp_constant, plp_constant : np.ndarray or None
        Boolean, ``(n, nH)``: the CP or PLP error is constant over the
        draws, so ``err_corr`` is 0.0 there.
    handled : np.ndarray or None
        Handling counts of each state, ``(n, len(DRAW_COUNTERS))``, int64.
        A row subset and the horizon slices of the sweep views do not change
        a column.
    clip_entries : dict[str, int] or None
        ``ENTRY_COUNTERS`` totals over (state, draw, horizon). Each subset
        sets it to None, because a view has no valid totals.
    lm_residual, lm_accepted, lm_late : np.ndarray or None
        Levenberg-Marquardt diagnostics of each oracle estimate, ``(n, M)``:
        final cost, accepted iterations and ``late_progress``.
    clip_cross_ref : np.ndarray or None
        Float64, ``(n,)``: ``(1/M) sum of sign * e_C`` over the draws with a
        clipped PLP error at ``H_ref``. It is the change of the cross moment
        for each unit of clip level at ``H_ref``. With the counts in
        ``handled``, it is all that the clip sensitivity needs. None also if
        no reference horizon was given.

    The diagnostics, ``handled`` and ``clip_cross_ref`` do not depend on the
    horizon. A row subset slices them, and a horizon subset keeps them.
    """

    horizons: np.ndarray
    mean_cp: np.ndarray
    mean_plp: np.ndarray
    sq_cp: np.ndarray
    sq_plp: np.ndarray
    cross: np.ndarray
    analog_seed: np.ndarray
    est_seed: np.ndarray
    noise_sens: np.ndarray
    kept: dict[str, np.ndarray] = field(default_factory=dict)
    err_corr: np.ndarray | None = None
    cp_constant: np.ndarray | None = None
    plp_constant: np.ndarray | None = None
    handled: np.ndarray | None = None
    clip_entries: dict[str, int] | None = None
    lm_residual: np.ndarray | None = None
    lm_accepted: np.ndarray | None = None
    lm_late: np.ndarray | None = None
    clip_cross_ref: np.ndarray | None = None

    def at(self, horizon: int) -> int:
        """Return the column index of a horizon (steps)."""
        return int(np.nonzero(self.horizons == horizon)[0][0])

    def subset(self, rows: np.ndarray) -> "EnsembleMoments":
        """Return the moments of a subset of states.

        The subset has no ``clip_entries``: the field is None.
        """
        return EnsembleMoments(
            horizons=self.horizons,
            mean_cp=self.mean_cp[rows],
            mean_plp=self.mean_plp[rows],
            sq_cp=self.sq_cp[rows],
            sq_plp=self.sq_plp[rows],
            cross=self.cross[rows],
            analog_seed=self.analog_seed[rows],
            est_seed=self.est_seed[rows],
            noise_sens=self.noise_sens[rows],
            kept={k: v[rows] for k, v in self.kept.items()},
            handled=None if self.handled is None else self.handled[rows],
            clip_entries=None,
            **{
                k: None if getattr(self, k) is None else getattr(self, k)[rows]
                for k in (*CORRELATION_FIELDS, *LM_FIELDS, "clip_cross_ref")
            },
        )


def ensemble_moments(
    setup: ForecastSetup,
    library: AnalogLibrary,
    split: str,
    unit_noise: np.ndarray,
    horizons: np.ndarray,
    keep_horizons: np.ndarray | None = None,
    keep_draws: int = 0,
    chunk_traj: int = 6000,
    reference_horizon: int | None = None,
    half_out: dict[str, np.ndarray] | None = None,
) -> EnsembleMoments:
    """Sum the oracle moments over the noise draws, chunk by chunk.

    Parameters
    ----------
    setup : ForecastSetup
        Forecasters.
    library : AnalogLibrary
        Analog library.
    split : str
        Split name.
    unit_noise : np.ndarray
        Standard-normal query noise, shape ``(n, M, D)``, used as common
        random numbers.
    horizons : np.ndarray
        Horizons of the moments (steps).
    keep_horizons : np.ndarray, optional
        Horizons at which the errors of each draw are kept, for the training
        of the error-predictor allocator. They are a subset of ``horizons``.
    keep_draws : int, optional
        Number of draws kept for each state.
    chunk_traj : int, optional
        Largest number of trajectories integrated at one time.
    reference_horizon : int, optional
        ``H_ref`` (steps), for the ``H_ref`` clip columns of ``handled``, as
        in ``forecast_draws``.
    half_out : dict[str, np.ndarray], optional
        If given, the function fills it for the optional state dump. See
        Notes.

    Returns
    -------
    EnsembleMoments
        Moments, seed errors, ``handled`` and the ``clip_entries`` totals.
        The values do not depend on ``chunk_traj``.

    Raises
    ------
    ValueError
        If ``half_out`` is given and there are fewer than two draws, or if
        ``reference_horizon`` is given and is not one of ``horizons``.

    Notes
    -----
    ``half_out`` gets the second moments of the two halves of the oracle
    draws, from the same draws and chunks. It draws no new random number
    and does not change the returned moments. Half ``A`` is draws
    ``[0, M // 2)`` and half ``B`` is ``[M // 2, M)``. The keys are:

    * ``sq_cp_A``, ``sq_plp_A``, ``cross_A`` and the same with ``_B``,
      each ``(n, nH)``. For an even ``M``, the mean of the halves is the
      full moment.
    * ``abs_cross``, ``(n, nH)``: ``mean |e_C e_P|`` over all draws. It is
      the exact scale of the round-off bound of the cross moment. The two
      squares are positive, so their moments are their own scale.
    * ``n_draws``, ``(2,)``, int64: the sizes of the halves.
    """
    n_states, n_draws, _ = unit_noise.shape
    if half_out is not None and n_draws < 2:
        raise ValueError(
            f"half_out needs at least two oracle draws, got {n_draws}"
        )
    half = n_draws // 2
    halves = (
        None
        if half_out is None
        else {
            **{
                f"{name}_{tag}": np.zeros((n_states, len(horizons)))
                for name in ("sq_cp", "sq_plp", "cross")
                for tag in ("A", "B")
            },
            "abs_cross": np.zeros((n_states, len(horizons))),
        }
    )
    per_chunk = max(1, chunk_traj // n_draws)
    out = {
        k: np.zeros((n_states, len(horizons)))
        for k in ("mean_cp", "mean_plp", "sq_cp", "sq_plp", "cross")
    }
    analog_seed = np.zeros(n_states)
    est_seed = np.zeros(n_states)
    noise_sens = np.zeros(n_states)
    err_corr = np.zeros((n_states, len(horizons)))
    cp_constant = np.zeros((n_states, len(horizons)), dtype=bool)
    plp_constant = np.zeros((n_states, len(horizons)), dtype=bool)
    kept: dict[str, list[np.ndarray]] = {
        "cp_err": [],
        "plp_err": [],
        "inputs": [],
    }
    keep_cols = (
        None
        if keep_horizons is None
        else np.searchsorted(horizons, keep_horizons)
    )
    handled = np.zeros((n_states, len(DRAW_COUNTERS)), dtype=np.int64)
    clip_entries = dict.fromkeys(ENTRY_COUNTERS, 0)
    lm_parts: dict[str, list[np.ndarray | None]] = {k: [] for k in LM_FIELDS}
    ref_col = _reference_column(horizons, reference_horizon)
    cross_parts: list[np.ndarray | None] = []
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
        handled[rows] = batch.handled
        cross_parts.append(
            None
            if batch.clip_sign_ref is None
            else (batch.clip_sign_ref * batch.cp_err[:, :, ref_col]).mean(
                axis=1
            )
        )
        for name in LM_FIELDS:
            lm_parts[name].append(getattr(batch, name))
        for name in ENTRY_COUNTERS:
            clip_entries[name] += batch.clip_entries[name]
        out["mean_cp"][rows] = batch.cp_err.mean(axis=1)
        out["mean_plp"][rows] = batch.plp_err.mean(axis=1)
        out["sq_cp"][rows] = (batch.cp_err**2).mean(axis=1)
        out["sq_plp"][rows] = (batch.plp_err**2).mean(axis=1)
        out["cross"][rows] = (batch.cp_err * batch.plp_err).mean(axis=1)
        if halves is not None:
            halves["abs_cross"][rows] = np.abs(
                batch.cp_err * batch.plp_err
            ).mean(axis=1)
            for tag, part in (("A", slice(0, half)), ("B", slice(half, None))):
                cp_half, plp_half = (
                    batch.cp_err[:, part],
                    batch.plp_err[:, part],
                )
                halves[f"sq_cp_{tag}"][rows] = (cp_half**2).mean(axis=1)
                halves[f"sq_plp_{tag}"][rows] = (plp_half**2).mean(axis=1)
                halves[f"cross_{tag}"][rows] = (cp_half * plp_half).mean(axis=1)
        analog_seed[rows] = np.sqrt(batch.analog_seed_sq.mean(axis=1))
        est_seed[rows] = np.sqrt(batch.est_seed_sq.mean(axis=1))
        noise_sens[rows] = retrieval_spread(batch.analog_vecs, setup.noise)
        err_corr[rows], cp_constant[rows], plp_constant[rows] = (
            draw_correlation(batch.cp_err, batch.plp_err)
        )
        if keep_cols is not None and keep_draws > 0:
            kept["cp_err"].append(batch.cp_err[:, :keep_draws][:, :, keep_cols])
            kept["plp_err"].append(
                batch.plp_err[:, :keep_draws][:, :, keep_cols]
            )
            kept["inputs"].append(batch.inputs[:, :keep_draws])
    kept_arrays = {k: np.concatenate(v) for k, v in kept.items() if v}
    if halves is not None:
        half_out.update(halves)
        half_out["n_draws"] = np.array([half, n_draws - half], dtype=np.int64)
    return EnsembleMoments(
        horizons=np.asarray(horizons),
        analog_seed=analog_seed,
        est_seed=est_seed,
        noise_sens=noise_sens,
        kept=kept_arrays,
        err_corr=err_corr,
        cp_constant=cp_constant,
        plp_constant=plp_constant,
        handled=handled,
        clip_entries=clip_entries,
        clip_cross_ref=stack_optional(cross_parts),
        **{k: stack_optional(v) for k, v in lm_parts.items()},
        **out,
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
    floored = (clean[:, :window] < TINY).any(axis=1)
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
