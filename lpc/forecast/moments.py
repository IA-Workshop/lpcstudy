"""Average the forecast errors of each state over the draws of the noise."""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

from lpc.forecast.analog import AnalogLibrary, retrieval_spread
from lpc.forecast.clipping import DRAW_COUNTERS, ENTRY_COUNTERS
from lpc.forecast.draws import (
    ForecastSetup,
    LM_FIELDS,
    forecast_draws,
    reference_column,
    stack_optional,
)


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
    ref_col = reference_column(horizons, reference_horizon)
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
