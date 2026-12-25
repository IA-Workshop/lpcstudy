"""Average the forecast errors of each state over the draws of the noise."""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

from lpc.forecast.analog import AnalogLibrary, retrieval_spread
from lpc.forecast.clipping import sum_entries
from lpc.forecast.draws import (
    LM_FIELDS,
    DrawBatch,
    ForecastSetup,
    chunk_rows,
    forecast_draws,
    reference_column,
    stack_fields,
)


def draw_correlation(
    cp_err: np.ndarray, plp_err: np.ndarray
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Return the correlation of the CP and PLP errors over the draws.

    The errors have the shape ``(n, M, nH)``, with ``M >= 2`` draws. Each one
    is first centered on its mean. The one-pass formula
    ``(E[cp] - E[c]E[p]) / (sd_c sd_p)`` loses almost all digits for a nearly
    constant error. The result is the input of H2e (v3, section 2).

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
    # A constant error has no correlation. For CP, this occurs when each draw
    # retrieves the same analog (Methods v2, section M11). A variance that is
    # not zero but underflows gives NaN, which the caller counts and keeps.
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

    The fields from ``handled`` on do not depend on the horizon. A row subset
    slices them, and a horizon subset keeps them.
    """

    horizons: np.ndarray
    """Horizons, ``(nH,)`` (steps)."""

    mean_cp: np.ndarray
    """``E[e_C]``, ``(n, nH)`` (sigma_x)."""

    mean_plp: np.ndarray
    """``E[e_P]``, ``(n, nH)`` (sigma_x)."""

    sq_cp: np.ndarray
    """``E_C = E[e_C^2]``, ``(n, nH)`` (squared error units)."""

    sq_plp: np.ndarray
    """``E_P = E[e_P^2]``, ``(n, nH)`` (squared error units)."""

    cross: np.ndarray
    """``C = E[e_C e_P]``, ``(n, nH)`` (squared error units)."""

    analog_seed: np.ndarray
    """Root-mean-square whitened analog mismatch ``epsilon_s``, ``(n,)``."""

    est_seed: np.ndarray
    """Root-mean-square whitened estimation error ``delta``, ``(n,)``."""

    noise_sens: np.ndarray
    """Oracle noise sensitivity ``N(s)``, ``(n,)`` (dimensionless).

    It is the root-mean-square spread of the retrieved analog delay vector
    over the draws, in each coordinate, in units of ``rho``."""

    kept: dict[str, np.ndarray] = field(default_factory=dict)
    """Arrays of each draw kept for the learned allocator. It can be empty."""

    err_corr: np.ndarray | None = None
    """Correlation of the CP and PLP errors, from ``draw_correlation``."""

    cp_constant: np.ndarray | None = None
    """Boolean, ``(n, nH)``: the CP error is constant over the draws."""

    plp_constant: np.ndarray | None = None
    """Boolean, ``(n, nH)``: the PLP error is constant over the draws."""

    handled: np.ndarray | None = None
    """Handling counts, ``(n, len(DRAW_COUNTERS))``, int64."""

    clip_entries: dict[str, int] | None = None
    """``ENTRY_COUNTERS`` totals over (state, draw, horizon).

    Each subset sets it to None, because a view has no valid totals."""

    lm_residual: np.ndarray | None = None
    """Final Levenberg-Marquardt cost of each oracle estimate, ``(n, M)``."""

    lm_accepted: np.ndarray | None = None
    """Accepted Levenberg-Marquardt iterations, ``(n, M)``."""

    lm_late: np.ndarray | None = None
    """The ``late_progress`` flag of each oracle estimate, ``(n, M)``."""

    clip_cross_ref: np.ndarray | None = None
    """``(1/M) sum of sign * e_C`` over the clipped PLP errors at ``H_ref``.

    It is the change of the cross moment for each unit of clip level at
    ``H_ref``, ``(n,)``. With the counts in ``handled``, it is all that the
    clip sensitivity needs. None also if no reference horizon was given."""

    def at(self, horizon: int) -> int:
        """Return the column index of a horizon (steps)."""
        return int(np.nonzero(self.horizons == horizon)[0][0])

    def subset(self, rows: np.ndarray) -> "EnsembleMoments":
        """Return the moments of a subset of states.

        The subset has no ``clip_entries``: the field is None.
        """
        whole = ("horizons", "kept", "clip_entries")
        views = {
            k: None if v is None else v[rows]
            for k, v in self.__dict__.items()
            if k not in whole
        }
        return EnsembleMoments(
            horizons=self.horizons,
            kept={k: v[rows] for k, v in self.kept.items()},
            **views,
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
    """Average the oracle forecasts over the noise draws, chunk by chunk.

    ``unit_noise`` is the standard-normal query noise, ``(n, M, D)``, used as
    common random numbers. The errors of the first ``keep_draws`` draws at
    ``keep_horizons``, a subset of ``horizons``, are kept for the
    error-predictor allocator. ``chunk_traj`` is the largest number of
    trajectories at one time, and no value depends on it.
    ``reference_horizon`` is as in ``forecast_draws``. If ``half_out`` is
    given, the function fills it with ``_half_moments`` for the state dump.

    Raises
    ------
    ValueError
        If ``half_out`` is given and there are fewer than two draws, or if
        ``reference_horizon`` is given and is not one of ``horizons``.
    """
    n_states, n_draws, _ = unit_noise.shape
    if half_out is not None and n_draws < 2:
        raise ValueError(
            f"half_out needs at least two oracle draws, got {n_draws}"
        )
    ref_col = reference_column(horizons, reference_horizon)
    keep = keep_horizons is not None and keep_draws > 0
    columns = np.searchsorted(horizons, keep_horizons) if keep else None
    parts, kept, halves, entries = [], [], [], []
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
        parts.append(_state_moments(batch, setup.noise, ref_col))
        entries.append(batch.clip_entries)
        if keep:
            kept.append(_kept_draws(batch, columns, keep_draws))
        if half_out is not None:
            halves.append(_half_moments(batch))
    if half_out is not None:
        half = n_draws // 2
        half_out.update(stack_fields(halves))
        half_out["n_draws"] = np.array([half, n_draws - half], dtype=np.int64)
    return EnsembleMoments(
        horizons=np.asarray(horizons),
        kept=stack_fields(kept) if keep else {},
        clip_entries=sum_entries(entries),
        **stack_fields(parts),
    )


def _state_moments(
    batch: DrawBatch, noise: float, ref_col: int | None
) -> dict[str, np.ndarray | None]:
    """Return the fields of ``EnsembleMoments`` for one chunk of states."""
    cp_err, plp_err = batch.cp_err, batch.plp_err
    correlation = draw_correlation(cp_err, plp_err)
    return {
        "mean_cp": cp_err.mean(axis=1),
        "mean_plp": plp_err.mean(axis=1),
        **_second_moments(cp_err, plp_err),
        "analog_seed": np.sqrt(batch.analog_seed_sq.mean(axis=1)),
        "est_seed": np.sqrt(batch.est_seed_sq.mean(axis=1)),
        "noise_sens": retrieval_spread(batch.analog_vecs, noise),
        "handled": batch.handled,
        "clip_cross_ref": _clip_cross(batch, ref_col),
        **dict(zip(CORRELATION_FIELDS, correlation)),
        **{name: getattr(batch, name) for name in LM_FIELDS},
    }


def _second_moments(
    cp_err: np.ndarray, plp_err: np.ndarray
) -> dict[str, np.ndarray]:
    """Return the mean squares and the mean product over the draws."""
    return {
        "sq_cp": (cp_err**2).mean(axis=1),
        "sq_plp": (plp_err**2).mean(axis=1),
        "cross": (cp_err * plp_err).mean(axis=1),
    }


def _clip_cross(batch: DrawBatch, ref_col: int | None) -> np.ndarray | None:
    """Return the mean of sign times ``e_C`` over the clipped draws."""
    if batch.clip_sign_ref is None:
        return None
    return (batch.clip_sign_ref * batch.cp_err[:, :, ref_col]).mean(axis=1)


def _kept_draws(
    batch: DrawBatch, columns: np.ndarray, count: int
) -> dict[str, np.ndarray]:
    """Return the errors of the first ``count`` draws, and their inputs."""
    return {
        "cp_err": batch.cp_err[:, :count][:, :, columns],
        "plp_err": batch.plp_err[:, :count][:, :, columns],
        "inputs": batch.inputs[:, :count],
    }


def _half_moments(batch: DrawBatch) -> dict[str, np.ndarray]:
    """Return the second moments of the two halves of the oracle draws.

    Half ``A`` is draws ``[0, M // 2)`` and half ``B`` is ``[M // 2, M)``. The
    keys are ``sq_cp_A``, ``sq_plp_A``, ``cross_A`` and the same with ``_B``,
    each ``(n, nH)``. For an even ``M``, the mean of the halves is the full
    moment. ``abs_cross`` is ``mean |e_C e_P|`` over all draws. It is the
    exact scale of the round-off bound of the cross moment. The two squares
    are positive, so their moments are their own scale.
    """
    half = batch.cp_err.shape[1] // 2
    out = {"abs_cross": np.abs(batch.cp_err * batch.plp_err).mean(axis=1)}
    for tag, part in (("A", slice(0, half)), ("B", slice(half, None))):
        moments = _second_moments(batch.cp_err[:, part], batch.plp_err[:, part])
        out |= {f"{name}_{tag}": value for name, value in moments.items()}
    return out
