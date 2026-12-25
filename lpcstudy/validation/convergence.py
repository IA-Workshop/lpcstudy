"""Check that more noise draws do not change the best weight (V4).

For each draw count ``M``, a bootstrap resamples the draws with replacement and
computes the best weight ``w*(H_ref)`` again. The check passes if the median
half-width of its 95 % interval is at most 0.05 at the ``M`` of the study.

With a state dump, a second forecast adds the horizons of 2 and 4 Lyapunov
times (LT, 30 steps). It uses the same states, noise and estimator, and draws
no random number. The result of the check never uses it.
"""

from __future__ import annotations

import logging
from dataclasses import dataclass

import numpy as np

from lpc.forecast.analog import AnalogLibrary
from lpc.randomness import make_rng
from lpcstudy.cells.study import Study
from lpcstudy.config import StudyConfig
from lpcstudy.counts.cells import check_record
from lpcstudy.dump.arrays import entry_names, v4_arrays
from lpcstudy.evaluation.clipping import DRAW_COLUMN, DRAW_COUNTERS, ENTRY_COUNTERS
from lpcstudy.evaluation.draws import DrawBatch, forecast_draws
from lpcstudy.evaluation.library import build_library
from lpcstudy.records import Cell

LOG = logging.getLogger("lpcstudy")


MAX_HALF_WIDTH = 0.05
"""Largest median half-width of the weight that passes (dimensionless)."""

N_RESAMPLES = 200
"""Bootstrap resamples of the draws for each draw count."""


def convergence_check(study: Study, cell: Cell) -> dict:
    """Do check V4: the convergence of the oracle weight in the draw count M.

    Parameters
    ----------
    study : Study
        Study: the configuration and the noise generators.
    cell : Cell
        Core cell.

    Returns
    -------
    dict
        For each ``M``, the median half-width and the mean deviation from the
        estimate at the largest ``M`` (dimensionless). Also ``used_M`` and
        ``pass``. The handling counts go to the study under the ID
        ``V4-convergence``.
    """
    cfg = study.config
    curves, extra = _error_curves(study, cell)
    references = [_v4_weight(cp, plp) for cp, plp in curves]
    # One random stream for the whole loop over M.
    rng = make_rng(cfg.seed, cell.system, "V4-convergence")
    counts = [
        _check_count(curves, references, rng.integers(0, m, (N_RESAMPLES, m)))
        for m in cfg.convergence_draws
    ]
    if extra is not None:
        study.dump.record_v4(
            cell.system,
            {
                "M": np.array(cfg.convergence_draws),
                "horizons": extra.horizons,
                "w_hat": np.stack([c.w_hat for c in counts]),
                "half_width": np.stack([c.half_width for c in counts]),
                "signed_dev": np.stack([c.signed_dev for c in counts]),
                "w_ref": np.column_stack(references),
                "extra_href_equal": extra.n_different == 0,
                "extra_href_diff": extra.n_different,
                "extra_handled": extra.handled,
                "extra_clip_entries": extra.clip_entries,
                "extra_clip_entry_names": entry_names(),
            },
        )
    out: dict = {
        str(m): count.summary()
        for m, count in zip(cfg.convergence_draws, counts)
    }
    used = out.get(str(cfg.n_oracle_draws))
    out["used_M"] = cfg.n_oracle_draws
    out["pass"] = bool(
        used is not None and used["median_half_width"] <= MAX_HALF_WIDTH
    )
    return out


@dataclass(frozen=True)
class _DrawCount:
    """Hold the weights at one draw count, one column per horizon.

    The first column is ``H_ref``. The others are only for the state dump.

    Attributes
    ----------
    w_hat, half_width, signed_dev : np.ndarray
        Weight, half-width of its interval, and deviation from the weight at
        the largest draw count, shape ``(states, horizons)`` (dimensionless).
    """

    w_hat: np.ndarray
    half_width: np.ndarray
    signed_dev: np.ndarray

    def summary(self) -> dict[str, float]:
        """Return the two reported numbers at ``H_ref``."""
        return {
            "median_half_width": float(np.median(self.half_width[:, 0])),
            "mean_abs_dev_from_max": float(
                np.mean(np.abs(self.signed_dev[:, 0]))
            ),
        }


def _check_count(
    curves: list[tuple[np.ndarray, np.ndarray]],
    references: list[np.ndarray],
    resamples: np.ndarray,
) -> _DrawCount:
    """Return the weights that use only the first ``M`` draws.

    ``resamples`` holds draw indices, shape ``(resamples, M)``.
    """
    m_draws = resamples.shape[1]
    weights = [_v4_weight(c[:, :m_draws], p[:, :m_draws]) for c, p in curves]
    return _DrawCount(
        w_hat=np.column_stack(weights),
        half_width=np.column_stack(
            [_v4_half_width(c, p, resamples) for c, p in curves]
        ),
        signed_dev=np.column_stack(
            [w - ref for w, ref in zip(weights, references)]
        ),
    )


def _v4_weight(cp: np.ndarray, plp: np.ndarray) -> np.ndarray:
    """Return the best weight per state from per-draw errors ``(n, M)``.

    The clip to [0, 1] is the definition of the admissible weight (P1), and
    1e-300 is the floor of ``oracle_weight``. Neither is counted here
    (DEF-0001, J). The errors come from ``forecast_draws``, whose clips are
    counted in the V4-convergence block.
    """
    num = np.mean(plp * (plp - cp), axis=-1)
    den = np.mean((cp - plp) ** 2, axis=-1)
    return np.clip(num / np.maximum(den, 1e-300), 0, 1)


def _v4_half_width(
    cp: np.ndarray, plp: np.ndarray, resamples: np.ndarray
) -> np.ndarray:
    """Return the half-width of the 95% bootstrap interval per state."""
    boots = np.stack([_v4_weight(cp[:, idx], plp[:, idx]) for idx in resamples])
    return 0.5 * (
        np.percentile(boots, 97.5, axis=0) - np.percentile(boots, 2.5, axis=0)
    )


@dataclass(frozen=True)
class _DrawInputs:
    """Hold what the V4 forecasts need.

    Attributes
    ----------
    cell : Cell
        The core cell.
    library : AnalogLibrary
        The core library.
    noise : np.ndarray
        Standard-normal query noise ``(n, M, D)`` of the ``n`` checked states.
    """

    cell: Cell
    library: AnalogLibrary
    noise: np.ndarray


def _error_curves(
    study: Study, cell: Cell
) -> tuple[list[tuple[np.ndarray, np.ndarray]], _ExtraForecasts | None]:
    """Forecast the V4 draws and record their handling counts.

    Returns
    -------
    tuple
        The CP and PLP errors ``(n, M)`` for each horizon, ``H_ref`` first, and
        the second forecast (None without a dump).
    """
    cfg = study.config
    inputs = _draw_inputs(study, cell)
    batches = _forecast(inputs, np.array([cfg.reference_horizon]), cfg)
    cp = np.concatenate([b.cp_err[:, :, 0] for b in batches])
    plp = np.concatenate([b.plp_err[:, :, 0] for b in batches])
    curves, extra = [(cp, plp)], None
    if study.dump is not None:
        extra = _extra_forecasts(inputs, (cp, plp), cfg)
        _log_extra_forecasts(cell.system, extra, cp.size)
        curves += list(zip(extra.cp, extra.plp))
    study.record_cell(
        cell.system,
        cell.label,
        "V4-convergence",
        _handling_record(inputs, batches),
    )
    return curves, extra


def _draw_inputs(study: Study, cell: Cell) -> _DrawInputs:
    """Return the convergence noise and the library of the core cell."""
    cfg, ctx = study.config, cell.ctx
    n_states = min(cfg.convergence_states, cfg.n_test)
    noise = study.unit_noise(
        ctx, "test", "convergence", max(cfg.convergence_draws), ctx.embed_dim
    )
    library = build_library(
        ctx, cell.noise, cell.library_size, cfg.horizon_max
    )
    return _DrawInputs(cell, library, noise[:n_states])


def _forecast(
    inputs: _DrawInputs, horizons: np.ndarray, cfg: StudyConfig
) -> list[DrawBatch]:
    """Forecast every draw at ``horizons``, in batches of five states."""
    n_states = len(inputs.noise)
    batches = []
    for start in range(0, n_states, 5):
        rows = np.arange(start, min(n_states, start + 5))
        batches.append(
            forecast_draws(
                inputs.cell.setup,
                inputs.library,
                "test",
                rows,
                inputs.noise[rows],
                horizons,
                cfg.reference_horizon,
            )
        )
    return batches


def _handling_record(inputs: _DrawInputs, batches: list[DrawBatch]) -> dict:
    """Return the handling record of the forecasts at ``H_ref``."""
    ctx = inputs.cell.ctx
    return check_record(
        {
            name: sum(
                int(b.handled[:, DRAW_COLUMN[name]].sum()) for b in batches
            )
            for name in DRAW_COUNTERS
        },
        _clip_totals(batches),
        len(inputs.noise),
        inputs.noise.shape[1],
        1,
        inputs.cell.noise,
        ctx.embed_dim - ctx.spec.dim,
        tuple(
            np.concatenate([getattr(b, name).ravel() for b in batches])
            for name in ("lm_residual", "lm_accepted", "lm_late")
        ),
    )


def _clip_totals(batches: list[DrawBatch]) -> dict[str, int]:
    """Return the total of each clip counter over the batches."""
    return {
        name: sum(b.clip_entries[name] for b in batches)
        for name in ENTRY_COUNTERS
    }


@dataclass(frozen=True)
class _ExtraForecasts:
    """Hold the second V4 forecast, which only the state dump uses.

    Attributes
    ----------
    cp, plp : np.ndarray
        Errors at 2 and 4 LT, shape ``(2, n, M)`` (units of sigma_x).
    horizons : np.ndarray
        All three horizons, ``H_ref`` first (steps).
    n_different : int
        Errors at ``H_ref`` that differ from the production forecast.
    handled, clip_entries : np.ndarray
        Handling counts ``(n, 8)``, and clip totals over the three horizons.
        They are not in ``handling``, because the run does not use them.
    """

    cp: np.ndarray
    plp: np.ndarray
    horizons: np.ndarray
    n_different: int
    handled: np.ndarray
    clip_entries: np.ndarray


def _extra_forecasts(
    inputs: _DrawInputs,
    production: tuple[np.ndarray, np.ndarray],
    cfg: StudyConfig,
) -> _ExtraForecasts:
    """Make the V4 forecasts at ``H_ref``, 2 and 4 LT for the state dump.

    ``production`` holds the CP and PLP errors at ``H_ref`` that the check
    uses.
    """
    horizons, _ = v4_arrays(cfg)
    batches = _forecast(inputs, horizons, cfg)
    later = lambda errors: np.concatenate(
        [np.moveaxis(e[:, :, 1:], -1, 0) for e in errors], axis=1
    )
    cp = [b.cp_err for b in batches]
    plp = [b.plp_err for b in batches]
    return _ExtraForecasts(
        cp=later(cp),
        plp=later(plp),
        horizons=horizons,
        n_different=sum(
            _count_different(np.concatenate([e[:, :, 0] for e in errors]), ref)
            for errors, ref in zip((cp, plp), production)
        ),
        handled=np.concatenate([b.handled for b in batches]).astype(np.int64),
        clip_entries=np.array(list(_clip_totals(batches).values())),
    )


def _count_different(second: np.ndarray, first: np.ndarray) -> int:
    """Count the entries whose float64 bit patterns differ, or that are NaN.

    Thus ``+0.0`` and ``-0.0`` differ, and a NaN always counts as different.
    """
    bits = lambda values: np.ascontiguousarray(values, dtype=np.float64).view(
        np.uint64
    )
    differ = bits(second) != bits(first)
    return int(np.count_nonzero(differ | np.isnan(second) | np.isnan(first)))


def _log_extra_forecasts(
    system: str, extra: _ExtraForecasts, n_entries: int
) -> None:
    """Warn if the dump's second V4 forecast was clipped or differs.

    ``n_entries`` is the number of errors per forecaster and horizon.
    """
    if extra.clip_entries.any():
        # The dump counts these clips, and the log shows them. The second call
        # covers three horizons (H_ref, 2 and 4 LT), so its totals and the
        # denominator cover all three. The production handling also counts an
        # H_ref clip.
        LOG.warning(
            "%s V4 dump forecasts (H_ref, 2 and 4 LT): clipped entries %s of "
            "%d; counted in states/%s.npz only, not in handling",
            system,
            dict(zip(ENTRY_COUNTERS, extra.clip_entries.tolist())),
            n_entries * len(extra.horizons),
            system,
        )
    if extra.n_different:
        # Then the 2 and 4 LT columns of the dump are not reliable.
        LOG.warning(
            "%s V4 dump: the H_ref errors of the second forecast differ from "
            "production in %d of %d entries (bit patterns; a NaN counts as "
            "different); the 2 and 4 LT arrays come from that second forecast",
            system,
            extra.n_different,
            n_entries * 2,
        )
