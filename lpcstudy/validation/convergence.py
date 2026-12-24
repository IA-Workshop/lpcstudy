"""Check that more noise draws do not change the best weight."""

from __future__ import annotations

import logging

import numpy as np

from lpc.forecast.analog import AnalogLibrary
from lpc.forecast.clipping import DRAW_COLUMN, DRAW_COUNTERS, ENTRY_COUNTERS
from lpc.forecast.draws import forecast_draws
from lpc.randomness import make_rng
from lpcstudy.cells.study import Study
from lpcstudy.config import StudyConfig
from lpcstudy.counts.cells import check_record
from lpcstudy.dump.arrays import entry_names, v4_arrays
from lpcstudy.records import Cell

LOG = logging.getLogger("lpcstudy")


def convergence_check(study: Study, cell: Cell) -> dict:
    """Do check V4: the convergence of the oracle weight in the draw count M.

    For each draw count ``M``, a bootstrap resamples the draws with
    replacement and recomputes the best weight ``w*(H_ref)``. The check
    reports the half-width of its 95% interval. The check passes if the
    median half-width is at most 0.05 at the ``M`` of the study.

    Parameters
    ----------
    study : Study
        Study: the configuration and the noise generators.
    cell : Cell
        Core cell.

    Returns
    -------
    dict
        For each ``M``, the median half-width and the mean deviation from
        the estimate at the largest ``M`` (dimensionless). Also ``used_M``
        and ``pass``. The handling counts of the forecasts go to the study
        under the ID ``V4-convergence``, not to this dict. Both errors at
        ``H_ref`` count there.
    """
    cfg = study.config
    cp, plp, extra = _v4_forecasts(study, cell)
    # The production errors, then those at 2 and 4 LT for the dump only.
    curves = [(cp, plp)]
    if extra is not None:
        curves += list(zip(extra["cp"], extra["plp"]))
    references = [_v4_weight(c, p) for c, p in curves]
    # One random stream for the whole loop over M.
    rng = make_rng(cfg.seed, cell.system, "V4-convergence")
    out: dict = {}
    dumped: dict[str, list] = {"w_hat": [], "half_width": [], "signed_dev": []}
    for m_draws in cfg.convergence_draws:
        resamples = rng.integers(0, m_draws, (200, m_draws))
        weights = [
            _v4_weight(c[:, :m_draws], p[:, :m_draws]) for c, p in curves
        ]
        halves = [_v4_half_width(c, p, resamples) for c, p in curves]
        deviations = [w - ref for w, ref in zip(weights, references)]
        out[str(m_draws)] = {
            "median_half_width": float(np.median(halves[0])),
            "mean_abs_dev_from_max": float(np.mean(np.abs(deviations[0]))),
        }
        dumped["w_hat"].append(np.column_stack(weights))
        dumped["half_width"].append(np.column_stack(halves))
        dumped["signed_dev"].append(np.column_stack(deviations))
    if extra is not None:
        study.dump.record_v4(
            cell.system,
            {
                "M": np.array(cfg.convergence_draws),
                "horizons": extra["horizons"],
                **{k: np.stack(v) for k, v in dumped.items()},
                "w_ref": np.column_stack(references),
                "extra_href_equal": extra["href_equal"],
                "extra_href_diff": extra["href_diff"],
                "extra_handled": extra["handled"],
                "extra_clip_entries": extra["clip_entries"],
                "extra_clip_entry_names": entry_names(),
            },
        )
    used = out.get(str(cfg.n_oracle_draws))
    out["used_M"] = cfg.n_oracle_draws
    out["pass"] = bool(used is not None and used["median_half_width"] <= 0.05)
    return out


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


def _v4_forecasts(
    study: Study, cell: Cell
) -> tuple[np.ndarray, np.ndarray, dict | None]:
    """Forecast the V4 draws at ``H_ref`` and record their handling counts.

    Returns
    -------
    tuple
        The CP and PLP errors ``(n, M)``, and the second forecast at ``H_ref``,
        2 and 4 Lyapunov times that only the state dump uses (None without a
        dump).
    """
    cfg, ctx = study.config, cell.ctx
    n = min(cfg.convergence_states, cfg.n_test)
    noise = study.unit_noise(
        ctx, "test", "convergence", max(cfg.convergence_draws), ctx.embed_dim
    )[:n]
    library = AnalogLibrary.build(
        ctx, cell.noise, cell.library_size, cfg.horizon_max
    )
    horizons = np.array([cfg.reference_horizon])
    batches = []
    for start in range(0, n, 5):
        rows = np.arange(start, min(n, start + 5))
        batches.append(
            forecast_draws(
                cell.setup,
                library,
                "test",
                rows,
                noise[rows],
                horizons,
                cfg.reference_horizon,
            )
        )
    cp = np.concatenate([b.cp_err[:, :, 0] for b in batches])
    plp = np.concatenate([b.plp_err[:, :, 0] for b in batches])
    extra = None
    if study.dump is not None:
        extra = _v4_extra_forecasts(cell, library, noise, n, cp, plp, cfg)
        _log_extra_forecasts(cell.system, extra, cp.size)
    study.record_cell(
        cell.system,
        cell.label,
        "V4-convergence",
        check_record(
            {
                name: sum(
                    int(b.handled[:, DRAW_COLUMN[name]].sum()) for b in batches
                )
                for name in DRAW_COUNTERS
            },
            {
                name: sum(b.clip_entries[name] for b in batches)
                for name in ENTRY_COUNTERS
            },
            n,
            noise.shape[1],
            1,
            cell.noise,
            ctx.embed_dim - ctx.spec.dim,
            tuple(
                np.concatenate([getattr(b, name).ravel() for b in batches])
                for name in ("lm_residual", "lm_accepted", "lm_late")
            ),
        ),
    )
    return cp, plp, extra


def _log_extra_forecasts(system: str, extra: dict, n_entries: int) -> None:
    """Warn if the dump's second V4 forecast was clipped or differs.

    ``n_entries`` is the number of errors per forecaster and horizon.
    """
    if extra["clip_entries"].any():
        # The dump counts these clips, and the log shows them. The second call
        # covers three horizons (H_ref, 2 and 4 LT), so its totals and the
        # denominator cover all three. The production handling also counts an
        # H_ref clip.
        LOG.warning(
            "%s V4 dump forecasts (H_ref, 2 and 4 LT): clipped entries %s of "
            "%d; counted in states/%s.npz only, not in handling",
            system,
            dict(zip(ENTRY_COUNTERS, extra["clip_entries"].tolist())),
            n_entries * len(extra["horizons"]),
            system,
        )
    if extra["href_diff"]:
        # Then the 2 and 4 LT columns of the dump are not reliable.
        LOG.warning(
            "%s V4 dump: the H_ref errors of the second forecast differ from "
            "production in %d of %d entries (bit patterns; a NaN counts as "
            "different); the 2 and 4 LT arrays come from that second forecast",
            system,
            extra["href_diff"],
            n_entries * 2,
        )


def _v4_extra_forecasts(
    cell: Cell,
    library: AnalogLibrary,
    noise: np.ndarray,
    n: int,
    cp_ref: np.ndarray,
    plp_ref: np.ndarray,
    cfg: StudyConfig,
) -> dict:
    """Make the V4 forecasts at ``H_ref``, 2 and 4 LT, for the state dump only.

    LT is a Lyapunov time, 30 steps. The forecasts use the states, noise and
    estimator of ``convergence_check``, in one more ``forecast_draws`` call
    for each batch of five states. The noise array is an input, so no random
    number is drawn. The results of ``H_ref`` use the production column, not
    this one. The function compares the two ``H_ref`` columns on their bit
    patterns (``href_equal``). So ``+0.0`` and ``-0.0`` differ, and a NaN
    counts as different also if both calls give the same NaN. It returns
    the sums of the clipped entries and handling counts of the call. The
    caller writes them to the dump, and a nonzero clip count to the run log.
    They do not go into ``handling``, because the run does not use these
    forecasts.

    Parameters
    ----------
    cell : Cell
        The core cell.
    library : AnalogLibrary
        The core library.
    noise : np.ndarray
        The convergence noise, shape ``(>= n, M, D)``.
    n : int
        Number of states.
    cp_ref, plp_ref : np.ndarray
        The production errors at ``H_ref``, shape ``(n, M)`` (sigma_x).
    cfg : StudyConfig
        Configuration.

    Returns
    -------
    dict
        The keys are:

        * ``cp``, ``plp``: the errors at 2 and 4 LT, shape ``(2, n, M)``.
        * ``horizons``: all three horizons (steps).
        * ``href_equal``: True if no ``H_ref`` entry differs.
        * ``href_diff``: the number of entries of the two ``H_ref`` arrays,
          CP and PLP, that differ in their bit patterns or are NaN.
        * ``handled``: int64, shape ``(n, 8)``.
        * ``clip_entries``: int64, shape ``(3,)``, the totals over all three
          horizons, ``H_ref`` included.
    """
    horizons, _ = v4_arrays(cfg)
    cp, plp, href_cp, href_plp = [], [], [], []
    handled = np.zeros((n, len(DRAW_COUNTERS)), dtype=np.int64)
    entries = dict.fromkeys(ENTRY_COUNTERS, 0)
    for start in range(0, n, 5):
        rows = np.arange(start, min(n, start + 5))
        batch = forecast_draws(
            cell.setup,
            library,
            "test",
            rows,
            noise[rows],
            horizons,
            cfg.reference_horizon,
        )
        href_cp.append(batch.cp_err[:, :, 0])
        href_plp.append(batch.plp_err[:, :, 0])
        cp.append(np.moveaxis(batch.cp_err[:, :, 1:], -1, 0))
        plp.append(np.moveaxis(batch.plp_err[:, :, 1:], -1, 0))
        handled[rows] = batch.handled
        for name in ENTRY_COUNTERS:
            entries[name] += batch.clip_entries[name]

    def bits(values: np.ndarray) -> np.ndarray:
        """Return the float64 bit patterns of ``values`` as uint64."""
        return np.ascontiguousarray(values, dtype=np.float64).view(np.uint64)

    # A strict comparison of bit patterns: +0.0 and -0.0 differ, and a NaN
    # always differs.
    differ = 0
    for second, first in (
        (np.concatenate(href_cp), cp_ref),
        (np.concatenate(href_plp), plp_ref),
    ):
        differ += int(
            np.count_nonzero(
                (bits(second) != bits(first))
                | np.isnan(second)
                | np.isnan(first)
            )
        )
    return {
        "cp": np.concatenate(cp, axis=1),
        "plp": np.concatenate(plp, axis=1),
        "horizons": horizons,
        "href_equal": differ == 0,
        "href_diff": differ,
        "handled": handled,
        "clip_entries": np.array([entries[k] for k in ENTRY_COUNTERS]),
    }
