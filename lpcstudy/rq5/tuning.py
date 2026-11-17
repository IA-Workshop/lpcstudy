"""NGRC structure and penalty search on DEV-1 calibration data (RQ5-10).

Plan: ``docs/agent/notes/rq5/plan-t5a.md`` section 2.3 with AM-17 to AM-19 of
``plan-master.md``. The loss is the mean squared error at h = 30 in
``sigma_x`` units against the noise-free future, with the v3 clip at 10
``sigma_x`` applied and counted, over every origin and every noise draw of the
construction and calibration splits (AM-17). A configuration is excluded when
more than 1 % of its rollouts are non-finite or leave ``|y| <= 10`` within
120 steps. Ties go to fewer features, then to the smaller tuple.

Search cost is cut by a screen: every (structure, alpha) pair is first scored
on a fixed subsample of the origins to 30 steps, and only the best pairs
are scored on all origins to 120 steps. The log keeps both losses for every
pair, so a reader can see what the screen dropped. Only the full-data loss
selects.
"""

from __future__ import annotations

import json
import multiprocessing as mp
import resource
from collections.abc import Iterable, Sequence
from dataclasses import dataclass
from math import comb
from pathlib import Path
from typing import TYPE_CHECKING

import numpy as np

from lpcstudy.rq5.ngrc import (
    NgrcConfig,
    NgrcModel,
    count_excursions,
    feature_count,
    fit_ridge,
    rollout,
)

if TYPE_CHECKING:
    from lpcstudy.pipeline import Study

K_GRID: tuple[int, ...] = (2, 3, 4, 5, 6, 7)
S_GRID: tuple[int, ...] = (1, 2, 3, 4, 5, 6, 8, 10)
M_GRID: tuple[int, ...] = (2, 3, 4, 5, 6, 7, 9, 11, 14, 17, 21)
ALPHA_GRID: tuple[float, ...] = tuple(10.0**-e for e in range(12, -1, -1))
BASES: tuple[str, ...] = ("monomial", "chebyshev")
MAX_FEATURES = 3000
CLIP = 10.0
H_LOSS = 30
H_ROLL = 120
EXCLUDE_FRACTION = 0.01
GUARD_GB = 12.0
GUARD_ROWS = 100_000
ODD_SYSTEMS = ("lorenz63", "chua")


@dataclass(frozen=True)
class TuneData:
    """Training series and origins of one cell.

    Attributes
    ----------
    system, seed_id : str
        Identity.
    embed_dim, history : int
        ``D`` and ``(D - 1) tau`` in steps.
    noise : float
        ``rho``.
    size : int
        Library size.
    series : np.ndarray
        Noisy training series.
    windows : np.ndarray
        Noisy windows ``(n, E, W)`` of construction then calibration.
    future : np.ndarray
        Clean futures ``(n, H_ROLL)``.
    n_construction : int
        Rows of ``windows`` that belong to construction.
    center : float
        Symmetry center ``-obs_mean / obs_scale`` (AM-15).
    """

    system: str
    seed_id: str
    embed_dim: int
    history: int
    noise: float
    size: int
    series: np.ndarray
    windows: np.ndarray
    future: np.ndarray
    n_construction: int
    center: float

    def save(self, path: Path) -> None:
        """Write the data to a ``.npz`` file."""
        meta = {
            key: getattr(self, key)
            for key in (
                "system", "seed_id", "embed_dim", "history", "noise", "size",
                "n_construction", "center",
            )
        }
        np.savez(
            path, series=self.series, windows=self.windows, future=self.future,
            meta=json.dumps(meta),
        )

    @classmethod
    def load(cls, path: Path) -> "TuneData":
        """Read data written by :meth:`save`."""
        with np.load(path) as archive:
            meta = json.loads(str(archive["meta"]))
            return cls(
                series=archive["series"], windows=archive["windows"],
                future=archive["future"], **meta,
            )


def build_data(
    study: Study, system: str, embed_dim: int, noise: float, size: int, seed_id: str
) -> TuneData:
    """Build the data of one cell from a study context.

    Parameters
    ----------
    study : lpcstudy.pipeline.Study
        Study on a development seed config.
    system : str
        System name.
    embed_dim : int
        ``D``.
    noise : float
        ``rho``.
    size : int
        Library size.
    seed_id : str
        Development seed id (recorded).

    Returns
    -------
    TuneData
        Series and the construction and calibration origins with four draws.
    """
    from lpcstudy.rq5.origins import build_origins, training_series

    ctx = study.context(system, embed_dim)
    horizon = study.config.horizon_max
    parts = [
        build_origins(study, ctx, split, noise, study.config.n_eval_draws, seed_id=seed_id)
        for split in ("construction", "calibration")
    ]
    return TuneData(
        system=system,
        seed_id=seed_id,
        embed_dim=embed_dim,
        history=int(ctx.history),
        noise=noise,
        size=size,
        series=training_series(ctx, noise, size, horizon),
        windows=np.concatenate([p.windows for p in parts]),
        future=np.concatenate([p.future_clean for p in parts])[:, :H_ROLL],
        n_construction=len(parts[0].times),
        center=-ctx.obs_mean / ctx.obs_scale,
    )


def search_grid(
    system: str,
    history: int,
    k_values: Iterable[int] = K_GRID,
    s_values: Iterable[int] = S_GRID,
    m_values: Iterable[int] = M_GRID,
) -> list[NgrcConfig]:
    """Return the structural configurations of a system (alpha unset).

    The lookback ``(k - 1) s`` may not exceed ``history`` and
    ``C(k + m, m)`` may not exceed ``MAX_FEATURES``. ``odd_only`` is offered
    for Lorenz-63 and Chua only, and then only for odd ``m`` (an even ``m``
    adds no feature over ``m - 1``).

    Returns
    -------
    list of NgrcConfig
        Sorted by ``(k, s, m, basis, odd_only)``.
    """
    odd_flags = (False, True) if system in ODD_SYSTEMS else (False,)
    out = []
    for k in k_values:
        for s in s_values:
            if (k - 1) * s > history:
                continue
            for m in m_values:
                if comb(k + m, m) > MAX_FEATURES:
                    continue
                for basis in BASES:
                    for odd in odd_flags:
                        if odd and m % 2 == 0:
                            continue
                        out.append(NgrcConfig(k, s, m, basis, odd, alpha=1e-6))
    return sorted(out, key=structure_key)


def structure_key(config: NgrcConfig) -> tuple:
    """Return the tuple that names a structure."""
    return (config.k, config.s, config.degree, config.basis, config.odd_only)


def memory_guard(rows: int, features: int, available_gb: float | None = None) -> float:
    """Refuse to start a fit that would not fit in memory (AM-19).

    At ``rows`` of 1e5 the requirement is 12 GB (2.4 GB of features at 3000
    columns plus the SVD); it scales linearly below, with a floor of 1 GB.

    Parameters
    ----------
    rows, features : int
        Size of the feature matrix.
    available_gb : float, optional
        Free RAM; read from ``/proc/meminfo`` when omitted.

    Returns
    -------
    float
        The requirement in GB.

    Raises
    ------
    MemoryError
        If less than the requirement is available.
    """
    need = max(1.0, GUARD_GB * rows / GUARD_ROWS)
    if available_gb is None:
        with open("/proc/meminfo") as handle:
            for line in handle:
                if line.startswith("MemAvailable:"):
                    available_gb = int(line.split()[1]) / 1024**2
                    break
    if available_gb is None or available_gb < need:
        raise MemoryError(f"NGRC fit needs {need:.1f} GB, {available_gb} GB available")
    return need


def peak_rss_gb() -> float:
    """Return the peak resident set size of this process in GB."""
    return resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024**2


def clipped_loss(pred: np.ndarray, truth: np.ndarray) -> tuple[float, int]:
    """Return the mean squared clipped error and the count of non-finite values.

    Non-finite predictions take the clip value (counted, never dropped).
    """
    err = np.abs(pred - truth)
    bad = ~np.isfinite(err)
    err = np.where(bad, CLIP, np.minimum(err, CLIP))
    return float(np.mean(err**2)), int(bad.sum())


def diverged(pred: np.ndarray) -> np.ndarray:
    """Return, per rollout, whether any step is non-finite or has ``|y| > 10``."""
    with np.errstate(invalid="ignore"):
        return ~(np.abs(pred) <= CLIP).all(axis=-1)


def _subsample(data: TuneData, count: int) -> np.ndarray:
    return np.linspace(0, len(data.windows) - 1, count).round().astype(int)


def _score(model: NgrcModel, data: TuneData, rows: np.ndarray, steps: int) -> dict:
    pred = rollout(model, data.windows[rows], steps)
    truth = data.future[rows, :steps][:, None, :]
    loss, nonfinite = clipped_loss(pred[..., H_LOSS - 1], truth[..., H_LOSS - 1])
    return {
        "loss": loss,
        "nonfinite_h30": nonfinite,
        "diverged": float(diverged(pred).mean()) if steps >= H_ROLL else float("nan"),
        "excursions": int(count_excursions(model, pred).sum()),
        "_pred": pred,
    }


def _fit(config: NgrcConfig, data: TuneData, alphas: Sequence[float]) -> list[NgrcModel]:
    memory_guard(len(data.series), feature_count(config, 1))
    center = data.center if config.odd_only else None
    return fit_ridge(config, data.series, alphas, center=center)


_DATA: TuneData | None = None
_SCREEN = 500
_ALPHAS: tuple[float, ...] = ALPHA_GRID


def _init(data: TuneData, screen: int) -> None:
    global _DATA, _SCREEN
    _DATA, _SCREEN = data, screen


def _screen_task(config: NgrcConfig) -> list[dict]:
    data = _DATA
    rows = _subsample(data, _SCREEN)
    out = []
    models = _fit(config, data, _ALPHAS)
    for model in models:
        result = _score(model, data, rows, H_LOSS)
        result.pop("_pred")
        out.append(
            {**_key(config), "alpha": model.config.alpha,
             "features": feature_count(config, 1), "screen_loss": result["loss"]}
        )
    return out


def _full_task(job: tuple[NgrcConfig, tuple[float, ...]]) -> list[dict]:
    config, alphas = job
    data = _DATA
    rows = np.arange(len(data.windows))
    out = []
    for model in _fit(config, data, alphas):
        result = _score(model, data, rows, H_ROLL)
        result.pop("_pred")
        out.append(
            {**_key(config), "alpha": model.config.alpha,
             "features": feature_count(config, 1), "full_loss": result["loss"],
             "diverged": result["diverged"], "nonfinite_h30": result["nonfinite_h30"],
             "excursions": result["excursions"],
             "excluded": result["diverged"] > EXCLUDE_FRACTION,
             "peak_rss_gb": peak_rss_gb()}
        )
    return out


def _key(config: NgrcConfig) -> dict:
    return {"k": config.k, "s": config.s, "m": config.degree,
            "basis": config.basis, "odd_only": config.odd_only}


def config_of(row: dict) -> NgrcConfig:
    """Rebuild the configuration named by a table row."""
    return NgrcConfig(row["k"], row["s"], row["m"], row["basis"], row["odd_only"],
                      alpha=row["alpha"])


def run_search(
    data: TuneData,
    structures: Sequence[NgrcConfig],
    promote: int = 300,
    screen: int = 500,
    workers: int = 4,
    alphas: Sequence[float] = ALPHA_GRID,
) -> list[dict]:
    """Screen every (structure, alpha) pair, then score the best on all origins.

    Parameters
    ----------
    data : TuneData
        Training data and origins.
    structures : sequence of NgrcConfig
        Structures to search.
    promote : int
        Number of pairs scored on all origins to 120 steps.
    screen : int
        Origins (each with all draws) in the screen.
    workers : int
        Worker processes (one BLAS thread each).
    alphas : sequence of float
        Penalty grid (the screen uses ``ALPHA_GRID``; pass the grid in use).

    Returns
    -------
    list of dict
        One row per pair. Promoted pairs carry ``full_loss``, ``diverged``,
        ``excluded`` and ``promoted`` is True.
    """
    global _ALPHAS
    _ALPHAS = tuple(alphas)
    ctx = mp.get_context("fork")
    with ctx.Pool(workers, _init, (data, screen)) as pool:
        rows = [r for chunk in pool.imap_unordered(_screen_task, structures, 1) for r in chunk]
        order = sorted(
            range(len(rows)),
            key=lambda i: (rows[i]["screen_loss"] if np.isfinite(rows[i]["screen_loss"]) else 1e9,
                           rows[i]["features"]),
        )
        keep = set(order[:promote])
        jobs: dict[tuple, list[float]] = {}
        lookup = {}
        for i in keep:
            row = rows[i]
            key = (row["k"], row["s"], row["m"], row["basis"], row["odd_only"])
            jobs.setdefault(key, []).append(row["alpha"])
            lookup[(key, row["alpha"])] = i
        tasks = [(config_of({**dict(zip(("k", "s", "m", "basis", "odd_only"), key)),
                             "alpha": 1e-6}), tuple(sorted(al)))
                 for key, al in jobs.items()]
        for chunk in pool.imap_unordered(_full_task, tasks, 1):
            for full in chunk:
                key = (full["k"], full["s"], full["m"], full["basis"], full["odd_only"])
                rows[lookup[(key, full["alpha"])]].update(full)
    for i, row in enumerate(rows):
        row["promoted"] = i in keep
    return rows


def select(rows: Sequence[dict]) -> dict:
    """Return the selected row: lowest ``full_loss`` among non-excluded pairs.

    Ties go to fewer features, then to the smaller ``(k, s, m, basis,
    odd_only, alpha)`` tuple.

    Raises
    ------
    ValueError
        If no pair was scored in full or all were excluded.
    """
    pool = [r for r in rows if "full_loss" in r and not r["excluded"]
            and np.isfinite(r["full_loss"])]
    if not pool:
        raise ValueError("no admissible configuration")
    return min(
        pool,
        key=lambda r: (r["full_loss"], r["features"], r["k"], r["s"], r["m"],
                       r["basis"], r["odd_only"], r["alpha"]),
    )


def edge_axes(
    row: dict,
    ks: Sequence[int] = K_GRID,
    ms: Sequence[int] = M_GRID,
    alphas: Sequence[float] = ALPHA_GRID,
) -> list[str]:
    """Return the axes (alpha, k, m) on which a row sits at a grid edge."""
    out = []
    if row["alpha"] in (min(alphas), max(alphas)):
        out.append("alpha")
    if row["k"] in (min(ks), max(ks)):
        out.append("k")
    if row["m"] in (min(ms), max(ms)):
        out.append("m")
    return out


def check_persistence(data: TuneData, rows: np.ndarray) -> dict:
    """Return h = 30 losses of persistence and climatology on given rows."""
    truth = data.future[rows, H_LOSS - 1][:, None]
    last = data.windows[rows][..., -1]
    persistence, _ = clipped_loss(last, truth)
    climatology, _ = clipped_loss(np.zeros_like(truth), truth)
    return {"persistence": persistence, "climatology": climatology}


def check_b1_b3(row: dict, data: TuneData) -> dict:
    """Evaluate B1 to B3 for the selected row on the calibration origins.

    B1: NMSE(30) below half of persistence and below half of climatology
    (= 1). B3: at most 1 % divergent rollouts within 120 steps. B2 (edge) is
    in ``edge_axes`` and is set by the caller after the extension.
    """
    config = config_of(row)
    rows = np.arange(data.n_construction, len(data.windows))
    model = _fit(config, data, (config.alpha,))[0]
    result = _score(model, data, rows, H_ROLL)
    base = check_persistence(data, rows)
    nmse = result["loss"]
    return {
        "nmse_h30": nmse,
        **base,
        "b1": bool(nmse < 0.5 * base["persistence"] and nmse < 0.5 * 1.0),
        "b3_diverged": result["diverged"],
        "b3": bool(result["diverged"] <= EXCLUDE_FRACTION),
        "excursions": result["excursions"],
        "origins": int(len(rows)),
    }


def check_b4(unit_scales: Sequence[float] = (1.0, 10.0, 20.0, 40.0),
             transients: Sequence[float] = (0.0, 40.0)) -> list[dict]:
    """Run B4: [G] mode NGRC on noise-free full-state Lorenz-63.

    Dt 0.025, k 2, s 1, degree 2 with a constant (28 features), alpha 2.5e-6
    on the summed loss, 400 training points. Passes when the error stays
    below 0.2 ``sigma_x`` for 88 steps (2 LT of 1.1 time units). AM-16 reads
    ``unit_scale = 1``; the deviation to a fixed divisor is reported.
    """
    from scipy.integrate import solve_ivp

    def field(_: float, state: np.ndarray) -> list[float]:
        return [10.0 * (state[1] - state[0]),
                state[0] * (28.0 - state[2]) - state[1],
                state[0] * state[1] - 8.0 / 3.0 * state[2]]

    out = []
    for transient in transients:
        times = transient + 0.025 * np.arange(400 + 1 + 88 + 400)
        path = solve_ivp(field, (0.0, times[-1]), [1.0, 1.0, 1.0], t_eval=times,
                         method="DOP853", rtol=1e-12, atol=1e-12).y.T
        for scale in unit_scales:
            config = NgrcConfig(2, 1, 2, alpha=2.5e-6, mode="reference", unit_scale=scale)
            model = fit_ridge(config, path[:400])[0]
            forecast = rollout(model, path[398:400], 88)
            error = np.linalg.norm(forecast - path[400:488], axis=1) / path[:, 0].std()
            exceed = np.nonzero(~(error < 0.2))[0]
            out.append({"unit_scale": scale, "transient": transient,
                        "features": feature_count(config, 3),
                        "steps_inside": int(exceed[0]) if len(exceed) else 88,
                        "pass": bool(len(exceed) == 0)})
    return out


def write_log(path: Path, rows: Iterable[dict]) -> None:
    """Append rows to a JSON-lines search log."""
    with path.open("a") as handle:
        for row in rows:
            handle.write(json.dumps(row) + "\n")

