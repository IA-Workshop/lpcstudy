"""Search the structure and the ridge penalty of the NGRC forecaster.

The next-generation reservoir computing (NGRC) forecaster of ``ngrc``
competes with the hybrid of the study in test T5a, on the data of DEV-1.
See docs/agent/notes/rq5/plan-t5a.md, section 2.3. The study design is
docs/study/proposal_and_methods_v3.md (v3).

An *origin* is a pair (test state, noise draw). The loss is the mean
squared error at step 30 against the noise-free future (sigma_x squared),
over every origin of the construction and calibration splits. Each error
is clipped at 10 sigma_x, as in v3. A non-finite error takes the clip
value and is counted. A configuration is *excluded* if more than 1 % of
its rollouts are non-finite or leave ``|y| <= 10`` within 120 steps. Ties
go to fewer features, then to the smaller tuple.

A *screen* lowers the cost: it scores each (structure, alpha) pair on a
fixed subsample of the origins to 30 steps. Only the best pairs get a
score on all origins to 120 steps, and only that score selects. The log
keeps both losses of each pair, to show what the screen dropped.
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
    from lpcstudy.cells.study import Study

# Grid of the number of taps k.
K_GRID: tuple[int, ...] = (2, 3, 4, 5, 6, 7)
# Grid of the tap spacing s (steps).
S_GRID: tuple[int, ...] = (1, 2, 3, 4, 5, 6, 8, 10)
# Grid of the maximum total degree m.
M_GRID: tuple[int, ...] = (2, 3, 4, 5, 6, 7, 9, 11, 14, 17, 21)
# Grid of the ridge penalty alpha, 1e-12 to 1 (dimensionless).
ALPHA_GRID: tuple[float, ...] = tuple(10.0**-e for e in range(12, -1, -1))
# Polynomial bases of the search.
BASES: tuple[str, ...] = ("monomial", "chebyshev")
# Largest feature count C(k + m, m) of a structure.
MAX_FEATURES = 3000
# Clip of the error and divergence bound, in multiples of sigma_x
# (dimensionless).
CLIP = 10.0
# Horizon of the loss (steps, 30 steps = 1 Lyapunov time).
H_LOSS = 30
# Length of a full rollout (steps).
H_ROLL = 120
# Largest fraction of divergent rollouts of an admissible configuration
# (dimensionless).
EXCLUDE_FRACTION = 0.01
# Memory requirement of a fit with GUARD_ROWS rows (GB).
GUARD_GB = 12.0
# Row count of the reference fit of GUARD_GB.
GUARD_ROWS = 100_000
# Systems with an odd-symmetric observable, which can use odd_only.
ODD_SYSTEMS = ("lorenz63", "chua")


@dataclass(frozen=True)
class TuneData:
    """Hold the training series and the origins of one cell.

    A *cell* is one (system, noise, library size) setting. In the shapes,
    ``n`` is the number of states, ``E`` the number of noise draws and
    ``W`` the window length (steps).

    Attributes
    ----------
    system, seed_id : str
        System name and development seed ID.
    embed_dim, history : int
        Embedding dimension ``D``, and ``(D - 1) tau`` (steps) for the
        delay ``tau``.
    noise : float
        Noise level ``rho``, as a fraction of sigma_x.
    size : int
        Library size (points).
    series : np.ndarray
        Noisy training series, in units of sigma_x.
    windows : np.ndarray
        Noisy windows ``(n, E, W)``, construction then calibration.
    future : np.ndarray
        Clean futures ``(n, H_ROLL)``, in units of sigma_x.
    n_construction : int
        Number of rows of ``windows`` from the construction split.
    center : float
        Symmetry center ``-obs_mean / obs_scale`` of ``odd_only``.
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
        """Write the data to a ``.npz`` file at ``path``."""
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
        """Return the data that ``save`` wrote to ``path``."""
        with np.load(path) as archive:
            meta = json.loads(str(archive["meta"]))
            return cls(
                series=archive["series"], windows=archive["windows"],
                future=archive["future"], **meta,
            )


def build_data(
    study: Study, system: str, embed_dim: int, noise: float, size: int, seed_id: str
) -> TuneData:
    """Return the data of one cell from a study context.

    Parameters
    ----------
    study : lpcstudy.cells.study.Study
        Study on the configuration of a development seed.
    system : str
        System name.
    embed_dim : int
        Embedding dimension ``D``.
    noise : float
        Noise level ``rho``, as a fraction of sigma_x.
    size : int
        Library size (points).
    seed_id : str
        Development seed ID, kept in the data.

    Returns
    -------
    TuneData
        The series, and the construction and calibration origins with all
        draws of the study configuration.
    """
    # Import here, at the first use. The module ngrc already imports
    # origins at load time, so this import does not delay a load.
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
    """Return the structures of a system, with a placeholder alpha.

    A structure is valid if the lookback ``(k - 1) s`` is at most
    ``history`` (steps) and ``C(k + m, m)`` is at most ``MAX_FEATURES``. The
    grid has ``odd_only`` only for Lorenz-63 and Chua, and only for odd
    ``m``, because an even ``m`` adds no feature to ``m - 1``. Each
    structure has ``alpha = 1e-6``, which the search replaces.

    Returns
    -------
    list of NgrcConfig
        The structures, sorted by ``(k, s, m, basis, odd_only)``.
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
    """Return the tuple ``(k, s, m, basis, odd_only)`` of a structure."""
    return (config.k, config.s, config.degree, config.basis, config.odd_only)


def memory_guard(rows: int, features: int, available_gb: float | None = None) -> float:
    """Make sure that the memory is sufficient for a fit, before it starts.

    At 1e5 rows the requirement is 12 GB: 2.4 GB of features at 3000
    columns, plus the SVD. It is linear in ``rows``, at least 1 GB.

    Parameters
    ----------
    rows, features : int
        Size of the feature matrix. The requirement does not use
        ``features``.
    available_gb : float, optional
        Free memory (GB). If None, the value comes from ``/proc/meminfo``.

    Returns
    -------
    float
        The requirement (GB).

    Raises
    ------
    MemoryError
        If the free memory is less than the requirement, or if
        ``/proc/meminfo`` has no ``MemAvailable`` line.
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
    """Return the peak resident set size of this process (GB)."""
    return resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024**2


def clipped_loss(pred: np.ndarray, truth: np.ndarray) -> tuple[float, int]:
    """Return the mean squared clipped error and the count of non-finite errors.

    Each absolute error is clipped at ``CLIP``. A non-finite error takes the
    clip value. It is counted, never dropped. The loss is in the units of
    the data squared.
    """
    err = np.abs(pred - truth)
    bad = ~np.isfinite(err)
    err = np.where(bad, CLIP, np.minimum(err, CLIP))
    return float(np.mean(err**2)), int(bad.sum())


def diverged(pred: np.ndarray) -> np.ndarray:
    """Return True for each rollout with a non-finite step or ``|y| > 10``."""
    with np.errstate(invalid="ignore"):
        return ~(np.abs(pred) <= CLIP).all(axis=-1)


def _subsample(data: TuneData, count: int) -> np.ndarray:
    """Return ``count`` evenly spaced row indices of the origins."""
    return np.linspace(0, len(data.windows) - 1, count).round().astype(int)


def _score(model: NgrcModel, data: TuneData, rows: np.ndarray, steps: int) -> dict:
    """Return the loss and the failure counts of a model on some origins.

    The keys are ``loss`` at step 30, ``nonfinite_h30``, the fraction
    ``diverged`` (NaN if ``steps`` is less than ``H_ROLL``), the
    ``excursions`` count and the predictions ``_pred``.
    """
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
    """Return one model for each penalty, after the memory check.

    Raises
    ------
    MemoryError
        If ``memory_guard`` refuses the fit.
    """
    memory_guard(len(data.series), feature_count(config, 1))
    center = data.center if config.odd_only else None
    return fit_ridge(config, data.series, alphas, center=center)


# State of the worker processes. run_search sets it before the fork, and
# _init sets it in each worker.
_DATA: TuneData | None = None
# Number of origins of the screen.
_SCREEN = 500
# Penalty grid of the screen (dimensionless).
_ALPHAS: tuple[float, ...] = ALPHA_GRID


def _init(data: TuneData, screen: int) -> None:
    """Set the data and the screen size of a worker process."""
    global _DATA, _SCREEN
    _DATA, _SCREEN = data, screen


def _screen_task(config: NgrcConfig) -> list[dict]:
    """Return one screen row for each penalty of one structure."""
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
    """Return one full-score row for each penalty of a structure.

    The job is the structure and its promoted penalties.
    """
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
    """Return the structure fields of a configuration as table columns."""
    return {"k": config.k, "s": config.s, "m": config.degree,
            "basis": config.basis, "odd_only": config.odd_only}


def config_of(row: dict) -> NgrcConfig:
    """Return the configuration that a table row names."""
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
        Number of pairs with a score on all origins to 120 steps.
    screen : int
        Number of origins of the screen, each with all draws.
    workers : int
        Number of worker processes, each with one BLAS thread.
    alphas : sequence of float
        Penalty grid of the screen (dimensionless).

    Returns
    -------
    list of dict
        One row for each pair. A promoted pair also has ``full_loss``,
        ``diverged`` and ``excluded``. Its ``promoted`` is True.
    """
    global _ALPHAS
    # The fork start method copies _ALPHAS into each worker.
    _ALPHAS = tuple(alphas)
    ctx = mp.get_context("fork")
    with ctx.Pool(workers, _init, (data, screen)) as pool:
        rows = [r for chunk in pool.imap_unordered(_screen_task, structures, 1) for r in chunk]
        order = sorted(
            range(len(rows)),
            key=lambda i: (rows[i]["screen_loss"] if np.isfinite(rows[i]["screen_loss"]) else 1e9,
                           rows[i]["features"]),
        )
        # A non-finite screen loss sorts last (as 1e9). Ties go to fewer
        # features.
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
    """Return the row with the lowest ``full_loss`` of the admissible pairs.

    A pair is admissible if it has a finite ``full_loss`` and is not
    excluded. Ties go to fewer features, then to the smaller ``(k, s, m,
    basis, odd_only, alpha)`` tuple.

    Raises
    ------
    ValueError
        If no pair is admissible.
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
    """Return the axes (alpha, k or m) on which a row is at a grid edge."""
    out = []
    if row["alpha"] in (min(alphas), max(alphas)):
        out.append("alpha")
    if row["k"] in (min(ks), max(ks)):
        out.append("k")
    if row["m"] in (min(ms), max(ms)):
        out.append("m")
    return out


def check_persistence(data: TuneData, rows: np.ndarray) -> dict:
    """Return the step-30 losses of two simple forecasts on some origins.

    *Persistence* repeats the last observed value. *Climatology* predicts
    0, the mean of the standardized observable. The losses are those of
    ``clipped_loss``.
    """
    truth = data.future[rows, H_LOSS - 1][:, None]
    last = data.windows[rows][..., -1]
    persistence, _ = clipped_loss(last, truth)
    climatology, _ = clipped_loss(np.zeros_like(truth), truth)
    return {"persistence": persistence, "climatology": climatology}


def check_b1_b3(row: dict, data: TuneData) -> dict:
    """Return the NGRC credibility checks B1 and B3 of the selected row.

    The checks use the calibration origins. The normalized mean squared
    error (NMSE) is the loss in units of sigma_x squared.

    * B1 (key ``b1``): NMSE at step 30 is below half of the persistence
      loss, and below 0.5, half of the climatology NMSE of 1.
    * B3 (key ``b3``): at most 1 % of the rollouts diverge in 120 steps.

    Check B2 (a selection at a grid edge) uses ``edge_axes``. The caller
    sets it after the grid extension.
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
    """Run the NGRC credibility check B4 on noise-free, full-state Lorenz-63.

    The NGRC is in the reference mode of Gauthier et al. (2021): time step
    0.025, k 2, s 1, degree 2 with a constant (28 features), alpha 2.5e-6
    on the summed loss, and 400 training points. The check passes if the
    error stays below 0.2 sigma_x for 88 steps. This is 2 Lyapunov times
    of 1.1 time units. The error is the Euclidean norm of the state error
    over the standard deviation of x on the whole path. The written rule
    is ``unit_scale = 1``. The other scales are a reported deviation.

    Returns
    -------
    list of dict
        One row for each (transient, unit scale) pair.
    """
    # Import here: only this check uses scipy.
    from scipy.integrate import solve_ivp

    def field(_: float, state: np.ndarray) -> list[float]:
        """Return the Lorenz-63 vector field (sigma 10, rho 28, beta 8/3)."""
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
    """Append rows to a search log in JSON Lines format."""
    with path.open("a") as handle:
        for row in rows:
            handle.write(json.dumps(row) + "\n")

