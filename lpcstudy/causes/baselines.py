"""Run earlier published methods on the same noisy signal.

Every method gets the same readings, the same noise level and, if it needs
them, the same equations, which may be wrong. None gets the true state or the
error of the forecast. The methods answer one of two questions.

How large will the error be? (``size_<method>``)

* ``ours``: the noise part and the systematic miss of this method.
* ``noise``: the noise part alone. It is the noise amplification of Casdagli et
  al. 1991 (doi 10.1016/0167-2789(91)90222-U), from which our formula comes.
* ``growth``: the same without the direction of the error, after the
  expansion factor of Kennel et al. 1994 (arXiv:chao-dyn/9403001).
* ``ensemble``: the spread of forecasts after fits to the readings with fresh
  noise.
* ``neighbors``: the noise amplification from the record alone, by Uzal et al.
  (arXiv:1205.3196, equations 13 to 17). It uses no equations.

Are the equations to blame? (``blame_<method>``, larger is more suspect)

* ``ours``: the systematic miss, relative to the noise part.
* ``misfit``: the squared residual of the fit, relative to the noise.
* ``consistency``: the share of the nearest past forecasts that no error of
  three noise levels explains, after McSharry and Smith 2004
  (arXiv:nlin/0401024). Their bound is for a cube of rounding errors. Here a
  ball of the Gaussian noise replaces it.
"""

from __future__ import annotations

import numpy as np
from scipy.spatial import cKDTree
from scipy.stats import spearmanr

from lpc.causes.hindcast import (
    PastMisses,
    excess_spread,
    expected_square,
    mean_miss,
)
from lpc.causes.windows import physics_error
from lpc.signal.delay_vectors import delay_vectors
from lpc.threads import worker_count
from lpcstudy.causes.measure import Bench, fit_history, in_batches

ENSEMBLE: int = 20
"""Members of the ensemble."""

CLOSE_READINGS: int = 3
"""Neighbors for the noise amplification. The authors advise 2 or 3."""

BOUND: float = 3.0
"""Noise levels inside the bound of the consistency test."""

ALARM_SHARE: float = 0.05
"""Share of false alarms at which the methods are compared."""

SIZES: tuple[str, ...] = ("ours", "noise", "growth", "ensemble", "neighbors")
BLAMES: tuple[str, ...] = ("ours", "misfit", "consistency")


def predict_baselines(
    bench: Bench,
    readings: np.ndarray,
    record: PastMisses,
    count: int,
) -> dict[str, np.ndarray]:
    """Return the answer of each method for each moment, ``(n,)``.

    Parameters
    ----------
    bench : Bench
        The system and the equations in use.
    readings : np.ndarray
        Noisy delay vectors of the present, ``(n, D)``.
    record : PastMisses
        The past forecasts (``rehearse_forecasts``).
    count : int
        Number of nearest stored moments.
    """
    noise, kernels = bench.setup.noise, bench.window(1)
    start = fit_history(bench, readings, 1)
    now = in_batches(kernels.advance, start)
    gradient = in_batches(bench.lead[1], now)
    error = in_batches(kernels.error, start)
    part = noise * physics_error(gradient, error)
    mean, variance = mean_miss(record, now, count)
    square = expected_square(mean, variance, excess_spread(record), count)
    residual = in_batches(kernels.readings, start) - readings
    return {
        "size_ours": np.sqrt(square + part**2),
        "size_noise": part,
        "size_growth": noise * physics_error(gradient, error, directed=False),
        "size_ensemble": ensemble_spread(bench, readings),
        "size_neighbors": noise * neighbor_amplification(bench, readings),
        "blame_ours": np.sqrt(square) / part,
        "blame_misfit": np.sum(residual**2, axis=1) / noise**2,
        "blame_consistency": inconsistent_share(record, now, noise, count),
    }


def ensemble_spread(bench: Bench, readings: np.ndarray) -> np.ndarray:
    """Return the standard deviation of the forecasts of an ensemble."""
    count, size = readings.shape
    unit = bench.rng("ensemble").standard_normal((count, ENSEMBLE, size))
    members = readings[:, None] + bench.setup.noise * unit
    start = fit_history(bench, members.reshape(-1, size), 1)
    now = in_batches(bench.window(1).advance, start)
    ahead = in_batches(bench.lead[0], now).reshape(count, ENSEMBLE)
    return np.std(ahead, axis=1, ddof=1)


def neighbor_amplification(bench: Bench, readings: np.ndarray) -> np.ndarray:
    """Return the growth of the distance between neighbors in the record.

    The value is the spread of the futures of the present moment's nearest
    stored moments, divided by the root-mean-square distance between them. The
    authors also count the present moment itself. Its future is not known at
    forecast time, so it is left out here.
    """
    ctx = bench.ctx
    series = ctx.library_clean + bench.setup.noise * ctx.library_unit_noise
    indices = ctx.library_admissible(bench.sizes.library, bench.horizon)
    stored = delay_vectors(series, indices, ctx.delay, ctx.embed_dim)
    _, near = cKDTree(stored).query(
        readings, k=CLOSE_READINGS + 1, workers=worker_count()
    )
    ahead = series[indices + bench.horizon][near]
    points = stored[near]
    # The mean squared distance over all pairs is twice the total variance.
    # The factor n / (n - 1) corrects for the pairs of a point with itself.
    members = CLOSE_READINGS + 1
    scatter = np.sum(np.var(points, axis=1), axis=1) * members / (members - 1)
    return np.sqrt(np.var(ahead, axis=1) / (2.0 * scatter))


def inconsistent_share(
    record: PastMisses, present: np.ndarray, noise: float, count: int
) -> np.ndarray:
    """Return the share of the nearest past forecasts outside the bound.

    The forecast is one number, so the worst direction of the reading noise
    gives exactly the first-order spread, and the bounds of the start and of
    the later reading add.
    """
    spread = np.sqrt(np.maximum(record.variances - noise**2, 0.0))
    outside = np.abs(record.misses) > BOUND * (spread + noise)
    share = np.full(len(present), np.nan)
    if record.usable.sum() < count:
        return share
    known = np.isfinite(present).all(axis=1)
    share[known] = np.mean(outside[record.nearest(present[known], count)], 1)
    return share


def compare_baselines(
    arrays: dict[str, np.ndarray], limited: np.ndarray
) -> dict[str, dict[str, list[float | None]]]:
    """Score every method on its question, in each case. No verdict.

    An answer that is not finite counts as the largest one: the fit of the
    present state ran off to infinity, which is an alarm in itself.

    Parameters
    ----------
    arrays : dict[str, np.ndarray]
        The arrays of ``predict_baselines``, and ``error_base``, each
        ``(n, cases)``. The first case has the right equations.
    limited : np.ndarray
        True where the right equations are the best repair, ``(n, cases)``.

    Returns
    -------
    dict[str, dict[str, list[float | None]]]
        ``size``: the rank correlation of the predicted and the measured
        error in each case. ``blame``: in each case with wrong equations,
        the share of the limited moments that the method finds. Each method
        gets the threshold at which it blames the right equations at 5% of
        the moments or fewer, so that the comparison is fair.
    """
    answers = {
        name: np.where(np.isfinite(values), values, np.inf)
        for name, values in arrays.items()
        if name.startswith(("size_", "blame_"))
    }
    error = arrays["error_base"]
    levels = range(error.shape[1])
    size = {
        name: [
            float(spearmanr(answers[f"size_{name}"][:, k], error[:, k])[0])
            for k in levels
        ]
        for name in SIZES
    }
    blame = {}
    for name in BLAMES:
        score = answers[f"blame_{name}"]
        limit = np.quantile(score[:, 0], 1.0 - ALARM_SHARE, method="higher")
        blame[name] = [
            (
                float(np.mean(score[limited[:, k], k] > limit))
                if limited[:, k].any()
                else None
            )
            for k in levels
            if k > 0
        ]
    return {"size": size, "blame": blame}
