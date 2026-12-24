"""Compare the LPC-guided hybrid with a partially observed NGRC forecaster.

The study design is docs/study/proposal_and_methods_v3.md (v3). *Method A*
is the deployable hybrid of CP and PLP. It takes its weights from the
regimes of the profile of the four local predictability conditions (LPC).
The next-generation reservoir computer (NGRC) is a regularized linear
regression on polynomial features of delayed values of the observable
``x``. It sees no other state component.

The *normalized mean squared error* (NMSE) is the mean squared error in
``sigma_x`` units. The primary outcome is ``Q = NMSE(A) / NMSE(NGRC)`` at
30 steps (1 Lyapunov time), pooled over the seeds. Hypothesis H5a says
that the NMSE of the hybrid is at most 20 % above that of the NGRC. It
needs the upper one-sided bootstrap bound of ``Q`` below 1.20. The
*intersection-union* p-value is the maximum over the systems. The *Holm
step* adjusts the p-values of H5a and H5b together. With two hypotheses,
it reads the smaller p-value at the one-sided level 0.975 and the larger
at 0.95. See test T5a in docs/agent/notes/rq5/plan-t5a.md, section 2.4.

Supporting outcomes are the NMSE against the horizon, the realized valid
prediction time, the noise and library sweeps, and the cost. Losses are
squared errors against the noise-free truth, after the error clip of v3,
which a caller applies and counts. A non-finite loss raises an error. Each
record has the label ``analysis.LABEL`` plus "provisional thresholds".
"""

from __future__ import annotations

import json
import time
from collections.abc import Callable, Mapping, Sequence
from dataclasses import asdict, dataclass, field
from pathlib import Path

import numpy as np
from scipy import stats as scipy_stats

from lpc.horizon.crossing import realized_horizon
from lpc.horizon.survival import SurvivalCurve, kaplan_meier
from lpc.randomness import make_rng
from lpcstudy.phase_j.analysis import LABEL
from lpcstudy.rq5 import store
from lpcstudy.rq5.guard import resolve_seed
from lpcstudy.rq5.spec import CellSpec, RQ5Spec
from lpcstudy.rq5.sweep import HYPER_SYSTEM
from lpcstudy.statistics.bootstrap import block_resample_indices
from lpcstudy.statistics.intervals import endpoint_mc_error

SPEC = RQ5Spec("t5a", ("analyze",), ("lorenz63", "rossler", "chua"))
"""Name, stages and core systems of this test."""
HELD_OUT_SEEDS: tuple[str, ...] = tuple(f"DEV-{n}" for n in range(10, 15))
"""Held-out development seeds DEV-10 to DEV-14, pooled in the analysis."""
MARGIN = 1.20
"""Provisional margin on ``Q``. H5a needs a bound below it (dimensionless)."""
HOLM_LEVEL = 0.95
"""Default one-sided level of the reading (dimensionless)."""
H_REF = 30
"""Horizon of the primary outcome, in steps (30 steps = 1 Lyapunov time)."""
CURVE_HORIZONS: tuple[int, ...] = (30, 60, 90, 120)
"""Horizons of the sweep NMSE rows, 1 to 4 Lyapunov times (steps)."""
PRIMARY_ORIGINS = 1000
"""Number of first test states in the analysis. They equal the ``full`` split.
"""
BLOCK_SENSITIVITY: tuple[int, ...] = (20, 40)
"""Block lengths of the fixed sensitivity rows, in consecutive origins.

The rows are reported beside the primary. A difference is reported, not
resolved.
"""
THETA_SENSITIVITY: tuple[float, ...] = (0.1, 0.3, 0.5)
"""Other tolerances of the valid prediction time (fraction of ``sigma_x``)."""
ERRORS_A_KEY = "errors_a5"
"""Store key of the errors of Method A. See the key table of ``rq5.driver``."""
ERRORS_B_KEY = "errors_ngrc"
"""Store key of the errors of the NGRC. See the key table of ``rq5.driver``."""
SEED_LABELS = ("rq5", "t5a")
"""First labels of each random stream of this module."""


def label_text(seed_id: str | Sequence[str]) -> str:
    """Return the development label of each record of this test.

    A pooled record gives the sequence of its seeds. Then the label names
    all of them, joined by "/".
    """
    seeds = seed_id if isinstance(seed_id, str) else "/".join(seed_id)
    return f"{LABEL.format(seed_id=seeds)}; provisional thresholds"


def theta_primary(noise: float) -> float:
    """Return the tolerance of the valid prediction time for a noise level.

    The tolerance is 0.3 at a noise of 5 % of ``sigma_x`` and above, and 0.2
    below. Both are fractions of ``sigma_x``.
    """
    return 0.3 if noise >= 0.05 - 1e-12 else 0.2


def origin_losses(errors: np.ndarray) -> np.ndarray:
    """Return the loss of each origin: the mean squared error over the draws.

    An *origin* is a test state, the start point of a forecast.

    Parameters
    ----------
    errors : np.ndarray
        Errors against the noise-free truth (``sigma_x`` units), shape
        ``(n, E, ...)`` for ``n`` origins and ``E`` noise draws.

    Returns
    -------
    np.ndarray
        Losses of shape ``(n, ...)`` (``sigma_x^2`` units).

    Raises
    ------
    ValueError
        If ``errors`` has fewer than two axes or holds a non-finite value.
    """
    array = np.asarray(errors, dtype=np.float64)
    if array.ndim < 2:
        raise ValueError("errors need an origin axis and a draw axis")
    if not np.all(np.isfinite(array)):
        raise ValueError("non-finite error; count it upstream, never drop it")
    return np.mean(array**2, axis=1)


def ratio_q(
    loss_a: Sequence[np.ndarray], loss_b: Sequence[np.ndarray]
) -> float:
    """Return ``Q = sum(a) / sum(b)``, pooled over all seeds and origins.

    Parameters
    ----------
    loss_a, loss_b : sequence of np.ndarray
        Losses of Method A and of the NGRC, one array for each seed.

    Returns
    -------
    float
        The ratio ``Q`` (dimensionless).

    Raises
    ------
    ValueError
        If the seeds differ in count or origins, or the denominator is not
        positive.
    """
    _check_pairs(loss_a, loss_b)
    numerator = sum(float(np.sum(a)) for a in loss_a)
    denominator = sum(float(np.sum(b)) for b in loss_b)
    if not denominator > 0.0:
        raise ValueError("denominator of Q is not positive")
    return numerator / denominator


def _check_pairs(
    loss_a: Sequence[np.ndarray], loss_b: Sequence[np.ndarray]
) -> None:
    """Make sure that the losses of the two methods have matching seeds.

    Raises
    ------
    ValueError
        If the seed counts differ or are zero, or if the arrays of one seed
        differ in shape or are empty.
    """
    if len(loss_a) != len(loss_b) or not len(loss_a):
        raise ValueError("need the same non-zero number of seeds for A and B")
    for a, b in zip(loss_a, loss_b):
        if np.shape(a) != np.shape(b) or np.ndim(a) < 1 or not len(a):
            raise ValueError("per-seed losses must share a non-empty shape")


def stratified_sums(
    values: Sequence[np.ndarray],
    n_resamples: int,
    block: int,
    rng: np.random.Generator,
) -> np.ndarray:
    """Return the sum over each seed of each moving-block resample.

    A *moving-block bootstrap* resamples blocks of consecutive states with
    replacement, so their serial dependence stays. The resample of an origin
    stays inside its seed. All columns of one origin move together, so the
    two methods stay paired.

    Parameters
    ----------
    values : sequence of np.ndarray
        One array of shape ``(n_s, K)`` for each seed ``s``: ``n_s``
        origins and ``K`` columns.
    n_resamples : int
        Number of resamples ``B``.
    block : int
        Block length, in consecutive origins.
    rng : np.random.Generator
        Random stream. The function uses it for the seeds in order.

    Returns
    -------
    np.ndarray
        Sums of shape ``(B, S, K)`` for ``S`` seeds.
    """
    sums = np.empty((n_resamples, len(values), values[0].shape[1]))
    for s, seed_values in enumerate(values):
        indices = block_resample_indices(len(seed_values), n_resamples, block, rng)
        for b, index in enumerate(indices):
            sums[b, s] = seed_values[index].sum(axis=0)
    return sums


def _stream(seed: int, system: str, *extra: object) -> np.random.Generator:
    """Return the bootstrap stream of one system, with extra labels."""
    return make_rng(seed, *SEED_LABELS, "q-boot", system, *extra)


@dataclass(frozen=True)
class QBootstrap:
    """Hold the primary outcome of one system.

    ``Q*`` is the value of ``Q`` on one resample. All ratios are
    dimensionless.

    Attributes
    ----------
    q_hat : float
        Pooled ratio of the summed losses.
    q_seed : tuple[float, ...]
        ``Q`` of each seed.
    n_resamples, block : int
        Number of resamples ``B``, and the block length in origins.
    u95, u975 : float
        95th and 97.5th percentiles of ``Q*``.
    p_value : float
        ``(1 + #{Q* >= margin}) / (B + 1)``.
    level : float
        One-sided level of the reading, the level that the Holm step used.
    upper_bound : float
        Quantile of ``Q*`` at ``level``.
    mc_error : float or None
        Monte Carlo error of that bound, or None if it is not defined.
    at_margin : bool
        True if ``|upper_bound - margin| < 2 * mc_error``. It is a label and
        does not change the reading.
    bound_p_disagree : bool
        True if the bound and the p-value disagree about the margin.
    seed_bound : float
        Upper t bound on ``log Q`` over the seeds (``n_seeds - 1`` degrees
        of freedom), as a ratio.
    not_replicated : bool
        True if the seed bound is at or above the margin and the pooled
        bound is below it.
    reading : str
        The development reading with its qualifiers. It has no verdict word.
    label : str
        The development label.
    """

    q_hat: float
    q_seed: tuple[float, ...]
    n_resamples: int
    block: int
    u95: float
    u975: float
    p_value: float
    level: float
    upper_bound: float
    mc_error: float | None
    at_margin: bool
    bound_p_disagree: bool
    seed_bound: float
    not_replicated: bool
    reading: str
    label: str
    by_level: dict[str, dict[str, object]] = field(default_factory=dict)
    """Fields that depend on the level, at each level of ``HOLM_LEVELS``.

    The Holm step sets the level only after both p-values exist. Thus the
    bound, its Monte Carlo error, ``at_margin``, ``seed_bound``,
    ``not_replicated`` and ``reading`` are kept at both levels."""


HOLM_LEVELS: tuple[float, ...] = (0.95, 0.975)
"""One-sided levels of a Holm step with two hypotheses (dimensionless).

With ``alpha = 0.05``, the levels are ``1 - alpha`` and ``1 - alpha/2``.
"""


def level_reading(
    q_star: np.ndarray, q_seed: Sequence[float], level: float, margin: float
) -> dict[str, object]:
    """Return the fields of a ``QBootstrap`` that depend on the level.

    Parameters
    ----------
    q_star : np.ndarray
        Values of ``Q*``, shape ``(B,)``.
    q_seed : sequence of float
        ``Q`` of each seed.
    level : float
        One-sided level (dimensionless).
    margin : float
        Margin on ``Q`` (dimensionless).

    Returns
    -------
    dict[str, object]
        ``level``, ``upper_bound``, ``mc_error``, ``at_margin``,
        ``seed_bound``, ``not_replicated`` and ``reading``.
    """
    upper = float(np.quantile(q_star, level))
    mc_error = endpoint_mc_error(q_star, 2.0 * level - 1.0)[1]
    at_margin = bool(mc_error is not None and abs(upper - margin) < 2.0 * mc_error)
    seed_bound = _seed_bound(q_seed, level)
    not_replicated = bool(seed_bound >= margin and upper < margin)
    below = upper < margin
    pct = f"{100.0 * level:g}"
    reading = (
        f"U{pct} < {margin:.2f} (provisional margin)"
        if below
        else f"U{pct} not below {margin:.2f} (provisional margin)"
    )
    if at_margin:
        reading += "; at the margin"
    if not_replicated:
        reading += "; not replicated across seeds"
    return {
        "level": level, "upper_bound": upper, "mc_error": mc_error,
        "at_margin": at_margin, "seed_bound": seed_bound,
        "not_replicated": not_replicated, "reading": reading,
    }


def q_bootstrap(
    loss_a: Sequence[np.ndarray],
    loss_b: Sequence[np.ndarray],
    seed: int,
    system: str,
    seed_id: str,
    n_resamples: int = 10_000,
    block: int = 5,
    level: float = HOLM_LEVEL,
    margin: float = MARGIN,
    stream_extra: Sequence[object] = (),
) -> tuple[QBootstrap, np.ndarray]:
    """Bootstrap ``Q`` with a moving-block resample inside each seed.

    The estimand is conditional on the trained instances in ``loss_a`` and
    ``loss_b``. Each resample draws blocks of ``block`` consecutive origins
    in each seed, with the same origins for both methods.

    Parameters
    ----------
    loss_a, loss_b : sequence of np.ndarray
        Losses of Method A and of the NGRC, one ``(n_s,)`` array per seed.
    seed : int
        Master seed of the stream.
    system : str
        System name, a stream label.
    seed_id : str
        Seed ID for the record label.
    n_resamples : int
        Number of resamples ``B``.
    block : int
        Block length in origins (5, ``cfg.bootstrap_block``).
    level : float
        One-sided level of the reading, the level that the Holm step used.
    margin : float
        Margin on ``Q`` (dimensionless).
    stream_extra : sequence
        Extra stream labels for the sensitivity rows.

    Returns
    -------
    tuple[QBootstrap, np.ndarray]
        The record and the ``B`` values of ``Q*``.

    Raises
    ------
    ValueError
        For a non-finite or non-positive loss total, or ``n_resamples < 20``.
    """
    _check_pairs(loss_a, loss_b)
    if n_resamples < 20:
        raise ValueError("need at least 20 resamples")
    for part in (*loss_a, *loss_b):
        if not np.all(np.isfinite(part)):
            raise ValueError("non-finite loss")
    pairs = [np.column_stack([a, b]) for a, b in zip(loss_a, loss_b)]
    rng = _stream(seed, system, *stream_extra)
    sums = stratified_sums(pairs, n_resamples, block, rng)
    totals = sums.sum(axis=1)
    if not np.all(totals[:, 1] > 0.0):
        raise ValueError("a resample has a non-positive denominator")
    q_star = totals[:, 0] / totals[:, 1]
    q_hat = ratio_q(loss_a, loss_b)
    q_seed = tuple(ratio_q([a], [b]) for a, b in zip(loss_a, loss_b))
    u95, u975 = (float(np.quantile(q_star, q)) for q in (0.95, 0.975))
    p_value = (1.0 + float(np.sum(q_star >= margin))) / (n_resamples + 1.0)
    fields = level_reading(q_star, q_seed, level, margin)
    record = QBootstrap(
        q_hat=q_hat,
        q_seed=q_seed,
        n_resamples=n_resamples,
        block=block,
        u95=u95,
        u975=u975,
        p_value=p_value,
        level=level,
        upper_bound=fields["upper_bound"],
        mc_error=fields["mc_error"],
        at_margin=fields["at_margin"],
        bound_p_disagree=bool((fields["upper_bound"] < margin) != (p_value < 1.0 - level)),
        seed_bound=fields["seed_bound"],
        not_replicated=fields["not_replicated"],
        reading=fields["reading"],
        label=label_text(seed_id),
        by_level={
            f"{lv:g}": level_reading(q_star, q_seed, lv, margin) for lv in HOLM_LEVELS
        },
    )
    return record, q_star


def _seed_bound(q_seed: Sequence[float], level: float) -> float:
    """Return the upper t bound at ``level`` on ``log Q`` over the seeds.

    The bound is returned as a ratio. It is NaN for fewer than two seeds.
    """
    logs = np.log(np.asarray(q_seed, dtype=np.float64))
    if len(logs) < 2:
        return float("nan")
    spread = float(logs.std(ddof=1)) / np.sqrt(len(logs))
    quantile = float(scipy_stats.t.ppf(level, len(logs) - 1))
    return float(np.exp(logs.mean() + quantile * spread))


def block_sensitivity(
    loss_a: Sequence[np.ndarray],
    loss_b: Sequence[np.ndarray],
    seed: int,
    system: str,
    seed_id: str,
    primary: QBootstrap,
    n_resamples: int = 2000,
    blocks: Sequence[int] = BLOCK_SENSITIVITY,
) -> dict[str, object]:
    """Return the rows for other block lengths beside the primary outcome.

    The default block lengths are 20 and 40 origins. A row whose reading
    differs from the primary is flagged, not resolved.

    Parameters
    ----------
    loss_a, loss_b : sequence of np.ndarray
        Losses of Method A and of the NGRC, one ``(n_s,)`` array per seed.
    seed, system, seed_id : int, str, str
        Master seed, system name and seed ID, as in ``q_bootstrap``.
    primary : QBootstrap
        The primary record. The rows use its level.
    n_resamples : int
        Number of resamples of each row.
    blocks : sequence of int
        Block lengths, in origins.

    Returns
    -------
    dict[str, object]
        ``blocks`` (one row for each length) and the ``label``.
    """
    rows = {}
    for block in blocks:
        record, _ = q_bootstrap(
            loss_a,
            loss_b,
            seed,
            system,
            seed_id,
            n_resamples=n_resamples,
            block=block,
            level=primary.level,
            stream_extra=("block", block),
        )
        rows[str(block)] = {
            "upper_bound": record.upper_bound,
            "u975": record.u975,
            "p_value": record.p_value,
            "disagrees": (record.upper_bound < MARGIN)
            != (primary.upper_bound < MARGIN),
        }
    return {"blocks": rows, "label": label_text(seed_id)}


def intersection_p(p_by_system: Mapping[str, float]) -> float:
    """Return the intersection-union p-value: the maximum over the systems.

    Raises
    ------
    ValueError
        If ``p_by_system`` is empty.
    """
    if not p_by_system:
        raise ValueError("no systems")
    return max(p_by_system.values())


def horizon_curves(
    errors: Mapping[str, Sequence[np.ndarray]],
    numerator: str,
    denominator: str,
    seed: int,
    system: str,
    n_resamples: int = 2000,
    block: int = 5,
    level: float = 0.95,
) -> dict[str, np.ndarray]:
    """Return the NMSE of each method and ``Q`` at each horizon, with bands.

    The bands are pointwise bootstrap percentile intervals.

    Parameters
    ----------
    errors : mapping
        Method name to one error array per seed, shape ``(n_s, E, H)`` for
        ``H`` horizons. The caller names an oracle method with the prefix
        ``oracle``.
    numerator, denominator : str
        The two methods of the ratio ``Q(h)``.
    seed, system : int, str
        Keys of the stream.
    n_resamples, block, level : int, int, float
        Number of resamples, block length in origins, and the two-sided
        level of the bands.

    Returns
    -------
    dict[str, np.ndarray]
        ``nmse_<m>``, ``nmse_<m>_lower`` and ``nmse_<m>_upper`` of shape
        ``(H,)`` for each method ``m``, and ``q``, ``q_lower``, ``q_upper``.
    """
    names = list(errors)
    losses = {name: [origin_losses(e) for e in errors[name]] for name in names}
    n_horizons = losses[names[0]][0].shape[1]
    stacked = [
        np.concatenate([losses[name][s] for name in names], axis=1)
        for s in range(len(losses[names[0]]))
    ]
    rng = _stream(seed, system, "curves")
    sums = stratified_sums(stacked, n_resamples, block, rng).sum(axis=1)
    counts = sum(len(part) for part in losses[names[0]])
    point = np.sum([part.sum(axis=0) for part in stacked], axis=0)
    out: dict[str, np.ndarray] = {}
    alpha = 100.0 * (1.0 - level) / 2.0
    for m, name in enumerate(names):
        columns = slice(m * n_horizons, (m + 1) * n_horizons)
        out[f"nmse_{name}"] = point[columns] / counts
        low, high = np.percentile(sums[:, columns] / counts, [alpha, 100.0 - alpha], axis=0)
        out[f"nmse_{name}_lower"], out[f"nmse_{name}_upper"] = low, high
    top = names.index(numerator) * n_horizons
    bottom = names.index(denominator) * n_horizons
    q_star = sums[:, top : top + n_horizons] / sums[:, bottom : bottom + n_horizons]
    out["q"] = point[top : top + n_horizons] / point[bottom : bottom + n_horizons]
    out["q_lower"], out["q_upper"] = np.percentile(q_star, [alpha, 100.0 - alpha], axis=0)
    return out


def vpt_summary(
    errors_a: Sequence[np.ndarray],
    errors_b: Sequence[np.ndarray],
    verify_noise: Sequence[np.ndarray],
    theta: float,
    seed: int,
    system: str,
    n_resamples: int = 2000,
    block: int = 5,
    level: float = 0.95,
) -> dict[str, object]:
    """Return the realized valid prediction time of both methods.

    The *valid prediction time* is the horizon at tolerance ``theta``. The
    ``realized`` row gives ``error - verify_noise`` to ``realized_horizon``:
    the forecast against the noisy truth. The ``clean`` row uses the error
    against the noise-free truth. Each row gives the Kaplan-Meier median,
    the restricted mean survival time (RMST) to ``H``, and the paired RMST
    difference A minus NGRC with a block-bootstrap percentile interval.

    Parameters
    ----------
    errors_a, errors_b, verify_noise : sequence of np.ndarray
        One array of shape ``(n_s, E, H)`` per seed (``sigma_x`` units).
    theta : float
        Tolerance (fraction of ``sigma_x``).
    seed, system : int, str
        Keys of the stream.
    n_resamples, block, level : int, int, float
        Number of resamples, block length in origins, and two-sided level.

    Returns
    -------
    dict[str, object]
        ``theta``, and the ``realized`` and ``clean`` rows (steps).
    """
    n_horizons = errors_a[0].shape[-1]
    horizons = np.arange(1, n_horizons + 1)
    rows = {}
    for kind in ("realized", "clean"):
        passes = []
        for method in (errors_a, errors_b):
            per_seed = []
            for err, noise in zip(method, verify_noise):
                used = err - noise if kind == "realized" else err
                per_seed.append(realized_horizon(used, horizons, theta))
            passes.append(per_seed)
        rng = _stream(seed, system, "vpt", kind)
        rows[kind] = _vpt_row(passes, n_horizons, n_resamples, block, level, rng)
    return {"theta": theta, **rows}


def _vpt_row(
    passes: list[list[tuple[np.ndarray, np.ndarray]]],
    h_max: int,
    n_resamples: int,
    block: int,
    level: float,
    rng: np.random.Generator,
) -> dict[str, float]:
    """Return the medians, the RMST values and the RMST difference interval.

    Parameters
    ----------
    passes : list
        For each method, one pair (first-passage horizon, event flag) per
        seed, from ``realized_horizon``.
    h_max : int
        Cutoff of the survival curves (steps).
    n_resamples, block, level : int, int, float
        Number of resamples, block length in origins, and two-sided level.
    rng : np.random.Generator
        Random stream of the resamples.

    Returns
    -------
    dict[str, float]
        Medians and RMST values in steps, keys ``*_a`` and ``*_b``.
    """

    def curves(index: Sequence[np.ndarray] | None) -> list[SurvivalCurve]:
        """Return one survival curve per method, on all or chosen origins."""
        out = []
        for method in passes:
            first = np.concatenate(
                [
                    (d if index is None else d[index[s]]).ravel()
                    for s, (d, _) in enumerate(method)
                ]
            )
            event = np.concatenate(
                [
                    (e if index is None else e[index[s]]).ravel()
                    for s, (_, e) in enumerate(method)
                ]
            )
            out.append(kaplan_meier(first, event, h_max))
        return out

    base_a, base_b = curves(None)
    sizes = [len(d) for d, _ in passes[0]]
    draws = [
        block_resample_indices(n, n_resamples, block, rng) for n in sizes
    ]
    diffs = np.empty(n_resamples)
    for b, chosen in enumerate(zip(*draws)):
        resampled_a, resampled_b = curves(chosen)
        diffs[b] = resampled_a.restricted_mean() - resampled_b.restricted_mean()
    alpha = (1.0 - level) / 2.0
    return {
        "median_a": base_a.median(),
        "median_b": base_b.median(),
        "rmst_a": base_a.restricted_mean(),
        "rmst_b": base_b.restricted_mean(),
        "rmst_diff": base_a.restricted_mean() - base_b.restricted_mean(),
        "rmst_diff_lower": float(np.quantile(diffs, alpha)),
        "rmst_diff_upper": float(np.quantile(diffs, 1.0 - alpha)),
    }


def sweep_row(
    errors_a: Sequence[np.ndarray],
    errors_b: Sequence[np.ndarray],
    seed: int,
    seed_id: str,
    system: str,
    cell: str,
    n_resamples: int = 2000,
    block: int = 5,
    horizons: Sequence[int] = CURVE_HORIZONS,
) -> dict[str, object]:
    """Return one cell of the noise or library sweep.

    The row gives ``Q`` with its bounds, and the NMSE at 1 to 4 Lyapunov
    times.

    Parameters
    ----------
    errors_a, errors_b : sequence of np.ndarray
        One array of shape ``(n_s, E, H)`` per seed, with
        ``H >= max(horizons)``.
    seed, seed_id, system, cell : int, str, str, str
        Keys of the stream and labels. ``cell`` is also a stream label.
    n_resamples, block : int, int
        Number of resamples, and block length in origins.
    horizons : sequence of int
        Horizons in steps, counted from 1.

    Returns
    -------
    dict[str, object]
        ``q`` (a ``QBootstrap`` as a dict) at ``H_REF``, and ``nmse_a`` and
        ``nmse_b`` with the horizon as key.
    """
    loss_a = [origin_losses(e) for e in errors_a]
    loss_b = [origin_losses(e) for e in errors_b]
    record, _ = q_bootstrap(
        [part[:, H_REF - 1] for part in loss_a],
        [part[:, H_REF - 1] for part in loss_b],
        seed,
        system,
        seed_id,
        n_resamples=n_resamples,
        block=block,
        stream_extra=("sweep", cell),
    )

    def pooled(parts: Sequence[np.ndarray], h: int) -> float:
        """Return the mean loss at horizon ``h`` over all seeds."""
        return float(np.concatenate([p[:, h - 1] for p in parts]).mean())

    return {
        "q": asdict(record),
        "nmse_a": {str(h): pooled(loss_a, h) for h in horizons},
        "nmse_b": {str(h): pooled(loss_b, h) for h in horizons},
    }


def smallest_within(
    sizes: Sequence[int], nmse: Sequence[float], tolerance: float = 0.2
) -> int | None:
    """Return the smallest size with an NMSE within ``tolerance`` of the last.

    The last size is the largest library (10^5 points). A size qualifies if
    its NMSE is at most ``(1 + tolerance)`` times the NMSE of the last size.
    The result is None if the last NMSE is not finite. For a finite last
    NMSE, the last size always qualifies.
    """
    order = np.argsort(sizes)
    sorted_sizes = np.asarray(sizes)[order]
    values = np.asarray(nmse, dtype=np.float64)[order]
    best = values[-1]
    if not np.isfinite(best):
        return None
    hit = np.nonzero(values <= (1.0 + tolerance) * best)[0]
    return int(sorted_sizes[hit[0]]) if hit.size else None


def median_seconds(
    work: Callable[[], object], repeats: int = 3
) -> tuple[float, tuple[float, ...]]:
    """Return the median wall time of ``work`` and each timing (s)."""
    timings = []
    for _ in range(repeats):
        start = time.perf_counter()
        work()
        timings.append(time.perf_counter() - start)
    return float(np.median(timings)), tuple(timings)


def cost_harness(
    training: Mapping[str, Callable[[], object]],
    prediction: Mapping[str, Callable[[], object]],
    n_origins: int,
    data_needs: Mapping[str, Mapping[str, int]],
    repeats: int = 3,
) -> dict[str, object]:
    """Measure the training and prediction time of both methods.

    Parameters
    ----------
    training, prediction : mapping
        Method name to a callable with no arguments. A ``prediction``
        callable runs all ``n_origins`` origins one time.
    n_origins : int
        Number of origins of the prediction callables.
    data_needs : mapping
        Method name to counts: noisy samples, clean pairs, oracle draws and
        calibration origins.
    repeats : int
        Number of timings of each callable. The result is the median. The
        caller sets the thread count (4) and the device (CPU).

    Returns
    -------
    dict[str, object]
        Training time (s), prediction time per origin (s), each timing, and
        the data needs.
    """
    train = {name: median_seconds(fn, repeats) for name, fn in training.items()}
    predict = {name: median_seconds(fn, repeats) for name, fn in prediction.items()}
    return {
        "train_seconds": {k: v[0] for k, v in train.items()},
        "train_timings": {k: list(v[1]) for k, v in train.items()},
        "seconds_per_origin": {k: v[0] / n_origins for k, v in predict.items()},
        "predict_timings": {k: list(v[1]) for k, v in predict.items()},
        "n_origins": n_origins,
        "data_needs": {k: dict(v) for k, v in data_needs.items()},
    }


def analyze_cells(
    root: Path,
    seed_ids: Sequence[str],
    systems: Sequence[str],
    rng_seed: int,
    rng_seed_id: str,
    cell: CellSpec | None = None,
    n_resamples: int = 10_000,
) -> dict[str, object]:
    """Read the stored cells and return the primary outcome of each system.

    The function reads only ``deployable.npz`` and ``ngrc_errors.npz`` of
    each seed. It never opens the oracle file. It uses the first
    ``PRIMARY_ORIGINS`` test states.

    Parameters
    ----------
    root : Path
        Root directory of the store.
    seed_ids, systems : sequence of str
        Seeds to pool, and systems to analyze.
    rng_seed, rng_seed_id : int, str
        Master seed of the bootstrap stream, and its seed ID for the label.
    cell : CellSpec, optional
        The core cell. The default is noise 1 % of ``sigma_x`` and a
        library of 10^4 points, for each system.
    n_resamples : int
        Number of resamples ``B``.

    Returns
    -------
    dict[str, object]
        For each system the ``QBootstrap`` record and the block sensitivity
        rows. Also the intersection-union p-value and the label.
    """
    out: dict[str, object] = {}
    p_values = {}
    for system in systems:
        spec = cell or CellSpec(system, 0.01, 10_000)
        loss_a, loss_b = [], []
        for seed_id in seed_ids:
            directory = store.cell_directory(root, seed_id, system, spec.label)
            data = store.read_deployable(directory)
            ngrc = store.read_ngrc(directory)
            first = slice(0, PRIMARY_ORIGINS)
            loss_a.append(origin_losses(data[ERRORS_A_KEY][first, :, H_REF - 1 : H_REF])[:, 0])
            loss_b.append(origin_losses(ngrc[ERRORS_B_KEY][first, :, H_REF - 1 : H_REF])[:, 0])
        record, _ = q_bootstrap(
            loss_a, loss_b, rng_seed, system, rng_seed_id, n_resamples=n_resamples
        )
        out[system] = {
            "q": asdict(record),
            "sensitivity": block_sensitivity(
                loss_a, loss_b, rng_seed, system, rng_seed_id, record
            ),
        }
        p_values[system] = record.p_value
    out["p_intersection_union"] = intersection_p(p_values)
    out["label"] = label_text(seed_ids)
    return out


def hyper_row(
    root: Path, rng_seed: int, seed_id: str, variant: str = ""
) -> dict[str, object]:
    """Return ``Q`` of rossler_hyper on the held-out seeds, or what is missing.

    The function reads the core cell of each held-out seed: delay dimension
    D = 7, or the ``D10`` variant cell (the sensitivity row with D = 10). If
    a seed has no NGRC errors, the result lists it and has no estimate. No
    seed is dropped silently.
    """
    cell = CellSpec(HYPER_SYSTEM, 0.01, 10_000, variant)
    missing = [
        seed
        for seed in HELD_OUT_SEEDS
        if not (store.cell_directory(root, seed, HYPER_SYSTEM, cell.label) / store.NGRC_FILE).exists()
    ]
    if missing:
        return {"available": False, "missing_seeds": missing}
    record = analyze_cells(
        root, HELD_OUT_SEEDS, (HYPER_SYSTEM,), rng_seed, seed_id, cell
    )
    return {"available": True, **record[HYPER_SYSTEM]}  # type: ignore[dict-item]


def run(
    spec: RQ5Spec, seed_id: str, stage: str, out_dir: Path
) -> Mapping[str, object]:
    """Run the analysis over the held-out seeds (the ``RQ5Run`` protocol).

    ``seed_id`` is the key of the bootstrap stream (the plan names DEV-10).
    Each pooled seed goes through ``guard.resolve_seed``. The summary goes
    to ``out_dir/t5a_analysis.json``. The ``rossler_hyper`` entry (D = 7)
    and the ``rossler_hyper_D10`` entry (D = 10) are separate rows. They
    are not in ``p_intersection_union``, the maximum over ``spec.systems``.
    If a held-out seed has no NGRC errors, the row has ``available: false``
    and the missing seeds. If ``out_dir/overrides.json`` exists, one
    held-out seed is read at its condition (``rq5.variation``).

    Raises
    ------
    ValueError
        For an unknown stage.
    FileExistsError
        If ``t5a_analysis.json`` already exists.
    lpcstudy.rq5.guard.RQ5Refusal
        For a refused seed ID.
    """
    # Import here: variation imports this module (circular import).
    from lpcstudy.rq5 import variation

    rng_seed = spec.check(seed_id, stage)
    condition = variation.read_condition(out_dir)
    if condition is not None:
        return variation.t5a_variation(spec, seed_id, stage, out_dir, condition)
    for held_out in HELD_OUT_SEEDS:
        resolve_seed(held_out)
    target = out_dir / "t5a_analysis.json"
    if target.exists():
        raise FileExistsError(f"{target} already written")
    root = out_dir.parent if out_dir.name == "t5a" else out_dir
    summary = analyze_cells(root, HELD_OUT_SEEDS, spec.systems, rng_seed, seed_id)
    summary[HYPER_SYSTEM] = hyper_row(root, rng_seed, seed_id)
    summary[f"{HYPER_SYSTEM}_D10"] = hyper_row(root, rng_seed, seed_id, "D10")
    out_dir.mkdir(parents=True, exist_ok=True)
    target.write_text(json.dumps(summary, indent=2, sort_keys=True, default=float))
    return summary


__all__ = [
    "QBootstrap",
    "SPEC",
    "analyze_cells",
    "block_sensitivity",
    "cost_harness",
    "horizon_curves",
    "intersection_p",
    "origin_losses",
    "q_bootstrap",
    "ratio_q",
    "run",
    "smallest_within",
    "stratified_sums",
    "sweep_row",
    "theta_primary",
    "vpt_summary",
]
