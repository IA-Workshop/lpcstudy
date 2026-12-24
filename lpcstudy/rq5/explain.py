"""Explain the weights of the regime allocator, and link the profile to gains.

The study design is docs/study/proposal_and_methods_v3.md (v3). The study
blends an analog forecaster (CP) and a physics-based forecaster (PLP). The
*allocator* is allocation rule A5 of ``lpc.blend``: a regression
tree sorts each deployable *LPC profile* into a regime, and each regime has
one CP weight for each horizon. The four profile features are, in order,
recurrence (R), observability (O), instability (I) and noise sensitivity
(N). An *origin* is a pair (test state, noise draw). See test T5d in
docs/agent/notes/rq5/plan-t5bde.md, section 2.4.

Part A asks if the explanations of the allocator are true to it:

* The *Shapley value* ``phi_j`` of feature ``j`` is interventional. It
  describes the behavior of the allocator only, not a physical cause.
* The *conditional response* of feature ``j`` replaces it with the value of
  a near neighbor in the other features. Thus a correlated feature never
  moves alone off the data manifold. Only this response is read as fidelity.
* *Fidelity* compares the ranks of ``|phi|`` with the ranks of the
  responses. *Stability* compares the explanations of allocators that were
  fitted on different training seeds.

Part B links the profile to the measured gains of the failed origins. A
*gain* is the relative reduction of the window loss when an intervention
improves CP or PLP (``lpcstudy.rq5.interventions``). The links have the
output keys "b1" to "b5".

Rank statistics use average ranks. An origin with a constant ``|phi|`` or a
constant response has no ranking. Such origins are left out and counted.
Every number is a development estimate with unadjusted intervals.
"""

from __future__ import annotations

import itertools
import json
from collections.abc import Callable, Iterator, Mapping, Sequence
from pathlib import Path

import joblib
import numpy as np
from scipy.spatial import cKDTree
from scipy.stats import rankdata

from lpc.blend.regimes import RegimeMap
from lpc.randomness import make_rng
from lpcstudy.phase_j.learner import Learner, Setting, make_estimator
from lpcstudy.phase_j.mechanisms.descriptions import spearman, terciles
from lpcstudy.rq5 import store
from lpcstudy.rq5.diagnosis import HELD_OUT_SEEDS, distinct_states, label_text
from lpcstudy.rq5.guard import resolve_seed
from lpcstudy.rq5.interventions import (
    CATEGORIES,
    GAIN_THRESHOLD,
    WINDOW,
    relative_gain,
    window_loss,
)
from lpcstudy.rq5.spec import CellSpec, RQ5Spec
from lpcstudy.rq5.sweep import PLP_INTERVENTION
from lpcstudy.rq5.t5b_train import NOISE, SIZE, THETA, TRAIN_SEEDS, VARIANT, build_table
from lpcstudy.sensitivity.ablation.conditions import SUBSETS, shapley_weight
from lpcstudy.statistics.bootstrap import block_resample_indices
from lpcstudy.statistics.intervals import percentile_interval
from lpcstudy.statistics.verdicts import MIN_STATES

SPEC = RQ5Spec("t5d", ("train", "heldout"), ("lorenz63", "rossler", "chua"))
"""Stages and systems of this test."""
SAMPLE = 2000
"""Number of origins of each system that get an explanation.

The value is from section 7A of the design document of the owner,
"Central Fair Experiments.pdf".
"""
DRAWS = 20
"""Number of conditional resamples for each feature and origin."""
NEIGHBORS = 20
"""Number of nearest profiles from which a conditional resample comes."""
BLOCK = 5
"""Length of a bootstrap block, in consecutive test states."""
MODELS_FILE = "t5d_models.joblib"
"""File name of the gain regressors that the training stage fits."""
SUPPORTING_THETA: dict[str, float] = {"rossler": 0.1}
"""Failure threshold of each supporting part B row (dimensionless).

A supporting row never enters an average. Rossler has too few failed
origins at the primary threshold.
"""
FAITHFUL_SPEARMAN = 0.5
"""Smallest mean Spearman correlation for the reading "faithful"."""
FAITHFUL_DELETION = 0.5
"""Lower bound of the deletion rate must exceed this for "faithful"."""
STABLE_SPEARMAN = 0.8
"""Smallest pairwise Spearman correlation for the reading "stable"."""
MEANINGFUL = 0.1
"""Smallest Spearman correlation of a link that counts as meaningful."""

HORIZON_REFERENCE = 30
"""Last horizon of the window over which the weight is averaged (steps)."""

Allocator = Callable[[np.ndarray], np.ndarray]


def allocator_function(
    regime_map: RegimeMap,
    columns: Sequence[int] | None = None,
    horizon: int = HORIZON_REFERENCE,
) -> Allocator:
    """Return the map from profiles to the mean allocator weight.

    The mean is over the horizons 1 to ``horizon``.

    Parameters
    ----------
    regime_map : RegimeMap
        Fitted regime map of the allocator.
    columns : sequence of int, optional
        Profile columns that the tree reads. If None, all columns.
    horizon : int
        Last horizon of the averaging window (steps).

    Returns
    -------
    Callable
        ``f(x)`` for ``x`` of shape ``(m, p)``, ``m`` profiles of ``p``
        features. It returns ``m`` weights (dimensionless).

    Raises
    ------
    ValueError
        If ``horizon`` is outside the weight grid of the map.
    """
    if horizon < 1 or horizon > regime_map.weights.shape[1]:
        raise ValueError("horizon outside the weight grid")
    used = None if columns is None else list(columns)

    def weight(profile: np.ndarray) -> np.ndarray:
        """Return the mean weight of the regime of each profile."""
        x = np.asarray(profile, dtype=np.float64)
        x = x if used is None else x[:, used]
        regime = regime_map.assign(x)
        return regime_map.weights[regime, :horizon].mean(axis=1)

    return weight


def exact_shapley(
    f: Allocator, x: np.ndarray, background: np.ndarray
) -> np.ndarray:
    """Return the interventional Shapley values of one profile.

    The value of a subset S of the 4 features is the mean of ``f`` over the
    background profiles, with the features in S set to those of ``x``. The
    sum uses all 16 subsets and the weights of ``conditions.shapley_weight``.

    Parameters
    ----------
    f : Callable
        Allocator, from shape ``(m, 4)`` to shape ``(m,)``.
    x : np.ndarray
        One profile, shape ``(4,)``.
    background : np.ndarray
        Background profiles, shape ``(B, 4)`` for ``B`` profiles.

    Returns
    -------
    np.ndarray
        ``phi``, shape ``(4,)`` (weight units, dimensionless). Its sum is
        ``f(x)`` minus the background mean of ``f``.

    Raises
    ------
    ValueError
        If ``x`` is not ``(4,)`` or ``background`` is not ``(B, 4)``.
    """
    point = np.asarray(x, dtype=np.float64)
    base = np.asarray(background, dtype=np.float64)
    if point.shape != (4,) or base.ndim != 2 or base.shape[1] != 4:
        raise ValueError("x must be (4,) and background (B, 4)")
    value: dict[tuple[int, ...], float] = {}
    for subset in SUBSETS:
        mixed = base.copy()
        mixed[:, list(subset)] = point[list(subset)]
        value[subset] = float(np.mean(f(mixed)))
    phi = np.zeros(4)
    for j in range(4):
        for subset in SUBSETS:
            if j in subset:
                continue
            with_j = tuple(sorted((*subset, j)))
            phi[j] += shapley_weight(len(subset)) * (
                value[with_j] - value[subset]
            )
    return phi


def conditional_resample(
    profile: np.ndarray,
    feature: int,
    rng: np.random.Generator,
    neighbors: int = 20,
) -> tuple[np.ndarray, np.ndarray]:
    """Replace one feature with that of a near neighbor in the other features.

    The neighbor of each row is a uniform draw from its ``neighbors`` nearest
    rows, the row itself excluded. The distance is in the space of the other
    features, each divided by its standard deviation.

    Parameters
    ----------
    profile : np.ndarray
        Profiles, shape ``(n, p)``: ``n`` rows of ``p`` features.
    feature : int
        Column to replace.
    rng : np.random.Generator
        Source of the neighbor draw.
    neighbors : int
        Neighborhood size ``k``, from 1 to ``n - 1``.

    Returns
    -------
    tuple[np.ndarray, np.ndarray]
        The resampled profiles ``(n, p)`` and the neighbor row indices
        ``(n,)``.

    Raises
    ------
    ValueError
        If ``neighbors`` is outside [1, n - 1].
    """
    x = np.asarray(profile, dtype=np.float64)
    count = x.shape[0]
    if not 1 <= neighbors < count:
        raise ValueError("neighbors must lie in [1, n - 1]")
    others = np.delete(x, feature, axis=1)
    scale = others.std(axis=0)
    # A constant feature keeps its scale, so the division stays finite.
    scale[scale == 0.0] = 1.0
    scaled = others / scale
    _, found = cKDTree(scaled).query(scaled, k=neighbors + 1)
    own = found == np.arange(count)[:, None]
    # A row with exact duplicates can be absent from its own query result.
    # Then drop the farthest found row, so that each row keeps k neighbors.
    own[~own.any(axis=1), -1] = True
    near = found[~own].reshape(count, neighbors)
    pick = near[np.arange(count), rng.integers(0, neighbors, size=count)]
    out = x.copy()
    out[:, feature] = x[pick, feature]
    return out, pick


def _row_ranks(values: np.ndarray) -> np.ndarray:
    """Return the average ranks of the values in each row."""
    return rankdata(values, axis=1, method="average")


def rank_agreement(phi: np.ndarray, response: np.ndarray) -> dict:
    """Return the Spearman correlation of ``|phi|`` and the response.

    The correlation is over the features of each origin.

    Parameters
    ----------
    phi, response : np.ndarray
        Shapley values and conditional responses, both ``(n, p)`` for ``n``
        origins and ``p`` features.

    Returns
    -------
    dict
        ``values``, shape ``(n,)``, NaN where it is not defined. ``mean``
        over the origins where neither row is constant. ``n_used`` and
        ``n_excluded``.

    Raises
    ------
    ValueError
        If the two arrays differ in shape or are not 2-D.
    """
    magnitude = np.abs(np.asarray(phi, dtype=np.float64))
    change = np.asarray(response, dtype=np.float64)
    if magnitude.shape != change.shape or magnitude.ndim != 2:
        raise ValueError("phi and response must share a 2-D shape")
    ok = (np.ptp(magnitude, axis=1) > 0) & (np.ptp(change, axis=1) > 0)
    values = np.full(len(magnitude), np.nan)
    if ok.any():
        rx = _row_ranks(magnitude[ok])
        ry = _row_ranks(change[ok])
        rx -= rx.mean(axis=1, keepdims=True)
        ry -= ry.mean(axis=1, keepdims=True)
        values[ok] = (rx * ry).sum(axis=1) / np.sqrt(
            (rx**2).sum(axis=1) * (ry**2).sum(axis=1)
        )
    mean = float(values[ok].mean()) if ok.any() else float("nan")
    return {
        "values": values,
        "mean": mean,
        "n_used": int(ok.sum()),
        "n_excluded": int((~ok).sum()),
    }


def deletion_scores(phi: np.ndarray, response: np.ndarray) -> np.ndarray:
    """Return the deletion score of each origin: 1, 0.5 for a tie, or 0.

    The *top* feature has the largest ``|phi|`` and the *bottom* feature
    the smallest (the first argmax and argmin). The score is 1 if the
    response of the top feature is more than that of the bottom feature.
    It is NaN where ``|phi|`` is constant, because then neither exists.

    Raises
    ------
    ValueError
        If the two arrays differ in shape or are not 2-D.
    """
    magnitude = np.abs(np.asarray(phi, dtype=np.float64))
    change = np.asarray(response, dtype=np.float64)
    if magnitude.shape != change.shape or magnitude.ndim != 2:
        raise ValueError("phi and response must share a 2-D shape")
    ok = np.ptp(magnitude, axis=1) > 0
    rows = np.arange(len(magnitude))
    top = change[rows, magnitude.argmax(axis=1)]
    bottom = change[rows, magnitude.argmin(axis=1)]
    score = np.where(top > bottom, 1.0, np.where(top == bottom, 0.5, 0.0))
    return np.where(ok, score, np.nan)


def deletion_agreement(phi: np.ndarray, response: np.ndarray) -> dict:
    """Return the deletion rate: the mean deletion score of the origins.

    The rate is the fraction of origins where the top feature changes ``f``
    more than the bottom feature. The comparison is strict, and a tie
    scores 0.5. An origin with a constant ``|phi|`` has no top or bottom
    feature. It is left out and counted.

    Parameters
    ----------
    phi, response : np.ndarray
        Shapley values and conditional responses, both ``(n, p)``.

    Returns
    -------
    dict
        ``rate``, ``n_used``, ``n_excluded`` and ``n_ties``.
    """
    score = deletion_scores(phi, response)
    ok = ~np.isnan(score)
    return {
        "rate": float(score[ok].mean()) if ok.any() else float("nan"),
        "n_used": int(ok.sum()),
        "n_excluded": int((~ok).sum()),
        "n_ties": int((score[ok] == 0.5).sum()),
    }


def seed_stability(phi_by_seed: Sequence[np.ndarray]) -> dict:
    """Return the agreement of the explanations of allocators of each seed.

    Parameters
    ----------
    phi_by_seed : sequence of np.ndarray
        One ``(n, p)`` array for each training seed, on the same origins.

    Returns
    -------
    dict
        ``min_pairwise`` and ``mean_pairwise``: the Spearman correlation of
        the mean ``|phi|`` vectors of each pair of seeds. The reading uses
        the minimum. ``kendall_w``: Kendall's W (coefficient of concordance)
        of the feature ranks across seeds for each origin, with the tie
        correction, NaN where each seed gives all features one rank.

    Raises
    ------
    ValueError
        If there are fewer than two arrays, or the shapes differ.
    """
    arrays = [np.abs(np.asarray(a, dtype=np.float64)) for a in phi_by_seed]
    if len(arrays) < 2 or any(a.shape != arrays[0].shape for a in arrays):
        raise ValueError("need two or more arrays of one shape")
    means = [a.mean(axis=0) for a in arrays]
    pairs = [
        spearman(means[i], means[j])
        for i, j in itertools.combinations(range(len(arrays)), 2)
    ]
    raters = len(arrays)
    count, items = arrays[0].shape
    ranks = np.stack([_row_ranks(a) for a in arrays])
    total = ranks.sum(axis=0)
    spread = ((total - total.mean(axis=1, keepdims=True)) ** 2).sum(axis=1)
    ties = np.zeros(count)
    for array in arrays:
        for row in range(count):
            _, size = np.unique(array[row], return_counts=True)
            ties[row] += float((size**3 - size).sum())
    denominator = raters**2 * (items**3 - items) - raters * ties
    with np.errstate(divide="ignore", invalid="ignore"):
        kendall = np.where(
            denominator > 0, 12.0 * spread / denominator, np.nan
        )
    return {
        "min_pairwise": float(np.min(pairs)),
        "mean_pairwise": float(np.mean(pairs)),
        "kendall_w": kendall,
    }


def failure_links(
    profile: np.ndarray,
    gain_cp: np.ndarray,
    gain_plp: np.ndarray,
    category: np.ndarray,
) -> dict:
    """Return the point values of the links "b1" to "b4" of the profile.

    Parameters
    ----------
    profile : np.ndarray
        Profiles ``(n, 4)`` of stable failed origins, in the order R, O, I, N.
    gain_cp, gain_plp : np.ndarray
        Gains ``g_CP`` and ``g_PLP`` of the CP and PLP interventions,
        shape ``(n,)`` (dimensionless).
    category : np.ndarray
        Response categories "A" to "D", shape ``(n,)``. A responds to the
        CP intervention, B to the PLP intervention.

    Returns
    -------
    dict
        ``b1`` and ``b2``: Spearman(R, g_CP) and Spearman(O, g_PLP).
        ``b3``: ``b1`` and ``b2`` in the top tercile of I or N minus that in
        the bottom tercile, keys "b1_by_I" and so on. ``b4``: the agreement
        of the rule "analog-limited if z(R) > z(O)" with category A, on the
        A and B origins. It also has the ``majority`` class rate and ``n``.

    Raises
    ------
    ValueError
        If ``profile`` is not ``(n, 4)``.
    """
    x = np.asarray(profile, dtype=np.float64)
    if x.ndim != 2 or x.shape[1] != 4:
        raise ValueError("profile must be (n, 4)")
    g_cp = np.asarray(gain_cp, dtype=np.float64)
    g_plp = np.asarray(gain_plp, dtype=np.float64)
    out: dict = {
        "b1": spearman(x[:, 0], g_cp),
        "b2": spearman(x[:, 1], g_plp),
        "b3": {},
    }
    for name, column in (("I", 2), ("N", 3)):
        groups, _ = terciles(x[:, column])
        low, high = groups == 0, groups == 2
        for label, feature, gain in (("b1", 0, g_cp), ("b2", 1, g_plp)):
            out["b3"][f"{label}_by_{name}"] = spearman(
                x[high, feature], gain[high]
            ) - spearman(x[low, feature], gain[low])
    # A constant feature keeps its scale, so the z-score stays finite.
    spread = x.std(axis=0)
    z = (x - x.mean(axis=0)) / np.where(spread > 0, spread, 1.0)
    label_a = np.asarray(category) == "A"
    both = label_a | (np.asarray(category) == "B")
    predicted_a = z[:, 0] > z[:, 1]
    count = int(both.sum())
    share_a = float(label_a[both].mean()) if count else float("nan")
    out["b4"] = {
        "agreement": (
            float((predicted_a[both] == label_a[both]).mean())
            if count
            else float("nan")
        ),
        "majority": max(share_a, 1.0 - share_a) if count else float("nan"),
        "n": count,
    }
    return out


def stored_allocator(
    data: Mapping[str, np.ndarray], horizon: int = HORIZON_REFERENCE
) -> Allocator:
    """Return the allocator, rebuilt from the tree arrays of the driver.

    The walk casts each profile to float32 and back, then compares it in
    float64, as sklearn does. Thus each profile reaches the same leaf as in
    the run.

    Parameters
    ----------
    data : mapping
        The ``deployable.npz`` arrays of a cell, keys ``a5_*``.
    horizon : int
        Last horizon of the averaging window (steps).

    Returns
    -------
    Callable
        ``f(x)`` for ``x`` of shape ``(m, p)``. It returns ``m`` weights.

    Raises
    ------
    ValueError
        If ``horizon`` is outside the weight grid.
    """
    feature, threshold = data["a5_feature"], data["a5_threshold"]
    left, right = data["a5_left"], data["a5_right"]
    leaf_ids, weights = data["a5_leaf_ids"], data["a5_weights"]
    if horizon < 1 or horizon > weights.shape[1]:
        raise ValueError("horizon outside the weight grid")
    value = weights[:, :horizon].mean(axis=1)

    def weight(profile: np.ndarray) -> np.ndarray:
        """Return the mean weight of the leaf of each profile."""
        x = np.asarray(profile, dtype=np.float64)
        x = x.astype(np.float32).astype(np.float64)
        rows = np.arange(len(x))
        node = np.zeros(len(x), dtype=np.int64)
        # The depth of the tree is less than its node count.
        for _ in range(len(feature)):
            # A leaf has the child index -1.
            inner = left[node] != -1
            if not inner.any():
                break
            goes_left = x[rows, feature[node]] <= threshold[node]
            node = np.where(
                inner, np.where(goes_left, left[node], right[node]), node
            )
        return value[np.searchsorted(leaf_ids, node)]

    return weight


def attribution(
    f: Allocator,
    background: np.ndarray,
    profile: np.ndarray,
    rng: np.random.Generator,
    draws: int = DRAWS,
    neighbors: int = NEIGHBORS,
) -> tuple[np.ndarray, np.ndarray]:
    """Return the Shapley values and conditional responses of each profile.

    The response of feature ``j`` is the mean of ``|f(moved) - f(x)|`` over
    ``draws`` conditional resamples. Each resample comes from the
    ``neighbors`` nearest profiles in the other features.

    Returns
    -------
    tuple[np.ndarray, np.ndarray]
        ``phi`` and ``response``, both ``(n, 4)`` for ``n`` profiles
        (dimensionless).
    """
    x = np.asarray(profile, dtype=np.float64)
    base = f(x)
    phi = np.stack([exact_shapley(f, row, background) for row in x])
    response = np.zeros_like(x)
    for j in range(x.shape[1]):
        for _ in range(draws):
            moved, _ = conditional_resample(x, j, rng, neighbors)
            response[:, j] += np.abs(f(moved) - base)
    return phi, response / draws


def state_resamples(
    state: np.ndarray,
    seed_index: np.ndarray,
    n_states: int,
    n_resamples: int,
    rng_seed: int,
    system: str,
    labels: Sequence[str],
    stream: Sequence[str] = ("t5d", "boot"),
) -> Iterator[np.ndarray]:
    """Yield the row indices of each moving-block resample of test states.

    The *moving-block bootstrap* resamples blocks of consecutive states with
    replacement, so their serial dependence stays. Each seed is one stratum.
    The blocks of ``BLOCK`` states are in time order over all ``n_states``
    test states of the seed. Each origin gets the multiplicity of its state.

    ``stream`` gives the random-number labels after "rq5". This test uses
    ("t5d", "boot"). The decision-utility test (``policy``) gives its own.
    """
    state = np.asarray(state)
    seed_index = np.asarray(seed_index)
    own = [np.flatnonzero(seed_index == k) for k in range(len(labels))]
    streams = [
        block_resample_indices(
            n_states, n_resamples, BLOCK,
            make_rng(rng_seed, "rq5", *stream, system, label),
        )
        for label in labels
    ]
    for draws in zip(*streams):
        parts = [
            np.repeat(rows, np.bincount(draw, minlength=n_states)[state[rows]])
            for draw, rows in zip(draws, own)
        ]
        yield np.concatenate(parts)


def interval_summary(values: np.ndarray) -> dict:
    """Return the one-sided 95 % bounds and the two-sided 95 % interval.

    The endpoints of the two-sided 90 % interval are the one-sided 95 %
    bounds. No interval has an adjustment for multiple tests.
    """
    lower, upper, failed = percentile_interval(values, 0.90)
    low, high, _ = percentile_interval(values, 0.95)
    return {
        "lower_95": lower,
        "upper_95": upper,
        "ci_95": [low, high],
        "n_failed": failed,
    }


def direction_reading(point: float, interval: Mapping[str, object]) -> str:
    """Return the reading of a link that the design predicts to be positive.

    The rule is from section 7B of "Central Fair Experiments.pdf" and
    section 4.5 of plan-t5bde.md. The reading is:

    * "consistent" if the one-sided 95 % lower bound is more than 0 and the
      point value is at least ``MEANINGFUL``.
    * "contradicted" if the upper bound is less than 0.
    * "inconclusive" otherwise.
    """
    if interval["lower_95"] > 0.0 and point >= MEANINGFUL:  # type: ignore[operator]
        return "consistent"
    if interval["upper_95"] < 0.0:  # type: ignore[operator]
        return "contradicted"
    return "inconclusive"


def explain_allocation(
    root: Path,
    seeds: Sequence[str],
    system: str,
    rng_seed: int,
    n_resamples: int,
    sample: int = SAMPLE,
) -> dict:
    """Return part A of one system: fidelity, deletion, stability, correlation.

    Each seed gives ``sample // len(seeds)`` origins, drawn with
    ``make_rng(rng_seed, system, seed, "t5d-sample")``. The allocator and
    background of each seed explain the origins of that seed. Stability
    compares the allocators of all seeds on the sample of the first seed.

    Returns
    -------
    dict
        ``fidelity`` and ``deletion`` (point value, counts and unadjusted
        intervals), ``stability``, ``correlation`` (Spearman matrix of the
        profile), ``n_origins`` and the readings.

    Raises
    ------
    ValueError
        If the seeds differ in their number of test states.
    """
    cell = CellSpec(system, NOISE, SIZE).label
    each = sample // len(seeds)
    columns: dict[str, list[np.ndarray]] = {k: [] for k in ("phi", "res", "state")}
    seed_col, datas, n_states = [], [], set()
    for position, seed in enumerate(seeds):
        data = store.read_deployable(store.cell_directory(root, seed, system, cell))
        datas.append(data)
        flat = data["profile_test"].reshape(-1, 4)
        draws = data["profile_test"].shape[1]
        n_states.add(data["profile_test"].shape[0])
        pick = np.sort(
            make_rng(rng_seed, system, seed, "t5d-sample").choice(
                len(flat), size=min(each, len(flat)), replace=False
            )
        )
        phi, response = attribution(
            stored_allocator(data), data["a5_background"], flat[pick],
            make_rng(rng_seed, system, seed, "t5d-resample"),
        )
        columns["phi"].append(phi)
        columns["res"].append(response)
        columns["state"].append(pick // draws)
        seed_col.append(np.full(len(pick), position))
        if position == 0:
            first = flat[pick]
    if len(n_states) != 1:
        raise ValueError("seeds differ in the number of test states")
    phi, response = np.concatenate(columns["phi"]), np.concatenate(columns["res"])
    state, seed_index = np.concatenate(columns["state"]), np.concatenate(seed_col)
    agree = rank_agreement(phi, response)
    scores = deletion_scores(phi, response)
    deletion = deletion_agreement(phi, response)
    boots = np.array([
        [np.nanmean(agree["values"][rows]), np.nanmean(scores[rows])]
        for rows in state_resamples(
            state, seed_index, n_states.pop(), n_resamples, rng_seed,
            system, seeds,
        )
    ])
    fidelity = {k: agree[k] for k in ("mean", "n_used", "n_excluded")}
    fidelity.update(interval_summary(boots[:, 0]))
    deletion.update(interval_summary(boots[:, 1]))
    out = {
        "fidelity": fidelity,
        "deletion": deletion,
        "correlation": np.corrcoef(
            np.apply_along_axis(rankdata, 0, first).T
        ).tolist(),
        "n_origins": len(state),
        "faithful": bool(
            fidelity["mean"] >= FAITHFUL_SPEARMAN
            and fidelity["lower_95"] > 0.0
            and deletion["lower_95"] > FAITHFUL_DELETION
        ),
    }
    if len(seeds) >= 2:
        phis = [phi[seed_index == 0]] + [
            np.stack([
                exact_shapley(stored_allocator(d), row, d["a5_background"])
                for row in first
            ])
            for d in datas[1:]
        ]
        stability = seed_stability(phis)
        out["stability"] = {
            "min_pairwise": stability["min_pairwise"],
            "mean_pairwise": stability["mean_pairwise"],
            "kendall_w_mean": float(np.nanmean(stability["kendall_w"])),
            "stable": bool(stability["min_pairwise"] >= STABLE_SPEARMAN),
        }
    return out


def failure_data(
    root: Path, seeds: Sequence[str], system: str, theta: float = THETA
) -> dict:
    """Return the stable failed origins of all seeds, with their gains.

    ``theta`` is the failure threshold of the blend error (dimensionless).
    The gains use the loss window ``WINDOW`` of ``interventions``.

    Returns
    -------
    dict
        ``profile`` ``(m, 4)`` for ``m`` origins. ``gain_cp``,
        ``gain_plp``, ``category``, ``state`` and ``seed_index`` ``(m,)``.
        ``n_states``, the number of test states of each seed.

    Raises
    ------
    ValueError
        If the seeds differ in their number of test states.
    """
    cell = CellSpec(system, NOISE, SIZE).label
    parts: dict[str, list[np.ndarray]] = {
        k: [] for k in ("profile", "gain_cp", "gain_plp", "category", "state", "seed_index")
    }
    sizes = set()
    for position, seed in enumerate(seeds):
        directory = store.cell_directory(root, seed, system, cell)
        table = build_table(directory, theta=theta)
        data = store.read_deployable(directory)
        rows = table.primary
        # Keep steps 1 to 36, as t5b_train.STEPS: the longest stability window.
        weight = data["weight_a5"][..., :36]
        cp0, plp0 = data["cp_err"][..., :36], data["plp_err"][..., :36]
        base = window_loss(weight, cp0, plp0, WINDOW)
        gain_cp = relative_gain(base, window_loss(weight, data["cp_err1"], plp0, WINDOW))
        gain_plp = relative_gain(
            base, window_loss(weight, cp0, data[f"plp_err2_{VARIANT}"], WINDOW)
        )
        state, _ = np.nonzero(rows)
        sizes.add(rows.shape[0])
        parts["profile"].append(table.profile[rows])
        parts["gain_cp"].append(gain_cp[rows])
        parts["gain_plp"].append(gain_plp[rows])
        parts["category"].append(np.asarray(CATEGORIES)[table.codes[rows]])
        parts["state"].append(state)
        parts["seed_index"].append(np.full(len(state), position))
    if len(sizes) != 1:
        raise ValueError("seeds differ in the number of test states")
    out = {k: np.concatenate(v) for k, v in parts.items()}
    out["n_states"] = sizes.pop()
    return out


def fit_effect_models(
    profile: np.ndarray,
    gain_cp: np.ndarray,
    gain_plp: np.ndarray,
    seeds: np.ndarray,
    learner: Learner,
) -> dict:
    """Fit regressors of the two gains on the profile alone.

    Each fold of the tuning leaves one seed out. The score of a setting is
    the mean over the folds of the sum, over the two gains, of the
    held-out MSE divided by the variance of that gain.

    Returns
    -------
    dict
        ``models`` (cp, plp), refit on all rows. ``setting`` (the name of
        the selected setting) and ``scores``. ``oof``: the out-of-fold
        predictions ``(m, 2)`` at the selected setting.

    Raises
    ------
    ValueError
        If there are fewer than two seeds.
    """
    x = np.asarray(profile, dtype=np.float64)
    targets = (np.asarray(gain_cp, dtype=np.float64), np.asarray(gain_plp, dtype=np.float64))
    ids = np.asarray(seeds)
    folds = np.unique(ids)
    if len(folds) < 2:
        raise ValueError("need at least two seeds")

    def fit(setting: Setting, mask: np.ndarray) -> tuple:
        """Return the two regressors fitted on the ``mask`` rows."""
        return tuple(
            make_estimator("regression", setting, learner.seed, 1).fit(x[mask], g[mask])
            for g in targets
        )

    # A gain with zero variance keeps the scale 1.
    scales = [float(np.var(g)) or 1.0 for g in targets]
    scores = {}
    for setting in learner.grid:
        total = []
        for held in folds:
            test = ids == held
            models = fit(setting, ~test)
            total.append(sum(
                np.mean((m.predict(x[test]) - g[test]) ** 2) / v
                for m, g, v in zip(models, targets, scales)
            ))
        scores[setting.name] = float(np.mean(total))
    best = min(learner.grid, key=lambda s: scores[s.name])
    oof = np.zeros((len(x), 2))
    for held in folds:
        test = ids == held
        oof[test] = np.stack(
            [m.predict(x[test]) for m in fit(best, ~test)], axis=1
        )
    return {
        "models": fit(best, np.ones(len(x), dtype=bool)),
        "setting": best.name,
        "scores": scores,
        "oof": oof,
    }


def _link_values(rows: np.ndarray, data: Mapping[str, np.ndarray], pred: np.ndarray) -> dict:
    """Return the links "b1" to "b5" on the selected rows.

    "b5_cp" and "b5_plp" are the Spearman correlations of each measured
    gain with its prediction.
    """
    links = failure_links(
        data["profile"][rows], data["gain_cp"][rows], data["gain_plp"][rows],
        data["category"][rows],
    )
    return {
        "b1": links["b1"],
        "b2": links["b2"],
        "b3": links["b3"],
        "b4": links["b4"],
        "b5_cp": spearman(data["gain_cp"][rows], pred[rows, 0]),
        "b5_plp": spearman(data["gain_plp"][rows], pred[rows, 1]),
    }


def response_gates(data: Mapping[str, np.ndarray]) -> dict:
    """Apply the class-count rule to the response label of each intervention.

    A gain of at least ``GAIN_THRESHOLD`` is a response. Each intervention
    has a binary label, "on" or "off". An intervention is estimable if each
    class has at least ``MIN_STATES`` distinct (seed, state) pairs. Each
    intervention gets its own gate.

    Returns
    -------
    dict
        Keys "cp" and "plp", each to a dict with the keys "estimable" and
        "distinct_states".
    """
    out = {}
    for side in ("cp", "plp"):
        label = np.where(data[f"gain_{side}"] >= GAIN_THRESHOLD, "on", "off")
        counts = distinct_states(
            label, data["state"], data["seed_index"], labels=("on", "off")
        )
        out[side] = {
            "estimable": all(c >= MIN_STATES for c in counts.values()),
            "distinct_states": counts,
        }
    return out


def explain_failures(
    data: Mapping[str, np.ndarray],
    pred: np.ndarray,
    seeds: Sequence[str],
    system: str,
    rng_seed: int,
    n_resamples: int,
) -> dict:
    """Return part B of one system: the links with unadjusted intervals.

    If neither intervention passes its gate, part B is not estimable. A
    link of an intervention that fails its gate reads "not estimable".
    The link "b4" needs ``MIN_STATES`` distinct states in both categories
    A and B. A modification "b3" is "present" if its two-sided 95 %
    interval excludes 0.

    Parameters
    ----------
    data : mapping
        The output of ``failure_data``.
    pred : np.ndarray
        Predicted (g_CP, g_PLP) of each origin, shape ``(m, 2)``. The
        models did not see the outcomes of the seed of the origin.
    """
    gates = response_gates(data)
    if not any(g["estimable"] for g in gates.values()):
        return {"estimable": False, "reason": "class count", "gates": gates}
    everything = np.arange(len(data["state"]))
    point = _link_values(everything, data, pred)
    boots = [
        _link_values(rows, data, pred)
        for rows in state_resamples(
            data["state"], data["seed_index"], data["n_states"],
            n_resamples, rng_seed, system, seeds,
        )
    ]
    out: dict = {"estimable": True, "gates": gates, "b3": {}}
    for name in ("b1", "b2", "b5_cp", "b5_plp"):
        side = "cp" if name in ("b1", "b5_cp") else "plp"
        if not gates[side]["estimable"]:
            out[name] = {"estimable": False, "distinct_states": gates[side]["distinct_states"]}
            continue
        interval = interval_summary(np.array([b[name] for b in boots]))
        out[name] = {
            "point": point[name],
            **interval,
            "reading": direction_reading(point[name], interval),
        }
    ab = distinct_states(
        data["category"], data["state"], data["seed_index"], labels=("A", "B")
    )
    out["b4"] = (
        point["b4"]
        if all(c >= MIN_STATES for c in ab.values())
        else {"estimable": False, "distinct_states": ab}
    )
    for key, value in point["b3"].items():
        side = "cp" if key.startswith("b1") else "plp"
        if not gates[side]["estimable"]:
            out["b3"][key] = {
                "estimable": False,
                "distinct_states": gates[side]["distinct_states"],
            }
            continue
        interval = interval_summary(np.array([b["b3"][key] for b in boots]))
        out["b3"][key] = {
            "point": value,
            **interval,
            "modification": (
                "present"
                if interval["ci_95"][0] > 0.0 or interval["ci_95"][1] < 0.0
                else "absent"
            ),
        }
    return out


def _failures_at(
    root: Path,
    seeds: Sequence[str],
    system: str,
    theta: float,
    stage: str,
    saved: tuple | None,
    learner: Learner,
    rng_seed: int,
    n_resamples: int,
) -> tuple[dict, tuple | None]:
    """Return the part B record at ``theta``, and the models of the training.

    The training stage fits the models if an intervention passes its gate.
    The held-out stage uses ``saved``. With no model, part B reads "not
    estimable", and the second value is None.
    """
    data = failure_data(root, seeds, system, theta)
    models, pred = None, None
    if stage == "train":
        if any(g["estimable"] for g in response_gates(data).values()):
            fit = fit_effect_models(
                data["profile"], data["gain_cp"], data["gain_plp"],
                np.asarray(seeds)[data["seed_index"]], learner,
            )
            models, pred = fit["models"], fit["oof"]
    elif saved is not None:
        pred = np.stack([m.predict(data["profile"]) for m in saved], axis=1)
    if pred is None:
        return {"estimable": False, "reason": "no trained model or class count"}, None
    return explain_failures(data, pred, seeds, system, rng_seed, n_resamples), models


def run(
    spec: RQ5Spec,
    seed_id: str,
    stage: str,
    out_dir: Path,
    n_resamples: int = 2000,
    learner: Learner | None = None,
    sample: int = SAMPLE,
) -> Mapping[str, object]:
    """Run one stage of this test (the ``RQ5Run`` protocol).

    Stage "train" runs parts A and B on ``TRAIN_SEEDS``. For each estimable
    system it fits the gain regressors, which part B uses on these seeds
    as out-of-fold predictions. It writes ``t5d_models.joblib`` and
    ``t5d_train.json``. Stage "heldout" runs both parts on
    ``HELD_OUT_SEEDS`` with the saved models, and writes
    ``t5d_analysis.json``. Part B of a system with no model reads "not
    estimable". Each interval is unadjusted. ``seed_id`` sets the random
    streams. Rossler also gets part B at ``SUPPORTING_THETA`` ("supporting").

    Raises
    ------
    ValueError
        If the stage is not known.
    lpcstudy.rq5.guard.RQ5Refusal
        If the seed ID is refused.
    FileExistsError
        If the output file of the stage exists.
    """
    rng_seed = spec.check(seed_id, stage)
    # The cells are beside the "t5d" output directory, or in it.
    root = out_dir.parent if out_dir.name == "t5d" else out_dir
    learner = learner or Learner(seed=rng_seed)
    seeds = TRAIN_SEEDS if stage == "train" else HELD_OUT_SEEDS
    for seed in seeds:
        resolve_seed(seed)
    target = out_dir / ("t5d_train.json" if stage == "train" else "t5d_analysis.json")
    if target.exists():
        raise FileExistsError(f"{target} already written")
    models = {} if stage == "train" else (
        joblib.load(out_dir / MODELS_FILE)
        if (out_dir / MODELS_FILE).exists() else {}
    )
    fitted: dict[str, tuple] = {}
    systems: dict[str, object] = {}
    for system in spec.systems:
        allocation = explain_allocation(
            root, seeds, system, rng_seed, n_resamples, sample
        )
        failures, fitted[system] = _failures_at(
            root, seeds, system, THETA, stage, models.get(system), learner,
            rng_seed, n_resamples,
        )
        systems[system] = {"allocation": allocation, "failures": failures}
        if system in SUPPORTING_THETA:
            theta = SUPPORTING_THETA[system]
            key = f"{system}@{theta:g}"
            supporting, fitted[key] = _failures_at(
                root, seeds, system, theta, stage, models.get(key), learner,
                rng_seed, n_resamples,
            )
            systems[system]["supporting"] = {"theta": theta, "failures": supporting}
    fitted = {k: v for k, v in fitted.items() if v is not None}
    out_dir.mkdir(parents=True, exist_ok=True)
    if stage == "train":
        joblib.dump(fitted, out_dir / MODELS_FILE)
    summary = {"stage": stage, "seeds": list(seeds), "systems": systems,
               "plp_action": PLP_INTERVENTION, "label": label_text(seeds)}
    target.write_text(json.dumps(summary, indent=2, sort_keys=True, default=float))
    return summary
