"""T5d: explanation fidelity of the A5 allocator and links to failure gains.

Interventional Shapley values describe the allocator's behavior only. The
fidelity reading uses the conditional response: one feature is replaced by the
value of a near neighbor in the other features, so correlated features are
never moved alone off the data manifold. Rank statistics use average ranks.
Origins with constant ``|phi|`` or constant response carry no ranking, and
they are excluded and counted (AM-30).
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

from lpcstudy.ablation import SUBSETS, shapley_weight
from lpcstudy.allocation import RegimeMap
from lpcstudy.contribution import Learner, Setting, make_estimator
from lpcstudy.data import make_rng
from lpcstudy.mechanisms import spearman, terciles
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
from lpcstudy.statistics import (
    MIN_STATES,
    block_resample_indices,
    percentile_interval,
)

SPEC = RQ5Spec("t5d", ("train", "heldout"), ("lorenz63", "rossler", "chua"))
SAMPLE = 2000
"""Origins per system whose explanations are computed (PDF 7A)."""
DRAWS = 20
NEIGHBORS = 20
BLOCK = 5
MODELS_FILE = "t5d_models.joblib"
SUPPORTING_THETA: dict[str, float] = {"rossler": 0.1}
"""Supporting part B rows: never enter any average (AM-22)."""
FAITHFUL_SPEARMAN = 0.5
FAITHFUL_DELETION = 0.5
STABLE_SPEARMAN = 0.8
MEANINGFUL = 0.1

HORIZON_REFERENCE = 30
"""Horizon in steps at which the allocator weight is also read."""

Allocator = Callable[[np.ndarray], np.ndarray]


def allocator_function(
    regime_map: RegimeMap,
    columns: Sequence[int] | None = None,
    horizon: int = HORIZON_REFERENCE,
) -> Allocator:
    """Return the map from profiles to the mean A5 weight over 1..horizon.

    Parameters
    ----------
    regime_map : RegimeMap
        Fitted A5 regime map.
    columns : sequence of int, optional
        Profile columns the tree reads. All columns when omitted.
    horizon : int
        Last horizon in steps of the averaging window.

    Returns
    -------
    Callable
        ``f(x)`` for ``x`` of shape ``(m, p)``, returning ``(m,)`` weights.
    """
    if horizon < 1 or horizon > regime_map.weights.shape[1]:
        raise ValueError("horizon outside the weight grid")
    used = None if columns is None else list(columns)

    def weight(profile: np.ndarray) -> np.ndarray:
        x = np.asarray(profile, dtype=np.float64)
        x = x if used is None else x[:, used]
        regime = regime_map.assign(x)
        return regime_map.weights[regime, :horizon].mean(axis=1)

    return weight


def exact_shapley(
    f: Allocator, x: np.ndarray, background: np.ndarray
) -> np.ndarray:
    """Return interventional Shapley values of one profile over 4 features.

    The value of a subset S is the mean of ``f`` over the background profiles
    with the features in S set to those of ``x``. All 16 subsets are used,
    with the weights of :func:`lpcstudy.ablation.shapley_weight`.

    Parameters
    ----------
    f : Callable
        Allocator, ``(m, 4) -> (m,)``.
    x : np.ndarray
        One profile, ``(4,)``.
    background : np.ndarray
        Background profiles, ``(B, 4)``.

    Returns
    -------
    np.ndarray
        ``phi``, ``(4,)``. Its sum is ``f(x)`` minus the background mean of
        ``f``.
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
    """Replace one feature by that of a near neighbor in the other features.

    The neighbor of each row is drawn uniformly from its ``neighbors`` nearest
    rows (itself excluded) in the space of the other features, each
    standardized by its standard deviation.

    Parameters
    ----------
    profile : np.ndarray
        Profiles, ``(n, p)``.
    feature : int
        Column to replace.
    rng : np.random.Generator
        Source of the neighbor draw.
    neighbors : int
        Neighborhood size ``k``, at most ``n - 1``.

    Returns
    -------
    tuple[np.ndarray, np.ndarray]
        The resampled profiles ``(n, p)`` and the neighbor row index ``(n,)``.
    """
    x = np.asarray(profile, dtype=np.float64)
    count = x.shape[0]
    if not 1 <= neighbors < count:
        raise ValueError("neighbors must lie in [1, n - 1]")
    others = np.delete(x, feature, axis=1)
    scale = others.std(axis=0)
    scale[scale == 0.0] = 1.0
    scaled = others / scale
    _, found = cKDTree(scaled).query(scaled, k=neighbors + 1)
    own = found == np.arange(count)[:, None]
    own[~own.any(axis=1), -1] = True
    near = found[~own].reshape(count, neighbors)
    pick = near[np.arange(count), rng.integers(0, neighbors, size=count)]
    out = x.copy()
    out[:, feature] = x[pick, feature]
    return out, pick


def _row_ranks(values: np.ndarray) -> np.ndarray:
    return rankdata(values, axis=1, method="average")


def rank_agreement(phi: np.ndarray, response: np.ndarray) -> dict:
    """Per-origin Spearman between ``|phi|`` and the response.

    Parameters
    ----------
    phi, response : np.ndarray
        Shapley values and conditional responses, both ``(n, p)``.

    Returns
    -------
    dict
        ``values`` (``(n,)``, NaN where undefined), ``mean`` over the origins
        where both rows are non-constant, ``n_used`` and ``n_excluded``.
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
    """Return each origin's deletion score: 1, 0.5 (tie) or 0 (AM-30).

    The score is 1 if the response of the top-``|phi|`` feature exceeds that
    of the bottom one (first argmax and argmin). NaN where ``|phi|`` is
    constant, so no top or bottom feature exists.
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
    """Share of origins where the top-``|phi|`` feature moves ``f`` more than
    the bottom one.

    The comparison is strict and a tie scores 0.5 (AM-30). An origin whose
    ``|phi|`` is constant has no top or bottom feature, so it is excluded and
    counted.

    Parameters
    ----------
    phi, response : np.ndarray
        Shapley values and conditional responses, both ``(n, p)``.

    Returns
    -------
    dict
        ``rate``, ``n_used``, ``n_excluded``, ``n_ties``.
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
    """Agreement of Shapley explanations of allocators fitted per seed.

    Parameters
    ----------
    phi_by_seed : sequence of np.ndarray
        One ``(n, p)`` array per training seed, on the same origins.

    Returns
    -------
    dict
        ``min_pairwise`` and ``mean_pairwise``: Spearman between the global
        mean-``|phi|`` vectors of every seed pair (the reading uses the
        minimum, AM-30); ``kendall_w``: per-origin coefficient of concordance
        of the feature ranks across seeds, with the tie correction, NaN where
        every seed ranks all features equal.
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
    """Links of the profile to the measured responses (B1 to B4 point values).

    Parameters
    ----------
    profile : np.ndarray
        Profiles ``(n, 4)`` ordered (R, O, I, N), of stable failed origins.
    gain_cp, gain_plp : np.ndarray
        Relative gains of the CP and PLP interventions, ``(n,)``.
    category : np.ndarray
        Categories ``"A"`` to ``"D"``, ``(n,)``.

    Returns
    -------
    dict
        ``b1`` and ``b2``: Spearman(R, g_CP) and Spearman(O, g_PLP).
        ``b3``: top minus bottom tercile Spearman of B1 and B2 within the
        terciles of I and of N, keyed ``"b1_by_I"`` and so on. ``b4``: the
        agreement of the rule "analog-limited if z(R) > z(O)" with category
        A versus B on the A and B origins, ``majority`` the majority-class
        rate there, and ``n``.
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
    """Return the A5 allocator rebuilt from the driver's tree arrays.

    The tree is walked in float64 over float32-cast profiles, as sklearn does,
    so every profile reaches the leaf it reached in the run.

    Parameters
    ----------
    data : mapping
        A cell's ``deployable.npz`` arrays (``a5_*`` keys).
    horizon : int
        Last step of the averaging window.

    Returns
    -------
    Callable
        ``f(x)`` for ``x`` of shape ``(m, p)``, returning ``(m,)`` weights.
    """
    feature, threshold = data["a5_feature"], data["a5_threshold"]
    left, right = data["a5_left"], data["a5_right"]
    leaf_ids, weights = data["a5_leaf_ids"], data["a5_weights"]
    if horizon < 1 or horizon > weights.shape[1]:
        raise ValueError("horizon outside the weight grid")
    value = weights[:, :horizon].mean(axis=1)

    def weight(profile: np.ndarray) -> np.ndarray:
        x = np.asarray(profile, dtype=np.float64)
        x = x.astype(np.float32).astype(np.float64)
        rows = np.arange(len(x))
        node = np.zeros(len(x), dtype=np.int64)
        for _ in range(len(feature)):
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
    """Return Shapley values and conditional responses of each profile.

    The response of feature ``j`` is the mean over ``draws`` conditional
    resamples of ``|f(moved) - f(x)|``, the resample drawn among the
    ``neighbors`` nearest profiles in the other features.

    Returns
    -------
    tuple[np.ndarray, np.ndarray]
        ``phi`` and ``response``, both ``(n, 4)``.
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
    """Yield row indices of moving-block resamples of test states.

    ``stream`` names the RNG labels after ``"rq5"`` (T5d: ``("t5d", "boot")``;
    T5e passes its own, AM-43).

    Blocks of ``BLOCK`` consecutive states are drawn per seed (the strata) in
    time order over all ``n_states``, and every origin keeps the multiplicity
    of its state (AM-28).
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
    """One-sided 95 % bounds and the two-sided 95 % interval, unadjusted."""
    lower, upper, failed = percentile_interval(values, 0.90)
    low, high, _ = percentile_interval(values, 0.95)
    return {
        "lower_95": lower,
        "upper_95": upper,
        "ci_95": [low, high],
        "n_failed": failed,
    }


def direction_reading(point: float, interval: Mapping[str, object]) -> str:
    """Read a link predicted positive (PDF 7B, plan 4.5).

    "consistent" if the one-sided 95 % lower bound exceeds 0 and the point
    value is at least ``MEANINGFUL``; "contradicted" if the upper bound is
    below 0; otherwise "inconclusive".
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
    """T5d part A of one system: fidelity, deletion, stability, correlation.

    ``sample // len(seeds)`` origins are drawn per seed with
    ``make_rng(rng_seed, system, seed, "t5d-sample")``. Each seed's own
    allocator and background explain its own origins. Stability compares the
    allocators of all seeds on the first seed's sample.

    Returns
    -------
    dict
        ``fidelity``, ``deletion`` (point, counts, unadjusted intervals),
        ``stability``, ``correlation`` (profile Spearman matrix), readings.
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
    """Stable failed origins pooled over seeds at ``theta``, with their responses.

    Returns
    -------
    dict
        ``profile`` ``(m, 4)``, ``gain_cp``, ``gain_plp``, ``category``,
        ``state`` and ``seed_index`` ``(m,)``, and ``n_states``.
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
    """Fit LPC-only regressors of the two gains, tuned leave-one-seed-out.

    The score of a setting is the sum over the two gains of the held-out MSE
    divided by the variance of that gain, averaged over the folds.

    Returns
    -------
    dict
        ``models`` ``(cp, plp)`` refit on all rows, ``setting`` (name),
        ``scores`` and ``oof`` ``(m, 2)`` out-of-fold predictions at the
        selected setting.
    """
    x = np.asarray(profile, dtype=np.float64)
    targets = (np.asarray(gain_cp, dtype=np.float64), np.asarray(gain_plp, dtype=np.float64))
    ids = np.asarray(seeds)
    folds = np.unique(ids)
    if len(folds) < 2:
        raise ValueError("need at least two seeds")

    def fit(setting: Setting, mask: np.ndarray) -> tuple:
        return tuple(
            make_estimator("regression", setting, learner.seed, 1).fit(x[mask], g[mask])
            for g in targets
        )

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
    """Gate each intervention's binary response label by the AM-27 count rule.

    A gain of at least ``GAIN_THRESHOLD`` is a response. An intervention is
    estimable if each class of its label (``"on"``, ``"off"``) has at least
    ``MIN_STATES`` distinct (seed, state) pairs (AM-42).

    Returns
    -------
    dict
        ``"cp"`` and ``"plp"`` to ``{"estimable", "distinct_states"}``.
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
    """T5d part B of one system: B1 to B5 with unadjusted bootstrap intervals.

    Parameters
    ----------
    data : mapping
        From :func:`failure_data`.
    pred : np.ndarray
        Predicted ``(g_CP, g_PLP)`` of each origin, ``(m, 2)``, from models
        that did not see the origin's seed's outcomes (B5).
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
    """Return the part B record at ``theta`` and the models fitted in training."""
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
    """Run a T5d stage (the ``RQ5Run`` protocol).

    Stage ``train`` explains the allocators of ``TRAIN_SEEDS`` (part A) and the
    stable failed origins there (part B), fits the LPC-only effect regressors
    of B5 per estimable system (leave-one-seed-out tuning; B5 on the training
    seeds uses their out-of-fold predictions) and writes ``t5d_models.joblib``
    and ``t5d_train.json``. A second call raises ``FileExistsError``.
    Stage ``heldout`` repeats both parts on ``HELD_OUT_SEEDS`` with the saved
    models and writes ``t5d_analysis.json``. A system without a model has part
    B "not estimable"; each intervention is gated on its own (AM-42). Every interval is unadjusted and every reading is a
    development reading; ``seed_id`` keys the streams. Rössler also gets part
    B at ``SUPPORTING_THETA`` under ``supporting`` (never in an average).

    Raises
    ------
    ValueError
        For an unknown stage.
    lpcstudy.rq5.guard.RQ5Refusal
        For a refused seed id.
    """
    rng_seed = spec.check(seed_id, stage)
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
               "plp_action": PLP_INTERVENTION, "label": label_text(seed_id)}
    target.write_text(json.dumps(summary, indent=2, sort_keys=True, default=float))
    return summary
