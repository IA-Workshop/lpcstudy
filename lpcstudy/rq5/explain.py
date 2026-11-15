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
from collections.abc import Callable, Sequence

import numpy as np
from scipy.spatial import cKDTree
from scipy.stats import rankdata

from lpcstudy.ablation import SUBSETS, shapley_weight
from lpcstudy.allocation import RegimeMap
from lpcstudy.mechanisms import spearman, terciles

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


def deletion_agreement(phi: np.ndarray, response: np.ndarray) -> dict:
    """Share of origins where the top-``|phi|`` feature moves ``f`` more than
    the bottom one.

    The comparison is strict and a tie scores 0.5 (AM-30). An origin whose
    ``|phi|`` is constant has no top or bottom feature, so it is excluded and
    counted. The top and bottom features are the first argmax and argmin.

    Parameters
    ----------
    phi, response : np.ndarray
        Shapley values and conditional responses, both ``(n, p)``.

    Returns
    -------
    dict
        ``rate``, ``n_used``, ``n_excluded``, ``n_ties``.
    """
    magnitude = np.abs(np.asarray(phi, dtype=np.float64))
    change = np.asarray(response, dtype=np.float64)
    if magnitude.shape != change.shape or magnitude.ndim != 2:
        raise ValueError("phi and response must share a 2-D shape")
    ok = np.ptp(magnitude, axis=1) > 0
    rows = np.arange(len(magnitude))[ok]
    top = change[rows, magnitude[ok].argmax(axis=1)]
    bottom = change[rows, magnitude[ok].argmin(axis=1)]
    score = np.where(top > bottom, 1.0, np.where(top == bottom, 0.5, 0.0))
    return {
        "rate": float(score.mean()) if len(score) else float("nan"),
        "n_used": int(ok.sum()),
        "n_excluded": int((~ok).sum()),
        "n_ties": int((top == bottom).sum()),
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
