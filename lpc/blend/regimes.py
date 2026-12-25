"""Group states into a few regimes with a decision tree, one weight for each."""

from __future__ import annotations

from dataclasses import dataclass, replace

import numpy as np
from sklearn.tree import DecisionTreeRegressor

from lpc.blend.constant import pooled_floor_count, pooled_weight
from lpc.blend.weight import excess_mse, hybrid_mse, oracle_weight
from lpc.digests import index_digest
from lpc.forecast.evaluation import EvaluationDraws
from lpc.forecast.moments import EnsembleMoments
from lpc.horizon.crossing import characteristic_horizon, realized_horizon
from lpc.horizon.survival import kaplan_meier
from lpc.randomness import sklearn_seed


def state_horizon_target(
    moments: EnsembleMoments, noise: float, theta: float
) -> np.ndarray:
    """Return the characteristic horizon of the oracle blend per state.

    The *characteristic horizon* is the first horizon (steps) at which the
    error of the best blend exceeds the tolerance ``theta``. If the error
    never exceeds it, the horizon is *censored* at the largest horizon
    ``H_max``. ``noise`` is ``rho`` (fraction of sigma_x).
    """
    mse = hybrid_mse(moments, oracle_weight(moments))
    horizon, _ = characteristic_horizon(mse, moments.horizons, noise, theta)
    return horizon


@dataclass
class RegimeMap:
    """Hold a regression tree that puts profiles into regimes.

    The map is ``F_hat -> k -> (w_k(H), T_k)``. Each profile goes to one
    regime ``k``. Each regime has one weight per horizon and one median
    horizon.
    """

    tree: DecisionTreeRegressor
    """Tree fitted on the construction split."""

    leaf_ids: np.ndarray
    """Leaf node IDs. Regime ``k`` is leaf ``leaf_ids[k]``."""

    weights: np.ndarray
    """Best regime weights from the calibration split, ``(K, nH)``."""

    horizons_km: np.ndarray
    """Kaplan-Meier median horizon of each regime (steps).

    NaN if the median is not reached."""

    empty: np.ndarray | None = None
    """True where regime ``k`` had no calibration (state, draw), ``(K,)``.

    Its weights are then the ``fallback`` row and its Kaplan-Meier
    horizon is NaN (``empty_regime_fallback``). None for hand-built maps."""

    pooled_curvature_floor: int = 0
    """Number of pools counted by ``pooled_floor_count``.

    A nonzero value is a warning sign. 0 for hand-built maps."""

    @property
    def n_regimes(self) -> int:
        """Number of regimes ``K``."""
        return len(self.leaf_ids)

    def assign(self, profile: np.ndarray) -> np.ndarray:
        """Return the regime index for profiles of shape ``(..., p)``.

        ``p`` is the number of profile columns that the tree was fitted on.
        """
        leaves = self.tree.apply(profile.reshape(-1, profile.shape[-1]))
        return np.searchsorted(self.leaf_ids, leaves).reshape(
            profile.shape[:-1]
        )

    def leaf_digest(self, *profiles: np.ndarray) -> str:
        """Return a SHA-256 fingerprint of the leaf of every (state, draw).

        ``profiles`` are arrays ``(n, E, p)``, for example the calibration and
        then the test profiles. Their leaf IDs are joined in the given order
        and hashed by :func:`lpc.digests.index_digest`. A change of the leaf
        of one state, or of the array order, changes the digest. Two runs can
        thus be compared.
        """
        leaves = [self.tree.apply(p.reshape(-1, p.shape[-1])) for p in profiles]
        return index_digest(np.concatenate(leaves))


def fit_regime_tree(
    profile: np.ndarray,
    w_target: np.ndarray,
    log_t_target: np.ndarray,
    n_regimes: int,
    seed: int,
) -> DecisionTreeRegressor:
    """Fit a two-output CART tree on the deployable profile.

    A classification and regression tree (CART) splits the profile space
    greedily. The fit uses only the construction split. Both targets are
    standardized, so they have equal importance.

    Parameters
    ----------
    profile : np.ndarray
        Profiles, shape ``(n, E, p)``.
    w_target, log_t_target : np.ndarray
        Best weight at the reference horizon ``H_ref``, and log
        characteristic horizon, of each state.
    n_regimes : int
        Number of leaves ``K``.
    seed : int
        Master seed. The seed of the tree comes from it.
    """
    n_states, n_draws, _ = profile.shape
    targets = np.column_stack([w_target, log_t_target])
    targets = (targets - targets.mean(axis=0)) / (targets.std(axis=0) + 1e-12)
    tree = DecisionTreeRegressor(
        max_leaf_nodes=n_regimes,
        min_samples_leaf=max(10, n_states * n_draws // 50),
        random_state=sklearn_seed(seed, "regime-tree"),
    )
    tree.fit(
        profile.reshape(-1, profile.shape[-1]),
        np.repeat(targets, n_draws, axis=0),
    )
    return tree


def constant_target_count(
    w_target: np.ndarray, log_t_target: np.ndarray
) -> int:
    """Count the tree targets whose spread is below the ``1e-12`` guard.

    :func:`fit_regime_tree` divides each target by ``std + 1e-12``. For a
    constant target (standard deviation 0, or round-off of order 1e-16),
    the guard is then larger than the spread. This function counts such
    target columns: 0, 1 or 2. The targets do not depend on the number of
    regimes ``K``, so the caller counts once for each fit.
    """
    targets = np.column_stack([w_target, log_t_target])
    return int(np.sum(targets.std(axis=0) < 1e-12))


def regime_weight(moments: EnsembleMoments, members: np.ndarray) -> np.ndarray:
    """Return the best common weight of a regime, per horizon.

    ``members`` holds the state index of each (state, draw) pair of the
    regime. A state appears once per draw that falls in the regime.

    The mean excess error over the members is a strictly convex quadratic in
    ``w``, with the vertex ``sum_i b_i / sum_i c_i`` (``b_i`` and ``c_i`` as
    in ``constant._pooled_sums``). The minimizer on ``[0, 1]`` is the clipped
    vertex: sum first, then clip .
    A ``c_i``-weighted mean of the clipped ``w*_i`` is a different, wrong
    answer. ``pooled_floor_count`` counts the pools where the floor binds.

    Raises
    ------
    ValueError
        If ``members`` is empty.
    """
    members = np.asarray(members)
    if members.size == 0:
        raise ValueError("regime_weight needs at least one member")
    return pooled_weight(moments, members)


def calibrate_regimes(
    tree: DecisionTreeRegressor,
    profile: np.ndarray,
    moments: EnsembleMoments,
    ev: EvaluationDraws,
    theta: float,
    fallback: np.ndarray,
) -> RegimeMap:
    """Compute the weight and median horizon of each regime on calibration.

    ``profile`` holds the calibration profiles, ``(n, E, p)``. ``moments``
    and ``ev`` are the oracle moments and the evaluation draws of the same
    states, at the same horizons. ``theta`` is the error tolerance of the
    regime horizons. ``fallback`` holds the weights, ``(nH,)``, of a regime
    with no calibration states. ``RegimeMap.empty`` marks such a regime.
    """
    leaf_ids = np.nonzero(tree.tree_.children_left == -1)[0]
    leaves = tree.apply(profile.reshape(-1, profile.shape[-1])).reshape(
        profile.shape[:2]
    )
    regime = np.searchsorted(leaf_ids, leaves)
    members = [np.nonzero(regime == k) for k in range(len(leaf_ids))]
    filled = [k for k, (states, _) in enumerate(members) if states.size]
    weights = np.tile(fallback, (len(leaf_ids), 1)).astype(float)
    horizons_km = np.full(len(leaf_ids), np.nan)
    for k in filled:
        weights[k] = regime_weight(moments, members[k][0])
        horizons_km[k] = _median_horizon(ev, members[k], weights[k], theta)
    return RegimeMap(
        tree=tree,
        leaf_ids=leaf_ids,
        weights=weights,
        horizons_km=horizons_km,
        empty=~np.isin(np.arange(len(leaf_ids)), filled),
        pooled_curvature_floor=sum(
            pooled_floor_count(moments, members[k][0]) for k in filled
        ),
    )


def _median_horizon(
    ev: EvaluationDraws,
    members: tuple[np.ndarray, np.ndarray],
    weight: np.ndarray,
    theta: float,
) -> float:
    """Return the median horizon of the blend over a regime (steps).

    ``members`` holds the state and the draw of each run. The Kaplan-Meier
    estimate handles *censored* runs, which are still accurate at the cutoff.

    The result is NaN if the horizons are not ``1, 2, ...`` with no gap. The
    core cells (``fit_rules``) have the horizons ``1..H_max``, so there no
    regime is skipped.
    """
    if not np.array_equal(ev.horizons, np.arange(1, len(ev.horizons) + 1)):
        return float("nan")
    error = (
        weight * ev.cp_err[members]
        + (1 - weight) * ev.plp_err[members]
        - ev.verify_noise[members]
    )
    duration, event = realized_horizon(error, ev.horizons, theta)
    return kaplan_meier(duration, event, len(ev.horizons)).median()


def regime_regret(
    regime_map: RegimeMap,
    profile: np.ndarray,
    moments: EnsembleMoments,
    column: int,
) -> tuple[float, float]:
    """Return the mean abstraction regret and its ratio to the best single one.

    The *abstraction regret* is the extra error from the common weight of a
    regime instead of the best weight of the state. ``column`` is the index
    of the horizon.

    Returns
    -------
    tuple[float, float]
        The mean exact excess error ``V(w_k) - V(w*)`` (squared error units),
        Theorem P1(a). Then its ratio to the mean of
        ``min(E e_C^2, E e_P^2)`` (dimensionless). The minimum is the
        definition of the best single forecaster of a state, not a guard.
    """
    regime = regime_map.assign(profile)
    w_k = regime_map.weights[regime, column]  # (n, E)
    # Only the three second moments enter ``excess_mse``. Slice them to one
    # column.
    one_column = replace(
        moments,
        horizons=moments.horizons[column : column + 1],
        sq_cp=moments.sq_cp[:, column : column + 1],
        sq_plp=moments.sq_plp[:, column : column + 1],
        cross=moments.cross[:, column : column + 1],
    )
    regret = float(np.mean(excess_mse(one_column, w_k[:, :, None])))
    best = float(
        np.mean(np.minimum(moments.sq_cp[:, column], moments.sq_plp[:, column]))
    )
    return regret, regret / best
