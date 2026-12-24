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
    """Hold A5, a regression tree that puts profiles into regimes.

    The map is ``F_hat -> k -> (w_k(H), T_k)``. Each profile goes to one
    regime ``k``. Each regime has one weight per horizon and one median
    horizon.

    Attributes
    ----------
    tree : DecisionTreeRegressor
        Tree fitted on the construction split.
    leaf_ids : np.ndarray
        Leaf node IDs. Regime ``k`` is leaf ``leaf_ids[k]``.
    weights : np.ndarray
        Best regime weights from the calibration split, shape ``(K, nH)``
        (Theorem P3(a), proposal_and_methods_v3.md).
    horizons_km : np.ndarray
        Kaplan-Meier median horizon per regime (steps). NaN if the median is
        not reached.
    empty : np.ndarray or None
        Boolean, shape ``(K,)``. True where regime ``k`` had no calibration
        (state, draw). Its weights are then the ``fallback`` row (A2) and its
        Kaplan-Meier horizon is NaN (``empty_regime_fallback``). None for
        hand-built maps.
    pooled_curvature_floor : int
        Number of (regime, horizon) pools whose summed curvature was below
        the ``1e-300`` floor of :func:`regime_weight`. A nonzero value is a
        warning sign. 0 for hand-built maps.
    """

    tree: DecisionTreeRegressor
    leaf_ids: np.ndarray
    weights: np.ndarray
    horizons_km: np.ndarray
    empty: np.ndarray | None = None
    pooled_curvature_floor: int = 0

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

        The leaf IDs are ``tree.apply`` of each array, with ``(n, E, p)``
        flattened to ``(n E, p)`` in C order. They are joined in the given
        order and hashed as int64 by :func:`lpc.digests.index_digest`.
        A change of the leaf of one state, or of the array order, changes the
        digest. The function only reads the fitted tree. It uses no random
        number and changes neither the tree nor the profiles. It records the
        A5 leaf membership of the calibration and test states, so two runs
        can be compared.

        Parameters
        ----------
        *profiles : np.ndarray
            Profile arrays of shape ``(n, E, p)``, for example the calibration
            and then the test profiles.

        Returns
        -------
        str
            64 lowercase hexadecimal characters.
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
    greedily. The fit uses only the construction split.

    Parameters
    ----------
    profile : np.ndarray
        Profiles, shape ``(n, E, p)``.
    w_target : np.ndarray
        Best weight of each state at the reference horizon ``H_ref``, shape
        ``(n,)`` (dimensionless).
    log_t_target : np.ndarray
        Log characteristic horizon per state, shape ``(n,)``.
    n_regimes : int
        Number of leaves ``K``.
    seed : int
        Study seed. The seed of the tree comes from it.

    Returns
    -------
    DecisionTreeRegressor
        The fitted tree. Both targets are standardized, so they have equal
        importance.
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


def regime_weight(moments: EnsembleMoments, members: np.ndarray) -> np.ndarray:
    """Return the best common weight of a regime, per horizon.

    This is Theorem P3(a), proposal_and_methods_v3.md. The mean excess error
    over the members is ``sum_i c_i (w - u_i)^2 / n + const``. It is a
    strictly convex quadratic in ``w``, with ``b_i`` and ``c_i`` as in
    ``_pooled_sums`` and the unclipped optima ``u_i = b_i / c_i``. Its vertex
    is ``sum_i c_i u_i / sum_i c_i``. The minimizer on ``[0, 1]`` is the
    clipped vertex, ``w_S = clip(sum_i b_i / sum_i c_i, 0, 1)``: sum first,
    then clip. A ``c_i``-weighted mean of the clipped ``w*_i`` gives a
    different, wrong answer.

    The denominator keeps the ``1e-300`` floor of ``oracle_weight``. No
    per-state lower bound on ``c_i`` is claimed (see ``pooled_floor_count``).
    ``pooled_floor_count`` counts the pools where the floor binds. The output
    key is ``pooled_curvature_floor`` in the ``fitting`` block of
    ``handling``.

    Parameters
    ----------
    moments : EnsembleMoments
        Oracle moments of the states, arrays of shape ``(n, nH)``.
    members : np.ndarray
        State indices of the (state, draw) pairs of the regime, shape
        ``(m,)``. A state appears once per draw that falls in the regime.

    Returns
    -------
    np.ndarray
        Weights, shape ``(nH,)`` (dimensionless).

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

    The weight of each regime is its best weight (Theorem P3(a)). The median
    horizon comes from a Kaplan-Meier estimate. That estimate handles
    *censored* runs: runs that are still accurate at the cutoff.

    Parameters
    ----------
    tree : DecisionTreeRegressor
        Fitted tree.
    profile : np.ndarray
        Calibration profiles, shape ``(n, E, p)``, with ``p`` the number of
        profile columns of the tree.
    moments : EnsembleMoments
        Calibration oracle moments. Their horizons are ``ev.horizons``.
    ev : EvaluationDraws
        Calibration evaluation draws, for the realized horizons.
    theta : float
        Error tolerance of the regime horizons.
    fallback : np.ndarray
        Weights, shape ``(nH,)``, for a regime with no calibration states.

    Returns
    -------
    RegimeMap
        The calibrated regime map. ``empty`` marks the regimes that use
        ``fallback``, with a NaN Kaplan-Meier horizon.
        ``pooled_curvature_floor`` counts the floored pools. Neither changes
        a weight.

    Notes
    -----
    The Kaplan-Meier horizon is computed only if the horizons are
    ``1, 2, ...`` with no gap. This function sees only the core cells, whose
    horizons are ``1..H_max`` (``fit_rules``). Thus the branch always runs
    here, and no regime is skipped without a report.
    """
    leaf_ids = np.nonzero(tree.tree_.children_left == -1)[0]
    leaves = tree.apply(profile.reshape(-1, profile.shape[-1])).reshape(
        profile.shape[:2]
    )
    regime = np.searchsorted(leaf_ids, leaves)
    n_regimes = len(leaf_ids)
    weights = np.tile(fallback, (n_regimes, 1)).astype(float)
    horizons_km = np.full(n_regimes, np.nan)
    empty = np.zeros(n_regimes, dtype=bool)
    pooled_floor = 0
    for k in range(n_regimes):
        state_idx, draw_idx = np.nonzero(regime == k)
        if state_idx.size == 0:
            empty[k] = True
            continue
        pooled_floor += pooled_floor_count(moments, state_idx)
        weights[k] = regime_weight(moments, state_idx)
        if np.array_equal(ev.horizons, np.arange(1, len(ev.horizons) + 1)):
            err = (
                weights[k] * ev.cp_err[state_idx, draw_idx]
                + (1 - weights[k]) * ev.plp_err[state_idx, draw_idx]
                - ev.verify_noise[state_idx, draw_idx]
            )
            dur, event = realized_horizon(err, ev.horizons, theta)
            horizons_km[k] = kaplan_meier(dur, event, len(ev.horizons)).median()
    return RegimeMap(
        tree=tree,
        leaf_ids=leaf_ids,
        weights=weights,
        horizons_km=horizons_km,
        empty=empty,
        pooled_curvature_floor=pooled_floor,
    )


def regime_regret(
    regime_map: RegimeMap,
    profile: np.ndarray,
    moments: EnsembleMoments,
    column: int,
) -> tuple[float, float]:
    """Return the mean abstraction regret and its ratio to the best single one.

    The *abstraction regret* is the extra error from the common weight of a
    regime instead of the best weight of the state.

    Parameters
    ----------
    regime_map : RegimeMap
        Regime map.
    profile : np.ndarray
        Profiles, shape ``(n, E, p)``.
    moments : EnsembleMoments
        Oracle moments of the same states.
    column : int
        Index of the horizon column.

    Returns
    -------
    tuple[float, float]
        The mean exact excess error ``V(w_k) - V(w*)`` (squared error
        units), Theorem P1(a). It equals ``c (w_k - w*)^2`` only for states
        whose ``w*`` is not clipped. The second value is its ratio to the
        mean of ``min(E e_C^2, E e_P^2)`` (dimensionless). The minimum is
        the definition of the best single forecaster of a state, not a
        guard.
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
