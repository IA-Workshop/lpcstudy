"""Hypotheses H3a to H3c: predictability regimes.

H3a compares the realized horizons of neighboring regimes, H3b the features
that the regime trees use, and H3c the cost of a regime weight (A5) against
the closed form (A4). H3c is a primary endpoint. H3a has no equivalence
margin, so its verdict is only ``pass`` or ``inconclusive`` (DEC-0008 A3). See
:mod:`lpcstudy.criteria` for the result format.
"""

from __future__ import annotations

import numpy as np
from sklearn.tree import DecisionTreeRegressor

from .allocation import deployable_profile, regime_regret, state_horizon_target
from .config import StudyConfig
from .criteria import (
    PRIMARY_LEVEL,
    PROFILE_NAMES,
    _combined_decision,
    _decision,
    _finite_or_none,
)
from .data import make_rng, sklearn_seed
from .identifiers import check_keys
from .oracle import curvature, oracle_weight
from .records import Cell, FittedRules, RuleScores
from .statistics import (
    MIN_STATES,
    bootstrap_values,
    criterion_verdict,
    endpoint_mc_error,
    holm_adjust,
    logrank_parts,
    logrank_test,
    percentile_interval,
)

H3B_LEAVES = 8
"""Fixed number of leaves of each H3b tree.

See DEC-0008 A3 (verdict guards) in docs/agent/records/decisions.md.
"""


H3A_ALPHA = 0.01
"""Bound on each Holm-adjusted log-rank p of H3a (v3, section 2).

Each adjusted p must be less than this value (dimensionless).
"""


H3C_BOUND = 1.05
"""Bound on the upper end of the H3c MSE ratio (closed, dimensionless)."""


def h3a_logrank(
    first_regime: np.ndarray,
    durations: np.ndarray,
    events: np.ndarray,
    horizons_km: np.ndarray,
    horizon_target: np.ndarray,
    lt: int,
    chosen_k: int,
) -> dict:
    """Test H3a, "regimes separate forecast horizons" (v3, section 2).

    The states are put in regimes. A log-rank test compares the time to
    failure (the realized horizon) of two groups, with censored runs. The
    test covers many pairs, so Holm's step-down method adjusts the p-values.
    There is one observation per state, the first evaluation draw. The caller
    gives the regime, realized horizon and event flag of that draw, so the
    test does not treat repeated draws of a state as independent.

    The regimes are in the order of their Kaplan-Meier median horizon, with
    ``np.argsort(kind="stable")``. A NaN median (not reached) maps to
    infinity, so it comes last, and ``n_km_not_reached`` counts these
    regimes. A tie goes in regime-index order, so the pairs do not depend on
    the CPU. The family is all ``K_real - 1`` consecutive pairs.

    A pair with an empty regime or a zero log-rank variance
    (``logrank_parts``) is not computed. Its raw p is None, and it enters the
    Holm family at p = 1 (conservative). There is no minimum of states for
    each regime. The full sample of test states needs at least
    ``MIN_STATES`` = 50, else the result is inconclusive with the reason
    ``"n_states < 50"``. ``pass`` needs each pair computed and each adjusted
    p < 0.01 (strict). No equivalence margin is set, so H3a cannot fail. Each
    other result is inconclusive, with the reason. Fewer than two regimes give
    no pair, and the result is inconclusive. See DEC-0008 A3 (verdict guards)
    in docs/agent/records/decisions.md.

    Parameters
    ----------
    first_regime : np.ndarray
        Regime index of each test state at the first draw, shape ``(n,)``.
    durations, events : np.ndarray
        Realized horizon (steps) and event flag of the A5 rule at that draw,
        shape ``(n,)``.
    horizons_km : np.ndarray
        Kaplan-Meier median horizon of each regime (steps), shape
        ``(K_real,)``.
    horizon_target : np.ndarray
        Characteristic horizon of each state (steps), shape ``(n,)``, for the
        reported spread.
    lt : int
        Steps per Lyapunov time.
    chosen_k : int
        The number of regimes that the K rule chose.

    Returns
    -------
    dict
        ``chosen_K``, ``pairs`` (regime indices, in test order),
        ``logrank_p_raw`` (None if not computed), ``logrank_p_holm``,
        ``n_per_regime``, ``n_events_per_regime``,
        ``n_censored_per_regime``, ``n_km_not_reached``, ``n_empty_regimes``,
        ``n_degenerate_pairs``, ``iqr_lt``, ``iqr_lt_mean``, ``threshold``,
        ``verdict``, ``reason`` and ``pass``.

    Notes
    -----
    The counts for each regime are in regime-index order, on the same
    first-draw states and event flags as the test. Events plus censored runs
    equal ``n_per_regime``. They are reported beside the p-values, because the
    test sets no minimum for each regime, and a regime with one event can give
    an extreme p. They enter no decision. ``n_empty_regimes`` counts the
    regimes with no test state. It is independent of ``n_km_not_reached``,
    which counts the regimes with a Kaplan-Meier median (from the calibration
    split) that is not reached. ``n_degenerate_pairs`` counts the pairs with a
    log-rank variance of 0, which are not computed. ``logrank_test`` would
    return p = 1 for them. A pair with an empty regime is not in this count.
    ``iqr_lt`` is the interquartile range of the characteristic horizon of
    each regime, in Lyapunov times (None for fewer than 2 states).
    ``iqr_lt_mean`` is their mean, weighted by regime size (the old
    ``mean_iqr_lyapunov``, None if no regime has 2 states).
    """
    n_regimes = len(horizons_km)
    members = [first_regime == k for k in range(n_regimes)]
    counts = [int(np.sum(m)) for m in members]
    # The events and the censored states of each regime, reported beside the
    # p-values. Only reported: no code below uses them.
    events_per_regime = [int(np.count_nonzero(events[m])) for m in members]
    iqr, iqr_mean = _regime_spread(horizon_target / lt, members)
    order = np.argsort(np.nan_to_num(horizons_km, nan=np.inf), kind="stable")
    pairs = [(int(a), int(b)) for a, b in zip(order[:-1], order[1:])]
    tests = [_pair_logrank(durations, events, members, pair) for pair in pairs]
    raw = [p for p, _ in tests]
    why = [
        f"pair ({a}, {b}): {cause}"
        for (a, b), (_, cause) in zip(pairs, tests)
        if cause is not None
    ]
    adjusted = (
        holm_adjust([1.0 if p is None else p for p in raw]) if pairs else []
    )
    verdict, reason = _h3a_verdict(len(first_regime), adjusted, why)
    return {
        "chosen_K": chosen_k,
        "pairs": [list(pair) for pair in pairs],
        "logrank_p_raw": raw,
        "logrank_p_holm": adjusted,
        "n_per_regime": counts,
        "n_events_per_regime": events_per_regime,
        "n_censored_per_regime": [
            c - e for c, e in zip(counts, events_per_regime)
        ],
        "n_km_not_reached": int(np.isnan(horizons_km).sum()),
        "n_empty_regimes": counts.count(0),
        "n_degenerate_pairs": sum(cause == ZERO_VARIANCE for _, cause in tests),
        "iqr_lt": iqr,
        "iqr_lt_mean": iqr_mean,
        "threshold": (
            "all Holm-adjusted log-rank p between consecutive regimes < "
            f"{H3A_ALPHA}"
        ),
        **_decision(verdict, reason),
    }


def _regime_spread(
    horizons: np.ndarray, members: list[np.ndarray]
) -> tuple[list[float | None], float | None]:
    """Return the interquartile range per regime and its weighted mean.

    ``horizons`` are in Lyapunov times. A regime below two states has no range,
    and the weights of the mean are the regime sizes.
    """
    iqr: list[float | None] = []
    for m in members:
        if m.sum() >= 2:
            q75, q25 = np.percentile(horizons[m], [75, 25])
            iqr.append(float(q75 - q25))
        else:
            iqr.append(None)
    spread = [(v, int(m.sum())) for v, m in zip(iqr, members) if v is not None]
    if not spread:
        return iqr, None
    values, weights = zip(*spread)
    return iqr, float(np.average(values, weights=weights))


ZERO_VARIANCE = "zero log-rank variance"


def _pair_logrank(
    durations: np.ndarray,
    events: np.ndarray,
    members: list[np.ndarray],
    pair: tuple[int, int],
) -> tuple[float | None, str | None]:
    """Return the log-rank p of two regimes, or None and why there is none."""
    in_a, in_b = (members[k] for k in pair)
    if not (in_a.any() and in_b.any()):
        return None, "empty regime"
    groups = (durations[in_a], events[in_a], durations[in_b], events[in_b])
    if logrank_parts(*groups)[1] <= 0:
        return None, ZERO_VARIANCE
    return logrank_test(*groups), None


def _h3a_verdict(
    n_states: int, adjusted: list[float], why: list[str]
) -> tuple[str, str | None]:
    """Return the H3a verdict and its reason (H3a cannot fail; DEC-0008 A3).

    ``adjusted`` are the Holm-adjusted p values and ``why`` names each pair
    that was not computed.
    """
    # The full-sample minimum of DEC-0008 A3 (DEC-0011 O1).
    if n_states < MIN_STATES:
        return "inconclusive", f"n_states < {MIN_STATES}"
    if not adjusted:
        return "inconclusive", "fewer than two regimes: no pair to test"
    if why:
        return "inconclusive", "; ".join(why)
    if max(adjusted) < H3A_ALPHA:
        return "pass", None
    return "inconclusive", (
        f"largest Holm-adjusted p {max(adjusted):.3g} >= {H3A_ALPHA}"
    )


def _h3b_trees(
    seed: int,
) -> tuple[DecisionTreeRegressor, DecisionTreeRegressor]:
    """Return the weight tree and the horizon tree of H3b, each with 8 leaves.

    ``max_leaf_nodes = 8`` is fixed, so the estimand does not depend on the
    number of regimes K that the data choose. See DEC-0008 A3 (verdict guards)
    in docs/agent/records/decisions.md.

    Parameters
    ----------
    seed : int
        Master seed.

    Returns
    -------
    tuple of DecisionTreeRegressor
        The weight tree and the horizon tree, not fitted.
    """
    return (
        DecisionTreeRegressor(
            max_leaf_nodes=H3B_LEAVES,
            random_state=sklearn_seed(seed, "h3b-weight-tree"),
        ),
        DecisionTreeRegressor(
            max_leaf_nodes=H3B_LEAVES,
            random_state=sklearn_seed(seed, "h3b-horizon-tree"),
        ),
    )


def _state_rows(idx: np.ndarray, n_draws: int) -> np.ndarray:
    """Return the rows of the flat ``(n * E, p)`` profile of the states ``idx``.

    State ``i`` has the rows ``i * E, ..., i * E + E - 1``: all of its ``E``
    draws. The rows of ``idx`` are concatenated in the order of ``idx``, so a
    resample keeps the draws of a state together.

    Parameters
    ----------
    idx : np.ndarray
        State indices.
    n_draws : int
        Number of draws ``E`` of each state.

    Returns
    -------
    np.ndarray
        Row indices, shape ``(len(idx) * E,)``.
    """
    return (idx[:, None] * n_draws + np.arange(n_draws)).ravel()


def h3b_importances(
    con_profile: np.ndarray,
    w_target: np.ndarray,
    curvature_ref: np.ndarray,
    t_target: np.ndarray,
    config: StudyConfig,
    system: str,
) -> dict:
    """Test H3b, "instability sets the horizon, not the weight" (v3, section 2).

    A regression tree splits the states into groups at thresholds of the
    profile columns. The *impurity importance* of a column is its share of the
    total error reduction of the splits. H3b requires that ``Lambda_tilde`` is
    important for the horizon, but not for the weight. Two trees with
    ``max_leaf_nodes = 8`` fit the deployable profiles of the construction
    states. The fixed count keeps the estimand independent of K. The weight
    tree fits ``w*(H_ref)`` with the curvature ``c`` at ``H_ref`` as the sample
    weight (the curvature-weighted regret of Theorem P3(a),
    proposal_and_methods_v3.md). The horizon tree fits ``ln T``, with no
    weights. The ``E`` draws of a state share its target. The point estimate
    is the fit on all data. See DEC-0008 A3 (verdict guards) in
    docs/agent/records/decisions.md.

    The interval is a moving-block bootstrap of the construction states, at
    95 %, with ``make_rng(config.seed, system, "h3b-bootstrap")``. All draws of
    a state stay together, and each resample fits both trees again, with the
    curvature of the resampled rows. The intervals are percentile intervals.
    The importances are in [0, 1], and under the hypothesis the weight
    importance is at the bound 0, where a basic interval is anti-conservative.
    The intervals take the fitted proxies as fixed. Their coverage is not
    sure, because the split column can change between resamples. For this
    reason, the result gives ``stability``. The parts are:

    * ``weight_lambda``: the importance of ``Lambda_tilde`` in the weight
      tree. It passes if and only if the interval is in [0, 0.2).
    * ``D``: ``imp_t(Lambda_tilde)`` minus the largest ``imp_t`` of the other
      columns, from the joint importance vector of each resample. It passes if
      and only if the lower bound is above 0 (strict).
    * ``stability``: the fraction of the ``B`` resamples with ``D > 0``
      (strict). A failed resample and ``D = 0`` count as "not first".

    A tree with one leaf has no split. Its importances are 0/0, so they cannot
    be computed, and they are not zero. ``tree_.n_leaves == 1`` finds such a
    fit. In a resample, the failure rule applies. A degenerate fit on all data
    makes that part inconclusive. ``pass`` needs both parts to pass.

    Parameters
    ----------
    con_profile : np.ndarray
        Deployable profile of the construction states, shape ``(n, E, 4)``
        for ``n`` states and ``E`` draws, in time order.
    w_target, curvature_ref, t_target : np.ndarray
        ``w*(H_ref)`` (dimensionless), the curvature ``c`` at ``H_ref``
        (squared error units) and ``ln T`` (log of steps) of each state,
        shape ``(n,)``.
    config : StudyConfig
        Study configuration: seed and bootstrap settings.
    system : str
        System name, a label of the bootstrap generator.

    Returns
    -------
    dict
        ``weight_lambda``, ``D``, ``stability``, ``weight_tree_importance``
        and ``horizon_tree_importance`` (vectors of the fit on all data, keyed
        by column, None if degenerate), ``degenerate_fits``,
        ``nan_resamples``, ``n_states``, ``n_resamples``, ``max_leaf_nodes``,
        ``threshold``, ``verdict``, ``reason`` and ``pass``.

    Raises
    ------
    ValueError
        If the shapes disagree, or the profile does not have
        ``len(PROFILE_NAMES)`` columns.
    """
    n_states, n_draws, n_coords = con_profile.shape
    if n_coords != len(PROFILE_NAMES) or any(
        a.shape != (n_states,) for a in (w_target, curvature_ref, t_target)
    ):
        raise ValueError(
            f"H3b needs a profile (n, E, {len(PROFILE_NAMES)}) and three (n,) "
            f"targets; got {con_profile.shape}, {w_target.shape}, "
            f"{curvature_ref.shape}, {t_target.shape}"
        )
    lam = PROFILE_NAMES.index("lambda_tilde")
    others = np.array([j for j in range(n_coords) if j != lam])

    def importances(idx: np.ndarray) -> np.ndarray:
        """Return the importances of the two trees fit on ``idx``."""
        return _tree_importances(
            con_profile, w_target, curvature_ref, t_target, idx, config
        )

    point, values = bootstrap_values(
        importances,
        n_states,
        config.bootstrap_resamples,
        config.bootstrap_block,
        make_rng(config.seed, system, "h3b-bootstrap"),
    )
    imp_w, imp_t = point[:n_coords], point[n_coords:]
    d_values = values[:, n_coords + lam] - values[:, n_coords + others].max(
        axis=1
    )
    d_point = imp_t[lam] - imp_t[others].max()
    w_lo, w_hi, w_failed = percentile_interval(values[:, lam], 0.95)
    d_lo, d_hi, d_failed = percentile_interval(d_values, 0.95)
    degenerate_point = {
        "weight_tree": bool(np.isnan(imp_w).all()),
        "horizon_tree": bool(np.isnan(imp_t).all()),
    }
    parts = {
        "weight_lambda": _named_degeneracy(
            criterion_verdict(
                imp_w[lam],
                w_lo,
                w_hi,
                (0.0, 0.2),
                (True, False),
                n_states=n_states,
            ),
            "weight_tree",
            degenerate_point,
        ),
        "D": _named_degeneracy(
            criterion_verdict(
                d_point,
                d_lo,
                d_hi,
                (0.0, np.inf),
                (False, True),
                n_states=n_states,
            ),
            "horizon_tree",
            degenerate_point,
        ),
    }
    stability = (
        float(np.count_nonzero(d_values > 0.0) / len(d_values))
        if len(d_values)
        else None
    )
    out = {
        "weight_lambda": {
            "importance": _finite_or_none(imp_w[lam]),
            "ci": [w_lo, w_hi],
            "level": 0.95,
            "band": [0.0, 0.2],
            "n_failed_resamples": w_failed,
            **_decision(*parts["weight_lambda"]),
        },
        "D": {
            "value": _finite_or_none(d_point),
            "ci": [d_lo, d_hi],
            "level": 0.95,
            "n_failed_resamples": d_failed,
            **_decision(*parts["D"]),
        },
        "stability": stability,
        "weight_tree_importance": {
            n: _finite_or_none(v) for n, v in zip(PROFILE_NAMES, imp_w)
        },
        "horizon_tree_importance": {
            n: _finite_or_none(v) for n, v in zip(PROFILE_NAMES, imp_t)
        },
        "degenerate_fits": {
            "weight_tree": int(
                np.isnan(values[:, :n_coords]).any(axis=1).sum()
            ),
            "horizon_tree": int(
                np.isnan(values[:, n_coords:]).any(axis=1).sum()
            ),
            "full_data": degenerate_point,
        },
        "nan_resamples": int(np.isnan(values).any(axis=1).sum()),
        "n_states": int(n_states),
        "n_resamples": int(len(values)),
        "max_leaf_nodes": H3B_LEAVES,
        "threshold": (
            "weight tree: Lambda_tilde importance interval inside [0, 0.2); "
            "horizon tree: D = importance(Lambda_tilde) - max(other "
            "importances) lower bound > 0"
        ),
    }
    out.update(_combined_decision(parts))
    return out


def _tree_importances(
    profile: np.ndarray,
    w_target: np.ndarray,
    curvature: np.ndarray,
    t_target: np.ndarray,
    idx: np.ndarray,
    config: StudyConfig,
) -> np.ndarray:
    """Fit both H3b trees on the states ``idx`` and join their importances.

    A tree with a single leaf has no importance (0/0): its entries are NaN.
    """
    n_draws, n_coords = profile.shape[1:]
    x = profile.reshape(-1, n_coords)[_state_rows(idx, n_draws)]
    tree_w, tree_t = _h3b_trees(config.seed)
    tree_w.fit(
        x,
        np.repeat(w_target[idx], n_draws),
        sample_weight=np.repeat(curvature[idx], n_draws),
    )
    tree_t.fit(x, np.repeat(t_target[idx], n_draws))
    return np.concatenate(
        [
            (
                tree.feature_importances_
                if tree.tree_.n_leaves > 1
                else np.full(n_coords, np.nan)
            )
            for tree in (tree_w, tree_t)
        ]
    )


def _named_degeneracy(
    decision: tuple[str, str | None], tree: str, degenerate: dict[str, bool]
) -> tuple[str, str | None]:
    """Name the single-leaf tree in the reason of a part it made undefined."""
    verdict, reason = decision
    if reason == "not computable" and degenerate[tree]:
        reason = (
            f"not computable: degenerate full-data fit ({tree} has a "
            "single leaf)"
        )
    return verdict, reason


def h3c_ratio(
    a5_state_mse: np.ndarray,
    a4_state_mse: np.ndarray,
    config: StudyConfig,
    system: str,
) -> dict:
    """Test H3c (primary): the cost of regimes, ``mean(A5) / mean(A4)``.

    H3c is "A few regimes cost almost nothing against the closed form" (v3,
    section 2). A5 uses the discrete regimes, and A4 uses the closed-form
    weights. The statistic, at ``H_ref``, is a ratio of means. The numerator
    and the denominator use the same block index array, so the ratio is
    paired on states. The level is ``1 - 0.05/3``, and the generator is
    ``make_rng(config.seed, system, "h3c-ratio")``. It passes if and only if
    the upper bound is at most 1.05 (closed). The failure rule applies. The
    interval takes the fitted A4 and A5 as fixed.

    Parameters
    ----------
    a5_state_mse, a4_state_mse : np.ndarray
        Realized squared error of each state at ``H_ref`` for A5 and A4, shape
        ``(n,)`` (squared error units).
    config : StudyConfig
        Study configuration.
    system : str
        System name, a label of the bootstrap generator.

    Returns
    -------
    dict
        ``A5_over_A4_mse``, ``ci``, ``ci_mc_se``, ``level``, ``n_states``,
        ``n_failed_resamples``, ``threshold``, ``verdict``, ``reason`` and
        ``pass``.

    Raises
    ------
    ValueError
        If the two arrays are not 1-D with the same shape.
    """
    if a5_state_mse.shape != a4_state_mse.shape or a5_state_mse.ndim != 1:
        raise ValueError(
            "need two (n,) arrays; "
            f"got {a5_state_mse.shape}, {a4_state_mse.shape}"
        )
    # The body of block_bootstrap_counted (same seed, bit for bit the same),
    # to keep the resample values for ci_mc_se.
    point, values = bootstrap_values(
        lambda idx: float(a5_state_mse[idx].mean() / a4_state_mse[idx].mean()),
        len(a5_state_mse),
        config.bootstrap_resamples,
        config.bootstrap_block,
        make_rng(config.seed, system, "h3c-ratio"),
    )
    lower, upper, n_failed = percentile_interval(values, PRIMARY_LEVEL)
    verdict, reason = criterion_verdict(
        float(point),
        lower,
        upper,
        (-np.inf, H3C_BOUND),
        (True, True),
        n_states=len(a5_state_mse),
    )
    return {
        "A5_over_A4_mse": _finite_or_none(float(point)),
        "ci": [lower, upper],
        "ci_mc_se": list(
            endpoint_mc_error(values, PRIMARY_LEVEL)
        ),
        "level": PRIMARY_LEVEL,
        "n_states": int(len(a5_state_mse)),
        "n_failed_resamples": n_failed,
        "threshold": H3C_BOUND,
        **_decision(verdict, reason),
    }


def h3_regimes(
    cell: Cell,
    rules: FittedRules,
    scores: dict[str, RuleScores],
    config: StudyConfig,
) -> dict:
    """Test H3a to H3c and give the regime curve.

    The three tests are sufficiency, structure and the cost of regimes.

    Parameters
    ----------
    cell : Cell
        Core cell.
    rules : FittedRules
        Fitted rules, with the regime maps.
    scores : dict[str, RuleScores]
        Test scores, for H3a and H3c.
    config : StudyConfig
        Study configuration.

    Returns
    -------
    dict
        Results of H3a (:func:`h3a_logrank`), H3b (:func:`h3b_importances`)
        and H3c (:func:`h3c_ratio`), and the reported ``regime_curve``: the
        regret ratio and the realized number of regimes for each requested
        ``K``.
    """
    test = cell.splits["test"]
    m, ev = test.moments, test.evals
    col = config.reference_horizon - 1
    lt = config.steps_per_lyapunov
    profile = deployable_profile(ev, rules.proxies, cell.noise, lt)
    curve = {
        k: regime_regret(rmap, profile, m, col)[1]
        for k, rmap in rules.regimes.items()
    }
    realized = {k: rmap.n_regimes for k, rmap in rules.regimes.items()}

    chosen = rules.chosen_regimes
    rmap = rules.regimes[chosen]
    regime = rmap.assign(profile)
    t_state = state_horizon_target(m, cell.noise, config.primary_threshold)
    a5 = scores["A5"]
    h3a = h3a_logrank(
        regime[:, 0],
        a5.durations[:, 0],
        a5.events[:, 0],
        rmap.horizons_km,
        t_state,
        lt,
        chosen,
    )

    regime_curve = {
        "regret_ratio_by_K": {str(k): v for k, v in curve.items()},
        "realized_K": {str(k): v for k, v in realized.items()},
    }

    con = cell.splits["construction"]
    con_profile = deployable_profile(con.evals, rules.proxies, cell.noise, lt)
    h3b = h3b_importances(
        con_profile,
        oracle_weight(con.moments)[:, col],
        curvature(con.moments)[:, col],
        np.log(
            state_horizon_target(
                con.moments, cell.noise, config.primary_threshold
            )
        ),
        config,
        cell.system,
    )

    h3c = h3c_ratio(
        scores["A5"].state_mse_ref,
        scores["A4"].state_mse_ref,
        config,
        cell.system,
    )
    out = {"H3a": h3a, "H3b": h3b, "H3c": h3c, "regime_curve": regime_curve}
    check_keys(out)
    return out
