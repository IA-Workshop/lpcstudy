"""Fit the allocation rules, which choose the blending weight ``w``.

``fit_rules`` learns every rule from the construction and calibration splits
of a cell. ``fit_regime_maps`` fits the regime trees of rule A5, and
``choose_regime_count`` selects the number of regimes.
"""

from __future__ import annotations

from collections.abc import Mapping

import numpy as np

from lpc.blend.constant import global_weight, pooled_floor_count
from lpc.blend.profile import ProfileProxies, deployable_profile
from lpc.blend.regimes import (
    RegimeMap,
    calibrate_regimes,
    constant_target_count,
    fit_regime_tree,
    regime_regret,
    state_horizon_target,
)
from lpc.blend.weight import oracle_weight
from lpc.randomness import make_rng
from lpcstudy.baselines.error_predictor import ErrorPredictor
from lpcstudy.cells.pooling import concat_evals, concat_moments
from lpcstudy.config import StudyConfig
from lpcstudy.counts.counters import fit_counters
from lpcstudy.evaluation.moments import EnsembleMoments
from lpcstudy.evaluation.scoring import EvaluationDraws
from lpcstudy.records import Cell, FittedRules, SplitData


def allocator_grid(config: StudyConfig) -> np.ndarray:
    """Return the horizons at which rule A3 is trained (steps).

    The grid is 1, ``H_max``, the evaluation horizons, and each multiple of
    one Lyapunov time up to ``H_max``, sorted and without duplicates.
    """
    lt = config.steps_per_lyapunov
    grid = {
        1,
        config.horizon_max,
        *config.eval_horizons,
        *range(lt, config.horizon_max + 1, lt),
    }
    return np.array(sorted(grid))


def fit_rules(cells: list[Cell], config: StudyConfig) -> FittedRules:
    """Fit the seed proxies and rules A2, A3 and A5 on the pooled core cells.

    Rule A2 is one global weight for each horizon. Rule A3 is a neural
    network that predicts the two errors. Rule A5 is a regression tree that
    puts the states into regimes, with one weight for each regime. The fit
    uses the construction split. Rule A5 also uses the calibration split.

    Parameters
    ----------
    cells : list[Cell]
        Core cells. A fit in one system uses one cell.
    config : StudyConfig
        Study configuration.

    Returns
    -------
    FittedRules
        The fitted rules, with the counters of the fit.
    """
    noise = cells[0].noise
    con = [c.splits["construction"] for c in cells]
    cal = [c.splits["calibration"] for c in cells]
    proxies = _fit_proxies(con, noise)
    moments = concat_moments([s.moments for s in con])
    global_weights = global_weight(moments)
    predictor = _fit_predictor(moments, cells[0], config)

    def profiles(splits: list[SplitData]) -> np.ndarray:
        """Return the deployable profile of all states of the splits."""
        lt = config.steps_per_lyapunov
        return np.concatenate(
            [deployable_profile(s.evals, proxies, noise, lt) for s in splits]
        )

    w_target = oracle_weight(moments)[:, config.reference_horizon - 1]
    t_target = np.log(
        state_horizon_target(moments, noise, config.primary_threshold)
    )
    regimes, chosen = fit_regime_maps(
        profiles(con),
        profiles(cal),
        w_target,
        t_target,
        concat_moments([s.moments for s in cal]),
        concat_evals([s.evals for s in cal]),
        global_weights,
        config,
    )
    return FittedRules(
        proxies=proxies,
        global_weights=global_weights,
        predictor=predictor,
        regimes=regimes,
        chosen_regimes=chosen,
        handled=fit_counters(
            regimes,
            chosen,
            pooled_floor_count(moments),
            constant_target_count(w_target, t_target),
        ),
    )


def _fit_proxies(splits: list[SplitData], noise: float) -> ProfileProxies:
    """Fit the proxies of the two seeds on the construction splits."""
    return ProfileProxies.fit(
        np.concatenate([s.evals.distance for s in splits]),
        np.concatenate([s.evals.est_nu for s in splits]),
        np.concatenate([s.moments.analog_seed for s in splits]),
        np.concatenate([s.moments.est_seed for s in splits]),
        noise,
    )


def _fit_predictor(
    moments: EnsembleMoments, cell: Cell, config: StudyConfig
) -> ErrorPredictor:
    """Train the error predictor of rule A3 on the kept draws.

    ``cell`` gives the noise level and the labels of the random stream.
    """
    return ErrorPredictor.fit(
        moments.kept["inputs"],
        moments.kept["cp_err"],
        moments.kept["plp_err"],
        allocator_grid(config),
        cell.noise,
        width=64,
        epochs=config.allocator_epochs,
        rng=make_rng(config.seed, cell.system, cell.ctx.embed_dim, "allocator"),
    )


def fit_regime_maps(
    con_profile: np.ndarray,
    cal_profile: np.ndarray,
    w_target: np.ndarray,
    t_target: np.ndarray,
    cal_moments: EnsembleMoments,
    cal_evals: EvaluationDraws,
    fallback: np.ndarray,
    config: StudyConfig,
) -> tuple[dict[int, RegimeMap], int]:
    """Fit and calibrate the rule A5 regime maps for each ``K``, choose ``K``.

    For each ``K`` of ``config.regime_counts``, the function fits one tree on
    the construction split, and sets the leaf weights on calibration.

    Parameters
    ----------
    con_profile, cal_profile : np.ndarray
        Deployable profiles of the two splits, shape ``(n, E, p)``: ``n``
        states, ``E`` draws, ``p`` coordinates.
    w_target, t_target : np.ndarray
        Tree targets of each construction state: ``w*(H_ref)`` and the log of
        the characteristic horizon.
    cal_moments, cal_evals : EnsembleMoments, EvaluationDraws
        Oracle moments and evaluation draws of the calibration split.
    fallback : np.ndarray
        Weights of an empty regime (rule A2), one for each horizon.
    """
    regimes: dict[int, RegimeMap] = {}
    for n_reg in config.regime_counts:
        tree = fit_regime_tree(
            con_profile, w_target, t_target, n_reg, config.seed
        )
        regimes[n_reg] = calibrate_regimes(
            tree,
            cal_profile,
            cal_moments,
            cal_evals,
            config.primary_threshold,
            fallback,
        )
    chosen = _choose_regimes(regimes, cal_profile, cal_moments, config)
    return regimes, chosen


def choose_regime_count(
    excess_by_count: Mapping[int, float], margin: float = 0.05
) -> int:
    """Choose the smallest ``K`` within ``margin`` of the best (v3, section 5).

    ``K`` is the number of regimes. A larger ``K`` always fits the calibration
    data a little better, so the rule takes the smallest ``K`` near the
    minimum. ``excess_by_count`` has the mean calibration excess error
    ``V(w_K) - V(w*)`` for each ``K`` (Theorem P1(a)), not a ratio to the
    better single forecaster. ``margin`` is relative.

    Raises
    ------
    ValueError
        If the mapping is empty, ``margin`` is negative, or a value is not
        finite or is negative.
    """
    if margin < 0.0:
        raise ValueError(f"margin must be >= 0, got {margin}")
    if not excess_by_count:
        raise ValueError("choose_regime_count needs at least one candidate K")
    values = {k: float(excess_by_count[k]) for k in sorted(excess_by_count)}
    for count, value in values.items():
        if not np.isfinite(value) or value < 0.0:
            raise ValueError(
                f"excess MSE for K={count} must be finite and >= 0, got {value}"
            )
    # The rule is excess_K <= (1 + margin) * min_K excess_K, on the unrounded
    # float64 values, with K in increasing order. A value at the edge counts
    # as inside. The test uses this expression, because with min = 1.0 it
    # gives 1.0 + 0.05 == 1.05 in float64. The other form,
    # excess - min <= margin * min, puts 1.05 against 1.0 outside. See
    # DEC-0008 A1 (boundary convention) in docs/agent/records/decisions.md.
    # The exact excess is not negative. A negative value is a defect, and
    # it would invert the margin, so the check above refuses it.
    minimum = min(values.values())
    return next(
        count
        for count, value in values.items()
        if value <= (1.0 + margin) * minimum
    )


def _choose_regimes(
    regimes: dict[int, RegimeMap],
    profile: np.ndarray,
    moments: EnsembleMoments,
    config: StudyConfig,
) -> int:
    """Choose ``K`` by the v3 rule on the calibration excess MSE at ``H_ref``.

    The candidates are the ``K`` of ``regimes`` up to
    ``config.regime_max_primary``. The function finds the horizon column by
    its value (``horizons == reference_horizon``). See ``choose_regime_count``
    for the rule.
    """
    column = int(np.nonzero(moments.horizons == config.reference_horizon)[0][0])
    excess = {
        k: regime_regret(regimes[k], profile, moments, column)[0]
        for k in sorted(regimes)
        if k <= config.regime_max_primary
    }
    return choose_regime_count(excess)
