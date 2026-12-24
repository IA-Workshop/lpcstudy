"""Test H2a: the starting errors set the weight, and instability does not."""

from __future__ import annotations

import numpy as np

from lpc.blend.weight import oracle_weight
from lpc.randomness import make_rng
from lpcstudy.config import StudyConfig
from lpcstudy.hypotheses.criteria import (
    PRIMARY_LEVEL,
    interval_block,
    masked_logit,
)
from lpcstudy.records import Cell
from lpcstudy.statistics.bootstrap import bootstrap_values
from lpcstudy.statistics.correlation import partial_correlation, spearman
from lpcstudy.statistics.intervals import endpoint_mc_error
from lpcstudy.statistics.verdicts import combine_verdicts, criterion_verdict

# Research question 2 (RQ2, "decision", v3, section 2): does an allocation
# from the conditions beat simple alternatives?
H2A_RANGE_BAND = (-np.inf, 0.1)
"""H2a part (i) band: the interval must be below 0.1, open edge.

The statistic is the median range of ``w*`` (dimensionless).
"""


H2A_PARTIAL_BAND = (-0.1, 0.1)
"""H2a part (ii) band: each interval must be inside this open band.

The statistic is a partial correlation (dimensionless).
"""


def quadratic_controls(seeds: np.ndarray) -> np.ndarray:
    """Return the controls ``[x1, x2, x1^2, x2^2, x1 x2]`` of the seeds.

    Here ``x = (ln(eps_s / rho), ln(delta / rho))``, centered on the mean of
    the given rows. See DEC-0008 A4 (definitions) in
    docs/agent/records/decisions.md. The centering does not change the span
    of ``[1, Q]``, because a translated polynomial of degree 2 is a
    polynomial of degree 2. Thus a partial correlation does not depend on
    it. The centering only
    improves the condition of the least-squares design.
    ``partial_correlation`` adds the intercept.

    Parameters
    ----------
    seeds : np.ndarray
        ``ln(eps_s / rho)`` and ``ln(delta / rho)``, shape ``(n, 2)``
        (dimensionless).

    Returns
    -------
    np.ndarray
        Controls, shape ``(n, 5)`` (dimensionless).

    Raises
    ------
    ValueError
        If ``seeds`` does not have the shape ``(n, 2)`` or has a non-finite
        entry.
    """
    x = np.asarray(seeds, dtype=float)
    if x.ndim != 2 or x.shape[1] != 2 or not np.all(np.isfinite(x)):
        raise ValueError(
            f"seeds must be a finite (n, 2) array; got shape {x.shape}"
        )
    x = x - x.mean(axis=0)
    return np.column_stack(
        [x[:, 0], x[:, 1], x[:, 0] ** 2, x[:, 1] ** 2, x[:, 0] * x[:, 1]]
    )


def _partial_corr(
    target: np.ndarray, variable: np.ndarray, controls: np.ndarray
) -> float:
    """Return the partial correlation of ``target`` and ``variable``.

    The partial correlation is given ``controls``. The value is NaN if it is
    not defined: a constant target or variable on the given rows (an
    indicator with one class in a resample), or too few rows for the
    least-squares fit. The bootstrap of the caller counts a non-finite value
    as a failed resample. This function replaces no value.

    Parameters
    ----------
    target, variable : np.ndarray
        The two variables, shape ``(n,)``.
    controls : np.ndarray
        Controls, shape ``(n, c)`` for ``c`` controls.

    Returns
    -------
    float
        The partial correlation (dimensionless).
    """
    if (
        target.size <= controls.shape[1] + 2
        or np.ptp(target) == 0.0
        or np.ptp(variable) == 0.0
    ):
        return float("nan")
    with np.errstate(invalid="ignore", divide="ignore"):
        return partial_correlation(target, variable, controls)


def h2a_initial_segments(
    w_cols: np.ndarray,
    small: np.ndarray,
    horizon_labels: list[str],
    *,
    n_resamples: int,
    block: int,
    seed: int | np.random.Generator,
    level: float = PRIMARY_LEVEL,
) -> dict:
    """Return H2a part (i): the median range of ``w*`` over the first horizons.

    Let ``L`` be the number of leading horizons at which both root-mean-square
    errors are small (the linear regime). A state is eligible if and only if
    ``L >= 2``. Its range (maximum minus minimum of ``w*``) is over the first
    ``L`` horizons. The statistic is the median of the ranges of the eligible
    states. See DEC-0008 A4 (definitions) in docs/agent/records/decisions.md.
    The block bootstrap is over all states in time order, at ``level``. Each
    resample evaluates the eligibility again. The complete-case version (``L``
    equal to all horizons) is a sensitivity, with its interval from the same
    resamples and no verdict. The failure rule applies: an empty eligible set
    gives a non-finite resample.

    The verdict is ``criterion_verdict`` for the band ``(-inf, 0.1)``, with
    the upper edge open. It passes if and only if the upper bound is less than
    0.1. It fails if and only if the lower bound is at least 0.1. It is
    inconclusive for fewer than 50 eligible states.

    Parameters
    ----------
    w_cols : np.ndarray
        Weights ``w*``, shape ``(n, k)``, at the ``k`` horizons of at least 1
        Lyapunov time (LT), in time order (dimensionless).
    small : np.ndarray
        Boolean, shape ``(n, k)``. True if both root-mean-square errors are at
        most ``linear_regime_rms``.
    horizon_labels : list[str]
        Labels of the ``k`` horizons (LT) for the span keys, for example
        ``["1", "2", "4"]``.
    n_resamples, block : int
        Number of resamples and block length (states).
    seed : int or np.random.Generator
        Randomness of the resample indices.
    level : float, optional
        Confidence level (``1 - 0.05/3``).

    Returns
    -------
    dict
        ``median_range``, ``range_ci``, ``ci_mc_se``,
        ``range_n_failed_resamples``, ``n_eligible_states``,
        ``n_excluded_states``, ``n_noncontiguous_states``, ``range_by_span``,
        ``complete_case``, ``part_i_verdict`` and ``part_i_reason``.
        ``n_noncontiguous_states`` counts the states with at least two small
        horizons that are not an initial segment. ``range_by_span`` gives the
        median and the count of the states for each value of ``L``.

    Raises
    ------
    ValueError
        If the arrays disagree in shape, there are fewer than two horizons, or
        ``w_cols`` is not finite.
    """
    w_arr = np.asarray(w_cols, dtype=float)
    ok = np.asarray(small, dtype=bool)
    n_states, n_cols = w_arr.shape
    if ok.shape != w_arr.shape or len(horizon_labels) != n_cols or n_cols < 2:
        raise ValueError(
            "w_cols and small must share a shape (n, k) with k >= 2 "
            "and one label per horizon"
        )
    if not np.all(np.isfinite(w_arr)):
        raise ValueError("w_cols holds non-finite weights")
    leading = np.cumprod(ok, axis=1).astype(bool)
    length = leading.sum(axis=1)
    eligible = length >= 2
    complete = length == n_cols
    high = np.where(leading, w_arr, -np.inf).max(axis=1)
    low = np.where(leading, w_arr, np.inf).min(axis=1)
    spread = np.where(eligible, high - low, np.nan)

    def median_of(rows: np.ndarray) -> float:
        """Return the median range of the states ``rows``, or NaN."""
        return float(np.median(spread[rows])) if rows.size else float("nan")

    def stat(idx: np.ndarray) -> np.ndarray:
        """Return the eligible and complete-case medians of one resample."""
        return np.array(
            [median_of(idx[eligible[idx]]), median_of(idx[complete[idx]])]
        )

    point, values = bootstrap_values(stat, n_states, n_resamples, block, seed)
    interval, n_failed = interval_block(values[:, 0], level)
    interval_cc, n_failed_cc = interval_block(values[:, 1], level)
    n_eligible = int(eligible.sum())
    verdict, reason = criterion_verdict(
        float(point[0]),
        interval[0],
        interval[1],
        H2A_RANGE_BAND,
        (True, False),
        n_states=n_eligible,
    )
    by_span = {}
    for span in range(2, n_cols + 1):
        rows = np.flatnonzero(length == span)
        by_span["-".join(horizon_labels[:span])] = {
            "median": median_of(rows),
            "n_states": int(rows.size),
        }
    admitted_before = ok.sum(axis=1) >= 2
    return {
        "median_range": float(point[0]),
        "range_ci": interval,
        "ci_mc_se": list(endpoint_mc_error(values[:, 0], level)),
        "range_n_failed_resamples": n_failed,
        "n_eligible_states": n_eligible,
        "n_excluded_states": int(n_states - n_eligible),
        "n_noncontiguous_states": int(
            (admitted_before & (ok.sum(axis=1) != length)).sum()
        ),
        "range_by_span": by_span,
        "complete_case": {
            "median_range": float(point[1]),
            "range_ci": interval_cc,
            "n_failed_resamples": n_failed_cc,
            "n_states": int(complete.sum()),
        },
        "part_i_verdict": verdict,
        "part_i_reason": reason,
    }


def h2a_part_ii(
    w_ref: np.ndarray,
    growth_scaled: np.ndarray,
    seeds: np.ndarray,
    *,
    n_resamples: int,
    block: int,
    seed: int | np.random.Generator,
    level: float = PRIMARY_LEVEL,
) -> dict:
    """Return H2a part (ii): does the weight depend on instability, given seeds?

    ``w*`` is the oracle weight at ``H_ref``, in ``[0, 1]``, with no clip
    constant. The controls are ``Q(x) = [x1, x2, x1^2, x2^2, x1 x2]``, with
    ``x = (ln(eps_s/rho), ln(delta/rho))``. A *partial correlation* is the
    correlation of two variables after the part that the controls explain is
    removed from both. See DEC-0008 A4 (definitions) in
    docs/agent/records/decisions.md. The parts are:

    * (ii-a) the partial correlation of ``1{w* = 0}`` with ``Lambda_tilde``
      given ``Q``, over all states,
    * (ii-b) the same for ``logit w*``, over the states with ``0 < w* < 1``,
    * (ii-c) the same for ``1{w* = 1}`` over all states. This part is added
      only if ``w* = 1`` in strictly more than 5 % of the states. The full
      sample decides this one time.

    All parts use ``level`` and the same resample indices. Each resample
    applies the domain filter over all states in time order and fits the
    least squares again. The failure rule applies, for example to a constant
    indicator or too few rows. Each part has ``criterion_verdict`` for the
    open band ``(-0.1, 0.1)``. A part is inconclusive if its full-sample
    domain has fewer than 50 states or its estimate cannot be computed. Part
    (ii) passes if and only if each part passes. It fails if and only if a
    part fails. Under the null at the band edge, the probability of a false
    fail is at most ``k * alpha / 2``, with ``alpha = 0.05/3`` and ``k`` the
    number of parts. This union bound counts only the near edge.

    Parameters
    ----------
    w_ref : np.ndarray
        Oracle weights ``w*(H_ref)``, shape ``(n,)``, in ``[0, 1]``, in time
        order (dimensionless).
    growth_scaled : np.ndarray
        ``Lambda_tilde`` of each state, shape ``(n,)`` (growth rate per
        Lyapunov time).
    seeds : np.ndarray
        ``ln(eps_s / rho)`` and ``ln(delta / rho)``, shape ``(n, 2)``.
    n_resamples, block : int
        Number of resamples and block length (states).
    seed : int or np.random.Generator
        Randomness of the shared resample indices.
    level : float, optional
        Confidence level (``1 - 0.05/3``).

    Returns
    -------
    dict
        ``part_ii``: the parts ``zero``, ``interior`` and, if added, ``one``.
        Each has ``partial_corr``, ``ci``, ``ci_mc_se``, ``n_states``,
        ``n_failed_resamples``, ``verdict`` and ``reason``. Also
        ``n_w_zero``, ``n_w_one``, ``controls`` and ``part_ii_verdict``.

    Raises
    ------
    ValueError
        If the arrays disagree in length, or ``w_ref`` is not finite or not
        in ``[0, 1]``.
    """
    weight = np.asarray(w_ref, dtype=float)
    lam = np.asarray(growth_scaled, dtype=float)
    n_states = len(weight)
    if len(lam) != n_states or len(seeds) != n_states:
        raise ValueError(
            "w_ref, growth_scaled and seeds must have the same length"
        )
    if (
        not np.all(np.isfinite(weight))
        or weight.min() < 0.0
        or weight.max() > 1.0
    ):
        raise ValueError("w_ref must be finite and inside [0, 1]")
    controls = quadratic_controls(seeds)
    is_zero, is_one = weight == 0.0, weight == 1.0
    interior = ~is_zero & ~is_one
    n_zero, n_one, n_interior = (
        int(is_zero.sum()),
        int(is_one.sum()),
        int(interior.sum()),
    )
    add_one = (
        20 * n_one > n_states
    )  # strictly more than 5% of the states, in integers
    logit = masked_logit(weight, interior)
    indicators = {"zero": is_zero.astype(float), "one": is_one.astype(float)}
    names = ["zero", "interior"] + (["one"] if add_one else [])
    domain_size = {"zero": n_states, "interior": n_interior, "one": n_states}

    def stat(idx: np.ndarray) -> np.ndarray:
        """Return the partial correlation of each part of resample ``idx``."""
        out = []
        for name in names:
            rows = idx[interior[idx]] if name == "interior" else idx
            target = (
                logit[rows] if name == "interior" else indicators[name][rows]
            )
            out.append(_partial_corr(target, lam[rows], controls[rows]))
        return np.array(out)

    point, values = bootstrap_values(stat, n_states, n_resamples, block, seed)
    parts, verdicts = {}, []
    for col, name in enumerate(names):
        interval, n_failed = interval_block(values[:, col], level)
        verdict, reason = criterion_verdict(
            float(point[col]),
            interval[0],
            interval[1],
            H2A_PARTIAL_BAND,
            (False, False),
            n_states=domain_size[name],
        )
        parts[name] = {
            "partial_corr": float(point[col]),
            "ci": interval,
            "ci_mc_se": list(endpoint_mc_error(values[:, col], level)),
            "n_states": domain_size[name],
            "n_failed_resamples": n_failed,
            "verdict": verdict,
            "reason": reason,
        }
        verdicts.append(verdict)
    return {
        "part_ii": parts,
        "n_w_zero": n_zero,
        "n_w_one": n_one,
        "controls": (
            "x1, x2, x1^2, x2^2, x1*x2 with x = (ln(eps_s/rho), "
            "ln(delta/rho)) centered on the full-sample mean"
        ),
        "part_ii_verdict": combine_verdicts(verdicts),
    }


def h2a_separation(cell: Cell, config: StudyConfig) -> dict:
    """Test H2a (primary): past 1 LT, the seeds set the weight, not instability.

    H2a is "Separation: once the seeds are fixed, w* does not depend on
    horizon or instability" (v3, section 2). See DEC-0008 A4 (definitions) in
    docs/agent/records/decisions.md. It has two parts:

    * (i) the median range of ``w*`` over initial segments of the horizons 1,
      2 and 4 LT in the small-error regime (:func:`h2a_initial_segments`),
    * (ii) the partial correlations of ``w*(H_ref)`` with ``Lambda_tilde``
      given quadratic seed controls (:func:`h2a_part_ii`).

    The two bootstraps use ``make_rng(config.seed, system, label)``, both at
    the level ``1 - 0.05/3``. H2a passes if and only if both parts pass. It
    fails if and only if a part fails. ``pass`` is ``verdict == "pass"``. In
    the *small-error regime*, the root-mean-square errors of the two
    forecasters are at most ``config.linear_regime_rms`` at the leading
    horizons. This is the operational form of assumption A6 of
    docs/study/methods_experimental_procedures_v2.md (small seeds, no
    saturation).

    Parameters
    ----------
    cell : Cell
        Core cell.
    config : StudyConfig
        Study configuration.

    Returns
    -------
    dict
        The keys of :func:`h2a_initial_segments` and :func:`h2a_part_ii`, plus
        ``verdict``, ``pass``, ``threshold``, ``median_range_unrestricted``,
        ``short_horizon_range_median`` and ``unconditional_spearman_w_lambda``.
        The last one uses the unclipped ``w*`` in ``[0, 1]``.
    """
    m = cell.splits["test"].moments
    o = cell.oracles["test"]
    lt = config.steps_per_lyapunov
    w_star = oracle_weight(m)
    long_horizons = [h for h in config.eval_horizons_lyapunov if h >= 1.0]
    cols = [m.at(int(h * lt)) for h in long_horizons]
    # Small-error regime (assumption A6 of Methods v2): the root-mean-square
    # errors of both forecasters are at most config.linear_regime_rms.
    small = (np.sqrt(m.sq_cp[:, cols]) <= config.linear_regime_rms) & (
        np.sqrt(m.sq_plp[:, cols]) <= config.linear_regime_rms
    )
    out = h2a_initial_segments(
        w_star[:, cols],
        small,
        [f"{h:g}" for h in long_horizons],
        n_resamples=config.bootstrap_resamples,
        block=config.bootstrap_block,
        seed=make_rng(config.seed, cell.system, "h2a-initial-segments"),
        level=PRIMARY_LEVEL,
    )
    out["median_range_unrestricted"] = float(
        np.median(np.ptp(w_star[:, cols], axis=1))
    )
    w_ref = w_star[:, m.at(config.reference_horizon)]
    seeds = np.column_stack(
        [np.log(m.analog_seed / cell.noise), np.log(m.est_seed / cell.noise)]
    )
    lam = o.growth * lt
    out.update(
        h2a_part_ii(
            w_ref,
            lam,
            seeds,
            n_resamples=config.bootstrap_resamples,
            block=config.bootstrap_block,
            seed=make_rng(config.seed, cell.system, "h2a-two-part"),
            level=PRIMARY_LEVEL,
        )
    )
    out["unconditional_spearman_w_lambda"] = spearman(w_ref, lam)
    out["short_horizon_range_median"] = float(
        np.median(
            np.ptp(
                w_star[
                    :,
                    [m.at(int(h * lt)) for h in config.eval_horizons_lyapunov],
                ],
                axis=1,
            )
        )
    )
    out["verdict"] = combine_verdicts(
        [out["part_i_verdict"], out["part_ii_verdict"]]
    )
    out["threshold"] = (
        "(i) upper bound of the median range over initial segments "
        "(small-error regime) < 0.1; (ii) each part's interval inside "
        "(-0.1, 0.1)"
    )
    out["pass"] = bool(out["verdict"] == "pass")
    return out
