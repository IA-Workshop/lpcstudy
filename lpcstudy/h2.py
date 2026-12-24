"""Hypotheses H2a to H2e: what decides the best blending weight.

H2a is the separation of the weight from the error growth, H2b the response to
noise and library size, H2c the gain of a state-dependent weight, H2d the
comparison with the learned allocator, and H2e the effect of matched noise.
H2a and H2b are primary endpoints. See :mod:`lpcstudy.criteria` for the result
format.
"""

from __future__ import annotations

import numpy as np
from scipy.stats import rankdata

from .config import StudyConfig
from .criteria import (
    H1_LEVEL,
    PRIMARY_LEVEL,
    _combined_decision,
    _decision,
    _interval_block,
    _masked_logit,
)
from .data import make_rng
from .oracle import oracle_weight
from .records import Cell, RuleScores, SplitData
from .statistics import (
    block_bootstrap_counted,
    bootstrap_values,
    combine_verdicts,
    criterion_verdict,
    endpoint_mc_error,
    partial_correlation,
    percentile_interval,
    spearman,
)

H2B_LIBRARY_SIZES = (1_000, 10_000)
"""Library sizes of H2b (ii), in points: paired change in w*, 10^3 to 10^4."""


H2E_NOISES = (0.01, 0.02)
"""Noise levels of H2e, as fractions of sigma_x. Both levels must pass."""


H2E_LIBRARY_SIZES = (1_000, 100_000)
"""Library sizes of H2e, in points.

H2e uses the change of the error correlation from 10^3 to 10^5.
"""


# H2c band: the upper bound must be less than 0. The edge 0 is open
# (squared error units).
H2C_BAND = (float("-inf"), 0.0)


# Which edges of H2C_BAND are closed, (lower, upper).
H2C_CLOSED = (True, False)


# H2d band: the upper bound must be at most 0.10. The edge is closed
# (dimensionless).
H2D_BAND = (float("-inf"), 0.10)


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
    interval, n_failed = _interval_block(values[:, 0], level)
    interval_cc, n_failed_cc = _interval_block(values[:, 1], level)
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
    logit = _masked_logit(weight, interior)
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
        interval, n_failed = _interval_block(values[:, col], level)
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
            "ci_mc_se": list(
                endpoint_mc_error(values[:, col], level)
            ),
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


def _per_state_spearman_counted(
    levels: np.ndarray, values: np.ndarray
) -> tuple[np.ndarray, int]:
    """Return the Spearman correlation of each row of ``values`` and ``levels``.

    Ties, for example weights clipped to 0 at several levels, get average
    ranks. Thus a state with the same weight at each level scores 0, not +1.
    This 0 is the convention that defines the H2b part (i) estimand. It moves
    the mean toward 0 and cannot change its sign. The states with this score
    have a zero rank denominator, and the function returns their count.

    The count is of ``not (denom > 0)``, which also includes a NaN
    denominator. ``rankdata`` propagates NaN, so ``np.where`` scores 0 for a
    row with a non-finite weight, and the count must include it. With
    ``denom == 0``, such a row would score 0 without a count. Such a row
    cannot occur now. The weights are ``oracle_weight`` of moments from errors
    clipped at +-10, so they are finite. :func:`h2b_knob_response` uses them
    without a change.

    Parameters
    ----------
    levels : np.ndarray
        The levels, shape ``(L,)``.
    values : np.ndarray
        Values of each state at each level, shape ``(n, L)``.

    Returns
    -------
    tuple[np.ndarray, int]
        The correlation of each state, and the number of states that score 0
        by the convention.
    """
    ranks = rankdata(values, axis=1)
    lev = rankdata(levels)
    lev_c = lev - lev.mean()
    ranks_c = ranks - ranks.mean(axis=1, keepdims=True)
    denom = np.sqrt(np.sum(ranks_c**2, axis=1) * np.sum(lev_c**2))
    return (
        np.where(denom > 0, ranks_c @ lev_c / np.maximum(denom, 1e-300), 0.0),
        int((~(denom > 0)).sum()),
    )


def _split_weights(cell: Cell, config: StudyConfig) -> np.ndarray:
    """Return the oracle weights ``w*(H_ref)`` of the test-sweep states."""
    m = cell.splits["test"].moments
    return oracle_weight(m)[:, m.at(config.reference_horizon)]


def _missing_cells(cells: dict, wanted: list[tuple[float, int]]) -> list[str]:
    """Return the names of the cells in ``wanted`` that are not in ``cells``."""
    return [
        f"rho={rho:g} n_lib={n}" for rho, n in wanted if (rho, n) not in cells
    ]


def _paired_change(
    low: np.ndarray,
    high: np.ndarray,
    config: StudyConfig,
    level: float,
    labels: tuple[str, ...],
    name: str,
    statistic: str = "mean",
    mc_error: bool = False,
) -> tuple[dict, str, str | None]:
    """Return the bootstrap interval of a mean or median of paired differences.

    Each state has a value in a ``low`` cell and in a ``high`` cell, for
    example the weight at two library sizes. Thus the difference of each state
    is *paired*. One index array, the block resample of the states, serves
    both cells. The generator is ``make_rng(config.seed, *labels)``, and the
    labels of the callers start with the system. The failure rule applies.
    If ``mc_error`` is True, the result also has ``ci_mc_se``, from
    ``statistics.endpoint_mc_error`` on the same resample values. Only the
    primary H2b part (ii) sets it. The estimate and the interval are those of
    ``block_bootstrap_counted``. This function calls its body
    (``bootstrap_values``, then ``percentile_interval``), bit for bit the same.

    Parameters
    ----------
    low, high : np.ndarray
        Values of each state in the two cells, shape ``(n,)``.
    config, level, labels, name, statistic, mc_error
        Study configuration, confidence level, generator labels, result key,
        ``"mean"`` or ``"median"``, and the flag for ``ci_mc_se``.

    Returns
    -------
    tuple[dict, str, str | None]
        ``{<name>, ci, level, n_states, n_failed_resamples,
        n_zero_difference}``, plus ``ci_mc_se`` if ``mc_error`` is True. Then
        the verdict and the reason of the criterion "lower bound > 0" (strict)
        from ``criterion_verdict``.

    Raises
    ------
    ValueError
        If ``low`` and ``high`` are not 1-D arrays of the same shape.
    """
    if low.shape != high.shape or low.ndim != 1:
        raise ValueError(
            "paired cells must hold the same states; "
            f"got {low.shape}, {high.shape}"
        )
    diff = high - low
    center = np.mean if statistic == "mean" else np.median
    point, values = bootstrap_values(
        lambda idx: float(center(diff[idx])),
        len(diff),
        config.bootstrap_resamples,
        config.bootstrap_block,
        make_rng(config.seed, *labels),
    )
    lower, upper, n_failed = percentile_interval(values, level)
    verdict, reason = criterion_verdict(
        float(point),
        lower,
        upper,
        (0.0, np.inf),
        (False, True),
        n_states=len(diff),
    )
    out = {
        name: float(point),
        "ci": [lower, upper],
        "level": level,
        "n_states": int(len(diff)),
        "n_failed_resamples": n_failed,
        "n_zero_difference": int(np.count_nonzero(diff == 0.0)),
    }
    if mc_error:
        out["ci_mc_se"] = list(endpoint_mc_error(values, level))
    return out, verdict, reason


def _unavailable(
    level: float, missing: list[str], name: str
) -> tuple[dict, str, str]:
    """Return a paired change that cannot be computed: no value, inconclusive.

    A missing cell gives None entries, not NaN, and a reason that names the
    cells. No value is invented.

    Parameters
    ----------
    level : float
        Confidence level (dimensionless).
    missing : list[str]
        Names of the missing cells.
    name : str
        Key of the statistic.

    Returns
    -------
    tuple[dict, str, str]
        The result, "inconclusive" and the reason.
    """
    return (
        {
            name: None,
            "ci": None,
            "level": level,
            "n_states": None,
            "n_failed_resamples": None,
            "n_zero_difference": None,
        },
        "inconclusive",
        "missing cell(s): " + ", ".join(missing),
    )


def h2b_knob_response(
    noise_cells: dict[float, Cell],
    library_cells: dict[tuple[float, int], Cell],
    config: StudyConfig,
) -> dict:
    """Test H2b (primary): ``w*`` rises with the noise level and library size.

    H2b is "w* rises with noise level, and with library size below
    saturation" (v3, section 2). It has two parts and a combined verdict:

    * (i) ``noise``: the mean over states of the Spearman correlation of
      ``w*(H_ref)`` with ``rho`` of each state, at the level ``1 - 0.05/3``.
      It passes if and only if the lower bound is above 0 (strict). It fails
      if and only if the interval is at or below 0. Else it is inconclusive
      (``criterion_verdict``, with the 50-state guard). The generator is
      ``make_rng(config.seed, system, "bootstrap", "H2b-noise")``.
    * (ii) ``library_change``: the mean over states of ``w*_i(H_ref, 10^4) -
      w*_i(H_ref, 10^3)`` at ``rho = config.core_noise`` (1 %). One block
      index array serves both sizes, at the level ``1 - 0.05/3``. It passes if
      and only if the lower bound is above 0 (strict). A missing cell gives
      ``mean_change = None``, an inconclusive verdict and the missing cells in
      ``reason``. The failure rule applies.
    * The verdict is ``combine_verdicts`` of (i) and (ii) (v3, section 7: one
      fail makes a fail). The reason lists the inconclusive parts.

    Part (i) gives three counts, which change no treatment.
    ``n_constant_states`` counts the states with the same weight at each
    level, which score 0 (a zero rank denominator). This tie convention is
    conservative for "> 0", because it moves the mean toward 0. At pilot
    size, 20 % to 40 % of the states have ``w* = 0`` at each level.
    ``n_failed_resamples`` counts the resamples that the failure rule places
    in the unfavorable tail. At the threshold ``floor((B - 1) a) + 1``, both
    bounds are infinite and the verdict is inconclusive. A mean of finite
    correlations cannot fail, so the expected count is 0.
    ``n_dropped_resamples`` is an alias with the same value. It is a published
    key, and no resample is dropped.

    Reported only, at 95 % (v3, section 7, Methods v2, section M12):
    ``library_curves`` gives the mean and the median of ``w*(H_ref)`` with
    intervals for each ``n_lib`` at each ``rho`` of the library sweep. All
    sizes share each resample. ``library_change_reported`` is the change from
    10^3 to 10^4 at each other ``rho`` of the sweep (``0.02``).
    ``library_change_largest`` is the change between the two largest sizes at
    each ``rho``, for the mean and the median of the paired changes. It shows
    if ``w*`` still moves at the end of the sweep. The library
    Spearman of each ``rho`` and the old saturation rule (median ``w*`` at the
    largest ``n_lib`` below 0.95) are removed (Methods v2, section M14).

    Parameters
    ----------
    noise_cells : dict[float, Cell]
        Noise sweep at the core library size, keyed by noise level.
    library_cells : dict[tuple[float, int], Cell]
        Library sweep, keyed ``(rho, n_lib)``.
    config : StudyConfig
        Study configuration.

    Returns
    -------
    dict
        ``noise``, ``library_change``, ``library_curves``,
        ``library_change_reported``, ``library_change_largest``,
        ``threshold``, ``verdict``, ``reason`` and ``pass``.
    """
    system = noise_cells[min(noise_cells)].system
    noise = _noise_part(noise_cells, config, system)
    rho = config.core_noise
    fields, (verdict, reason), _ = _library_change(
        library_cells, rho, PRIMARY_LEVEL, config, system
    )
    levels = sorted({k[0] for k in library_cells})
    return {
        "noise": noise,
        "library_change": {
            **fields,
            "rho": rho,
            "n_lib": list(H2B_LIBRARY_SIZES),
            **_decision(verdict, reason),
        },
        "library_curves": {
            f"{level:g}": _library_curve(library_cells, level, config, system)
            for level in levels
        },
        "library_change_reported": {
            f"{level:g}": _reported_change(library_cells, level, config, system)
            for level in levels
            if level != rho
        },
        "library_change_largest": {
            f"{level:g}": _largest_change(library_cells, level, config, system)
            for level in levels
        },
        "threshold": (
            "(i) per-state Spearman of w* with rho: CI lower bound > 0; (ii) "
            "mean paired change in w*(H_ref) from n_lib 10^3 to 10^4 at rho = "
            "1%: CI lower bound > 0 (both at level 1 - 0.05/3)"
        ),
        **_combined_decision(
            {
                "noise": (noise["verdict"], noise["reason"]),
                "library_change": (verdict, reason),
            }
        ),
    }


def _noise_part(
    noise_cells: dict[float, Cell], config: StudyConfig, system: str
) -> dict:
    """Return part (i) of H2b: the correlation of ``w*`` with the noise."""
    rho_levels = np.array(sorted(noise_cells))
    w_rho = np.column_stack(
        [_split_weights(noise_cells[r], config) for r in rho_levels]
    )
    rho_corr, n_constant = _per_state_spearman_counted(rho_levels, w_rho)
    # The body of block_bootstrap_counted, to keep the resample values for
    # ci_mc_se.
    point, values = bootstrap_values(
        lambda idx: float(np.mean(rho_corr[idx])),
        len(rho_corr),
        config.bootstrap_resamples,
        config.bootstrap_block,
        make_rng(config.seed, system, "bootstrap", "H2b-noise"),
    )
    lo, hi, n_failed = percentile_interval(values, PRIMARY_LEVEL)
    medians = np.median(w_rho, axis=0)
    return {
        "median_w_by_noise": dict(zip(map(str, rho_levels), medians.tolist())),
        "mean_state_spearman": float(point),
        "ci": [lo, hi],
        # WU-0008.2a
        "ci_mc_se": list(endpoint_mc_error(values, PRIMARY_LEVEL)),
        "monotone_medians": bool(np.all(np.diff(medians) > 0)),
        "n_constant_states": n_constant,
        "n_failed_resamples": int(n_failed),
        "n_dropped_resamples": int(n_failed),
        **_decision(
            *criterion_verdict(
                float(point),
                lo,
                hi,
                (0.0, np.inf),
                (False, True),
                n_states=len(rho_corr),
            )
        ),
    }


def _library_change(
    library_cells: dict[tuple[float, int], Cell],
    rho: float,
    level: float,
    config: StudyConfig,
    system: str,
) -> tuple[dict, tuple[str, str | None], list[str]]:
    """Return the 10^3 to 10^4 change of ``w*`` at one noise level.

    The verdict with its reason and the missing cells follow the fields. The
    Monte Carlo error of the interval is given at the primary level only.
    """
    wanted = [(rho, n) for n in H2B_LIBRARY_SIZES]
    missing = _missing_cells(library_cells, wanted)
    fields, verdict, reason = (
        _unavailable(level, missing, "mean_change")
        if missing
        else _paired_change(
            *(_split_weights(library_cells[key], config) for key in wanted),
            config,
            level,
            (system, "h2b-library-change", f"{rho:g}"),
            "mean_change",
            mc_error=level == PRIMARY_LEVEL,
        )
    )
    return fields, (verdict, reason), missing


def _reported_change(
    library_cells: dict[tuple[float, int], Cell],
    rho: float,
    config: StudyConfig,
    system: str,
) -> dict:
    """Return the library change at a noise level that has no verdict."""
    fields, _, missing = _library_change(
        library_cells, rho, 0.95, config, system
    )
    return {
        **fields,
        "role": "reported",
        "unavailable_reason": (
            ("missing cell(s): " + ", ".join(missing)) if missing else None
        ),
    }


def _largest_change(
    library_cells: dict[tuple[float, int], Cell],
    rho: float,
    config: StudyConfig,
    system: str,
) -> dict:
    """Return the change of ``w*`` between the two largest library sizes (95%).

    The mean and the median of the paired per-state changes each have an
    interval, from the same resamples. With fewer than two sizes at ``rho``
    the entries are None and ``unavailable_reason`` says so.
    """
    sizes = sorted(n for r, n in library_cells if r == rho)[-2:]
    if len(sizes) < 2:
        return {
            "n_lib": sizes,
            "mean": None,
            "median": None,
            "role": "reported",
            "unavailable_reason": f"fewer than two library sizes at rho={rho:g}",
        }
    low, high = (_split_weights(library_cells[(rho, n)], config) for n in sizes)
    labels = (system, "h2b-library-largest", f"{rho:g}")
    changes = {
        statistic: _paired_change(
            low, high, config, 0.95, labels, "change", statistic
        )[0]
        for statistic in ("mean", "median")
    }
    return {
        "n_lib": sizes,
        **changes,
        "role": "reported",
        "unavailable_reason": None,
    }


def _library_curve(
    library_cells: dict[tuple[float, int], Cell],
    rho: float,
    config: StudyConfig,
    system: str,
) -> dict[str, dict]:
    """Return the mean and median of ``w*`` per library size (95%)."""
    sizes = sorted(n for r, n in library_cells if r == rho)
    weights = np.column_stack(
        [_split_weights(library_cells[(rho, n)], config) for n in sizes]
    )
    _, values = bootstrap_values(
        lambda idx: np.concatenate(
            [weights[idx].mean(axis=0), np.median(weights[idx], axis=0)]
        ),
        len(weights),
        config.bootstrap_resamples,
        config.bootstrap_block,
        make_rng(config.seed, system, "h2b-curves", f"{rho:g}"),
    )
    curve = {}
    for j, n in enumerate(sizes):
        mean_lo, mean_hi, mean_failed = percentile_interval(values[:, j], 0.95)
        med_lo, med_hi, med_failed = percentile_interval(
            values[:, len(sizes) + j], 0.95
        )
        curve[str(n)] = {
            "mean": float(weights[:, j].mean()),
            "mean_ci": [mean_lo, mean_hi],
            "median": float(np.median(weights[:, j])),
            "median_ci": [med_lo, med_hi],
            "level": 0.95,
            "n_states": int(len(weights)),
            "n_failed_resamples": {"mean": mean_failed, "median": med_failed},
        }
    return curve


def h2e_noise_matching(
    library_cells: dict[tuple[float, int], Cell], config: StudyConfig
) -> dict:
    """Test H2e: the CP-PLP error correlation changes with library size.

    H2e is "Noise matching: CP and PLP errors become correlated as the library
    grows" (v3, section 2). The correlation ``r_i(rho, n_lib)`` of each state
    is over the oracle noise draws, of the CP and PLP errors at ``H_ref``
    (``ensemble.draw_correlation``, two-pass Pearson). At each ``rho`` of
    ``H2E_NOISES``, the statistic is the median over states of
    ``r_i(rho, 10^5) - r_i(rho, 10^3)``. Its 95 % interval uses one block
    index array for both cells. ``pass`` needs the lower bound above 0
    (strict) at 1 % and at 2 %.

    A state with a constant CP or PLP error over the draws has the
    correlation 0 exactly in both cells (Methods v2, section M11). The result
    gives the count of such states in each cell (``zero_variance_corr``, for
    CP constant, PLP constant and both). It also gives the count of states
    with a change of exactly 0 (``n_zero_difference``). A median with an atom
    at 0 can put the lower bound at exactly 0, which is inconclusive. This is
    intended.

    The generator is ``make_rng(config.seed, system, "h2e", f"{rho:g}")``. A
    missing cell for a ``rho`` gives ``median_change = None`` and a reason
    that names the cell. The smoke preset has neither 10^5 nor 2 %. No NaN is
    invented. Non-finite correlations are not dropped. They make the estimate
    or a resample non-finite, so they are counted and widen the interval.

    Parameters
    ----------
    library_cells : dict[tuple[float, int], Cell]
        Library sweep, keyed ``(rho, n_lib)``, with ``err_corr`` moments.
    config : StudyConfig
        Study configuration.

    Returns
    -------
    dict
        ``by_noise``: for each ``rho``, ``median_change``, ``ci``, ``level``,
        ``n_states``, ``n_failed_resamples``, ``n_zero_difference``,
        ``verdict``, ``reason`` and ``pass``. Also ``corr_curve[rho][n_lib]``
        (median correlation of each available cell),
        ``zero_variance_corr[rho][n_lib]``, ``threshold``, ``verdict``,
        ``reason`` and ``pass``.

    Raises
    ------
    ValueError
        If the moments of a cell have no ``err_corr``, ``cp_constant`` or
        ``plp_constant``.
    """
    ref = config.reference_horizon
    corr: dict[tuple[float, int], np.ndarray] = {}
    out: dict = {"corr_curve": {}, "zero_variance_corr": {}}
    for rho, n in sorted(library_cells):
        cell = library_cells[(rho, n)]
        m = cell.splits["test"].moments
        if (
            m.err_corr is None
            or m.cp_constant is None
            or m.plp_constant is None
        ):
            raise ValueError(
                f"cell (rho={rho:g}, n_lib={n}) has no err_corr; H2e needs "
                "moments from ensemble_moments"
            )
        col = m.at(ref)
        corr[(rho, n)] = m.err_corr[:, col]
        cp_const, plp_const = m.cp_constant[:, col], m.plp_constant[:, col]
        out["corr_curve"].setdefault(f"{rho:g}", {})[str(n)] = float(
            np.median(corr[(rho, n)])
        )
        out["zero_variance_corr"].setdefault(f"{rho:g}", {})[str(n)] = {
            "cp_constant": int(cp_const.sum()),
            "plp_constant": int(plp_const.sum()),
            "both_constant": int((cp_const & plp_const).sum()),
            "n_nonfinite": int((~np.isfinite(corr[(rho, n)])).sum()),
            "n_states": int(len(cp_const)),
        }
    parts: dict[str, tuple[str, str | None]] = {}
    by_noise: dict = {}
    for rho in H2E_NOISES:
        wanted = [(rho, n) for n in H2E_LIBRARY_SIZES]
        missing = _missing_cells(library_cells, wanted)
        fields, verdict, reason = (
            _unavailable(0.95, missing, "median_change")
            if missing
            else _paired_change(
                corr[wanted[0]],
                corr[wanted[1]],
                config,
                0.95,
                (library_cells[wanted[0]].system, "h2e", f"{rho:g}"),
                "median_change",
                "median",
            )
        )
        by_noise[f"{rho:g}"] = {**fields, **_decision(verdict, reason)}
        parts[f"rho={rho:g}"] = (verdict, reason)
    out["by_noise"] = by_noise
    out["threshold"] = (
        "median per-state change in CP-PLP error correlation at H_ref, n_lib "
        "10^3 to 10^5: 95% CI lower bound > 0 at rho = 1% and 2%"
    )
    out.update(_combined_decision(parts))
    return out


def h2c_state_dependence(
    scores: dict[str, RuleScores],
    calibration: SplitData,
    config: StudyConfig,
    system: str,
) -> dict:
    """Test H2c: A4 beats A2 and the better single forecaster at ``H_ref``.

    H2c is "The closed-form allocator beats a global weight and the better
    single forecaster" (v3, section 2). A0 is CP alone and A1 is PLP alone.
    The calibration split selects the better single forecaster, not the test
    data of the differences. See DEC-0008 A4 (definitions) in
    docs/agent/records/decisions.md. It is the one of A0 and A1 with the
    smaller realized MSE at ``H_ref`` on the evaluation draws of the
    calibration split, against the noise-free truth, as on the test split. A
    tie goes to A0. The result gives the two values as ``calibration_mse``.

    Each decided part uses ``block_bootstrap_counted`` with a new
    ``make_rng(config.seed, system, "bootstrap", "H2c")``. Each part has its
    own new generator, so the index arrays of the parts are identical. A
    shared generator would advance. The failure rule applies. The verdict of
    a part is ``criterion_verdict`` for the band ``(-inf, 0)``, with the upper
    edge open, at 95 % and with the 50-state minimum. Thus a difference with
    the upper bound 0 is not below 0, and it fails. The criterion is
    ``combine_verdicts`` of the two parts (v3, section 7). The top-level
    ``n_failed_resamples`` is the larger count of the two parts.

    ``A4o_minus_A2`` is only reported, with no pass. It is the paired mean
    difference of the squared errors at ``H_ref``, at 95 %, on the same
    states and resamples as the other differences. It uses
    ``block_bootstrap_counted``, so it gives ``n_failed_resamples``. If no
    resample fails, it is bit for bit equal to ``block_bootstrap``.

    Parameters
    ----------
    scores : dict[str, RuleScores]
        Scores of the test split.
    calibration : SplitData
        Calibration split of the core cell, with evaluation draws. Only
        ``evals.cp_err`` and ``evals.plp_err`` at ``H_ref`` are read.
    config : StudyConfig
        Study configuration.
    system : str
        System name, a label of the bootstrap generator.

    Returns
    -------
    dict
        ``best_single``, ``calibration_mse``, and the mean paired differences
        with intervals. ``A4_minus_A2`` and ``A4_minus_<best>`` each have
        ``mean``, ``ci``, ``relative``, ``n_failed_resamples``, ``verdict``,
        ``reason`` and ``pass``. ``A4o_minus_A2`` is only reported. Also the
        ``verdict``, ``reason``, ``pass`` and ``n_failed_resamples`` of the
        criterion.

    Raises
    ------
    ValueError
        If the calibration split has no evaluation draws, does not include
        ``H_ref``, or has a calibration MSE that is not finite.
    """
    evals = calibration.evals
    if evals is None or config.reference_horizon not in evals.horizons:
        raise ValueError(
            "H2c needs calibration evaluation draws that include H_ref"
        )
    col = int(np.nonzero(evals.horizons == config.reference_horizon)[0][0])
    calibration_mse = {
        "A0": float(np.mean(evals.cp_err[:, :, col] ** 2)),
        "A1": float(np.mean(evals.plp_err[:, :, col] ** 2)),
    }
    if not all(np.isfinite(v) for v in calibration_mse.values()):
        raise ValueError(
            f"calibration MSE at H_ref is not finite: {calibration_mse}"
        )
    a4 = scores["A4"].state_mse_ref
    best_single = (
        "A0" if calibration_mse["A0"] <= calibration_mse["A1"] else "A1"
    )
    out = {"best_single": best_single, "calibration_mse": calibration_mse}
    for other in ("A2", best_single):
        diff = a4 - scores[other].state_mse_ref
        boot = block_bootstrap_counted(
            lambda idx: float(np.mean(diff[idx])),
            len(diff),
            config.bootstrap_resamples,
            config.bootstrap_block,
            make_rng(config.seed, system, "bootstrap", "H2c"),
            H1_LEVEL,
        )
        verdict, reason = criterion_verdict(
            boot.estimate,
            boot.lower,
            boot.upper,
            H2C_BAND,
            H2C_CLOSED,
            n_states=len(diff),
        )
        out[f"A4_minus_{other}"] = {
            "mean": boot.estimate,
            "ci": [boot.lower, boot.upper],
            "relative": boot.estimate
            / float(scores[other].state_mse_ref.mean()),
            "n_failed_resamples": boot.n_failed,
            **_decision(verdict, reason),
        }
    parts = {
        name: out[name] for name in ("A4_minus_A2", f"A4_minus_{best_single}")
    }
    out.update(
        _combined_decision(
            {
                name: (part["verdict"], part["reason"])
                for name, part in parts.items()
            }
        )
    )
    out["n_failed_resamples"] = max(
        part["n_failed_resamples"] for part in parts.values()
    )
    diff_o = scores["A4o"].state_mse_ref - scores["A2"].state_mse_ref
    boot = block_bootstrap_counted(
        lambda idx: float(np.mean(diff_o[idx])),
        len(diff_o),
        config.bootstrap_resamples,
        config.bootstrap_block,
        make_rng(config.seed, system, "bootstrap", "H2c"),
        0.95,
    )
    out["A4o_minus_A2"] = {
        "mean": boot.estimate,
        "ci": [boot.lower, boot.upper],
        "level": 0.95,
        "n_failed_resamples": boot.n_failed,
        "relative": boot.estimate / float(scores["A2"].state_mse_ref.mean()),
        "role": "reported",
    }
    return out


def h2d_empirical_comparison(
    scores: dict[str, RuleScores], config: StudyConfig, system: str
) -> dict:
    """Test H2d: the MSE of A4 is within 10 % of the MSE of A3.

    H2d is "The closed form is within 10% of a learned allocator" (v3,
    section 2). Its part (ii) is removed in v3. The statistic is
    ``mean(A4) / mean(A3) - 1`` over states. The verdict uses the 95 %
    interval (``make_rng(config.seed, system, "bootstrap", "H2d")``) for the
    band ``(-inf, 0.10]``, closed at 0.10 (v3: "upper bound <= 0.10"). It
    passes if the upper bound is at most 0.10. It fails if the lower bound is
    above 0.10, and else it is inconclusive, with the 50-state minimum. The
    failure rule applies.

    No single resample value can be equal to 0.10. Near 0.1, the subtraction
    is exact on a multiple of ``2**-52``, and 0.1 is not such a multiple. But
    the interpolated percentile bound can be equal to 0.10, so the code must
    handle the edge.

    Parameters
    ----------
    scores : dict[str, RuleScores]
        Scores of the core test split.
    config : StudyConfig
        Study configuration.
    system : str
        System name, a label of the bootstrap generator.

    Returns
    -------
    dict
        ``in_distribution_excess``, ``ci``, ``n_failed_resamples``,
        ``verdict``, ``reason`` and ``pass``.
    """
    a3, a4 = scores["A3"].state_mse_ref, scores["A4"].state_mse_ref
    boot = block_bootstrap_counted(
        lambda idx: float(a4[idx].mean() / a3[idx].mean() - 1.0),
        len(a3),
        config.bootstrap_resamples,
        config.bootstrap_block,
        make_rng(config.seed, system, "bootstrap", "H2d"),
        H1_LEVEL,
    )
    verdict, reason = criterion_verdict(
        boot.estimate,
        boot.lower,
        boot.upper,
        H2D_BAND,
        (True, True),
        n_states=len(a3),
    )
    return {
        "in_distribution_excess": boot.estimate,
        "ci": [boot.lower, boot.upper],
        "n_failed_resamples": boot.n_failed,
        **_decision(verdict, reason),
    }
