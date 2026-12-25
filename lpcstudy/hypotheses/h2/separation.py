"""Test H2a: the starting errors set the weight, and instability does not.

H2a is "Separation: once the seeds are fixed, w* does not depend on horizon
or instability" (v3, section 2). Here ``w*`` is the oracle weight of the
analog forecaster, and the *seeds* are the starting errors ``eps_s`` (analog)
and ``delta`` (physics-based). H2a is a primary endpoint with two parts:

* (i) the median range of ``w*`` over the first horizons
  (:func:`h2a_initial_segments`),
* (ii) the partial correlation of ``w*(H_ref)`` with the instability, given
  the seeds (:func:`h2a_part_ii`).

See DEC-0008 A4 (definitions) in docs/agent/records/decisions.md.
"""

from __future__ import annotations

from dataclasses import dataclass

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

H2A_RANGE_BAND = (-np.inf, 0.1)
"""H2a part (i) band: the interval must be below 0.1, open edge.

The statistic is the median range of ``w*`` (dimensionless).
"""


H2A_PARTIAL_BAND = (-0.1, 0.1)
"""H2a part (ii) band: each interval must be inside this open band.

The statistic is a partial correlation (dimensionless).
"""


def h2a_separation(cell: Cell, config: StudyConfig) -> dict:
    """Test H2a (primary): past 1 LT, the seeds set the weight, not instability.

    H2a passes if both parts pass, and fails if a part fails. Both intervals
    have the level ``1 - 0.05/3``.

    Returns
    -------
    dict
        The keys of :func:`h2a_initial_segments` and :func:`h2a_part_ii`, the
        combined decision, and three reported numbers: the median range of
        ``w*`` without the small-error condition, the median range with the
        short horizons, and the Spearman correlation of ``w*(H_ref)`` with the
        instability without controls.
    """
    m = cell.splits["test"].moments
    lt = config.steps_per_lyapunov
    w_star = oracle_weight(m)
    w_ref = w_star[:, m.at(config.reference_horizon)]
    growth_scaled = cell.oracles["test"].growth * lt
    long_horizons = [h for h in config.eval_horizons_lyapunov if h >= 1.0]
    long_cols = [m.at(int(h * lt)) for h in long_horizons]
    all_cols = [m.at(int(h * lt)) for h in config.eval_horizons_lyapunov]
    part_i = h2a_initial_segments(
        w_star[:, long_cols],
        _small_errors(m, long_cols, config),
        [f"{h:g}" for h in long_horizons],
        n_resamples=config.bootstrap_resamples,
        block=config.bootstrap_block,
        seed=make_rng(config.seed, cell.system, "h2a-initial-segments"),
        level=PRIMARY_LEVEL,
    )
    part_ii = h2a_part_ii(
        w_ref,
        growth_scaled,
        _log_seeds(cell),
        n_resamples=config.bootstrap_resamples,
        block=config.bootstrap_block,
        seed=make_rng(config.seed, cell.system, "h2a-two-part"),
        level=PRIMARY_LEVEL,
    )
    verdict = combine_verdicts(
        [part_i["part_i_verdict"], part_ii["part_ii_verdict"]]
    )
    return {
        **part_i,
        "median_range_unrestricted": _median_range(w_star[:, long_cols]),
        **part_ii,
        "unconditional_spearman_w_lambda": spearman(w_ref, growth_scaled),
        "short_horizon_range_median": _median_range(w_star[:, all_cols]),
        "verdict": verdict,
        "threshold": (
            "(i) upper bound of the median range over initial segments "
            "(small-error regime) < 0.1; (ii) each part's interval inside "
            "(-0.1, 0.1)"
        ),
        "pass": bool(verdict == "pass"),
    }


def _small_errors(m, cols: list[int], config: StudyConfig) -> np.ndarray:
    """Return where both root-mean-square errors are small, per horizon.

    The limit is ``config.linear_regime_rms``. This is the operational form of
    assumption A6 of docs/study/methods_experimental_procedures_v2.md (small
    seeds, no saturation). ``m`` holds the error moments.
    """
    return (np.sqrt(m.sq_cp[:, cols]) <= config.linear_regime_rms) & (
        np.sqrt(m.sq_plp[:, cols]) <= config.linear_regime_rms
    )


def _log_seeds(cell: Cell) -> np.ndarray:
    """Return ``ln(eps_s / rho)`` and ``ln(delta / rho)`` of each test state."""
    m = cell.splits["test"].moments
    return np.column_stack(
        [np.log(m.analog_seed / cell.noise), np.log(m.est_seed / cell.noise)]
    )


def _median_range(weights: np.ndarray) -> float:
    """Return the median over states of the range of ``w*`` over the columns."""
    return float(np.median(np.ptp(weights, axis=1)))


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

    The upper bound must be less than 0.1. ``complete_case`` is the same
    median for the states with all horizons in the small-error regime, from
    the same resamples. It is a sensitivity with no verdict.

    Parameters
    ----------
    w_cols, small : np.ndarray
        Weights, and where both errors are small, shape ``(n, k)``: ``n``
        states in time order, ``k`` horizons of at least 1 LT.
    horizon_labels : list[str]
        Labels of the horizons (LT), for example ``["1", "2", "4"]``.
    """
    weights = _checked_weights(w_cols, small, horizon_labels)
    ranges = _leading_ranges(weights, np.asarray(small, dtype=bool))
    point, values = bootstrap_values(
        lambda idx: np.array(
            [
                ranges.median(idx[ranges.eligible[idx]]),
                ranges.median(idx[ranges.complete[idx]]),
            ]
        ),
        len(weights),
        n_resamples,
        block,
        seed,
    )
    interval, n_failed = interval_block(values[:, 0], level)
    interval_cc, n_failed_cc = interval_block(values[:, 1], level)
    n_eligible = int(ranges.eligible.sum())
    verdict, reason = criterion_verdict(
        float(point[0]),
        *interval,
        H2A_RANGE_BAND,
        (True, False),
        n_states=n_eligible,
    )
    return {
        "median_range": float(point[0]),
        "range_ci": interval,
        "ci_mc_se": list(endpoint_mc_error(values[:, 0], level)),
        "range_n_failed_resamples": n_failed,
        "n_eligible_states": n_eligible,
        "n_excluded_states": int(len(weights) - n_eligible),
        "n_noncontiguous_states": ranges.n_noncontiguous,
        "range_by_span": _range_by_span(ranges, horizon_labels),
        "complete_case": {
            "median_range": float(point[1]),
            "range_ci": interval_cc,
            "n_failed_resamples": n_failed_cc,
            "n_states": int(ranges.complete.sum()),
        },
        "part_i_verdict": verdict,
        "part_i_reason": reason,
    }


def _checked_weights(
    w_cols: np.ndarray, small: np.ndarray, horizon_labels: list[str]
) -> np.ndarray:
    """Return the weights as floats, and refuse arrays that do not agree."""
    weights = np.asarray(w_cols, dtype=float)
    n_cols = weights.shape[1]
    if (
        np.shape(small) != weights.shape
        or len(horizon_labels) != n_cols
        or n_cols < 2
    ):
        raise ValueError(
            "w_cols and small must share a shape (n, k) with k >= 2 "
            "and one label per horizon"
        )
    if not np.all(np.isfinite(weights)):
        raise ValueError("w_cols holds non-finite weights")
    return weights


@dataclass(frozen=True)
class _LeadingRanges:
    """Hold the range of ``w*`` over the leading small-error horizons.

    Attributes
    ----------
    length : np.ndarray
        Number of leading horizons of each state in the small-error regime.
    spread : np.ndarray
        Range of ``w*`` over them, NaN for fewer than two (dimensionless).
    n_horizons : int
        Number of horizons.
    n_noncontiguous : int
        States with two or more small horizons that do not all come first.
    """

    length: np.ndarray
    spread: np.ndarray
    n_horizons: int
    n_noncontiguous: int

    @property
    def eligible(self) -> np.ndarray:
        """Return the states with at least two leading horizons."""
        return self.length >= 2

    @property
    def complete(self) -> np.ndarray:
        """Return the states with every horizon in the small-error regime."""
        return self.length == self.n_horizons

    def median(self, rows: np.ndarray) -> float:
        """Return the median range of the states ``rows``, or NaN if none."""
        if not rows.size:
            return float("nan")
        return float(np.median(self.spread[rows]))


def _leading_ranges(weights: np.ndarray, small: np.ndarray) -> _LeadingRanges:
    """Return the range of ``w*`` over the leading small horizons per state."""
    leading = np.cumprod(small, axis=1).astype(bool)
    length = leading.sum(axis=1)
    high = np.where(leading, weights, -np.inf).max(axis=1)
    low = np.where(leading, weights, np.inf).min(axis=1)
    n_small = small.sum(axis=1)
    return _LeadingRanges(
        length=length,
        spread=np.where(length >= 2, high - low, np.nan),
        n_horizons=weights.shape[1],
        n_noncontiguous=int(((n_small >= 2) & (n_small != length)).sum()),
    )


def _range_by_span(ranges: _LeadingRanges, labels: list[str]) -> dict:
    """Return the median range and the state count per number of horizons."""
    by_span = {}
    for span in range(2, ranges.n_horizons + 1):
        rows = np.flatnonzero(ranges.length == span)
        by_span["-".join(labels[:span])] = {
            "median": ranges.median(rows),
            "n_states": int(rows.size),
        }
    return by_span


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

    A *partial correlation* is the correlation of two variables after the part
    that the controls explain is removed from both. Each interval must be
    inside the open band ``(-0.1, 0.1)``. Part (ii) passes if each part of
    :func:`_weight_parts` passes, and fails if one fails.

    Parameters
    ----------
    w_ref : np.ndarray
        ``w*(H_ref)`` of each state in time order, in ``[0, 1]``.
    growth_scaled : np.ndarray
        ``Lambda_tilde`` of each state (growth rate per Lyapunov time).
    seeds : np.ndarray
        ``ln(eps_s / rho)`` and ``ln(delta / rho)``, shape ``(n, 2)``.
    """
    weight = np.asarray(w_ref, dtype=float)
    growth = np.asarray(growth_scaled, dtype=float)
    _check_part_ii(weight, growth, seeds)
    controls = quadratic_controls(seeds)
    targets = _weight_parts(weight)

    def correlations(idx: np.ndarray) -> np.ndarray:
        """Return the partial correlation of each part on resample ``idx``."""
        out = []
        for domain, target in targets.values():
            rows = idx[domain[idx]]
            out.append(
                _partial_corr(target[rows], growth[rows], controls[rows])
            )
        return np.array(out)

    point, values = bootstrap_values(
        correlations, len(weight), n_resamples, block, seed
    )
    parts = {
        name: _correlation_part(
            float(point[col]), values[:, col], level, int(domain.sum())
        )
        for col, (name, (domain, _)) in enumerate(targets.items())
    }
    return {
        "part_ii": parts,
        "n_w_zero": int((weight == 0.0).sum()),
        "n_w_one": int((weight == 1.0).sum()),
        "controls": (
            "x1, x2, x1^2, x2^2, x1*x2 with x = (ln(eps_s/rho), "
            "ln(delta/rho)) centered on the full-sample mean"
        ),
        "part_ii_verdict": combine_verdicts(
            part["verdict"] for part in parts.values()
        ),
    }


def _check_part_ii(
    weight: np.ndarray, growth: np.ndarray, seeds: np.ndarray
) -> None:
    """Refuse arrays of different lengths, and weights not in ``[0, 1]``."""
    if len(growth) != len(weight) or len(seeds) != len(weight):
        raise ValueError(
            "w_ref, growth_scaled and seeds must have the same length"
        )
    if (
        not np.all(np.isfinite(weight))
        or weight.min() < 0.0
        or weight.max() > 1.0
    ):
        raise ValueError("w_ref must be finite and inside [0, 1]")


def _weight_parts(
    weight: np.ndarray,
) -> dict[str, tuple[np.ndarray, np.ndarray]]:
    """Return the domain (mask of states) and the target of each part.

    * (ii-a) ``zero``: ``1{w* = 0}`` over all states.
    * (ii-b) ``interior``: ``logit w*`` over the states with ``0 < w* < 1``.
    * (ii-c) ``one``: ``1{w* = 1}`` over all states. The full sample adds this
      part one time, if ``w* = 1`` in strictly more than 5 % of the states.

    With ``k`` parts, the probability of a false fail at the band edge is at
    most ``k * alpha / 2``, with ``alpha = 0.05/3``. This union bound counts
    only the near edge.
    """
    everywhere = np.ones(len(weight), dtype=bool)
    is_zero, is_one = weight == 0.0, weight == 1.0
    interior = ~is_zero & ~is_one
    parts = {
        "zero": (everywhere, is_zero.astype(float)),
        "interior": (interior, masked_logit(weight, interior)),
    }
    if 20 * int(is_one.sum()) > len(weight):  # more than 5 %, in integers
        parts["one"] = (everywhere, is_one.astype(float))
    return parts


def quadratic_controls(seeds: np.ndarray) -> np.ndarray:
    """Return the controls ``[x1, x2, x1^2, x2^2, x1 x2]`` of the seeds.

    The seeds are centered on the mean of the given rows. This does not change
    a partial correlation, because a translated polynomial of degree 2 is a
    polynomial of degree 2. It only improves the condition of the least-squares
    design. ``partial_correlation`` adds the intercept.

    Parameters
    ----------
    seeds : np.ndarray
        ``ln(eps_s / rho)`` and ``ln(delta / rho)``, shape ``(n, 2)``
        (dimensionless).

    Raises
    ------
    ValueError
        If ``seeds`` does not have that shape or has a non-finite entry.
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

    The value is NaN if it is not defined: a constant target or variable on the
    given rows, or too few rows for the least-squares fit. The bootstrap counts
    a NaN as a failed resample.

    Parameters
    ----------
    target, variable : np.ndarray
        The two variables, shape ``(n,)``.
    controls : np.ndarray
        Controls, shape ``(n, c)`` for ``c`` controls.
    """
    if (
        target.size <= controls.shape[1] + 2
        or np.ptp(target) == 0.0
        or np.ptp(variable) == 0.0
    ):
        return float("nan")
    with np.errstate(invalid="ignore", divide="ignore"):
        return partial_correlation(target, variable, controls)


def _correlation_part(
    estimate: float, values: np.ndarray, level: float, n_states: int
) -> dict:
    """Return the interval and verdict of one part from its resamples."""
    interval, n_failed = interval_block(values, level)
    verdict, reason = criterion_verdict(
        estimate,
        *interval,
        H2A_PARTIAL_BAND,
        (False, False),
        n_states=n_states,
    )
    return {
        "partial_corr": estimate,
        "ci": interval,
        "ci_mc_se": list(endpoint_mc_error(values, level)),
        "n_states": n_states,
        "n_failed_resamples": n_failed,
        "verdict": verdict,
        "reason": reason,
    }
