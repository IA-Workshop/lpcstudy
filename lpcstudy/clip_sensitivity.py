"""Report how much each verdict depends on the level of the error clip.

The study design is docs/study/proposal_and_methods_v3.md (v3). The study
measures forecast errors against the noise-free truth, and clips each error
at ``ERROR_CLIP`` = 10 sigma_x (v3, section 4). Here sigma_x is the standard
deviation of the x-coordinate. The clip is part of the estimated quantity,
so no verdict depends on the clip level. This module only reports how
sensitive each verdict is to that level: it recomputes the verdict
statistics with the clip level doubled to 20 sigma_x. It reads the arrays
that the forecast code stores, and it works on copies. It never changes a
verdict, never marks a result provisional (v3, section 4), and draws no new
random numbers.

Each bootstrap gets a fresh ``make_rng`` generator with the same labels,
system included, as the verdict that it reads again. Thus the resample
indices are the same, and no shared generator advances. Otherwise a flag
would measure the resampling noise, not the clip. See DEC-0012 (shared
bootstrap and verdict helpers) in docs/agent/records/decisions.md.

``experiments`` calls ``clip_sensitivity_block`` for each system and stores
the result in ``results["clip_sensitivity"]``. ``report`` prints it as the
``clip`` column. Read ``clip_sensitivity_block`` and ``_compute`` first.
Each ``*_part`` function reads one verdict again. The derivations are in
docs/archive/records/work/WU-0002.11e-clip-sensitivity.md.

Terms
-----

The hypotheses (v3, section 2) that this module reads are:

* H1b, "PLP error = seed x amplifier".
* H1c, "Horizon law: horizon grows with log tolerance at rate 1/Lambda".
* Q-N, "How much does N add to the other three?". N is the noise
  sensitivity of the local predictability conditions.
* H2a, "Separation: once the seeds are fixed, w* does not depend on
  horizon or instability".
* H2b, "w* rises with noise level, and with library size below
  saturation".
* H2c, "The closed-form allocator beats a global weight and the better
  single forecaster".
* H2d, "The closed form is within 10% of a learned allocator".
* H2e, "Noise matching: CP and PLP errors become correlated as the library
  grows".
* H3a, "Regimes separate forecast horizons".
* H3b, "Instability sets the horizon, not the weight".
* H3c, "A few regimes cost almost nothing against the closed form".

The allocation rules (v3, section 5) give a weight on CP for each state and
horizon. A0 is CP alone, A1 is PLP alone, and A2 is one global weight for
each horizon. A3 is a learned allocator (a neural network), A4 is the closed
form, and A4o is A4 with the exact seeds (a reference). A5 is a regime
lookup: a regression tree with ``K`` leaves, with one weight for each leaf.

The doubled clip
----------------

Let ``L`` be the clip level and ``H_ref`` the primary horizon (steps). The
code stores a clipped PLP error at ``H_ref`` as ``sigma * L``, with ``sigma
= +-1`` its sign. The *doubled clip* (called P2 in the derivations) moves
each such error to ``sigma * 2 L``. All else stays fixed: the states, the
draws, the unclipped entries, the proxies, the A3 network, the regime tree,
its assignment of draws to regimes, the chosen ``K``, and the bootstrap
resample indices. On the stored arrays, the update is exact:

* An evaluation draw: ``e_P -> e_P + sigma L``.
* The oracle moments of a state with ``q`` clipped draws out of ``M``, and
  ``chi = (1/M) sum sigma e_C`` over the clipped draws:
  ``E e_P^2 -> E e_P^2 + 3 L^2 q / M`` and
  ``E e_C e_P -> E e_C e_P + L chi``. ``E e_C^2`` does not change, because
  CP never clips. This is the *CP hypothesis*, which ``_block`` checks.

For a raw value that is not finite or has ``|raw| >= 2 L``, the update is
what the same code gives at clip level ``2 L``. For a finite raw value in
``(L, 2 L)``, the update is the extreme case, because the code does not
store the raw value. So the flag can fire more often than necessary, never
less often.

The flag
--------

Let ``T`` be the estimate that decides a verdict ``v``, with the interval
``[lo, hi]``. Let ``T2`` and ``v2`` be the same quantities under the
doubled clip. With ``delta = T2 - T`` and the half-width
``hw = (hi - lo) / 2``, the flag is ``(10 |delta| > hw) or (v2 != v)``. The
code multiplies the inequality out, so that the edge is exact in floating
point.

Each verdict is in one of four *tiers*:

* A, exact recomputation: H1b (PLP), H2a(ii), H2b(i), H2b(ii), H2c, H2d
  and H3c.
* B, a bound from counts: H2e, the median of the differences per state.
* C, a count of the affected states: Q-N and H3b.
* D, invariant under the doubled clip by an argument that the code checks
  at run time: H1c and H2a(i) through
  ``L^2 / M > max(theta_max, r_lin)^2``, and H3a through the absence of
  clipped inputs (see ``invariance``). H2a(i) is tier D, and H2a(ii) is
  tier A.

A quantity that the code cannot compute has ``status = "not_computed"`` and
a ``reason``. It never has a False flag.

The code counts each special case. The part entry of H1b counts the 1e-12
floor of its regression (``n_floored``, ``n_floored_2L``). ``h1b_part``
gives what is proved about these counts. The block counts each exception
that it catches in ``n_caught_exceptions``. ``handling.result_counts``
also holds both counts.
"""

from __future__ import annotations

import logging
from collections.abc import Callable
from dataclasses import dataclass, replace
from types import SimpleNamespace

import numpy as np

from .allocation import deployable_profile, global_weight, regime_weight
from .config import StudyConfig
from .criteria import H1_LEVEL, PRIMARY_LEVEL
from .data import make_rng
from .ensemble import DRAW_COLUMN, ERROR_CLIP, EnsembleMoments
from .h1 import H1B_BAND
from .h2 import (
    H2B_LIBRARY_SIZES,
    H2E_LIBRARY_SIZES,
    H2E_NOISES,
    _paired_change,
    _per_state_spearman_counted,
    h2a_part_ii,
    h2c_state_dependence,
    h2d_empirical_comparison,
)
from .h3 import h3c_ratio
from .oracle import oracle_weight
from .statistics import (
    block_bootstrap_counted,
    bootstrap_values,
    criterion_verdict,
    ols_slope,
    percentile_interval,
)

LOG = logging.getLogger("lpcstudy")

# Clip level of the doubled clip (units of sigma_x). The change is upward
# only. The clipped second moments are lower bounds of the unclipped ones,
# and a halved level would clip regular errors on the attractor.
PERTURBED_LEVEL: float = 2.0 * ERROR_CLIP

# The flag fires when ``FLAG_FACTOR * |delta| > hw`` (dimensionless). A
# shift below one tenth of the interval half-width is immaterial: a
# numerical error at least 10 times below the sampling half-width can be
# ignored (NVVUQ.9, "numerical error estimated", in
# docs/agent/governance/LVL1-profile-NVVUQ.md).
FLAG_FACTOR: float = 10.0

# Rules whose mean squared error (MSE) for each state at ``H_ref`` is
# recomputed. The state-optimal rule ``A*`` feeds no verdict.
STATE_RULES: tuple[str, ...] = ("A0", "A1", "A2", "A3", "A4", "A5", "A4o")

# Words of the tier-D statements of ``invariance``. "not_computed" is the
# word of a block that the code cannot compute.
INVARIANCE_EXACT = "exact"
INVARIANCE_NOT_GUARANTEED = "not guaranteed"
INVARIANCE_OUTSIDE = "outside the invariance hypothesis"
INVARIANCE_NOT_COMPUTED = "not_computed"


# The doubled clip, as pure functions.
def clipped_draws(handled: np.ndarray) -> np.ndarray:
    """Return the number of clipped PLP draws at ``H_ref`` for each state.

    A draw counts if its error is finite and beyond the clip, or not finite.

    Parameters
    ----------
    handled : np.ndarray
        The ``handled`` counters of the moments or evaluation draws, shape
        ``(n, len(DRAW_COUNTERS))`` for ``n`` states.

    Returns
    -------
    np.ndarray
        ``error_clips_plp_href + error_clips_nonfinite_href``, shape
        ``(n,)``, int64.
    """
    return (
        handled[:, DRAW_COLUMN["error_clips_plp_href"]]
        + handled[:, DRAW_COLUMN["error_clips_nonfinite_href"]]
    )


def perturb_moments(
    moments: EnsembleMoments, column: int, n_draws: int
) -> EnsembleMoments:
    """Return the oracle moments under the doubled clip.

    Only ``sq_plp`` and ``cross`` at ``column`` change, by the increments of
    the module docstring. ``sq_cp`` does not change (CP hypothesis). The
    first moment ``mean_plp``, the correlation fields and ``kept`` are NOT
    updated. So use the result only in ``oracle_weight``, ``curvature``,
    ``global_weight`` and ``regime_weight``, which read only the three
    second moments. A state with no clipped draw gets ``+ 0.0``, so it does
    not change bit for bit. The input does not change.

    Parameters
    ----------
    moments : EnsembleMoments
        Moments from ``ensemble_moments`` with a reference horizon, so they
        have ``handled`` and ``clip_cross_ref``.
    column : int
        Column of ``H_ref`` in the moment arrays.
    n_draws : int
        Number ``M`` of oracle draws for each state.

    Returns
    -------
    EnsembleMoments
        A copy with the new ``sq_plp`` and ``cross``.

    Raises
    ------
    ValueError
        If ``handled`` or ``clip_cross_ref`` is None: the moments are made
        by hand, or without a reference horizon.
    """
    # The 1e-300 curvature floors of oracle_weight, global_weight and
    # regime_weight are not counted for these moments, for this reason.
    # The curvature is c = E sq_cp - 2 E cross + E sq_plp. CP never clips
    # (checked in _block), so |e_C| <= L and |chi| <= L q / M. Thus the
    # doubled clip changes the curvature by
    # c' - c = 3 L^2 q / M - 2 L chi >= L^2 q / M >= 0, and with q = 0 the
    # curvature does not change bit for bit. So a floor binds under the
    # doubled clip only where it binds already, and the counters
    # curvature_floor and pooled_curvature_floor count those cases.
    if moments.handled is None or moments.clip_cross_ref is None:
        raise ValueError(
            "perturb_moments needs moments with handled and clip_cross_ref "
            "(built by ensemble_moments with a reference horizon)"
        )
    sq_plp, cross = moments.sq_plp.copy(), moments.cross.copy()
    sq_plp[:, column] = (
        sq_plp[:, column]
        + 3.0
        * ERROR_CLIP
        * ERROR_CLIP
        * clipped_draws(moments.handled)
        / n_draws
    )
    cross[:, column] = cross[:, column] + ERROR_CLIP * moments.clip_cross_ref
    return replace(moments, sq_plp=sq_plp, cross=cross)


def perturb_errors(plp_err: np.ndarray, sign: np.ndarray) -> np.ndarray:
    """Return the PLP errors under the doubled clip: ``e_P + sign * L``.

    Parameters
    ----------
    plp_err : np.ndarray
        Stored PLP errors at ``H_ref``, after the clip, any shape (units of
        sigma_x).
    sign : np.ndarray
        ``clip_sign_ref``, the same shape, with the values -1, 0 and +1.
        The value is 0 where the entry is not clipped.

    Returns
    -------
    np.ndarray
        A new array (units of sigma_x). The entries with ``sign == 0`` are
        equal to ``plp_err`` bit for bit.
    """
    return plp_err + ERROR_CLIP * sign


def rule_state_mse(
    weight: np.ndarray, cp_err: np.ndarray, plp_err: np.ndarray
) -> np.ndarray:
    """Return the MSE of an allocation rule for each state at one horizon.

    The expression is that of ``score_rules``. Thus the code can compare the
    recomputation with the stored baseline.

    Parameters
    ----------
    weight, cp_err, plp_err : np.ndarray
        The weight on CP (dimensionless) and the CP and PLP errors at
        ``H_ref`` (units of sigma_x). The shape is ``(n, E)`` for ``n``
        states and ``E`` evaluation draws.

    Returns
    -------
    np.ndarray
        ``mean_r (w e_C + (1 - w) e_P)^2`` over the draws ``r``, shape
        ``(n,)`` (squared error units).
    """

    err = weight * cp_err + (1 - weight) * plp_err
    return (err**2).mean(axis=1)


# The flag rule.
def flag_rule(
    delta: float, lower: float, upper: float, verdict: str, verdict_2l: str
) -> tuple[bool, float | None]:
    """Return the flag: ``10 |delta| > hw``, or a changed verdict.

    Here ``hw = (upper - lower) / 2`` is the half-width of the reported
    interval. The inequality is strict. The code writes it multiplied out,
    never as ``|delta| / hw > 0.1``, so the edge is exact in floating point.
    If ``hw`` is not finite, only the verdict clause applies. This occurs
    with failed resamples at the A3 tail. If ``hw = 0``, the first clause
    is ``delta != 0``.

    Parameters
    ----------
    delta : float
        ``T2 - T``, the change of the estimate.
    lower, upper : float
        The reported interval of the verdict, at the original clip level.
    verdict, verdict_2l : str
        The verdict, and the verdict under the doubled clip.

    Returns
    -------
    tuple[bool, float | None]
        The flag, and the ratio ``|delta| / hw``. The ratio is None if
        ``hw`` is not finite or is 0.
    """
    half_width = (upper - lower) / 2.0
    usable = bool(np.isfinite(half_width))
    flag = bool(
        (usable and FLAG_FACTOR * abs(delta) > half_width)
        or verdict_2l != verdict
    )
    ratio = (
        float(abs(delta) / half_width) if usable and half_width > 0.0 else None
    )
    return flag, ratio


def not_computed(reason: str, n_clipped: int = 0, bound: bool = False) -> dict:
    """Return the entry of a quantity that the code cannot compute.

    The entry is visible in the results, and its flag is None, never False.

    Parameters
    ----------
    reason : str
        Why the code cannot compute the quantity.
    n_clipped : int
        Number of clipped ``H_ref`` draws in the inputs.
    bound : bool
        True for a tier-B entry, with ``delta_bound`` and no ``verdict_2L``.

    Returns
    -------
    dict
        The entry, with ``status = "not_computed"``.
    """
    out = {
        "status": "not_computed",
        "reason": reason,
        "delta_bound" if bound else "delta": None,
        "ratio": None,
        "flag": None,
        "n_clipped_inputs": int(n_clipped),
    }
    if not bound:
        out["verdict_2L"] = None
    return out


def part_entry(
    estimate: float | None,
    interval: list | None,
    verdict: str,
    estimate_2l: float | None,
    interval_2l: list | None,
    verdict_2l: str,
    n_clipped: int,
) -> dict:
    """Return the clip-sensitivity entry of one part with a verdict (tier A).

    Parameters
    ----------
    estimate, interval, verdict
        ``T``, its interval and its verdict, as the verdict code gives them.
        The estimate and the interval are None if not computed.
    estimate_2l, interval_2l, verdict_2l
        The same under the doubled clip. The code only checks that
        ``interval_2l`` is not None.
    n_clipped : int
        Number of clipped ``H_ref`` draws in the changed inputs of this
        part. The value 0 means that the doubled clip does not affect it.

    Returns
    -------
    dict
        ``status``, ``reason``, ``delta`` (``T2 - T``), ``ratio``
        (``|delta| / hw``), ``flag``, ``verdict_2L`` and
        ``n_clipped_inputs``. If ``T`` or ``T2`` is absent or not finite, the
        status is "not_computed", with a ``reason`` and no flag.
    """
    if estimate is None or interval is None:
        return not_computed("the verdict itself is not computed", n_clipped)
    if not np.isfinite(estimate):
        return not_computed("estimate not finite", n_clipped)
    if (
        estimate_2l is None
        or interval_2l is None
        or not np.isfinite(estimate_2l)
    ):
        return not_computed("estimate at 20 sigma_x not finite", n_clipped)
    delta = float(estimate_2l) - float(estimate)
    flag, ratio = flag_rule(
        delta, interval[0], interval[1], verdict, verdict_2l
    )
    return {
        "status": "computed",
        "reason": None,
        "delta": delta,
        "ratio": ratio,
        "flag": flag,
        "verdict_2L": verdict_2l,
        "n_clipped_inputs": int(n_clipped),
    }


def median_bound(diffs: np.ndarray, n_changed: int) -> float:
    """Return the largest move of the median if ``n_changed`` values change.

    This is the tier-B bound of H2e. Let ``d(1) <= ... <= d(n)`` be the
    sorted values and ``a = n_changed``. If at most ``a`` values change, the
    median stays in ``[d(m+1-a), d(m+1+a)]`` for ``n = 2m + 1``, and in
    ``[(d(m-a) + d(m+1-a)) / 2, (d(m+a) + d(m+1+a)) / 2]`` for ``n = 2m``.
    The values are differences of correlations, so they are in ``[-2, 2]``.
    Thus ``d(j)`` is -2 for ``j < 1`` and +2 for ``j > n``.

    Parameters
    ----------
    diffs : np.ndarray
        The differences for each state, finite, 1-D, not empty
        (dimensionless).
    n_changed : int
        ``a``, the number of states whose value can change.

    Returns
    -------
    float
        The larger distance from the median to the two limits
        (dimensionless).

    Raises
    ------
    ValueError
        If ``diffs`` is empty or not finite, or ``n_changed`` is negative.
    """
    d = np.sort(np.asarray(diffs, dtype=float).ravel())
    if d.size == 0 or not np.all(np.isfinite(d)) or n_changed < 0:
        raise ValueError(
            "median_bound needs finite differences and n_changed >= 0"
        )
    n, a = d.size, int(n_changed)

    def at(
        j: int,
    ) -> float:
        """Return ``d(j)`` (1-based), or the range limit outside 1 to n."""
        return -2.0 if j < 1 else 2.0 if j > n else float(d[j - 1])

    m = n // 2
    if n % 2:
        median, lower, upper = float(d[m]), at(m + 1 - a), at(m + 1 + a)
    else:
        median = 0.5 * (float(d[m - 1]) + float(d[m]))
        lower = 0.5 * (at(m - a) + at(m + 1 - a))
        upper = 0.5 * (at(m + a) + at(m + 1 + a))
    return float(max(median - lower, upper - median))


def bound_entry(interval: list | None, bound: float, n_clipped: int) -> dict:
    """Return the clip-sensitivity entry of a tier-B quantity.

    The flag is ``10 * bound > hw``. It has no verdict clause, because the
    code does not recompute a verdict.

    Parameters
    ----------
    interval : list or None
        The reported interval ``[lo, hi]`` of the verdict.
    bound : float
        The bound on the change of the estimate, ``delta_bound``.
    n_clipped : int
        Number of clipped ``H_ref`` draws in the inputs.

    Returns
    -------
    dict
        The entry. If the half-width is not finite, the status is
        "not_computed".
    """
    half_width = (
        np.nan if interval is None else (interval[1] - interval[0]) / 2.0
    )
    if not np.isfinite(half_width):
        return not_computed(
            "interval half-width not finite (a bound has no second clause)",
            n_clipped,
            bound=True,
        )
    ratio = float(bound / half_width) if half_width > 0.0 else None
    return {
        "status": "computed",
        "reason": None,
        "delta_bound": float(bound),
        "ratio": ratio,
        "flag": bool(FLAG_FACTOR * bound > half_width),
        "n_clipped_inputs": int(n_clipped),
    }


def aggregate_flag(parts: dict[str, dict], extra: bool = False) -> bool | None:
    """Return the flag of a criterion with several parts.

    The flag is True if a part fired, or if ``extra`` is True. It is False if
    the code computed every part and no part fired. It is None if the code
    could not compute some part and no part fired.
    """
    flags = [p["flag"] for p in parts.values()]
    if extra or any(f is True for f in flags):
        return True
    return None if any(f is None for f in flags) else False


def _hypothesis(parts: dict[str, dict], **extra: object) -> dict:
    """Return ``{parts, flag, **extra}`` for one hypothesis.

    This function removes the key ``extra_flag`` from ``extra``. If its value
    is True, the flag fires.
    """
    fired = bool(extra.pop("extra_flag", False))
    return {"parts": parts, "flag": aggregate_flag(parts, fired), **extra}


# Recomputation of the tier-A verdict statistics.
def _counted(entry: dict, n_failed: int | None, **more: int) -> dict:
    """Return ``entry`` plus the counts of the recomputation.

    Without these keys, the entry would drop the counts.

    Parameters
    ----------
    entry : dict
        A part entry. The function adds keys and changes no key.
    n_failed : int or None
        Number of failed bootstrap resamples of the recomputed statistic,
        as in the verdict code (*failure rule*: a resample fails if its value
        is not finite, and goes to the unfavorable tail). It is None if the
        recomputation gives no count. The key is ``n_failed_resamples``.
    **more : int
        Other counts, such as ``n_constant_states``.
    """

    return {
        **entry,
        "n_failed_resamples": None if n_failed is None else int(n_failed),
        **more,
    }


def h3c_part(
    original: dict,
    a5_2: np.ndarray,
    a4_2: np.ndarray,
    config: StudyConfig,
    system: str,
    n_clipped: int,
) -> dict:
    """Return H3c under the doubled clip, from ``h3.h3c_ratio``.

    The inputs are the new MSEs of A5 and A4 for each state. The bootstrap
    generator has the same labels as the original verdict.
    """
    out = h3c_ratio(a5_2, a4_2, config, system)
    return _counted(
        part_entry(
            original["A5_over_A4_mse"],
            original["ci"],
            original["verdict"],
            out["A5_over_A4_mse"],
            out["ci"],
            out["verdict"],
            n_clipped,
        ),
        out["n_failed_resamples"],
    )


def h2d_part(
    original: dict,
    a3_2: np.ndarray,
    a4_2: np.ndarray,
    config: StudyConfig,
    system: str,
    n_clipped: int,
) -> dict:
    """Return H2d under the doubled clip, from ``h2.h2d_empirical_comparison``.

    The inputs are the new MSEs of A3 and A4 for each state. The generator
    labels are the same as in the original verdict.
    """
    out = h2d_empirical_comparison(
        {
            "A3": SimpleNamespace(state_mse_ref=a3_2),
            "A4": SimpleNamespace(state_mse_ref=a4_2),
        },
        config,
        system,
    )
    return _counted(
        part_entry(
            original["in_distribution_excess"],
            original["ci"],
            original["verdict"],
            out["in_distribution_excess"],
            out["ci"],
            out["verdict"],
            n_clipped,
        ),
        out["n_failed_resamples"],
    )


def h2c_parts(
    original: dict,
    mse_2: dict[str, np.ndarray],
    calibration_2: SimpleNamespace,
    config: StudyConfig,
    system: str,
    n_clipped: dict[str, int],
) -> dict:
    """Return H2c under the doubled clip, from ``h2.h2c_state_dependence``.

    The better single forecaster on the calibration split can change
    (``best_single_2L``). Then the second part no longer compares the same
    rules. It gets ``delta = None``, ``flag = True`` and ``reason = "best
    single changes at 2L"``, and the flag of the criterion fires.

    Parameters
    ----------
    original : dict
        The ``H2c`` result.
    mse_2 : dict[str, np.ndarray]
        New MSE at ``H_ref`` for each state, for A2, A4, A4o and both single
        forecasters at least (squared error units).
    calibration_2 : SimpleNamespace
        ``.evals`` with ``horizons``, ``cp_err`` and the new ``plp_err`` of
        the calibration split.
    config : StudyConfig
        Configuration.
    system : str
        System name, a label of the bootstrap generator of the verdict.
    n_clipped : dict[str, int]
        Number of clipped ``H_ref`` draws in the inputs, by part name.

    Returns
    -------
    dict
        ``parts``, ``best_single_2L`` and ``flag``.
    """
    out = h2c_state_dependence(
        {k: SimpleNamespace(state_mse_ref=v) for k, v in mse_2.items()},
        calibration_2,
        config,
        system,
    )
    best, best_2 = original["best_single"], out["best_single"]
    parts = {}
    for name in ("A4_minus_A2", f"A4_minus_{best}"):
        old = original[name]
        if name == "A4_minus_A2" or best_2 == best:
            new = out[name]
            parts[name] = _counted(
                part_entry(
                    old["mean"],
                    old["ci"],
                    old["verdict"],
                    new["mean"],
                    new["ci"],
                    new["verdict"],
                    n_clipped[name],
                ),
                new["n_failed_resamples"],
            )
        else:
            parts[name] = {
                "status": "computed",
                "reason": "best single changes at 2L",
                "delta": None,
                "ratio": None,
                "flag": True,
                "verdict_2L": None,
                "n_clipped_inputs": int(n_clipped[name]),
            }
    return _hypothesis(parts, best_single_2L=best_2, extra_flag=best_2 != best)


def h1b_part(
    original: dict,
    sq_plp: np.ndarray,
    sq_plp_2: np.ndarray,
    gain: np.ndarray,
    seed_err: np.ndarray,
    dim: int,
    config: StudyConfig,
    system: str,
    n_clipped: int,
) -> dict:
    """Return H1b (PLP) under the doubled clip.

    The statistic is the ordinary least squares (OLS) slope of
    ``y = 0.5 ln max(E e_P^2, 1e-12)`` on ``x = ln(g d / sqrt(m))``. The
    statistic, the generator and the verdict are those of the PLP regression
    in ``h1.h1b_seed_amplifier``. The generator is a fresh
    ``make_rng(config.seed, system, "bootstrap", "H1b")``. The regressor
    ``x`` does not depend on the errors. If the set of regression states
    with finite values changes, or is empty, the part is not computed.

    Parameters
    ----------
    sq_plp, sq_plp_2 : np.ndarray
        ``E e_P^2`` at ``H_ref``, original and under the doubled clip
        (squared error units).
    gain, seed_err, dim
        The amplifier gain ``g`` (dimensionless), the PLP seed size ``d``
        (v3 writes delta, units of sigma_x) and the dimension ``m``.

    Returns
    -------
    dict
        A ``part_entry`` or ``not_computed`` entry, plus ``n_floored`` and
        ``n_floored_2L``. These count the regression states with
        ``E e_P^2 < 1e-12``, original and under the doubled clip. The entry
        has them also if the part is not computed.
    """
    # Why the floor counts are sufficient. n_floored has the same expression
    # and inputs as H1b.PLP.n_floored, so the two are equal.
    # (i) Under the doubled clip, sq_plp_2 = sq_plp + 3 L^2 q / M with q >= 0
    # (perturb_moments). The sum of a float and a non-negative float is not
    # below the float. So sq_plp_2 >= sq_plp and n_floored_2L <= n_floored:
    # the floor binds under the doubled clip only where it binds already.
    # (ii) A state with q >= 1 has sq_plp_2 >= 3 L^2 / M, above 1e-12 for
    # each M <= 3e14. So under the doubled clip the floor binds only on
    # states with no clipped draw. Where the floor does not bind,
    # np.maximum returns its first argument unchanged. The code does not
    # prove that the floor never binds: n_floored is a sentinel (expected
    # value 0), and the entry reports it.
    x_all = np.log(gain * seed_err / np.sqrt(dim))
    keep = np.isfinite(x_all) & np.isfinite(
        0.5 * np.log(np.maximum(sq_plp, 1e-12))
    )
    y_2 = 0.5 * np.log(np.maximum(sq_plp_2, 1e-12))
    floored = {
        "n_floored": int(
            (sq_plp < 1e-12)[keep].sum()
        ),  # the floor binds at the original clip level
        "n_floored_2L": int((sq_plp_2 < 1e-12)[keep].sum()),
    }  # ... and under the doubled clip
    if not np.array_equal(keep, np.isfinite(x_all) & np.isfinite(y_2)):
        return {
            **not_computed("regression states change at 20 sigma_x", n_clipped),
            **floored,
        }
    x, y = x_all[keep], y_2[keep]
    if len(x) == 0:
        return {**not_computed("no regression state", n_clipped), **floored}
    boot = block_bootstrap_counted(
        lambda idx: ols_slope(x[idx], y[idx]),
        len(x),
        config.bootstrap_resamples,
        config.bootstrap_block,
        make_rng(config.seed, system, "bootstrap", "H1b"),
        H1_LEVEL,
    )
    verdict_2, _ = criterion_verdict(
        boot.estimate, boot.lower, boot.upper, H1B_BAND, n_states=len(x)
    )
    plp = original["PLP"]
    return {
        **_counted(
            part_entry(
                plp["slope"],
                plp["ci"],
                original["verdict"],
                boot.estimate,
                [boot.lower, boot.upper],
                verdict_2,
                n_clipped,
            ),
            boot.n_failed,
        ),
        **floored,
    }


def h2a_parts(
    original: dict,
    w_ref_2: np.ndarray,
    growth_scaled: np.ndarray,
    seeds: np.ndarray,
    config: StudyConfig,
    system: str,
    n_clipped: int,
) -> dict:
    """Return H2a(ii) under the doubled clip, from ``h2.h2a_part_ii``.

    The input is the new best weight ``w*(H_ref)``. The generator labels are
    those of the original verdict. The ``w* = 1`` part exists only if
    ``w* = 1`` holds for more than 5% of the states. So a part can exist at
    one clip level and not at the other. A part of the original that is
    absent under the doubled clip is not computed. A part that only the
    doubled clip has gets no entry, but it fires the flag of the criterion.
    ``parts_2L`` lists the parts under the doubled clip.
    """
    out = h2a_part_ii(
        w_ref_2,
        growth_scaled,
        seeds,
        n_resamples=config.bootstrap_resamples,
        block=config.bootstrap_block,
        seed=make_rng(config.seed, system, "h2a-two-part"),
        level=PRIMARY_LEVEL,
    )
    parts = {}
    for name, old in original["part_ii"].items():
        new = out["part_ii"].get(name)
        parts[name] = (
            not_computed("part absent at 20 sigma_x", n_clipped)
            if new is None
            else _counted(
                part_entry(
                    old["partial_corr"],
                    old["ci"],
                    old["verdict"],
                    new["partial_corr"],
                    new["ci"],
                    new["verdict"],
                    n_clipped,
                ),
                new["n_failed_resamples"],
            )
        )
    return _hypothesis(
        parts,
        parts_2L=list(out["part_ii"]),
        extra_flag=set(out["part_ii"]) != set(original["part_ii"]),
    )


def h2b_noise_part(
    original: dict,
    w_by_noise_2: np.ndarray,
    levels: np.ndarray,
    config: StudyConfig,
    system: str,
    n_clipped: int,
) -> dict:
    """Return H2b(i) under the doubled clip.

    The statistic is the mean over the states of the Spearman correlation of
    ``w*(H_ref)`` with the noise level ``rho``. The statistic, the generator
    ``make_rng(config.seed, system, "bootstrap", "H2b-noise")``, the level
    ``1 - 0.05/3`` and the verdict rule are those of
    ``h2.h2b_knob_response``.
    """
    rho_corr, n_constant = _per_state_spearman_counted(levels, w_by_noise_2)
    point, values = bootstrap_values(
        lambda idx: float(np.mean(rho_corr[idx])),
        len(rho_corr),
        config.bootstrap_resamples,
        config.bootstrap_block,
        make_rng(config.seed, system, "bootstrap", "H2b-noise"),
    )
    lower, upper, n_failed = percentile_interval(values, PRIMARY_LEVEL)
    verdict_2, _ = criterion_verdict(
        float(point),
        lower,
        upper,
        (0.0, np.inf),
        (False, True),
        n_states=len(rho_corr),
    )
    return _counted(
        part_entry(
            original["mean_state_spearman"],
            original["ci"],
            original["verdict"],
            float(point),
            [lower, upper],
            verdict_2,
            n_clipped,
        ),
        n_failed,
        n_constant_states=int(n_constant),
    )


def h2b_library_part(
    original: dict,
    low_2: np.ndarray,
    high_2: np.ndarray,
    rho: float,
    config: StudyConfig,
    system: str,
    n_clipped: int,
) -> dict:
    """Return H2b(ii) under the doubled clip, from ``h2._paired_change``.

    The inputs are the new weights. The labels and the level are the same as
    in the original verdict.
    """
    fields, verdict_2, _ = _paired_change(
        low_2,
        high_2,
        config,
        PRIMARY_LEVEL,
        (system, "h2b-library-change", f"{rho:g}"),
        "mean_change",
        mc_error=True,
    )
    return _counted(
        part_entry(
            original["mean_change"],
            original["ci"],
            original["verdict"],
            fields["mean_change"],
            fields["ci"],
            verdict_2,
            n_clipped,
        ),
        fields["n_failed_resamples"],
    )


# Orchestration.
def _part_names(results: dict) -> dict[str, list[str]]:
    """Return the parts of each tier-A or tier-B criterion in ``results``.

    The parts are in the order of the report.
    """
    names: dict[str, list[str]] = {}
    if "H1b" in results:
        names["H1b"] = ["PLP"]
    if "H2a" in results:
        names["H2a"] = list(results["H2a"]["part_ii"])
    if "H2b" in results:
        names["H2b"] = ["noise", "library_change"]
    if "H2c" in results:
        names["H2c"] = [
            "A4_minus_A2",
            f"A4_minus_{results['H2c']['best_single']}",
        ]
    if "H2d" in results:
        names["H2d"] = ["A4_over_A3"]
    if "H2e" in results:
        names["H2e"] = list(results["H2e"]["by_noise"])
    if "H3c" in results:
        names["H3c"] = ["A5_over_A4"]
    return names


class _BaselineMismatch(Exception):
    """Signal that the recomputation does not give the stored weights or MSEs.

    This is a defect, not a finding. The block then reports "not_computed"
    with the reason.
    """


def _all_not_computed(results: dict, reason: str) -> dict:
    """Return each part as not computed, with ``reason``.

    This is the fallback for the whole block.
    """
    return {
        h: _hypothesis({n: not_computed(reason) for n in parts})
        for h, parts in _part_names(results).items()
    }


def _arrays_missing(cells: list) -> str | None:
    """Return a reason if a moments object lacks the two clip arrays.

    Parameters
    ----------
    cells : list
        Pairs ``(name, moments)``.

    Returns
    -------
    str or None
        The reason, or None if each object has ``handled`` and
        ``clip_cross_ref``.
    """
    for name, moments in cells:
        if moments.handled is None or moments.clip_cross_ref is None:
            return (
                f"clip arrays absent in {name} moments (hand-built, or made "
                "without a reference horizon)"
            )
    return None


def _cp_clips(objects: list) -> int:
    """Return the sum of ``error_clips_cp`` over the objects with totals.

    The function skips views, because they have no totals.
    """
    return int(
        sum(
            o.clip_entries["error_clips_cp"]
            for o in objects
            if o.clip_entries is not None
        )
    )


def _unique_cells(*groups: dict) -> list:
    """Return the distinct cells of the sweep dictionaries, in a stable order.

    A cell can be in both dictionaries.
    """
    seen: dict[int, object] = {}
    for group in groups:
        for cell in group.values():
            seen.setdefault(id(cell), cell)
    return list(seen.values())


def clip_sensitivity_block(
    cell,
    rules,
    weights: dict[str, np.ndarray],
    scores: dict,
    noise_cells: dict,
    library_cells: dict,
    results: dict,
    config: StudyConfig,
) -> dict:
    """Return the ``clip_sensitivity`` result of one system.

    The module docstring gives the definitions. This is a report-only
    block. It catches each exception in it, so that a defect here cannot
    stop a run and lose the verdicts.

    Parameters
    ----------
    cell : Cell
        The core cell (all splits, all horizons, with evaluation draws).
    rules : FittedRules
        The rules fitted on the core cell.
    weights : dict[str, np.ndarray]
        ``rule_weights`` of the test split for each rule, shape
        ``(n, E, nH)`` for ``nH`` horizons (dimensionless).
    scores : dict[str, RuleScores]
        ``score_rules`` of the test split. Its ``state_mse_ref`` is the
        baseline of the recomputation.
    noise_cells : dict[float, Cell]
        The noise sweep, as given to ``h2b_knob_response``.
    library_cells : dict[tuple[float, int], Cell]
        The library sweep.
    results : dict
        The results of the system so far: ``H1b``, ``H2a``, ``H2b``,
        ``H2c``, ``H2d``, ``H2e`` and ``H3c``. The block skips an absent
        criterion.
    config : StudyConfig
        Configuration.

    Returns
    -------
    dict
        ``clip_level``, ``perturbed_level``, ``status`` ("computed" or
        "not_computed", with ``reason``), ``href_clipped_draws``,
        ``held_fixed_entries``, ``test_eval_clipped_entries``,
        ``share_test``, ``weight_shift``, ``by_hypothesis`` (``parts`` and
        ``flag`` for each criterion), ``invariance``, ``affected_states``
        and ``n_caught_exceptions``.

    Notes
    -----
    ``share_test`` gives, for each rule, the share of the pooled squared
    error on the test draws with a clipped PLP error. It shows where the
    error is. For A0 it is the share of the CP squared error. Only its
    change under the doubled clip is 0.

    The block catches each exception, records it as ``status =
    "not_computed"`` with ``reason = "error: <repr>"``, and logs it with
    ``LOG.exception``. ``run_robustness`` uses the same pattern.
    ``n_caught_exceptions`` counts the exceptions that the three broad
    ``except`` clauses of this module catch: one for each failed criterion
    in ``_guarded``, one for the whole block here, and one for a failed list
    of the parts in ``_failed``. The count is 0 if there is no exception. It
    is a sentinel, with the expected value 0. A refusal with its own reason
    (absent arrays, a CP clip, a baseline that the code does not reproduce)
    is not an exception, and the count does not include it.
    """
    caught: list[str] = []
    try:
        return _block(
            cell,
            rules,
            weights,
            scores,
            noise_cells,
            library_cells,
            results,
            config,
            caught,
        )
    # Report-only block: record and log the error, and do not stop the run.
    except Exception as exc:  # noqa: BLE001
        LOG.exception("clip sensitivity: block not computed: %r", exc)
        caught.append(repr(exc))
        return _failed(results, f"error: {exc!r}", len(caught))


def _failed(results: dict, reason: str, n_caught: int = 0) -> dict:
    """Return a block that is not computed, with each part not computed.

    Each part has the reason, and no part has a False flag.

    Parameters
    ----------
    results : dict
        The results of the system, for the list of the parts.
    reason : str
        Why the block is not computed.
    n_caught : int
        Number of exceptions that the code caught before this call. If the
        list of the parts fails, the function logs it and adds one.

    Returns
    -------
    dict
        The block, with ``status = "not_computed"``.
    """
    try:
        by_hypothesis = _all_not_computed(results, reason)
    # Malformed results: there are no parts to list, but the reason stays.
    except Exception as exc:  # noqa: BLE001
        LOG.exception(
            "clip sensitivity: the parts of the failed block could not be "
            "listed: %r",
            exc,
        )
        by_hypothesis = {}
        n_caught += 1
    return {
        "clip_level": ERROR_CLIP,
        "perturbed_level": PERTURBED_LEVEL,
        "status": "not_computed",
        "reason": reason,
        "by_hypothesis": by_hypothesis,
        "invariance": dict.fromkeys(
            ("H1c", "H2a_i", "H3a"), INVARIANCE_NOT_COMPUTED
        ),
        "affected_states": {"Q-N": None, "H3b": None},
        "n_caught_exceptions": int(n_caught),
    }


def _block(
    cell,
    rules,
    weights,
    scores,
    noise_cells,
    library_cells,
    results,
    config,
    caught: list[str],
) -> dict:
    """Return the body of ``clip_sensitivity_block``.

    The function checks the inputs first: the clip arrays, and the CP
    hypothesis. The caller catches each exception that this function
    raises. ``caught`` collects the repr of each exception that the code
    catches while it builds the block. The list belongs to the caller, so
    the count stays if the whole block fails later.
    """
    out: dict = {
        "clip_level": ERROR_CLIP,
        "perturbed_level": PERTURBED_LEVEL,
        "status": "computed",
        "reason": None,
    }
    con, cal, test = (
        cell.splits[s] for s in ("construction", "calibration", "test")
    )
    sweeps = _unique_cells(noise_cells, library_cells)
    reason = _arrays_missing(
        [
            ("core construction", con.moments),
            ("core calibration", cal.moments),
            ("core test", test.moments),
            *(
                (f"sweep cell {i}", c.splits["test"].moments)
                for i, c in enumerate(sweeps)
            ),
        ]
    )
    if reason is None and (
        cal.evals.clip_sign_ref is None or test.evals.clip_sign_ref is None
    ):
        reason = "clip_sign_ref absent in the core evaluation draws"
    if reason is None:
        n_cp = _cp_clips(
            [
                *(s.moments for s in cell.splits.values()),
                *(s.evals for s in cell.splits.values() if s.evals is not None),
                *(c.splits["test"].moments for c in sweeps),
            ]
        )
        if n_cp:
            reason = f"CP clip sentinel nonzero ({n_cp} entries)"
    if reason is not None:
        return _failed(results, reason, len(caught))
    try:
        out.update(
            _compute(
                cell,
                rules,
                weights,
                scores,
                noise_cells,
                library_cells,
                results,
                config,
                sweeps,
                caught,
            )
        )
    except _BaselineMismatch as exc:
        return _failed(results, str(exc), len(caught))
    out["n_caught_exceptions"] = len(caught)
    return out


def _guarded(names: list[str], build, tier_b: bool, caught: list[str]) -> dict:
    """Return ``build()``, or each part not computed if ``build`` raises.

    The function logs and counts the error: it appends its repr to
    ``caught``, which gives ``n_caught_exceptions`` of the block.
    """
    try:
        return build()
    # A flag that cannot be computed is reported, not fatal.
    except Exception as exc:  # noqa: BLE001
        LOG.exception("clip sensitivity: %s", exc)
        caught.append(repr(exc))
        return _hypothesis(
            {n: not_computed(f"error: {exc!r}", bound=tier_b) for n in names}
        )


@dataclass(frozen=True)
class _ClipCounts:
    """What the P2 clip changed in the arrays of one main cell.

    ``per_state`` holds the clipped draws per state of each oracle ensemble,
    ``draws`` the clipped draws per ensemble at ``H_ref``, and ``entries`` the
    clipped array entries per ensemble over every horizon.
    """

    per_state: dict[str, np.ndarray]
    draws: dict[str, int]
    entries: dict[str, int]


@dataclass(frozen=True)
class _Refit:
    """A2 and A5 refitted from the perturbed oracle moments.

    ``a2`` and ``a5`` are ``(original, perturbed)`` weight pairs on the oracle
    horizons, ``col`` is the ``H_ref`` column, ``empty`` marks the regimes
    without a calibration member, and ``empty_used`` is true if a test draw
    falls in one of them. ``test_moments`` are the perturbed test moments.
    """

    a2: tuple[np.ndarray, np.ndarray]
    a5: tuple[np.ndarray, np.ndarray]
    col: int
    regime_test: np.ndarray
    empty: np.ndarray
    empty_used: bool
    test_moments: EnsembleMoments


def _compute(
    cell,
    rules,
    weights,
    scores,
    noise_cells,
    library_cells,
    results,
    config,
    sweeps,
    caught: list[str],
) -> dict:
    """Return the body of ``clip_sensitivity_block`` for inputs with the arrays.

    The function recomputes the weights of A2 and A5 from the new oracle
    moments. It makes sure that the recomputation at the original clip level
    gives the stored baseline. Then it builds each criterion again.
    ``caught`` gets the repr of each failed criterion (see ``_guarded``).

    Raises
    ------
    _BaselineMismatch
        If the recomputation does not give the stored baseline, the clip
        arrays disagree, or the bitwise A5 check of H3a fails.
    """
    counts = _count_clips(cell)
    refit = _refit_weights(cell, rules, config)
    a2_shift = refit.a2[1][refit.col] - refit.a2[0][refit.col]
    a5_shift = np.max(
        np.abs(refit.a5[1][:, refit.col] - refit.a5[0][:, refit.col])
    )
    mse_2, share = _rescore_rules(cell, weights, scores, refit, config)
    names = _part_names(results)
    builders = {
        **_state_rule_builders(cell, results, config, mse_2, counts, refit),
        **_moment_builders(cell, results, config, counts, refit),
        "H2b": lambda: _h2b(
            results["H2b"],
            noise_cells,
            library_cells,
            config,
            config.n_oracle_draws,
        ),
        "H2e": lambda: _h2e(results["H2e"], library_cells, config),
    }
    out = {
        "href_clipped_draws": counts.draws,
        "held_fixed_entries": counts.entries["construction_oracle"]
        + counts.entries["calibration_oracle"]
        + counts.entries["calibration_eval"],
        "test_eval_clipped_entries": counts.entries["test_eval"],
        "weight_shift": {"A2": float(a2_shift), "A5_max": float(a5_shift)},
        "share_test": share,
        "by_hypothesis": {
            name: _guarded(names[name], build, name == "H2e", caught)
            for name, build in builders.items()
            if name in names
        },
        "affected_states": {
            "Q-N": sum(int((q > 0).sum()) for q in counts.per_state.values()),
            "H3b": int((counts.per_state["construction_oracle"] > 0).sum()),
        },
        "invariance": invariance(
            config,
            {
                name: (counts.entries[name], counts.draws[name])
                for name in (
                    "test_eval",
                    "calibration_eval",
                    "calibration_oracle",
                    "construction_oracle",
                )
            },
            float(a5_shift),
            refit.empty_used,
        ),
    }
    if out["invariance"]["H3a"] == INVARIANCE_EXACT:
        _check_invariant_weights(refit)
    return out


def _count_clips(cell) -> _ClipCounts:
    """Count the clipped draws and entries of the main cell.

    Raises
    ------
    _BaselineMismatch
        If ``clip_sign_ref`` disagrees with ``handled`` in an evaluation set.
    """
    con, cal, test = (
        cell.splits[s] for s in ("construction", "calibration", "test")
    )
    ensembles = {
        "construction_oracle": con.moments,
        "calibration_oracle": cal.moments,
        "calibration_eval": cal.evals,
        "test_oracle": test.moments,
        "test_eval": test.evals,
    }
    draws = {}
    for name, ensemble in ensembles.items():
        draws[name] = int(clipped_draws(ensemble.handled).sum())
        if name.endswith("_eval") and draws[name] != int(
            np.abs(ensemble.clip_sign_ref).sum()
        ):
            raise _BaselineMismatch(
                f"clip_sign_ref disagrees with handled in the {name} draws"
            )
    return _ClipCounts(
        per_state={
            name: clipped_draws(ensemble.handled)
            for name, ensemble in ensembles.items()
            if name.endswith("_oracle")
        },
        draws=draws,
        entries={
            name: int(
                ensemble.clip_entries["error_clips_plp"]
                + ensemble.clip_entries["error_clips_nonfinite"]
            )
            for name, ensemble in ensembles.items()
        },
    )


def _refit_weights(cell, rules, config: StudyConfig) -> _Refit:
    """Refit A2 and A5 from the perturbed moments (the fitting channel).

    The tree and the regime assignment are held fixed. A regime with no
    calibration member takes the fallback A2' (the construction oracle).

    Raises
    ------
    _BaselineMismatch
        If the unperturbed refit differs from the stored weights, or the empty
        regimes differ from those of the map.
    """
    con, cal, test = (
        cell.splits[s] for s in ("construction", "calibration", "test")
    )
    col = con.moments.at(config.reference_horizon)
    con_2, cal_2, test_2 = (
        perturb_moments(s.moments, col, config.n_oracle_draws)
        for s in (con, cal, test)
    )
    rmap = rules.regimes[rules.chosen_regimes]
    regime_cal, regime_test = (
        rmap.assign(
            deployable_profile(
                s.evals, rules.proxies, cell.noise, config.steps_per_lyapunov
            )
        )
        for s in (cal, test)
    )
    empty = np.array(
        [not (regime_cal == k).any() for k in range(rmap.n_regimes)]
    )
    if rmap.empty is not None and not np.array_equal(rmap.empty, empty):
        raise _BaselineMismatch(
            "the empty regimes of the map disagree with the calibration "
            "assignment"
        )

    def regime_weights(
        fallback: np.ndarray, moments: EnsembleMoments
    ) -> np.ndarray:
        """Return the weights of calibrate_regimes, one row per regime."""
        # An empty regime keeps the fallback. The others get regime_weight.
        table = np.tile(fallback, (rmap.n_regimes, 1)).astype(float)
        for k in np.nonzero(~empty)[0]:
            table[k] = regime_weight(moments, np.nonzero(regime_cal == k)[0])
        return table

    a2_0, a2_2 = global_weight(con.moments), global_weight(con_2)
    a5_0, a5_2 = regime_weights(a2_0, cal.moments), regime_weights(a2_2, cal_2)
    if not (
        np.array_equal(a2_0, rules.global_weights)
        and np.array_equal(a5_0, rmap.weights)
    ):
        raise _BaselineMismatch("baseline A2 or A5 weights not reproduced")
    return _Refit(
        a2=(a2_0, a2_2),
        a5=(a5_0, a5_2),
        col=col,
        regime_test=regime_test,
        empty=empty,
        empty_used=bool(empty[regime_test].any()),
        test_moments=test_2,
    )


def _rescore_rules(
    cell, weights, scores, refit: _Refit, config: StudyConfig
) -> tuple[dict[str, np.ndarray], dict[str, float | None]]:
    """Return the perturbed per-state MSE of every rule (evaluation channel).

    The second item is the share of the test squared error at ``H_ref`` that
    the clipped draws carry, per rule.

    Raises
    ------
    _BaselineMismatch
        If the original weights or MSE at ``H_ref`` are not reproduced.
    """
    evals = cell.splits["test"].evals
    ecol = int(np.nonzero(evals.horizons == config.reference_horizon)[0][0])
    cp, plp = evals.cp_err[:, :, ecol], evals.plp_err[:, :, ecol]
    plp_2 = perturb_errors(plp, evals.clip_sign_ref)
    (a2_0, a2_2), (a5_0, a5_2) = refit.a2, refit.a5
    col, regime = refit.col, refit.regime_test
    w_0 = {r: weights[r][:, :, ecol] for r in STATE_RULES}
    w_2 = {
        **w_0,
        "A2": np.broadcast_to(a2_2[col], plp.shape),
        "A5": a5_2[regime, col],
    }
    if not (
        np.array_equal(w_0["A5"], a5_0[regime, col])
        and np.array_equal(w_0["A2"], np.broadcast_to(a2_0[col], plp.shape))
        and all(
            np.array_equal(
                rule_state_mse(w_0[r], cp, plp), scores[r].state_mse_ref
            )
            for r in STATE_RULES
        )
    ):
        raise _BaselineMismatch(
            "baseline A2/A5 weights or per-state MSE at H_ref not reproduced"
        )
    clipped = evals.clip_sign_ref != 0

    def share(rule: str) -> float | None:
        """Return the share of the squared error on clipped test draws."""
        h2 = (w_0[rule] * cp + (1 - w_0[rule]) * plp) ** 2
        return float(h2[clipped].sum() / h2.sum()) if h2.sum() > 0 else None

    mse_2 = {r: rule_state_mse(w_2[r], cp, plp_2) for r in STATE_RULES}
    return mse_2, {r: share(r) for r in ("A0", "A1", "A2", "A3", "A4", "A5")}


def _state_rule_builders(
    cell,
    results: dict,
    config: StudyConfig,
    mse_2: dict[str, np.ndarray],
    counts: _ClipCounts,
    refit: _Refit,
) -> dict[str, Callable[[], dict]]:
    """Return the builders of the criteria that read per-state rule errors."""
    draws = counts.draws

    def build_h3c() -> dict:
        """Return H3c, with the new regime and A4 errors."""
        n_clipped = (
            draws["test_eval"]
            + draws["calibration_oracle"]
            + refit.empty_used * draws["construction_oracle"]
        )
        part = h3c_part(
            results["H3c"],
            mse_2["A5"],
            mse_2["A4"],
            config,
            cell.system,
            n_clipped,
        )
        return _hypothesis({"A5_over_A4": part})

    def build_h2d() -> dict:
        """Return H2d, with the new A3 and A4 errors."""
        part = h2d_part(
            results["H2d"],
            mse_2["A3"],
            mse_2["A4"],
            config,
            cell.system,
            draws["test_eval"],
        )
        return _hypothesis({"A4_over_A3": part})

    def build_h2c() -> dict:
        """Return H2c, with the new calibration errors."""
        evals = cell.splits["calibration"].evals
        plp = evals.plp_err.copy()
        col = int(np.nonzero(evals.horizons == config.reference_horizon)[0][0])
        plp[:, :, col] = perturb_errors(plp[:, :, col], evals.clip_sign_ref)
        calibration_2 = SimpleNamespace(
            evals=SimpleNamespace(
                horizons=evals.horizons, cp_err=evals.cp_err, plp_err=plp
            )
        )
        shared = draws["test_eval"] + draws["calibration_eval"]
        n_clipped = {
            "A4_minus_A2": shared + draws["construction_oracle"],
            _part_names(results)["H2c"][1]: shared,
        }
        return h2c_parts(
            results["H2c"], mse_2, calibration_2, config, cell.system, n_clipped
        )

    return {"H3c": build_h3c, "H2d": build_h2d, "H2c": build_h2c}


def _moment_builders(
    cell,
    results: dict,
    config: StudyConfig,
    counts: _ClipCounts,
    refit: _Refit,
) -> dict[str, Callable[[], dict]]:
    """Return the builders of the criteria that read the test moments."""
    moments = cell.splits["test"].moments
    col = moments.at(config.reference_horizon)
    n_clipped = counts.draws["test_oracle"]

    def build_h1b() -> dict:
        """Return H1b for PLP, with the new test moments."""
        part = h1b_part(
            results["H1b"],
            moments.sq_plp[:, col],
            refit.test_moments.sq_plp[:, col],
            cell.oracles["test"].gains[:, config.reference_horizon - 1],
            moments.est_seed,
            cell.ctx.spec.dim,
            config,
            cell.system,
            n_clipped,
        )
        return _hypothesis({"PLP": part})

    def build_h2a() -> dict:
        """Return H2a(ii), with the two seeds as controls."""
        seeds = np.column_stack(
            [
                np.log(moments.analog_seed / cell.noise),
                np.log(moments.est_seed / cell.noise),
            ]
        )
        return h2a_parts(
            results["H2a"],
            oracle_weight(refit.test_moments)[:, col],
            cell.oracles["test"].growth * config.steps_per_lyapunov,
            seeds,
            config,
            cell.system,
            n_clipped,
        )

    return {"H1b": build_h1b, "H2a": build_h2a}


def _check_invariant_weights(refit: _Refit) -> None:
    """Check P-c of Amendment 1 where H3a is reported as exactly invariant.

    With no clipped entry feeding A5 or the Kaplan-Meier order, the A5 weights
    at ``H_ref`` that H3a reads must be bitwise unchanged. The row of an empty
    regime matters only if a test draw falls in one. A failure is a defect, not
    a finding.
    """
    rows = ~refit.empty | refit.empty_used
    original, perturbed = (a5[rows, refit.col] for a5 in refit.a5)
    if not np.array_equal(perturbed, original):
        raise _BaselineMismatch(
            "P-c failed: the A5 weights at H_ref changed although no "
            "clipped entry feeds H3a (defect)"
        )


def invariance(
    config: StudyConfig,
    counts: dict[str, tuple[int, int]],
    a5_shift: float = 0.0,
    empty_regime_used: bool = False,
) -> dict[str, str]:
    """Return the tier-D statements, checked at run time.

    The code checks the hypotheses of each argument, as NVVUQ.14 ("theorem
    hypotheses", docs/agent/governance/LVL1-profile-NVVUQ.md) requires.
    H1c and H2a(i) read only the test oracle, never a fitted weight. A
    horizon where the doubled clip changes a value has a clipped draw, so
    its mean square is at least ``L^2 / M``. Let ``theta_max`` be the
    largest error tolerance and ``r_lin`` the error limit of the small-error
    regime (units of sigma_x). If ``L^2 / M > max(theta_max, r_lin)^2``, the
    statistic is already above the threshold, or not small, at ``L``. Then
    it does not change. If the inequality fails, the statement is "outside
    the invariance hypothesis".

    H3a reads the A5 weights and the Kaplan-Meier regime order, from the
    calibration oracle. A regime with no calibration member gets its weight
    from the construction oracle. H3a also reads the test and calibration
    evaluation errors. H3a is "exact" only if none of these inputs has a
    clipped entry at a horizon. The construction oracle counts only if a
    test draw is in an empty regime. Otherwise the statement is
    ``"not guaranteed: " + "; ".join(causes)``. Each cause gives the source,
    its total, its count at ``H_ref`` and what it feeds. "Not guaranteed"
    does not mean "changed".

    Parameters
    ----------
    config : StudyConfig
        Configuration: ``thresholds``, ``linear_regime_rms`` and
        ``n_oracle_draws``.
    counts : dict[str, tuple[int, int]]
        For ``test_eval``, ``calibration_eval``, ``calibration_oracle`` and
        ``construction_oracle``: the clipped PLP entries at all horizons,
        and the clipped draws at ``H_ref``. A clipped entry is finite and
        beyond the clip, or not finite.
    a5_shift : float, optional
        ``max_k |A5'_k - A5_k|`` at ``H_ref``, for the calibration-oracle
        cause (dimensionless).
    empty_regime_used : bool, optional
        True if a test draw is in a regime with no calibration member.

    Returns
    -------
    dict[str, str]
        ``H1c`` and ``H2a_i`` ("exact" or "outside the invariance
        hypothesis"), and ``H3a`` ("exact" or "not guaranteed: <causes>").
    """
    holds = ERROR_CLIP**2 / config.n_oracle_draws > max(
        max(config.thresholds) ** 2, config.linear_regime_rms**2
    )
    note = {
        "test_eval": ("test evaluation", ""),
        "calibration_eval": (
            "calibration evaluation",
            "; Kaplan-Meier regime order",
        ),
        "calibration_oracle": (
            "calibration oracle",
            f"; A5 weights, A5_max shift {a5_shift:.3g}",
        ),
        "construction_oracle": (
            "construction oracle",
            "; A2 fallback of an empty regime",
        ),
    }
    causes = []
    for key, (label, what) in note.items():
        total, at_ref = counts[key]
        if total and (key != "construction_oracle" or empty_regime_used):
            causes.append(
                f"{label}: {total} clipped entries ({at_ref} at H_ref{what})"
            )
    return {
        "H1c": INVARIANCE_EXACT if holds else INVARIANCE_OUTSIDE,
        "H2a_i": INVARIANCE_EXACT if holds else INVARIANCE_OUTSIDE,
        "H3a": (
            INVARIANCE_EXACT
            if not causes
            else INVARIANCE_NOT_GUARANTEED + ": " + "; ".join(causes)
        ),
    }


def _weights_at_ref(
    cell, config: StudyConfig, m_draws: int
) -> tuple[np.ndarray, np.ndarray, int]:
    """Return ``w*(H_ref)`` of the test states of a sweep cell, doubled clip.

    The function also returns the number of clipped draws for each state,
    and the column of ``H_ref``.
    """
    m = cell.splits["test"].moments
    col = m.at(config.reference_horizon)
    return (
        oracle_weight(perturb_moments(m, col, m_draws))[:, col],
        clipped_draws(m.handled),
        col,
    )


def _h2b(
    original: dict,
    noise_cells: dict,
    library_cells: dict,
    config: StudyConfig,
    m_draws: int,
) -> dict:
    """Return H2b(i) and H2b(ii) under the doubled clip.

    The sweep cells have their own clip arrays.
    """
    levels = np.array(sorted(noise_cells))
    pieces = [_weights_at_ref(noise_cells[r], config, m_draws) for r in levels]
    system = noise_cells[min(noise_cells)].system
    noise = h2b_noise_part(
        original["noise"],
        np.column_stack([p[0] for p in pieces]),
        levels,
        config,
        system,
        int(sum(p[1].sum() for p in pieces)),
    )
    rho = config.core_noise
    wanted = [(rho, n) for n in H2B_LIBRARY_SIZES]
    old = original["library_change"]
    if old["mean_change"] is None:
        library = not_computed(
            f"the verdict itself is not computed ({old['reason']})"
        )
    else:
        low, high = (
            _weights_at_ref(library_cells[key], config, m_draws)
            for key in wanted
        )
        library = h2b_library_part(
            old,
            low[0],
            high[0],
            rho,
            config,
            system,
            int(low[1].sum() + high[1].sum()),
        )
    return _hypothesis({"noise": noise, "library_change": library})


def _h2e(original: dict, library_cells: dict, config: StudyConfig) -> dict:
    """Return H2e under the doubled clip: a bound on the median change.

    The bound comes from the counts of clipped states. This is tier B, so
    the code does not recompute a verdict.
    """
    ref = config.reference_horizon
    parts = {}
    for rho in H2E_NOISES:
        entry = original["by_noise"][f"{rho:g}"]
        wanted = [(rho, n) for n in H2E_LIBRARY_SIZES]
        if entry["median_change"] is None:
            parts[f"{rho:g}"] = not_computed(
                f"the verdict itself is not computed ({entry['reason']})",
                bound=True,
            )
            continue
        moments = [library_cells[key].splits["test"].moments for key in wanted]
        corr = [m.err_corr[:, m.at(ref)] for m in moments]
        counts = [clipped_draws(m.handled) for m in moments]
        diff = corr[1] - corr[0]
        if not np.all(np.isfinite(diff)):
            parts[f"{rho:g}"] = not_computed(
                "a per-state correlation is not finite", bound=True
            )
            continue
        n_changed = int(((counts[0] > 0) | (counts[1] > 0)).sum())
        parts[f"{rho:g}"] = bound_entry(
            entry["ci"],
            median_bound(diff, n_changed),
            int(counts[0].sum() + counts[1].sum()),
        )
    return _hypothesis(parts)


# Reading and logging.
def part_state(entry: dict) -> str:
    """Return the state of one entry: "none", "ok", "fired" or "not_computed".

    "none" means that no input is clipped. "ok" means that some input is
    clipped and the flag did not fire.
    """
    if entry["status"] != "computed":
        return "not_computed"
    if entry["flag"]:
        return "fired"
    return "none" if entry["n_clipped_inputs"] == 0 else "ok"


def log_flags(system: str, block: dict) -> int:
    """Write one WARNING line for each fired flag, event and block failure.

    The lines make each flag visible in the log. The events are an H2a part
    set that changes, an H3a statement "not guaranteed", a tier-D statement
    outside the invariance hypothesis, and clipped entries in inputs that
    stay fixed.

    Parameters
    ----------
    system : str
        System name, for the text of the line.
    block : dict
        The ``clip_sensitivity`` result.

    Returns
    -------
    int
        The number of WARNING lines.
    """

    lines = 0
    if block["status"] != "computed":
        LOG.warning(
            "clip sensitivity %s: NOT COMPUTED: %s", system, block["reason"]
        )
        return 1
    for hypothesis, entry in block["by_hypothesis"].items():
        for name, part in entry["parts"].items():
            if part["status"] == "computed" and part["flag"]:
                size = part.get("delta", part.get("delta_bound"))
                LOG.warning(
                    "clip sensitivity %s %s %s: CLIP-SENSITIVE (|delta|/hw = "
                    "%s, delta = %s, at 20 sigma_x: %s; %s of the part's "
                    "inputs clipped at H_ref)",
                    system,
                    hypothesis,
                    name,
                    "n/a" if part["ratio"] is None else f"{part['ratio']:.3g}",
                    "n/a" if size is None else f"{size:.3g}",
                    part.get("verdict_2L") or part["reason"] or "bound",
                    part["n_clipped_inputs"],
                )
                lines += 1
        if (
            hypothesis == "H2a"
            and entry["flag"]
            and not any(p["flag"] for p in entry["parts"].values())
        ):
            LOG.warning(
                "clip sensitivity %s H2a: CLIP-SENSITIVE (the parts of (ii) "
                "change at 20 sigma_x: %s)",
                system,
                entry["parts_2L"],
            )
            lines += 1
    if block["invariance"]["H3a"].startswith(INVARIANCE_NOT_GUARANTEED):
        LOG.warning(
            "clip sensitivity %s H3a: invariance %s",
            system,
            block["invariance"]["H3a"],
        )
        lines += 1
    for name in ("H1c", "H2a_i"):
        if block["invariance"][name] == INVARIANCE_OUTSIDE:
            LOG.warning(
                "clip sensitivity %s %s: outside the invariance hypothesis "
                "(L^2/M <= max(theta_max, r_lin)^2)",
                system,
                name,
            )
            lines += 1
    if block["held_fixed_entries"]:
        LOG.warning(
            "clip sensitivity %s: tree, A3 and KM inputs contain %d clipped "
            "entries; not recomputed",
            system,
            block["held_fixed_entries"],
        )
        lines += 1
    return lines
