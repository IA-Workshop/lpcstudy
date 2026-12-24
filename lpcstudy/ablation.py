"""Compute the ablation estimates of the follow-on study, with no verdicts.

The study design is docs/study/proposal_and_methods_v3.md (v3). The
ablations follow sections 6 and 7 of the Phase I pre-registration draft,
docs/archive/notes/2026-10-25-phase-i-preregistration-draft.md (the draft).
Each result is an estimate with a *reading*: the fixed words for an
interval. It is not a pass or fail verdict.

*CP* is the analog forecaster (context parroting). It copies the future of
the nearest past delay vector. *PLP* is the physics-based forecaster
(latent-state propagation). It estimates the hidden state, then integrates
the known equations. A rule gives the weight ``w`` on CP.

Each core system gets two ablations, at the core cell (noise 1 % of
sigma_x, library size 10^4) and the reference horizon ``H_ref`` (steps):

* (a) The coefficients of rule A4, the closed-form weight
  ``w = delta_hat^2 / (eps_hat^2 + delta_hat^2)`` (v3, section 5). The
  seeds are ``eps_hat^2 = a (R nu)^2 + b (rho nu)^2`` and
  ``delta_hat^2 = a' (rho nu)^2 + b' rho^2`` (``allocation.ProfileProxies``).
  Here ``R`` is the recurrence distance, ``nu`` the deployable
  observability and ``rho`` the noise level. Mode "zero" sets one
  coefficient to 0 and keeps the other three at their fit. Mode "refit"
  removes the term and refits its partner by the same robust log-scale
  least squares (``allocation.log_scale_fit``). Each variant is scored as
  A4 is (``scoring.score_rules`` on the test evaluation draws). The
  statistic ``r = MSE(variant) / MSE(A4)`` at ``H_ref`` gets a paired
  *moving-block bootstrap* interval, as for H3c, "a few regimes cost almost
  nothing against the closed form" (v3, section 2).
* (b) The four profile conditions R, O, I, N (the profile coordinates),
  by the procedure of the estimate Q-N, "how much does N add to the other
  three?" (v3, section 2), in ``qn.qn_profile_block``. The regressor,
  hyperparameters and splits are those of Q-N. The models stay fixed in
  the resamples. Targets and rows share the resample index sets with Q-N.
  Row (b1) is the leave-one-out gain ``Delta R^2_X``, row (b2) the Shapley
  share over the 16 subsets, and row (b3) rule A5 (the regime lookup)
  refitted without ``X``.

A moving-block bootstrap resamples blocks of consecutive states with
replacement, so their serial dependence stays. The levels are module
constants. Then the open points of draft section 12.1 on the levels (M-3)
and on failed resamples (M-4) can change them in one place.

Random streams: ablation (a) and row (b3) use the new ``make_rng`` labels
``(seed, system, "bootstrap", "ablation-A4")`` and ``"ablation-A5"``. Rows
(b1) and (b2) intentionally make a new generator with the label of Q-N,
``(seed, system, "bootstrap", "Q-N")``, so they draw the resamples of Q-N.
The regressors use ``qn_regressor(seed)``, and the trees use the seed of
``fit_regime_tree``, as in the study runs. No existing stream is consumed
or moved.

The counts of handled cases go to the results, and
``experiments.collect_result_counts`` copies them to
``handling.result_counts``:

* ``n_floored``: weights with ``eps_hat^2 + delta_hat^2`` below the
  ``1e-300`` floor of ``closed_form_weight``. The weight there is 0 (PLP).
* ``n_failed_resamples``: resamples with a value that is not finite.
* ``n_empty_regimes``: regimes with no state.
"""

from __future__ import annotations

import time
from dataclasses import replace
from itertools import combinations
from math import factorial

import numpy as np

from .allocation import (
    ProfileProxies,
    SeedProxy,
    closed_form_floor_count,
    closed_form_weight,
    deployable_profile,
    log_scale_fit,
    state_horizon_target,
)
from .qn import (
    QN_PROFILES,
    _qn_reading_reason,
    _r2,
    qn_data,
    qn_regressor,
    qn_targets,
)
from .config import StudyConfig
from .data import make_rng
from .oracle import oracle_weight
from .rules import fit_regime_maps
from .scoring import score_rules
from .records import Cell, FittedRules, RuleScores, SplitData
from .statistics import (
    MIN_STATES,
    bootstrap_values,
    endpoint_mc_error,
    percentile_interval,
)

A4_LEVEL: float = 1.0 - 0.05 / 3.0
"""Interval level of ablation (a), draft section 6.1 (dimensionless)."""
A5_LEVEL: float = 1.0 - 0.05 / 3.0
"""Interval level of row (b3), A5 without ``X``, draft section 7.2.

The level is dimensionless.
"""
PROFILE_LEVEL: float = 0.95
"""Interval level of rows (b1) and (b2) (dimensionless).

It must stay equal to the level of Q-N. Then the row that drops N
reproduces Q-N bit for bit.
"""
RATIO_MARGIN: float = 1.05
"""Margin of the MSE-ratio reading table (dimensionless).

It is the band of H3c, and the comparisons with it are closed, as in H3c.
"""
IDENTIFIABLE_CHANGE: float = 1e-6
"""Largest weight change of the boundary rule (dimensionless).

*Boundary rule*: if a coefficient set to 0 in the full A4 changes no test
weight by more than this value, the coefficient is fitted at its bound 0.
Then both rows of the coefficient read "not identifiable".

The fit is on a log scale, and ``exp(x)`` never reaches 0. Thus a
coefficient that the data do not support is a small positive number. On
development data, ``b`` was 1e-16 to 1e-7 with a weight change of at most
8.4e-8. A ``b'`` that was not at the bound was 2.4e-3 to 1.3e-2. A weight
change of 1e-6 moves ``r`` by about 1e-5 at most.
"""
UNDEFINED_FLOOR: float = 1e-300
"""Floor of the denominator of ``closed_form_weight``.

A denominator below the floor gives an undefined weight.
"""

COEFFICIENTS: dict[str, tuple[str, str]] = {
    "a": ("analog", "slope"),
    "b": ("analog", "floor"),
    "a_prime": ("estimation", "slope"),
    "b_prime": ("estimation", "floor"),
}
"""Coefficients of A4, as (``ProfileProxies`` proxy, ``SeedProxy`` field)."""
MODES: tuple[str, str] = ("zero", "refit")
"""Names of the two ways to remove a coefficient."""
CONDITIONS: tuple[str, ...] = ("R", "O", "I", "N")
"""Four profile coordinates, in the column order of the profile."""
EMPTY_SUBSET: str = "none"
"""Key of the empty subset (the training-mean predictor) in ``r2_by_subset``."""


def ratio_reading(lower: float, upper: float) -> str:
    """Return the reading of an MSE-ratio interval.

    The table is that of draft section 6.2, revised: the comparisons with
    ``RATIO_MARGIN`` are closed, as in H3c, and "substantial" needs a lower
    bound above the margin. The first matching row applies, on the
    unrounded float64 bounds:

    * a NaN or infinite bound: ``"undetermined"``.
    * upper < 1: ``"lowers"`` (removal of the term lowers the MSE).
    * lower <= 1 and upper <= 1.05: ``"negligible"`` (at this precision).
    * lower > 1 and upper <= 1.05: ``"small"`` (the term is necessary, but
      its contribution is small).
    * lower > 1.05: ``"substantial"``.
    * lower > 1 and upper > 1.05: ``"needed, size not determined"``.
    * otherwise: ``"undetermined"``.

    :func:`ratio_reading_reason` applies the 50-state rule and the boundary
    rule first.

    Parameters
    ----------
    lower, upper : float
        Bounds of the interval of the ratio (dimensionless).

    Returns
    -------
    str
        One of the six readings.
    """
    if not (np.isfinite(lower) and np.isfinite(upper)):
        return "undetermined"
    if upper < 1.0:
        return "lowers"
    if lower <= 1.0 and upper <= RATIO_MARGIN:
        return "negligible"
    if lower > 1.0 and upper <= RATIO_MARGIN:
        return "small"
    if lower > RATIO_MARGIN:
        return "substantial"
    if lower > 1.0:
        return "needed, size not determined"
    return "undetermined"


def ratio_reading_reason(
    lower: float,
    upper: float,
    n_states: int,
    identifiable: bool = True,
) -> tuple[str, str | None]:
    """Return the ratio reading and its reason, with the guards first.

    The guards apply in this order:

    1. Fewer than ``MIN_STATES`` (50) states, a NaN bound, or an infinite
       bound (failed resamples): "undetermined", with the reason.
    2. ``identifiable`` False (the boundary rule, ablation (a) only):
       "not identifiable".
    3. Otherwise, :func:`ratio_reading`, with the reason None.

    Parameters
    ----------
    lower, upper : float
        Bounds of the interval of the ratio (dimensionless).
    n_states : int
        Number of test states.
    identifiable : bool, optional
        False if the boundary rule applies.

    Returns
    -------
    tuple[str, str | None]
        The reading, and the reason or None.
    """
    if n_states < MIN_STATES:
        return "undetermined", f"n_states < {MIN_STATES}"
    if np.isnan(lower) or np.isnan(upper):
        return "undetermined", "not computable"
    if np.isinf(lower) or np.isinf(upper):
        return "undetermined", "failed resamples >= threshold"
    if not identifiable:
        return "not identifiable", "fitted at the boundary"
    return ratio_reading(lower, upper), None


def _finite(value: float) -> float | None:
    """Return ``value``, or ``None`` if it is not finite (JSON has no NaN)."""
    return float(value) if np.isfinite(value) else None


def ratio_rows(
    variant_mse: dict[str, np.ndarray],
    base_mse: np.ndarray,
    level: float,
    n_resamples: int,
    block: int,
    rng: np.random.Generator,
    identifiable: dict[str, bool] | None = None,
) -> dict[str, dict]:
    """Return the MSE ratios of variants to a base rule, with paired intervals.

    The statistic of a variant is ``mean(variant[idx]) / mean(base[idx])``,
    the form of H3c. One index array serves the numerator and the
    denominator, so the ratio is paired on states. All variants are one
    vector statistic, so they share the resamples. A resample with a value
    that is not finite *fails*, and ``percentile_interval`` counts it.

    Parameters
    ----------
    variant_mse : dict[str, np.ndarray]
        Squared error of each state at ``H_ref`` for each variant, shape
        ``(n,)`` for ``n`` test states (squared error units).
    base_mse : np.ndarray
        The same for the base rule (A4 or A5).
    level : float
        Interval level (dimensionless).
    n_resamples, block : int
        Number of bootstrap resamples, and block length in states.
    rng : np.random.Generator
        Generator of the resample indices. The function consumes it.
    identifiable : dict[str, bool], optional
        For each variant, False if the boundary rule applies. Then the row
        reads "not identifiable". The default is True for every variant.

    Returns
    -------
    dict[str, dict]
        For each variant: ``mse_ratio``, ``ci``, ``ci_mc_se``,
        ``n_failed_resamples``, ``mse_href``, ``reading`` and ``reason``.
    """
    names = list(variant_mse)

    def stat(idx: np.ndarray) -> np.ndarray:
        """Return the ratio of each variant on the resample ``idx``."""
        denominator = base_mse[idx].mean()
        return np.array(
            [variant_mse[k][idx].mean() / denominator for k in names]
        )

    point, values = bootstrap_values(
        stat, len(base_mse), n_resamples, block, rng
    )
    out = {}
    for col, name in enumerate(names):
        lower, upper, n_failed = percentile_interval(values[:, col], level)
        reading, reason = ratio_reading_reason(
            lower,
            upper,
            len(base_mse),
            True if identifiable is None else identifiable[name],
        )
        out[name] = {
            "mse_ratio": _finite(point[col]),
            "ci": [lower, upper],
            "ci_mc_se": list(endpoint_mc_error(values[:, col], level)),
            "n_failed_resamples": n_failed,
            "mse_href": float(variant_mse[name].mean()),
            "reading": reading,
            "reason": reason,
        }
    return out


def score_weight(
    weight: np.ndarray,
    split: SplitData,
    horizons: np.ndarray,
    config: StudyConfig,
) -> RuleScores:
    """Score a weight that has no horizon axis, exactly as A4 is scored.

    The weight is broadcast over the horizons as ``scoring.rule_weights``
    does for A4, then ``scoring.score_rules`` scores it.

    Parameters
    ----------
    weight : np.ndarray
        Weight on CP, shape ``(n, E)`` for ``n`` states and ``E`` noise
        draws (dimensionless).
    split : SplitData
        Split to score on.
    horizons : np.ndarray
        Scored horizons (steps).
    config : StudyConfig
        Study configuration.

    Returns
    -------
    RuleScores
        Scores of the weight.
    """
    shape = split.evals.cp_err.shape
    full = np.broadcast_to(weight[..., None], shape).copy()
    return score_rules(
        {"variant": full}, split, horizons, config, config.primary_threshold
    )["variant"]


def construction_design(
    proxies: ProfileProxies,
    split: SplitData,
    noise: float,
) -> dict[str, np.ndarray]:
    """Return the design of the proxy fits, per construction state.

    These are the arrays that ``ProfileProxies.fit`` fits on: the median
    over the draws of each squared feature, with the fitted cap on ``nu``,
    and the squared oracle seeds.

    Parameters
    ----------
    proxies : ProfileProxies
        Fitted proxies (for the cap on ``nu``).
    split : SplitData
        Construction split.
    noise : float
        Noise level, as a fraction of sigma_x.

    Returns
    -------
    dict[str, np.ndarray]
        ``analog_f``, ``analog_g``, ``est_f``, ``est_g``,
        ``analog_seed_sq`` and ``est_seed_sq``, each of shape ``(n,)`` for
        ``n`` states.
    """
    ev, moments = split.evals, split.moments
    features = ProfileProxies.features(
        ev.distance, ev.est_nu, noise, proxies.nu_cap
    )
    design = {k: np.median(v**2, axis=1) for k, v in features.items()}
    design["analog_seed_sq"] = moments.analog_seed**2
    design["est_seed_sq"] = moments.est_seed**2
    return design


PROXY_COLUMNS: dict[str, tuple[str, str, str]] = {
    "analog": ("analog_f", "analog_g", "analog_seed_sq"),
    "estimation": ("est_f", "est_g", "est_seed_sq"),
}
"""Design keys of each proxy: (slope column, floor column, squared seed)."""


def term_share(
    proxies: ProfileProxies, design: dict[str, np.ndarray], name: str
) -> float:
    """Return the largest share of one term in its fitted seed.

    The maximum is over the construction states. For ``b`` the share is
    ``max_i b g_i / (a f_i + b g_i)`` on the design of the fit. If both
    coefficients of a hand-built proxy are 0, the share is undefined, and
    the result is NaN.

    Parameters
    ----------
    proxies : ProfileProxies
        Fitted proxies.
    design : dict[str, np.ndarray]
        Design from :func:`construction_design`.
    name : str
        Coefficient, a key of ``COEFFICIENTS``.

    Returns
    -------
    float
        Largest share (dimensionless), or NaN.
    """
    proxy_name, field = COEFFICIENTS[name]
    proxy = getattr(proxies, proxy_name)
    f_key, g_key, _ = PROXY_COLUMNS[proxy_name]
    slope_term = proxy.slope * design[f_key]
    floor_term = proxy.floor * design[g_key]
    term = slope_term if field == "slope" else floor_term
    total = slope_term + floor_term
    if np.any(total <= 0.0):
        return float("nan")
    return float(np.max(term / total))


def coefficient_records(
    proxies: ProfileProxies,
    design: dict[str, np.ndarray],
    weight_change: dict[str, float],
) -> dict[str, dict]:
    """Return the fitted value, term share and bound flag of each coefficient.

    ``max_term_share`` is a diagnostic on the construction design.
    ``max_abs_weight_change`` is the largest ``|w(zero variant) - w(A4)|``
    over the test (state, draw) pairs. ``at_bound`` is the boundary rule. It
    is True if that change is at most ``IDENTIFIABLE_CHANGE``. Then the
    coefficient is fitted at its bound 0, the data cannot identify it, and
    both of its rows read "not identifiable".

    Parameters
    ----------
    proxies : ProfileProxies
        Fitted proxies.
    design : dict[str, np.ndarray]
        Design from :func:`construction_design`.
    weight_change : dict[str, float]
        Largest weight change of the zero variant of each coefficient
        (dimensionless).

    Returns
    -------
    dict[str, dict]
        For each coefficient: ``value``, ``max_term_share``,
        ``max_abs_weight_change`` and ``at_bound``.
    """
    out = {}
    for name, (proxy_name, field) in COEFFICIENTS.items():
        change = weight_change[name]
        out[name] = {
            "value": float(getattr(getattr(proxies, proxy_name), field)),
            "max_term_share": _finite(term_share(proxies, design, name)),
            "max_abs_weight_change": change,
            "at_bound": bool(change <= IDENTIFIABLE_CHANGE),
        }
    return out


def zero_variant(proxies: ProfileProxies, name: str) -> ProfileProxies:
    """Return the proxies with only coefficient ``name`` set to 0."""
    proxy_name, field = COEFFICIENTS[name]
    proxy = getattr(proxies, proxy_name)
    return replace(
        proxies, **{proxy_name: replace(proxy, **{field: 0.0})}
    )


def refit_variant(
    proxies: ProfileProxies, design: dict[str, np.ndarray], name: str
) -> tuple[ProfileProxies, dict]:
    """Remove one term and refit its partner by the same log-scale fit.

    The fit of the other proxy is a separate problem, and the removal does
    not change it. ``log_scale_fit`` is deterministic, so a refit would equal
    the fit. Thus the function keeps the other proxy.

    Parameters
    ----------
    proxies : ProfileProxies
        Fitted proxies.
    design : dict[str, np.ndarray]
        Design from :func:`construction_design`.
    name : str
        Removed coefficient, a key of ``COEFFICIENTS``.

    Returns
    -------
    tuple[ProfileProxies, dict]
        The variant, and a record: ``partner`` (the refitted coefficient),
        ``partner_value``, ``nfev``, ``status`` and ``coefficients`` (the
        four coefficients of the variant, with the removed one at 0).
    """
    proxy_name, field = COEFFICIENTS[name]
    f_key, g_key, seed_key = PROXY_COLUMNS[proxy_name]
    kept = g_key if field == "slope" else f_key
    (value,), nfev, status = log_scale_fit([design[kept]], design[seed_key])
    refit = (
        SeedProxy(slope=0.0, floor=float(value), nfev=nfev, status=status)
        if field == "slope"
        else SeedProxy(slope=float(value), floor=0.0, nfev=nfev, status=status)
    )
    variant = replace(proxies, **{proxy_name: refit})
    partner = next(
        k
        for k, (p, f) in COEFFICIENTS.items()
        if p == proxy_name and f != field
    )
    return variant, {
        "partner": partner,
        "partner_value": float(value),
        "nfev": nfev,
        "status": status,
        "coefficients": {
            k: float(getattr(getattr(variant, p), f))
            for k, (p, f) in COEFFICIENTS.items()
        },
    }


def a4_weight(
    proxies: ProfileProxies, split: SplitData, noise: float
) -> tuple[np.ndarray, dict[str, int]]:
    """Return the A4 weight under ``proxies``, and its floor counts.

    The steps are those of A4 in ``scoring.rule_weights``: seeds, squares,
    then ``closed_form_weight``. Thus the fitted proxies give A4 bit for bit.

    Parameters
    ----------
    proxies : ProfileProxies
        Proxies of the variant.
    split : SplitData
        Split to compute the weight on.
    noise : float
        Noise level, as a fraction of sigma_x.

    Returns
    -------
    tuple[np.ndarray, dict[str, int]]
        Weight on CP, shape ``(n, E)`` for ``n`` states and ``E`` draws
        (dimensionless). The counts are ``entries``, the (state, draw)
        entries with a denominator below the ``1e-300`` floor, and
        ``states``, the states with at least one. Such a denominator,
        0 included, is undefined, and the weight there is 0.
    """
    eps_hat, delta_hat = proxies.seeds(split.evals, noise)
    eps_sq, delta_sq = eps_hat**2, delta_hat**2
    undefined = eps_sq + delta_sq < UNDEFINED_FLOOR
    return closed_form_weight(eps_sq, delta_sq), {
        "entries": closed_form_floor_count(eps_sq, delta_sq),
        "states": int(np.sum(np.any(undefined, axis=1))),
    }


def a4_coefficient_block(
    core: Cell,
    rules: FittedRules,
    a4_state_mse: np.ndarray,
    config: StudyConfig,
) -> dict:
    """Compute ablation (a): the eight coefficient variants of A4, against A4.

    Parameters
    ----------
    core : Cell
        Core cell. The refits use its construction split, and the scores
        use its test split.
    rules : FittedRules
        Fitted rules (the A4 proxies).
    a4_state_mse : np.ndarray
        Squared error of A4 on each test state at ``H_ref``, from
        ``scores["A4"]`` (squared error units).
    config : StudyConfig
        Study configuration.

    Returns
    -------
    dict
        ``role``, ``level``, ``n_states``, ``coefficients`` (fit records),
        ``full`` (the unchanged proxies scored again, where
        ``reproduces_A4`` is the bit-for-bit check against
        ``a4_state_mse``), ``variants`` (``zero`` and ``refit``, each keyed
        by coefficient) and ``threshold``.
    """
    proxies = rules.proxies
    test = core.splits["test"]
    design = construction_design(
        proxies, core.splits["construction"], core.noise
    )
    full_weight, full_floor = a4_weight(proxies, test, core.noise)
    full_mse = score_weight(
        full_weight, test, core.horizons, config
    ).state_mse_ref

    variants: dict[str, ProfileProxies] = {}
    extra: dict[str, dict] = {}
    for name in COEFFICIENTS:
        variants[f"zero/{name}"] = zero_variant(proxies, name)
        variant, record = refit_variant(proxies, design, name)
        variants[f"refit/{name}"] = variant
        extra[f"refit/{name}"] = record

    mse: dict[str, np.ndarray] = {}
    weights: dict[str, dict] = {}
    change: dict[str, float] = {}
    for key, variant in variants.items():
        weight, floored = a4_weight(variant, test, core.noise)
        mse[key] = score_weight(
            weight, test, core.horizons, config
        ).state_mse_ref
        weights[key] = {
            "mean_weight": float(weight.mean()),
            "n_floored": floored,
        }
        mode, name = key.split("/")
        if mode == "zero":
            change[name] = float(np.max(np.abs(weight - full_weight)))
    records = coefficient_records(proxies, design, change)
    rows = ratio_rows(
        mse,
        a4_state_mse,
        A4_LEVEL,
        config.bootstrap_resamples,
        config.bootstrap_block,
        make_rng(config.seed, core.system, "bootstrap", "ablation-A4"),
        identifiable={
            key: not records[key.split("/")[1]]["at_bound"] for key in mse
        },
    )
    by_mode: dict[str, dict] = {mode: {} for mode in MODES}
    for key, row in rows.items():
        mode, name = key.split("/")
        by_mode[mode][name] = {**row, **weights[key], **extra.get(key, {})}
    return {
        "role": "estimate",
        "level": A4_LEVEL,
        "n_states": int(len(a4_state_mse)),
        "coefficients": records,
        "full": {
            "mse_href": float(full_mse.mean()),
            "mean_weight": float(full_weight.mean()),
            "reproduces_A4": bool(np.array_equal(full_mse, a4_state_mse)),
            "n_floored": full_floor,
        },
        "variants": by_mode,
        "threshold": (
            "estimate, no pass/fail: r = MSE(variant)/MSE(A4) at H_ref, "
            "paired block bootstrap; reading by the table of M-2 (WU-0041b): "
            "n < 50 or a NaN or infinite bound: undetermined; max |dw| of "
            f"the zero variant <= {IDENTIFIABLE_CHANGE:g}: not identifiable "
            "(both rows); upper < 1: lowers; lower <= 1 and upper <= "
            f"{RATIO_MARGIN:g}: negligible; lower > 1 and upper <= "
            f"{RATIO_MARGIN:g}: small; lower > {RATIO_MARGIN:g}: "
            "substantial; lower > 1 and upper > "
            f"{RATIO_MARGIN:g}: needed, size not determined; otherwise "
            "undetermined"
        ),
    }


def subset_key(columns: tuple[int, ...]) -> str:
    """Return the key of a subset of conditions: its letters, or ``none``."""
    return "".join(CONDITIONS[j] for j in columns) or EMPTY_SUBSET


def shapley_weight(size: int, n_players: int = len(CONDITIONS)) -> float:
    """Return the Shapley weight ``|S|! (p - 1 - |S|)! / p!`` of a subset.

    Here ``|S|`` is ``size`` and ``p`` is ``n_players``.
    """
    return (
        factorial(size)
        * factorial(n_players - 1 - size)
        / factorial(n_players)
    )


SUBSETS: tuple[tuple[int, ...], ...] = tuple(
    s
    for size in range(len(CONDITIONS) + 1)
    for s in combinations(range(len(CONDITIONS)), size)
)
"""Sixteen subsets of the four conditions, by size, each in column order."""


def _columns(profile: np.ndarray, subset: tuple[int, ...]) -> np.ndarray:
    """Return the columns ``subset`` of ``profile``, indexed as Q-N indexes.

    Q-N fits the full model on the profile itself, and the model of three
    coordinates on the slice ``[:, :3]``. Thus a leading run of columns is
    a slice, the same array operation. Any other subset is a list index.
    """
    if subset == tuple(range(profile.shape[1])):
        return profile
    if subset == tuple(range(len(subset))):
        return profile[:, : len(subset)]
    return profile[:, list(subset)]


def profile_ablation_block(
    x_train: np.ndarray,
    x_test: np.ndarray,
    w_train: np.ndarray,
    w_test: np.ndarray,
    log_t_train: np.ndarray,
    log_t_test: np.ndarray,
    *,
    seed: int,
    n_resamples: int,
    block: int,
    boot_seed: int | np.random.Generator,
    level: float = PROFILE_LEVEL,
    horizon_cap: float | None = None,
) -> dict:
    """Compute rows (b1) and (b2) for one profile: leave-one-out and Shapley.

    The targets, domains and regressor are those of
    :func:`lpcstudy.qn.qn_profile_block` (``qn_targets``,
    ``qn_regressor(seed)``). For each target, a model is fitted on each
    non-empty subset ``S`` of the four coordinates, on the training rows of
    the domain of the target. It is scored on the test rows of that domain.
    The empty subset is the training-mean predictor. With ``F`` the full set:

    * (b1) ``Delta R^2_X = R^2(F) - R^2(F without X)``. For ``X = N`` this is
      the Q-N statistic, with the same operations. Thus, with the same
      ``boot_seed`` and level, its output values equal those of Q-N bit for
      bit.
    * (b2) ``phi_X = sum_{S not containing X} |S|! (3 - |S|)! / 4!
      [R^2(S + X) - R^2(S)]``. The sum over ``X`` is ``R^2(F) - R^2(empty)``.

    Notes
    -----
    All rows of the three targets are one vector statistic, so they share
    the resamples. These are the Q-N resamples when ``boot_seed`` is the
    generator of Q-N. The models stay fixed in the resamples. The interior
    filter applies in each resample, as in Q-N. A resample with a value
    that is not finite fails and is counted. The Q-N table
    (``qn.qn_reading``) reads each interval, also for the horizon
    target (draft section 7.2).

    Parameters
    ----------
    x_train, x_test, w_train, w_test, log_t_train, log_t_test
        As in :func:`lpcstudy.qn.qn_profile_block`.
    seed : int
        Master seed for :func:`lpcstudy.qn.qn_regressor`.
    n_resamples, block : int
        Number of bootstrap resamples, and block length in states.
    boot_seed : int or np.random.Generator
        Source of randomness for the resample indices.
    level : float, optional
        Interval level (dimensionless), by default ``PROFILE_LEVEL``.
    horizon_cap : float, optional
        Censoring value of the log horizon, ``ln H_max``. If given, each
        row of ``log_horizon`` gets ``n_censored``, the test states with
        ``log_t >= horizon_cap`` (``T >= 8`` Lyapunov times), and
        ``n_uncensored``. A horizon row with fewer than 50 uncensored test
        states reads "undetermined", with the reason ``n_uncensored < 50``.

    Returns
    -------
    dict
        For each target:

        * ``r2_by_subset``: the 16 point values.
        * ``leave_one_out`` and ``shapley``: for each condition, the point
          value, ``ci``, ``n_failed_resamples``, ``reading`` and
          ``reason``. Leave-one-out rows also have ``r2_without``.
        * ``shapley_sum``, ``r2_full_minus_empty``, ``n_train``, ``n_test``.
        * With ``horizon_cap``, the horizon target also has ``n_censored``
          and ``n_uncensored``, in the entry and in each row.
    """
    targets = qn_targets(
        x_train, x_test, w_train, w_test, log_t_train, log_t_test
    )
    preds = {
        name: _subset_predictions(x_train, x_test, rows, y, seed)
        for name, (rows, y, _, _) in targets.items()
    }

    def r2_all(name: str, idx: np.ndarray) -> dict[tuple[int, ...], float]:
        """Return the R^2 of each subset for target ``name`` on ``idx``."""
        return {s: _r2(targets[name][3], preds[name][s], idx) for s in SUBSETS}

    def stat(idx: np.ndarray) -> np.ndarray:
        """Return all rows of all targets on the resample ``idx``."""
        out = []
        for name, (_, _, rows_test, _) in targets.items():
            out += _condition_shares(r2_all(name, idx[rows_test[idx]]))
        return np.array(out)

    point, values = bootstrap_values(
        stat, len(w_test), n_resamples, block, boot_seed
    )
    n_rows = 2 * len(CONDITIONS)
    out: dict = {}
    for t, (name, (rows_train, _, rows_test, _)) in enumerate(targets.items()):
        n_test = int(rows_test.sum())
        censoring: dict[str, int] = {}
        if name == "log_horizon" and horizon_cap is not None:
            n_censored = int(np.sum(log_t_test[rows_test] >= horizon_cap))
            censoring = {
                "n_censored": n_censored,
                "n_uncensored": n_test - n_censored,
            }
        columns = slice(t * n_rows, (t + 1) * n_rows)
        out[name] = {
            **_ablation_entry(
                r2_all(name, np.flatnonzero(rows_test)),
                point[columns],
                values[:, columns],
                level,
                n_test,
                censoring,
            ),
            "n_train": int(rows_train.sum()),
            "n_test": n_test,
            **censoring,
        }
    return out


def _subset_predictions(
    x_train: np.ndarray,
    x_test: np.ndarray,
    rows: np.ndarray,
    y: np.ndarray,
    seed: int,
) -> dict[tuple[int, ...], np.ndarray]:
    """Fit one target on every condition subset and predict the test states.

    The empty subset is the training-mean predictor.
    """
    preds = {(): np.full(len(x_test), y[rows].mean())}
    for subset in SUBSETS[1:]:
        preds[subset] = (
            qn_regressor(seed)
            .fit(_columns(x_train[rows], subset), y[rows])
            .predict(_columns(x_test, subset))
        )
    return preds


def _without(subset: tuple[int, ...], j: int) -> tuple[int, ...]:
    """Return the subset without the condition ``j``."""
    return tuple(k for k in subset if k != j)


def _condition_shares(r2: dict[tuple[int, ...], float]) -> list[float]:
    """Return the leave-one-out losses, then the Shapley shares, of R^2."""
    full = SUBSETS[-1]
    loo = [r2[full] - r2[_without(full, j)] for j in range(len(CONDITIONS))]
    phi = [
        sum(
            shapley_weight(len(s)) * (r2[tuple(sorted((*s, j)))] - r2[s])
            for s in SUBSETS
            if j not in s
        )
        for j in range(len(CONDITIONS))
    ]
    return loo + phi


def _ablation_entry(
    r2: dict[tuple[int, ...], float],
    point: np.ndarray,
    values: np.ndarray,
    level: float,
    n_test: int,
    censoring: dict[str, int],
) -> dict:
    """Return the rows of one target from its eight statistics.

    ``point`` and the columns of ``values`` follow ``_condition_shares``.
    """
    full, n_conditions = SUBSETS[-1], len(CONDITIONS)
    rows = []
    for column in values.T:
        lower, upper, n_failed = percentile_interval(column, level)
        reading, reason = _qn_reading_reason(lower, upper, n_test)
        if censoring and censoring["n_uncensored"] < MIN_STATES:
            reading = "undetermined"
            reason = f"n_uncensored < {MIN_STATES}"
        rows.append(
            {
                "ci": [lower, upper],
                "n_failed_resamples": n_failed,
                "reading": reading,
                "reason": reason,
                **censoring,
            }
        )
    return {
        "r2_by_subset": {subset_key(s): _finite(r2[s]) for s in SUBSETS},
        "leave_one_out": {
            name: {
                "delta_r2": float(point[j]),
                "r2_without": _finite(r2[_without(full, j)]),
                **rows[j],
            }
            for j, name in enumerate(CONDITIONS)
        },
        "shapley": {
            name: {
                "share": float(point[n_conditions + j]),
                **rows[n_conditions + j],
            }
            for j, name in enumerate(CONDITIONS)
        },
        "shapley_sum": float(np.sum(point[n_conditions:])),
        "r2_full_minus_empty": float(r2[full] - r2[()]),
    }


def profile_ablation(
    core: Cell, rules: FittedRules, config: StudyConfig
) -> dict:
    """Compute rows (b1) and (b2) for the oracle and deployable profiles.

    The oracle profile is primary. The data are those of Q-N
    (``qn.qn_data``). Each profile gets a new Q-N generator,
    ``make_rng(config.seed, system, "bootstrap", "Q-N")``, so the resamples
    are those of Q-N. This sharing is intentional: the row that drops N is
    Q-N.

    Parameters
    ----------
    core : Cell
        Core cell.
    rules : FittedRules
        Rules fitted on the core cell.
    config : StudyConfig
        Study configuration.

    Returns
    -------
    dict
        ``role``, ``primary``, ``level``, one block of
        :func:`profile_ablation_block` for each profile, and ``threshold``.
    """
    data = qn_data(core, rules, config)
    out: dict = {
        "role": "estimate",
        "primary": "oracle",
        "level": PROFILE_LEVEL,
    }
    for kind in QN_PROFILES:
        x_train, x_test = data[kind]
        out[kind] = profile_ablation_block(
            x_train,
            x_test,
            data["w_train"],
            data["w_test"],
            data["log_t_train"],
            data["log_t_test"],
            seed=config.seed,
            n_resamples=config.bootstrap_resamples,
            block=config.bootstrap_block,
            boot_seed=make_rng(config.seed, core.system, "bootstrap", "Q-N"),
            level=PROFILE_LEVEL,
            horizon_cap=float(np.log(config.horizon_max)),
        )
    out["threshold"] = (
        "estimate, no pass/fail: leave-one-out Delta R^2_X and Shapley share "
        "phi_X (16 subsets, empty = training mean) by the Q-N procedure; each "
        "interval read by the Q-N table of v3 section 7"
    )
    return out


def a5_ablation_block(
    core: Cell,
    rules: FittedRules,
    a5_state_mse: np.ndarray,
    config: StudyConfig,
) -> dict:
    """Compute row (b3): A5 refitted on the three coordinates other than X.

    The refit is the A5 procedure, ``rules.fit_regime_maps``, on the
    deployable profile without column ``X``. It fits a tree for each number
    of regimes ``K`` on construction and the leaf weights on calibration,
    and it selects ``K`` by the v3 rule. The refit is scored on test as A5
    is. ``full`` is the same refit on all four columns, checked bit for bit
    against A5.

    Parameters
    ----------
    core : Cell
        Core cell.
    rules : FittedRules
        Fitted rules: the proxies for the profile, and rule A2 (one global
        weight for each horizon) for empty regimes.
    a5_state_mse : np.ndarray
        Squared error of A5 on each test state at ``H_ref`` (squared error
        units).
    config : StudyConfig
        Study configuration.

    Returns
    -------
    dict
        ``role``, ``level``, ``n_states``, ``full`` (``reproduces_A5``,
        ``chosen_K``), ``without`` (for each condition: the ratio row,
        ``chosen_K``, ``n_empty_regimes``) and ``threshold``.
    """
    lt = config.steps_per_lyapunov
    col = config.reference_horizon - 1
    con, cal, test = (
        core.splits[s] for s in ("construction", "calibration", "test")
    )
    profiles = [
        deployable_profile(s.evals, rules.proxies, core.noise, lt)
        for s in (con, cal, test)
    ]
    w_target = oracle_weight(con.moments)[:, col]
    t_target = np.log(
        state_horizon_target(con.moments, core.noise, config.primary_threshold)
    )

    def refit(columns: list[int]) -> tuple[np.ndarray, int, int]:
        """Return the test MSE, chosen ``K`` and empty regimes of a refit."""
        con_p, cal_p, test_p = (p[..., columns] for p in profiles)
        regimes, chosen = fit_regime_maps(
            con_p,
            cal_p,
            w_target,
            t_target,
            cal.moments,
            cal.evals,
            rules.global_weights,
            config,
        )
        rmap = regimes[chosen]
        weight = rmap.weights[rmap.assign(test_p)][..., core.horizons - 1]
        scores = score_rules(
            {"A5": weight},
            test,
            core.horizons,
            config,
            config.primary_threshold,
        )
        return scores["A5"].state_mse_ref, chosen, int(rmap.empty.sum())

    all_columns = list(range(len(CONDITIONS)))
    full_mse, full_k, _ = refit(all_columns)
    mse, fits = {}, {}
    for j, name in enumerate(CONDITIONS):
        mse[name], chosen, empty = refit([k for k in all_columns if k != j])
        fits[name] = {"chosen_K": chosen, "n_empty_regimes": empty}
    rows = ratio_rows(
        mse,
        a5_state_mse,
        A5_LEVEL,
        config.bootstrap_resamples,
        config.bootstrap_block,
        make_rng(config.seed, core.system, "bootstrap", "ablation-A5"),
    )
    return {
        "role": "estimate",
        "level": A5_LEVEL,
        "n_states": int(len(a5_state_mse)),
        "full": {
            "reproduces_A5": bool(np.array_equal(full_mse, a5_state_mse)),
            "chosen_K": full_k,
        },
        "without": {k: {**rows[k], **fits[k]} for k in CONDITIONS},
        "threshold": (
            "estimate, no pass/fail: r = MSE(A5 without X)/MSE(A5) at H_ref, "
            "paired block bootstrap; reading by the table of M-2 (WU-0041b), "
            "without the boundary rule"
        ),
    }


def ablation_block(
    core: Cell,
    rules: FittedRules,
    scores: dict[str, RuleScores],
    config: StudyConfig,
) -> dict:
    """Return the ``ablation`` block of one system, with no verdict.

    Parameters
    ----------
    core : Cell
        Core cell.
    rules : FittedRules
        Rules fitted on the core cell.
    scores : dict[str, RuleScores]
        Test scores of the rules. A4 and A5 are the bases of the ratios.
    config : StudyConfig
        Study configuration.

    Returns
    -------
    dict
        ``role``, ``cell`` (noise, library size, ``H_ref`` in steps),
        ``A4_coefficients``, ``profile_conditions`` and
        ``A5_without_condition``. Each part has its wall time in the key
        ``seconds`` (s), which ``tools/leafdiff.py`` skips.
    """
    out: dict = {
        "role": "estimate",
        "cell": {
            "noise": core.noise,
            "library_size": core.library_size,
            "reference_horizon": config.reference_horizon,
        },
    }
    parts = (
        (
            "A4_coefficients",
            lambda: a4_coefficient_block(
                core, rules, scores["A4"].state_mse_ref, config
            ),
        ),
        ("profile_conditions", lambda: profile_ablation(core, rules, config)),
        (
            "A5_without_condition",
            lambda: a5_ablation_block(
                core, rules, scores["A5"].state_mse_ref, config
            ),
        ),
    )
    for key, build in parts:
        start = time.time()
        out[key] = build()
        out[key]["seconds"] = time.time() - start
    return out
