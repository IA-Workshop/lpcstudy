"""Remove each coefficient of the closed-form weight."""

from __future__ import annotations

from dataclasses import replace

import numpy as np

from lpc.blend.closed_form import closed_form_floor_count, closed_form_weight
from lpc.blend.profile import ProfileProxies, SeedProxy, log_scale_fit
from lpc.randomness import make_rng
from lpcstudy.config import StudyConfig
from lpcstudy.records import Cell, FittedRules, SplitData
from lpcstudy.sensitivity.ablation.readings import (
    A4_LEVEL,
    IDENTIFIABLE_CHANGE,
    RATIO_MARGIN,
    UNDEFINED_FLOOR,
    finite_or_none,
    ratio_rows,
    score_weight,
)

COEFFICIENTS: dict[str, tuple[str, str]] = {
    "a": ("analog", "slope"),
    "b": ("analog", "floor"),
    "a_prime": ("estimation", "slope"),
    "b_prime": ("estimation", "floor"),
}
"""Coefficients of A4, as (``ProfileProxies`` proxy, ``SeedProxy`` field)."""
MODES: tuple[str, str] = ("zero", "refit")
"""Names of the two ways to remove a coefficient."""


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
            "max_term_share": finite_or_none(term_share(proxies, design, name)),
            "max_abs_weight_change": change,
            "at_bound": bool(change <= IDENTIFIABLE_CHANGE),
        }
    return out


def zero_variant(proxies: ProfileProxies, name: str) -> ProfileProxies:
    """Return the proxies with only coefficient ``name`` set to 0."""
    proxy_name, field = COEFFICIENTS[name]
    proxy = getattr(proxies, proxy_name)
    return replace(proxies, **{proxy_name: replace(proxy, **{field: 0.0})})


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
