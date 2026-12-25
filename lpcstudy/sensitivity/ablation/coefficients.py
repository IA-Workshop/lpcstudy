"""Remove each coefficient of the closed-form weight: ablation (a).

Rule A4 gives the weight ``w = delta_hat^2 / (eps_hat^2 + delta_hat^2)`` on
CP, the analog forecaster (v3, section 5). The seeds are
``eps_hat^2 = a (R nu)^2 + b (rho nu)^2`` and
``delta_hat^2 = a' (rho nu)^2 + b' rho^2`` (``profile.ProfileProxies``).
Here ``R`` is the recurrence distance, ``nu`` the deployable observability
and ``rho`` the noise level.

Mode "zero" sets one coefficient to 0 and keeps the other three at their
fit. Mode "refit" removes the term and refits its partner by the same robust
log-scale least squares (``profile.log_scale_fit``). The statistic is
``r = MSE(variant) / MSE(A4)`` at ``H_ref``. Read ``a4_coefficient_block``
first.
"""

from __future__ import annotations

from dataclasses import replace

import numpy as np

from lpc.blend.closed_form import closed_form_floor_count, closed_form_weight
from lpc.blend.profile import ProfileProxies, SeedProxy, log_scale_fit
from lpc.floors import TINY
from lpc.randomness import make_rng
from lpcstudy.acceptance import PRIMARY_LEVEL
from lpcstudy.config import StudyConfig
from lpcstudy.records import Cell, FittedRules, SplitData
from lpcstudy.sensitivity.ablation.readings import (
    IDENTIFIABLE_CHANGE,
    RATIO_MARGIN,
    PairedBootstrap,
    finite_or_none,
    ratio_rows,
    reference_mse,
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
    and the squared oracle seeds. ``noise`` is a fraction of sigma_x.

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
    ``max_i b g_i / (a f_i + b g_i)`` on the design of the fit
    (dimensionless). If both coefficients of a hand-built proxy are 0, the
    share is undefined, and the result is NaN.

    Parameters
    ----------
    proxies : ProfileProxies
        Fitted proxies.
    design : dict[str, np.ndarray]
        Design from :func:`construction_design`.
    name : str
        Coefficient, a key of ``COEFFICIENTS``.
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
        Largest weight change of each zero variant (dimensionless).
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

    The fit of the other proxy is a separate problem, and ``log_scale_fit``
    is deterministic. Thus the function keeps the other proxy. ``name`` is
    the removed coefficient, a key of ``COEFFICIENTS``.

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
    ``noise`` is a fraction of sigma_x.

    Returns
    -------
    tuple[np.ndarray, dict[str, int]]
        Weight on CP, shape ``(n, E)`` for ``n`` states and ``E`` draws
        (dimensionless). The counts are ``entries``, the (state, draw)
        entries with a denominator below the ``1e-300`` floor, and
        ``states``, the states with at least one. Such a denominator,
        0 included, is undefined, and the weight there is 0 (PLP).
    """
    eps_hat, delta_hat = proxies.seeds(split.evals, noise)
    eps_sq, delta_sq = eps_hat**2, delta_hat**2
    undefined = eps_sq + delta_sq < TINY
    return closed_form_weight(eps_sq, delta_sq), {
        "entries": closed_form_floor_count(eps_sq, delta_sq),
        "states": int(np.sum(np.any(undefined, axis=1))),
    }


A4_THRESHOLD = (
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
)
"""The reading rule of the A4 rows, as the results state it."""


def _variants(
    proxies: ProfileProxies, design: dict[str, np.ndarray]
) -> tuple[dict[str, ProfileProxies], dict[str, dict]]:
    """Return the eight variants, and the record of each refit.

    The keys are ``<mode>/<coefficient>``.
    """
    variants, records = {}, {}
    for name in COEFFICIENTS:
        variants[f"zero/{name}"] = zero_variant(proxies, name)
        key = f"refit/{name}"
        variants[key], records[key] = refit_variant(proxies, design, name)
    return variants, records


def _by_mode(rows: dict[str, dict]) -> dict[str, dict]:
    """Sort rows with the keys ``<mode>/<coefficient>`` into the two modes."""
    out: dict[str, dict] = {mode: {} for mode in MODES}
    for key, row in rows.items():
        mode, name = key.split("/")
        out[mode][name] = row
    return out


def _full_record(
    weight: np.ndarray, state_mse: np.ndarray, a4_state_mse: np.ndarray
) -> dict:
    """Return the record of the unchanged proxies, scored again.

    ``reproduces_A4`` is the bit-for-bit check against ``a4_state_mse``.
    """
    return {
        "mse_href": float(state_mse.mean()),
        "mean_weight": float(weight.mean()),
        "reproduces_A4": bool(np.array_equal(state_mse, a4_state_mse)),
    }


def a4_coefficient_block(
    core: Cell,
    rules: FittedRules,
    a4_state_mse: np.ndarray,
    config: StudyConfig,
) -> dict:
    """Compute the eight coefficient variants of A4, against A4.

    The refits use the construction split of the core cell, and the scores
    use its test split. ``a4_state_mse`` is the squared error of A4 on each
    test state at ``H_ref``, from ``scores["A4"]`` (squared error units).

    Returns
    -------
    dict
        ``role``, ``level``, ``n_states``, ``coefficients`` (fit records),
        ``full`` (the unchanged proxies), ``variants`` (``zero`` and
        ``refit``, each keyed by coefficient) and ``threshold``.
    """
    proxies, test = rules.proxies, core.splits["test"]
    design = construction_design(
        proxies, core.splits["construction"], core.noise
    )
    variants, refits = _variants(proxies, design)
    full_weight, full_floor = a4_weight(proxies, test, core.noise)
    weighted = {
        key: a4_weight(variant, test, core.noise)
        for key, variant in variants.items()
    }
    change = {
        name: float(np.max(np.abs(weighted[f"zero/{name}"][0] - full_weight)))
        for name in COEFFICIENTS
    }
    records = coefficient_records(proxies, design, change)
    rows = ratio_rows(
        {k: reference_mse(w, core, config) for k, (w, _) in weighted.items()},
        a4_state_mse,
        PairedBootstrap(
            PRIMARY_LEVEL,
            config.bootstrap_resamples,
            config.bootstrap_block,
            make_rng(config.seed, core.system, "bootstrap", "ablation-A4"),
        ),
        not_identifiable=[
            key for key in variants if records[key.split("/")[1]]["at_bound"]
        ],
    )
    for key, (weight, floored) in weighted.items():
        rows[key] |= {
            "mean_weight": float(weight.mean()),
            "n_floored": floored,
            **refits.get(key, {}),
        }
    full_mse = reference_mse(full_weight, core, config)
    return {
        "role": "estimate",
        "level": PRIMARY_LEVEL,
        "n_states": int(len(a4_state_mse)),
        "coefficients": records,
        "full": {
            **_full_record(full_weight, full_mse, a4_state_mse),
            "n_floored": full_floor,
        },
        "variants": _by_mode(rows),
        "threshold": A4_THRESHOLD,
    }
