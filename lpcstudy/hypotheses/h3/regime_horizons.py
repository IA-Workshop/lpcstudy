"""Test H3a: the regimes have different forecast horizons."""

from __future__ import annotations

import numpy as np

from lpcstudy.hypotheses.criteria import criterion_decision
from lpcstudy.statistics.multiple_tests import holm_adjust
from lpcstudy.statistics.survival import logrank_parts, logrank_test
from lpcstudy.statistics.verdicts import MIN_STATES

H3A_ALPHA = 0.01
"""Bound on each Holm-adjusted log-rank p of H3a (v3, section 2).

Each adjusted p must be less than this value (dimensionless).
"""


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
        **criterion_decision(verdict, reason),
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
