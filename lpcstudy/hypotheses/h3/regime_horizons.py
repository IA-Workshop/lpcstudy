"""Test H3a: the regimes have different forecast horizons.

A log-rank test compares the time to failure (the realized horizon) of two
groups, with censored runs. The test covers many pairs, so Holm's step-down
method adjusts the p-values. There is one observation per state, the first
evaluation draw, so repeated draws of a state are not treated as independent.

No equivalence margin is set, so H3a cannot fail: it is ``pass`` or
``inconclusive``. There is no minimum of states for each regime. The state
and event counts of each regime are beside the p-values for this reason: a
regime with one event can give an extreme p.

See DEC-0008 A3 (verdict guards) in docs/agent/records/decisions.md.
"""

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


ZERO_VARIANCE = "zero log-rank variance"
"""Reason of a pair that is not computed. ``logrank_test`` would give p = 1."""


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

    Parameters
    ----------
    first_regime, durations, events : np.ndarray
        Regime index, realized horizon (steps) and event flag of the A5 rule
        for each test state at the first draw.
    horizons_km : np.ndarray
        Kaplan-Meier median horizon of each regime (steps), from the
        calibration split. NaN if it is not reached.
    horizon_target : np.ndarray
        Characteristic horizon of each state (steps), for the spread.
    lt, chosen_k : int
        Steps per Lyapunov time, and the number of regimes that the K rule
        chose.
    """
    members = [first_regime == k for k in range(len(horizons_km))]
    pairs = _consecutive_pairs(horizons_km)
    tests = [_pair_logrank(durations, events, members, pair) for pair in pairs]
    raw = [p for p, _ in tests]
    why = [
        f"pair ({a}, {b}): {cause}"
        for (a, b), (_, cause) in zip(pairs, tests)
        if cause is not None
    ]
    # A pair that is not computed enters the family at p = 1 (conservative).
    adjusted = (
        holm_adjust([1.0 if p is None else p for p in raw]) if pairs else []
    )
    iqr, iqr_mean = _regime_spread(horizon_target / lt, members)
    return {
        "chosen_K": chosen_k,
        "pairs": [list(pair) for pair in pairs],
        "logrank_p_raw": raw,
        "logrank_p_holm": adjusted,
        **_regime_counts(members, events),
        "n_km_not_reached": int(np.isnan(horizons_km).sum()),
        "n_empty_regimes": sum(not m.any() for m in members),
        "n_degenerate_pairs": sum(cause == ZERO_VARIANCE for _, cause in tests),
        "iqr_lt": iqr,
        "iqr_lt_mean": iqr_mean,
        "threshold": (
            "all Holm-adjusted log-rank p between consecutive regimes < "
            f"{H3A_ALPHA}"
        ),
        **criterion_decision(*_h3a_verdict(len(first_regime), adjusted, why)),
    }


def _consecutive_pairs(horizons_km: np.ndarray) -> list[tuple[int, int]]:
    """Return the regime pairs that are next to each other in horizon order.

    A median that is not reached (NaN) comes last. A tie goes in regime-index
    order, so the pairs do not depend on the CPU.
    """
    order = np.argsort(np.nan_to_num(horizons_km, nan=np.inf), kind="stable")
    return [(int(a), int(b)) for a, b in zip(order[:-1], order[1:])]


def _regime_counts(
    members: list[np.ndarray], events: np.ndarray
) -> dict[str, list[int]]:
    """Count the states, events and censored runs of each regime.

    The counts are only reported. They enter no decision.
    """
    states = [int(np.sum(m)) for m in members]
    observed = [int(np.count_nonzero(events[m])) for m in members]
    return {
        "n_per_regime": states,
        "n_events_per_regime": observed,
        "n_censored_per_regime": [n - e for n, e in zip(states, observed)],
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
