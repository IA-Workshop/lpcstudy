"""Compare the horizons of two groups with the log-rank test."""

from __future__ import annotations

import numpy as np
from scipy import stats as sps


def logrank_parts(
    dur_a: np.ndarray, ev_a: np.ndarray, dur_b: np.ndarray, ev_b: np.ndarray
) -> tuple[float, float]:
    """Return the two sums of the log-rank test.

    At each event time, ``n`` runs are at risk, ``n_A`` of them in group A,
    and ``d`` runs have an event, ``d_A`` of them in group A. The first sum
    is ``O - E = sum (d_A - d n_A / n)``, observed minus expected events of
    A if both groups have the same hazard. The second is its variance ``V``,
    the sum of the tie-corrected hypergeometric variances
    ``d (n_A/n)(1 - n_A/n)(n - d)/(n - 1)``, without the terms with n = 1.
    ``logrank_test`` gives ``p = 1.0`` for ``V = 0``. A caller that must
    tell "no information" from "no evidence" reads ``V`` here. An example
    is hypothesis H3a, "regimes separate forecast horizons" (v3 section 2).
    See DEC-0011 O1 (degenerate log-rank pairs) in
    docs/agent/records/decisions.md.

    Parameters
    ----------
    dur_a, ev_a : np.ndarray
        Durations and event indicators of group A.
    dur_b, ev_b : np.ndarray
        Durations and event indicators of group B.

    Returns
    -------
    tuple[float, float]
        ``(O - E, V)``: observed minus expected events of A, and the variance.
    """
    dur = np.concatenate([dur_a, dur_b]).ravel()
    ev = np.concatenate([ev_a, ev_b]).ravel().astype(bool)
    group = np.concatenate([np.zeros(np.size(dur_a)), np.ones(np.size(dur_b))])
    observed_minus_expected, variance = 0.0, 0.0
    for t in np.unique(dur[ev]):
        at_risk = dur >= t
        n_total = at_risk.sum()
        n_a = (at_risk & (group == 0)).sum()
        d_total = (ev & (dur == t)).sum()
        d_a = (ev & (dur == t) & (group == 0)).sum()
        observed_minus_expected += d_a - d_total * n_a / n_total
        if n_total > 1:
            variance += (
                d_total
                * (n_a / n_total)
                * (1 - n_a / n_total)
                * (n_total - d_total)
                / (n_total - 1)
            )
    return float(observed_minus_expected), float(variance)


def logrank_test(
    dur_a: np.ndarray, ev_a: np.ndarray, dur_b: np.ndarray, ev_b: np.ndarray
) -> float:
    """Return the p-value of the two-sample log-rank test.

    The test asks if two groups of horizons have the same hazard. A small
    p-value is evidence that the hazards are different.

    Parameters
    ----------
    dur_a, ev_a : np.ndarray
        Durations and event indicators of group A.
    dur_b, ev_b : np.ndarray
        Durations and event indicators of group B.

    Returns
    -------
    float
        Two-sided p-value (chi-square, 1 degree of freedom); 1.0 if the
        variance is 0 (see ``logrank_parts``).

    Notes
    -----
    ``p = 1.0`` at ``V <= 0`` is a convention, not a measurement. ``V`` is
    a sum of non-negative terms, so ``V < 0`` cannot occur and ``V = 0`` is
    exact. The only caller, ``regime_horizons.h3a_logrank``, reads
    ``logrank_parts`` first. For a pair with ``V = 0`` it does not call this
    function. It records the reason and counts the pair in
    ``H3a.n_degenerate_pairs``.
    """
    observed_minus_expected, variance = logrank_parts(dur_a, ev_a, dur_b, ev_b)
    if variance <= 0:
        return 1.0
    return float(sps.chi2.sf(observed_minus_expected**2 / variance, df=1))
