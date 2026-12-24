"""Simulation tests of the false-alarm rate of the H3a log-rank tests.

Hypothesis H3a asks if forecast skill lasts a different time in different
regimes of the system (docs/study/proposal_and_methods_v3.md (v3), section
2). The study answers with log-rank tests on pairs of regimes. A *log-rank
test* is a standard test that compares how quickly events occur in two
groups. The study corrects for the test of several pairs with the Holm
method. The *size* of a test is how often it reports a difference when there
is none. Here the tests make synthetic durations whose true answer is known,
run the production function ``h3a_logrank`` many times, and count the false
alarms. The simulation tools are in ``tests/slow/wu0006_harness.py``, and
the independent reference tables are in ``tests/slow/wu0006_reference.py``.
The rest of this docstring is the detailed specification.

Slow tier: R = 2000 families per (row, phi), about 5 s each on the pool.

**Design.** There are 3 regimes of exactly 200 states each, the terciles of
an AR(1) latent. The durations are geometric with hazard h = 0.0125 per step,
through a Gaussian copula of an independent AR(1) latent, and *censored*
(still accurate at the cutoff) at 240 steps (4.89% censored in L1). The
horizons for the regime order come from ``kaplan_meier(...).median()`` on an
independent calibration draw, as in the pipeline. The rows are:

- L1: all hazards equal (global null).
- L2: regimes 0 and 1 at h, regime 2 at 2h (partial null). "pass" needs the
  null pair to reject.
- L3: no pair is left uncomputed.

phi (the lag-1 correlation of both latents) is in {0, 0.3}.
``h3a_logrank`` uses the Holm family of the 2 consecutive pairs at 0.01.

**Reference and prediction** (production ``h3a_logrank``, 40 000 families
per row, scratch seed 20261011). L1 FWER (any Holm-adjusted p < 0.01) is
0.0105 at phi 0 and 0.0134 at 0.3, and P(pass) is 0.0010 and 0.0013. L2
P(pass) is 0.0115 and 0.0122. The variance inflation of the null pair is
1.009 and 1.079 (L1), 1.012 and 1.046 (L2). The predicted P(the size bound
fails | correct code) is 0.006 (phi 0) and 0.105 (phi 0.3) for L1, and 0.021
and 0.041 for L2. The log-rank test assumes independent states. The serially
correlated labels and durations at phi = 0.3 inflate its variance by about
1.08, a property of the method.

**Assertion groups.**

- Exact: L3, no pair left uncomputed, counted, 0.
- Consistency: the pre-registered ranges of counts of 2000. L1 FWER is 7 to
  39 at phi 0 and 11 to 47 at 0.3. L1 pass is 0 to 9 and 0 to 10. L2 pass
  is 8 to 42 and 9 to 44.
- Size bound (from ROADMAP.md): each error count <= 33 of 2000, which is
  nominal 0.01 + 3 SE, with SE 0.00222 and bound 0.016675.

Under Option C (``ASSERT_ROADMAP_BOUNDS = False``, in force since
2026-10-12), the size bound is a recorded characterization row. It is
computed, written to the results table and shown as a pytest warning, but
not asserted. See DEC-0026 item 2 (Option C for the size bounds) in
docs/agent/records/decisions.md. The exact and consistency groups are
asserted in both positions. The bound is asserted only under Option K
(True). The results go to ``runs/tests/wu0006_logrank.json`` with the
censoring fraction and the variance inflation.
"""

from __future__ import annotations

import pytest

import wu0006_harness as wu
import wu0006_reference as ref

ROWS = ("L1", "L2")


@pytest.fixture(scope="module")
def pool():
    """Start the pool of single-thread worker processes for the module."""
    with wu.worker_pool() as shared:
        yield shared


@pytest.fixture(scope="module")
def cache() -> wu.RunCache:
    """Return the on-disk cache of the simulation results of the module."""
    return wu.RunCache("logrank")


@pytest.mark.parametrize("phi", wu.PHIS)
@pytest.mark.parametrize("row", ROWS)
def test_no_pair_is_left_uncomputed(
    pool, cache: wu.RunCache, row: str, phi: float
) -> None:
    """Row L3: no pair is left uncomputed in any of the 2000 families.

    With 200 states per regime and 4.9% censoring, no pair has zero log-rank
    variance or an empty regime (reference: 0 in 160 000 families). The cases
    are counted, and the tolerance is zero.
    """
    evaluation = cache.logrank(pool, row, phi)
    assert not evaluation.exact, "; ".join(evaluation.exact)


@pytest.mark.parametrize("phi", wu.PHIS)
@pytest.mark.parametrize("row", ROWS)
def test_counts_are_consistent_with_the_reference(
    pool, cache: wu.RunCache, row: str, phi: float
) -> None:
    """The FWER and P(pass) counts lie in the pre-registered ranges.

    FWER is the family-wise error rate, the chance of at least one false alarm
    among the pairs. A range is the central 0.9995 of the predictive
    distribution of the count out of 2000 under the reference rate.
    """
    evaluation = cache.logrank(pool, row, phi)
    assert not evaluation.consistency, "; ".join(evaluation.consistency)


@pytest.mark.parametrize("phi", wu.PHIS)
@pytest.mark.parametrize("row", ROWS)
def test_roadmap_size_bound(
    pool, cache: wu.RunCache, row: str, phi: float
) -> None:
    """Check the size bound: FWER and P(pass) are <= 33 of 2000.

    The bound applies to FWER (L1) and to P(H3a verdict = pass) (L1 and L2).

    That is 0.01 + 3 SE = 0.016675. Under L1 a "pass" is a false positive; under
    L2 it needs the null pair to reject. Predicted P(fail): see the module table
    (0.105 for L1 at phi = 0.3). A failure is a finding of class "method"
    (dependent labels). It is recorded and never tuned away. Under Option C
    (``ASSERT_ROADMAP_BOUNDS = False``, the current setting), the outcome is
    only recorded and shown as a warning, never asserted. Under Option K
    (True), a failed bound raises.
    """
    evaluation = cache.logrank(pool, row, phi)
    assert wu.enforce(evaluation.roadmap) in ("pass", "fail")


def test_reference_table_is_the_m5_table() -> None:
    """The reference table holds what the module docstring says.

    The study reads its references from ``wu0006_reference``. A change there
    selects this file for the test run. The table holds L1 and L2 at phi 0
    and 0.3 (R_ref = 40 000 per row), 6 ranges of counts out of 2000 in all.
    """
    assert sorted(ref.LOGRANK_REFERENCE) == [
        (row, f"{phi:g}") for row in ROWS for phi in wu.PHIS
    ]
    ranges = [
        entry[key][1]
        for entry in ref.LOGRANK_REFERENCE.values()
        for key in ("fwer", "pass")
        if entry[key] is not None
    ]
    assert len(ranges) == 6 and all(
        0 <= low <= high <= wu.R_LOGRANK for low, high in ranges
    )
