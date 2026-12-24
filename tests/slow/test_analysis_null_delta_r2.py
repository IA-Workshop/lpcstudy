"""Simulation tests of the Q-N interval for the R^2 gain when there is none.

The *Q-N check* asks if a fourth feature improves the predictions of a
learner. R^2 is the fraction of the variance that a model explains, and
*delta R^2* is the gain from the extra feature. Here the fourth feature is
useless by design, so the true gain is zero. The production function
``qn_profile_block`` must not report a gain too often. Each trial builds
synthetic data, fits the learners and builds a bootstrap interval for the
gain. The test compares the counts over many trials with a reference that
was computed independently. The simulation tools are in
``tests/slow/wu0006_harness.py``, and the reference tables in
``tests/slow/wu0006_reference.py``. The rows N1 to N3 and Options C and K
are as that harness defines them. The *review note* is
docs/archive/notes/2026-10-11-math-wu0006.md.

Slow tier: R = 500 replications for each phi at the full sizes (3000
training, 1000 test states), 2000 resamples of blocks of 5, about 3 s for
each replication on a single-thread worker.

**Design** (review note, section M3 (g)). x1, x2, x3, xi, e, e' are
independent stationary AR(1) series with lag-1 correlation phi in {0, 0.3}.
x4 = 0.6 x1 + 0.8 xi. L = x1 - 0.5 x2^2 + 0.5 x2 x3 + e. w* = 0 where L is
below its 15% quantile (-2.1471), else expit(L). The log horizon is 0.5 x1
+ 0.3 x3 + 0.5 e'. All three targets depend on x1..x3 and on noise
independent of x4, so the population gain of x4 is 0. Training: two
independent paths (2000 + 1000). Test: one path of 1000.

**What the interval covers.** The test-state bootstrap holds the two fitted
models fixed (v3, and Methods v2, item E3). Thus the interval is for the
*conditional gain* Delta_cond = [E(Y - f3)^2 - E(Y - f4)^2] / Var(Y) of the
fitted pair over a new stationary state in the domain of the target. It is
not for the population gain 0. Under the null, Delta_cond has a negative
mean (the learner pays for an irrelevant feature). The reference (phi 0)
gives -0.0024 (logit) and -0.0032 (indicator), positive in 17% and 22% of
training sets.

**Reference** (review note, addendum A9): production ``qn_profile_block``
at these sizes, R_ref = 1000 for each phi, scratch seed 20261014. The table
gives the rates with their standard errors (0.003 to 0.009), the
probability that the bound fails at R = 500 for correct code, and the
consistency range of the count out of 500:

| phi | target | N1: P(0 in CI) | P(N1 fails) | N1 range | N2: P(lo > 0) | P(N2 fails) | N2 range | N3: coverage | P(N3 fails) | N3 range |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| 0 | logit | 0.919 | 0.54 | 431-483 | 0.016 | 0.000 | 0-23 | 0.941 | 0.066 | 446-490 |
| 0 | indicator | 0.933 | 0.19 | 440-487 | 0.019 | 0.001 | 0-25 | 0.945 | 0.033 | 448-491 |
| 0.3 | logit | 0.924 | 0.41 | 434-484 | 0.009 | 0.000 | 0-16 | 0.946 | 0.028 | 449-491 |
| 0.3 | indicator | 0.926 | 0.35 | 436-485 | 0.014 | 0.000 | 0-21 | 0.945 | 0.033 | 448-491 |

**Rows.**

* N1 (ROADMAP as written): the 95% interval contains 0, for
  ``logit_w_interior`` and ``w_zero_indicator``, >= 461 of 500 (0.921, SE
  0.00975). The predicted P(fail) is 0.19 to 0.54 for each row. This is an
  estimand mismatch, not a defect.
* N2: false "distinct", P(lower bound > 0) <= 22 of 500 (0.045946, SE
  0.00698). The predicted P(fail) is at most 0.001 for each row.
* N3: coverage of Delta_cond. The truth is computed from the returned
  fitted pair on 10^5 new i.i.d. stationary states (Monte Carlo error 0.05
  of the half-width on average). The bound is >= 461 of 500. The predicted
  P(fail) is 0.03 to 0.07 for each row. The block-5 percentile interval
  covers Delta_cond at 0.941 to 0.946, 2.0 to 2.4 SE above the bound.
* The nominal bounds of N1, N2 and N3 are recorded characterization rows
  while ``ASSERT_ROADMAP_BOUNDS`` is False (Option C, which the owner
  ratified on 2026-10-12). The outcome is computed, written to the results
  table and shown as a pytest warning, but never asserted. It is asserted
  only under Option K (True). DEC-0026 (owner ratifies the
  recommendations), item 2, in docs/agent/records/decisions.md, names N2
  and N3 the criteria of this study, with N1 reported. Over the 8 N2 and N3
  rows, a correct implementation fails at least one with probability about
  0.15 per run (almost all from N3). Such a failure at a count inside its
  range is a predicted finding of class "method", not a defect.
* Consistency (always asserted, in either switch position): each of the 12
  counts is in its range above. This is the defect test, with a family-wise
  false alarm of at most 12 x 0.0005 = 0.6%. The ranges were fixed after
  the counts of an earlier run were known. A rerun with the same design and
  seeds is bitwise deterministic. Thus a pass is a determinism check and a
  regression guard, not independent confirmation that the ranges detect a
  defect. Their first true pre-registered use is the first run whose counts
  were not known when they were fixed (for example, after a change of seed
  derivation).
* Exact: a refit of ``qn_regressor(seed)`` on the same data gives the
  returned ``delta_r2`` bitwise in each replication.

The failed resamples, the reading frequencies, the Delta_cond moments and
the half-width are written to ``runs/tests/wu0006_delta_r2.json`` and
compared with the reference there.
"""

from __future__ import annotations

import pytest

import wu0006_harness as wu
import wu0006_reference as ref


@pytest.fixture(scope="module")
def pool():
    """Start the pool of single-thread worker processes for the module."""
    with wu.worker_pool() as shared:
        yield shared


@pytest.fixture(scope="module")
def cache() -> wu.RunCache:
    """Return the cache that keeps each simulation result for the tests."""
    return wu.RunCache("delta_r2")


@pytest.mark.parametrize("phi", wu.PHIS)
def test_refit_reproduces_the_returned_gain_bitwise(
    pool, cache: wu.RunCache, phi: float
) -> None:
    """A refit of ``qn_regressor(seed)`` in the same worker is bitwise equal.

    The refit gives ``delta_r2`` bitwise. Reference: 1000 of 1000 in the
    review note. This makes the truth of N3 the conditional gain of the
    same pair of fitted models that was returned.
    """
    evaluation = cache.delta(pool, phi)
    assert not evaluation.exact, "; ".join(evaluation.exact)


@pytest.mark.parametrize("phi", wu.PHIS)
@pytest.mark.parametrize("target", wu.DELTA_TARGETS)
@pytest.mark.parametrize("row", ("n1", "n2", "n3"))
def test_count_is_consistent_with_the_reference(
    pool, cache: wu.RunCache, row: str, target: str, phi: float
) -> None:
    """The count of N1, N2 or N3 is in its reference range.

    The range is from the review note, addendum A9: the central 0.9995 of
    Bin(500, p_ref), a binomial count of 500 trials, mixed over the error of
    the reference, R_ref = 1000. The ranges were fixed after the counts of
    an earlier run were known. Until a run whose counts are not known in
    advance, a pass is a regression guard (determinism), not independent
    confirmation. Always asserted. A count outside is a candidate defect of
    class "code".
    """
    evaluation = cache.delta(pool, phi)
    assert (
        evaluation.consistency_rows[f"{row}|{target}"] is None
    ), evaluation.consistency_rows[f"{row}|{target}"]


@pytest.mark.parametrize("phi", wu.PHIS)
def test_roadmap_false_distinct_rate_and_conditional_coverage(
    pool, cache: wu.RunCache, phi: float
) -> None:
    """N2 and N3 on both targets.

    N2 is P(lower > 0) <= 22 of 500, N3 is coverage of Delta_cond >= 461 of
    500. The nominal -/+ 3 SE with R = 500 gives 0.045946 and 0.92076
    (rounded up to the 0.921 of the ROADMAP). Predicted P(fail) for each
    row: N2 at most 0.001, N3 0.03 to 0.07 (module table). Both are under
    the switch: only recorded under Option C (as shipped), asserted under
    Option K.
    """
    evaluation = cache.delta(pool, phi)
    assert wu.enforce(wu.delta_rows(evaluation, "n2", "n3")) in ("pass", "fail")


@pytest.mark.parametrize("phi", wu.PHIS)
def test_roadmap_interval_contains_zero(
    pool, cache: wu.RunCache, phi: float
) -> None:
    """N1 as the ROADMAP words it: the 95% interval contains 0.

    The bound is >= 461 of 500 replications. The predicted P(fail) is 0.19
    to 0.54 for each row. The cause is an estimand mismatch: the interval is
    for Delta_cond, whose mean is negative under the null. A failure is a
    finding for the owner, who can amend the ROADMAP row, and is never tuned
    away. Under Option C (``ASSERT_ROADMAP_BOUNDS = False``, as shipped) the
    outcome is only recorded and warned about. Under Option K (True) a
    failed bound raises.
    """
    evaluation = cache.delta(pool, phi)
    assert wu.enforce(wu.delta_rows(evaluation, "n1")) in ("pass", "fail")


def test_reference_table_is_the_a9_table() -> None:
    """The reference table holds what the module docstring says.

    This is the table of the review note, addendum A9. The study reads its
    references from ``wu0006_reference``, and a change there selects this
    file. It has 4 (phi, target) cells x 3 rows = 12 ranges, from R_ref =
    1000.
    """
    assert ref.DELTA_R2_REFERENCE_R == 1000
    assert sorted(ref.DELTA_R2_REFERENCE) == [
        (f"{phi:g}", target) for phi in wu.PHIS for target in wu.DELTA_TARGETS
    ]
    assert (
        sum(
            len(cell[row]) == 4
            for cell in ref.DELTA_R2_REFERENCE.values()
            for row in ("n1", "n2", "n3")
        )
        == 12
    )
