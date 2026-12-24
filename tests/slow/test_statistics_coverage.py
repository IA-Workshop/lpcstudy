"""Simulate the coverage of the basic bootstrap intervals (cases C1, C3, C1s).

The *coverage* of a 95% confidence interval is the fraction of repeated
experiments in which it contains the true value. It is expected to be about
0.95. The study builds intervals with a *moving-block bootstrap*: a
bootstrap that resamples blocks of consecutive states with replacement, so
their serial dependence stays. It computes the statistic again for each
resample and takes percentiles of the results. This module checks the
coverage in the simplest cases, where the true answer is known exactly. Case
C1 is the mean, and case C3 the median, of a series with known
autocorrelation. Case C1s is the mean at other autocorrelations. It calls
``bootstrap_values`` and ``percentile_interval`` from
``lpcstudy.statistics``. The simulation tools are in
``tests/slow/wu0006_harness.py``, and the independent reference tables are
in ``tests/slow/wu0006_reference.py``. The case names and the row names (A1,
A2, A5) are those of the simulation plan,
docs/archive/records/work/WU-0006-simstudies.md.

Slow tier: R = 1000 replications of 2000 resamples per (case, phi), run once on
a pool of single-thread workers (about 15 s per run). The harness and the
reference tables are in ``wu0006_harness`` and ``wu0006_reference``.

**Procedure.** ``bootstrap_values`` and ``percentile_interval`` (the body of
``block_bootstrap_counted``) with blocks of 5 and B = 2000, at 95% and at 1 -
0.05/3 from the same resamples. **Data.** A stationary Gaussian AR(1) series
with lag-1 autocorrelation phi (0 and 0.3), 500 states. **Truth.** 0, analytic
(C1 the mean; C3 the median of a symmetric law). **Seeds.** ``make_rng(6006,
"wu0006", case, phi, r, .)``.

**Reference and prediction** (an independent simulation, scratch seed
20261011, R_ref 20 000 to 40 000, fixed before any result): the coverage at
95% / 98.3%, and the probability that the ROADMAP bound fails for correct
code.

| case | phi | 95% | 98.3% | P(A1 fails) | P(A2 fails) |
| --- | --- | --- | --- | --- | --- |
| C1 | 0 | 0.9451 (0.0011) | 0.9800 (0.0007) | 0.02 | 0.03 |
| C3 | 0 | 0.9448 (0.0016) | 0.9807 (0.0010) | 0.02 | 0.03 |
| C1 | 0.3 | 0.9257 (0.0013) | 0.9695 (0.0009) | 0.67 | 0.63 |
| C3 | 0.3 | 0.9292 (0.0018) | 0.9732 (0.0011) | 0.51 | 0.36 |
| C1s | 0.1 | 0.9398 (0.0017) | 0.9794 (0.0010) | reported only | |
| C1s | 0.2 | 0.9328 (0.0018) | 0.9740 (0.0011) | reported only | |

The block-5 bootstrap captures a long-run variance factor of about 1.60 against
the true 1.857 at phi = 0.3. This is a property of the method, not of the
code. Thus a failed A1 or A2 at phi = 0.3 is a predicted finding of class
"method", not a defect.

**Assertion groups** (each (case, phi) is a separate test, so one failure hides
no other):

* exact: a regression guard (for these generic cases the harness path is the
  body of ``block_bootstrap_counted``, so the identity in 10 replications is a
  self-comparison), and no failed resamples (row A5). Zero tolerance.
* consistency: the observed counts lie in the pre-registered range of the
  reference. This is the defect test. The familywise false-alarm rate is at
  most 3.5% over all 70 ranges of the simulation plan.
* roadmap: A1 (count of covering intervals at 95% >= 930 of 1000, that is
  nominal - 3 SE = 0.929324, SE 0.00689) and A2 (>= 972, 0.971188, SE
  0.00405). Option C and Option K are the two choices of DEC-0018
  (simulation studies: what is asserted) in docs/agent/records/decisions.md.
  Option C (``ASSERT_ROADMAP_BOUNDS = False``) is in force since 2026-10-12.
  Under it, these rows are recorded characterization rows: the test computes
  the outcome, writes it to the results table and shows it as a pytest
  warning, but never asserts it. Only Option K
  (``ASSERT_ROADMAP_BOUNDS = True``) asserts it. The exact and consistency
  groups are asserted under both options.

The outcomes of all groups are written to
``runs/tests/wu0006_coverage_statistics.json``.
"""

from __future__ import annotations

import pytest

import wu0006_harness as wu

CASES = ("C1", "C3")


@pytest.fixture(scope="module")
def pool():
    """Start the pool of single-thread worker processes for the module."""
    with wu.worker_pool() as shared:
        yield shared


@pytest.fixture(scope="module")
def cache() -> wu.RunCache:
    """Return the disk cache of the simulation results of the module."""
    return wu.RunCache("coverage_statistics")


@pytest.mark.parametrize("phi", wu.PHIS)
@pytest.mark.parametrize("case", CASES)
def test_exact_checks(pool, cache: wu.RunCache, case: str, phi: float) -> None:
    """Regression guard: identity with ``block_bootstrap_counted``, and row A5.

    The identity is bitwise, over 10 replications. Row A5 requires 0 failed
    resamples in continuous data. For C1 and C3 the harness path is the body
    of that function, so the identity is a self-comparison, not correctness
    evidence. The evidence is the coverage against the analytic truth and the
    independent reference (the other two tests).
    """
    evaluation = cache.coverage(pool, wu.CaseSpec(case), phi)
    assert not evaluation.exact, "; ".join(evaluation.exact)


@pytest.mark.parametrize("phi", wu.PHIS)
@pytest.mark.parametrize("case", CASES)
def test_counts_are_consistent_with_the_reference(
    pool, cache: wu.RunCache, case: str, phi: float
) -> None:
    """The coverage counts at 95% and 98.3% lie in the pre-registered ranges.

    A range is the central 0.9995 of Bin(1000, p_ref), a binomial count of 1000
    trials, mixed over the Monte Carlo error of the reference. A count outside
    is a candidate defect of class "code".
    """
    evaluation = cache.coverage(pool, wu.CaseSpec(case), phi)
    assert not evaluation.consistency, "; ".join(evaluation.consistency)


@pytest.mark.parametrize("phi", wu.PHIS)
@pytest.mark.parametrize("case", CASES)
def test_roadmap_coverage_bounds(
    pool, cache: wu.RunCache, case: str, phi: float
) -> None:
    """Check rows A1 and A2: the nominal coverage minus 3 SE, R = 1000.

    Row A1 is >= 930 of 1000 at 95%. Row A2 is >= 972 of 1000 at 1 - 0.05/3.

    The truth is 0 (analytic). The predicted P(fail) is in the module table. A
    failure at phi = 0.3 is a recorded finding of class "method". The test is
    never tuned to remove it. Under Option C (``ASSERT_ROADMAP_BOUNDS = False``,
    as shipped), the test only records the outcome and warns, and never
    asserts it. Under Option K (True), a failed bound raises.
    """
    evaluation = cache.coverage(pool, wu.CaseSpec(case), phi)
    outcome = wu.enforce(evaluation.roadmap)
    assert outcome in ("pass", "fail")


@pytest.mark.parametrize("phi", (0.1, 0.2))
def test_c1s_dependence_curve_is_reported(
    pool, cache: wu.RunCache, phi: float
) -> None:
    """Report the coverage of the mean at lag-1 values 0.1 and 0.2 (case C1s).

    The test reports the values for the owner and does not assert them.

    Reference (R_ref 20 000): 0.9398 / 0.9794 at 0.1 and 0.9328 / 0.9740 at 0.2
    (95% / 98.3%). The row records the deviation in standard errors. Only the
    exact checks are asserted.
    """
    evaluation = cache.coverage(pool, wu.CaseSpec("C1", tag="s"), phi)
    assert (
        evaluation.row["asserted"] is False
        and "z_vs_reference" in evaluation.row
    )
    assert not evaluation.exact, "; ".join(evaluation.exact)
