"""Test the rehearsal diagnostics tool ``tools/rehearsal_diagnostics.py``.

The tool reads a finished development *rehearsal* run and prints the
diagnostics D1 to D6 and the Levenberg-Marquardt (LM) fit readings of
section C4. The diagnostics tell how dependent the test states are, which
bootstrap block length to use, how noisy the per-state errors are, and how
large the bias from a finite number M of noise draws is. The tool module
docstring defines each diagnostic and gives the v3 title of each hypothesis
ID (H1a to H3c, Q-N) of docs/study/proposal_and_methods_v3.md (v3). The
*influence series* of a statistic has one number per test state, in time
order: the first-order change of the statistic from that state. The *case
value* of a criterion is the lag-1 autocorrelation of its influence series
at a latent serial correlation phi = 0.3 in the coverage simulation.

The tests use synthetic arrays in the *dump* schema ``lpcstudy.states/1``
(the per-state arrays that a run saves). No real run output was available
when the tests were written, so no test here uses real data. The tool is
statistics code, so the owner reviews it before the freeze. The test names
carry the acceptance-check codes (c1, a1, e1, r1 and others) of the tool
plan, docs/archive/records/work/WU-0003-dev-rehearsal.md. The *mathematics
note* is docs/archive/notes/2026-10-14-math-wu0003.md, and the mathematics
note on the H1a influence series is
docs/archive/notes/2026-10-14-math-wu0003-ma1.md. The references are
independent of the output of the tool:

* Influence series (c1): the numerical *Gateaux derivative* of each smooth
  statistic ``T`` at the empirical measure. This is the response of ``T`` to
  a small extra weight at one state: ``(T(w_eps) - T(w_0))/eps``, with
  ``w_eps = (1 - eps)/n + eps 1{j = i}`` and ``eps = 1e-6``. The test writes
  each statistic from its definition with weights (weighted least squares
  with rows scaled by ``sqrt(w)``, weighted R^2, weighted ratio). The fitted
  models of Q-N stay fixed. The check is ``max_i |psi_i - G_i| <= 1e-4 max_i
  |G_i|``. The one-sided difference has a truncation error ``eps T''/2``
  (about ``1e-6 psi^2``, at most 1e-5 of ``max |G|`` for ``|psi|`` up to 10)
  and a round-off ``u/eps`` (about 1e-10). Thus 1e-4 is 10 times the
  truncation. The sign-type series are compared with hand values: the exact
  rank score without ties, and the mid-rank rule with ties. The mid-rank
  rule does not sum to 0 at an atom.
* Autocorrelation (c2): an alternating +-1 series, in closed form.
* Block variance (c3): ``V*(b)`` against a naive loop over the blocks with
  ``math.fsum``. The relative bound is 1e-12: about ``n`` unit round-offs
  for n <= 500 give 5e-14, which leaves a margin of 20.
* Factor beta_5 (c4, c5): ``beta_5`` at 0 and 0.3 (closed forms in the
  plan), a central difference of it, and the trigamma identity
  ``psi'(z) - psi'(z + 1) = 1/z^2``.
* Finite-M bias (c6): the model of ``m5_d5split.py`` (seed 20261017),
  written again here, the order law ``m(M) = c (M^-p - 800^-p)``, and
  three-way readings built by hand on dyadic numbers, which are exact in
  floating point.
* Near-bound share (c7): constructed sets where a hand count decides
  ``f_b`` and the split-half mean bias.

The *synthetic world* is a dump and a results tree. This file computes each
compared statistic of the world by an independent route: ``np.corrcoef`` of
``lstsq`` residuals, ``scipy.stats.spearmanr`` for each row, loops for the
ranges, and ``np.polyfit`` for the slope. A full run thus gives MATCH for each
leaf, and a perturbed leaf gives exit 1. Each test takes less than 5 s (n = 80
states, 100 resamples, 50 permutations).
"""

from __future__ import annotations

import copy
import importlib.util
import json
import math
import sys
from pathlib import Path

import numpy as np
import pytest
from scipy import stats as sps

from lpcstudy.data import make_rng
from lpcstudy.h1 import _fit_seed_law

ROOT = Path(__file__).resolve().parents[2]
_SPEC = importlib.util.spec_from_file_location(
    "rehearsal_diagnostics", ROOT / "tools" / "rehearsal_diagnostics.py"
)
assert _SPEC is not None and _SPEC.loader is not None
rd = importlib.util.module_from_spec(_SPEC)
sys.modules["rehearsal_diagnostics"] = rd
_SPEC.loader.exec_module(rd)

# Master seed of the random arrays of these tests.
SEED = 20261030
STACK = rd.stack_record()
"""Stack fields of this process (Python, packages, CPU, BLAS). The provenance
of the synthetic world carries them, so a run through ``main`` is on the
same stack as the tool.
"""


def rng_for(label: str) -> np.random.Generator:
    """Return a generator from ``make_rng``, the only random source."""
    return make_rng(SEED, "test_rehearsal_diagnostics", label)


# Influence series against the numerical Gateaux derivative.
EPS = 1e-6


def gateaux(functional, n: int) -> np.ndarray:
    """Compute ``(T(w_eps) - T(w_0))/eps`` at every point.

    The functional ``T`` maps a weight vector to a number.
    """
    base = np.full(n, 1.0 / n)
    t0 = functional(base)
    out = np.empty(n)
    for i in range(n):
        w = (1.0 - EPS) * base
        w[i] += EPS
        out[i] = (functional(w) - t0) / EPS
    return out


def assert_gateaux(psi: np.ndarray, truth: np.ndarray) -> None:
    """Make sure that psi agrees with the numerical Gateaux derivative.

    Check ``max |psi - G| <= 1e-4 max |G|`` and that psi sums to 0 (within 1e-12
    of the sum of ``|psi|``).
    """
    assert np.max(np.abs(psi - truth)) <= 1e-4 * np.max(np.abs(truth))
    assert abs(psi.sum()) <= 1e-12 * np.abs(psi).sum()


def weighted_corr_residuals(
    w: np.ndarray, y: np.ndarray, x: np.ndarray, q: np.ndarray
) -> float:
    """Compute the weighted partial correlation by weighted least squares.

    The rows are scaled by ``sqrt(w)``.
    """
    design = np.column_stack([np.ones(len(y)), q])
    root = np.sqrt(w)[:, None]
    res = []
    for target in (y, x):
        beta = np.linalg.lstsq(design * root, target * root[:, 0], rcond=None)[
            0
        ]
        res.append(target - design @ beta)
    ey, ex = res
    return float(
        np.sum(w * ey * ex) / math.sqrt(np.sum(w * ey**2) * np.sum(w * ex**2))
    )


def test_c1_partial_correlation_influence_equals_gateaux_derivative() -> None:
    """Psi of the H2a(ii) partial correlation equals the Gateaux derivative.

    The sample has n = 50 states and a domain mask.

    Reference: the weighted partial correlation functional above, over the
    domain rows only (the states outside it carry no weight and psi 0).
    Tolerance: see the module docstring.
    """
    rng = rng_for("c1-partial")
    n = 50
    q = rng.standard_normal((n, 5))
    x = 0.6 * q[:, 0] + rng.standard_normal(n)
    y = 0.3 * x - 0.5 * q[:, 1] + rng.standard_normal(n)
    dom = rng.random(n) < 0.8
    psi, r = rd.psi_partial_corr(y, x, q, dom)
    assert np.all(psi[~dom] == 0.0)
    rows = np.flatnonzero(dom)
    truth = gateaux(
        lambda w: weighted_corr_residuals(w, y[rows], x[rows], q[rows]),
        len(rows),
    )
    assert_gateaux(psi[rows], truth)
    assert r == pytest.approx(
        weighted_corr_residuals(
            np.full(len(rows), 1 / len(rows)), y[rows], x[rows], q[rows]
        ),
        abs=1e-12,
    )


def test_c1_slope_ratio_difference_and_delta_r2_influences_equal_gateaux() -> (
    None
):
    """Psi of four more statistics equals the Gateaux derivative.

    The statistics are the ordinary least squares (OLS) slope of H1b, a ratio
    of means (H3c, H2d), a mean (H2c, H2b) and the Delta R^2 of Q-N.

    Reference: the weighted functionals written from their definitions; the Q-N
    models are fixed arrays (``pred3``, ``pred4``), the domain a boolean mask.
    """
    rng = rng_for("c1-others")
    n = 50
    x = rng.standard_normal(n)
    y = 0.8 * x + 0.5 * rng.standard_normal(n)

    def slope(w: np.ndarray) -> float:
        """Weighted OLS slope of ``y`` on ``x`` for a weight vector ``w``."""
        xm, ym = np.sum(w * x), np.sum(w * y)
        return float(
            np.sum(w * (x - xm) * (y - ym)) / np.sum(w * (x - xm) ** 2)
        )

    assert_gateaux(rd.psi_slope(x, y), gateaux(slope, n))
    a, b = np.exp(rng.standard_normal(n)), np.exp(0.5 * rng.standard_normal(n))
    assert_gateaux(
        rd.psi_ratio(a, b),
        gateaux(lambda w: float(np.sum(w * a) / np.sum(w * b)), n),
    )
    assert_gateaux(rd.psi_mean(a), gateaux(lambda w: float(np.sum(w * a)), n))
    target = rng.standard_normal(n)
    f3, f4 = 0.4 * target + 0.3 * rng.standard_normal(
        n
    ), 0.6 * target + 0.3 * rng.standard_normal(n)
    dom = rng.random(n) < 0.85
    rows = np.flatnonzero(dom)
    psi, delta = rd.psi_delta_r2(target, f3, f4, dom)
    assert np.all(psi[~dom] == 0.0)

    def gain(w: np.ndarray) -> float:
        """Compute the weighted R^2 gain of the fixed model F4 over F3."""
        yy = target[rows]
        ybar = np.sum(w * yy)
        total = np.sum(w * (yy - ybar) ** 2)
        return float(
            (
                np.sum(w * (yy - f3[rows]) ** 2)
                - np.sum(w * (yy - f4[rows]) ** 2)
            )
            / total
        )

    assert_gateaux(psi[rows], gateaux(gain, len(rows)))
    assert delta == pytest.approx(
        gain(np.full(len(rows), 1 / len(rows))), abs=1e-12
    )


def test_c1_sign_type_is_the_exact_rank_score_and_the_mid_rank_rule_with_ties() -> (
    None
):
    """``psi_sign`` equals hand values for odd and even samples and ties.

    A domain mask is also used.

    Reference: the rule ``1{v < m} + 1/2 1{v = m} - 1/2`` evaluated by hand.

    * [5, 1, 4, 2, 3] has median 3: the two values below score +1/2, the two
      above -1/2, and the median itself 0.
    * [1, 2, 3, 4] has median 2.5.
    * [0, 0, 0, 1, 2] has median 0 and an atom (a tied group) of three. The atom
      scores 1/2 - 1/2 = 0 and the others -1/2. The sum is -1: at an atom the
      rule does not sum to 0, so the diagnostics center the series.
    * A domain mask leaves 0 outside.

    The comparison is exact.
    """
    assert rd.psi_sign(np.array([5.0, 1.0, 4.0, 2.0, 3.0])).tolist() == [
        -0.5,
        0.5,
        -0.5,
        0.5,
        0.0,
    ]
    assert rd.psi_sign(np.array([1.0, 2.0, 3.0, 4.0])).tolist() == [
        0.5,
        0.5,
        -0.5,
        -0.5,
    ]
    assert rd.psi_sign(np.array([0.0, 0.0, 0.0, 1.0, 2.0])).tolist() == [
        0.0,
        0.0,
        0.0,
        -0.5,
        -0.5,
    ]
    dom = np.array([True, False, True, True, False, True])
    out = rd.psi_sign(np.array([9.0, 100.0, 1.0, 5.0, -3.0, 7.0]), dom)
    assert out.tolist() == [
        -0.5,
        0.0,
        0.5,
        0.5,
        0.0,
        -0.5,
    ]  # domain values 9, 1, 5, 7: median 6
    with pytest.raises(rd.NotComputable, match="empty domain"):
        rd.psi_sign(np.array([1.0, 2.0]), np.array([False, False]))


# Autocorrelation and the moving-block variance.
def test_c2_acf_of_alternating_series_is_minus_n_minus_one_over_n() -> None:
    """The acf of an alternating +-1 series with even n has a closed form.

    The closed forms are acf(1) = -(n - 1)/n and acf(2) = +(n - 2)/n.

    Reference: the sum ``sum x_t x_{t+k} = (-1)^k (n - k)`` over ``sum x_t^2 =
    n`` for a series of mean 0. Tolerance 1e-12 (a handful of exact additions of
    integers, and the division rounds one time).
    """
    for n in (20, 50, 500):
        x = np.where(np.arange(n) % 2 == 0, 1.0, -1.0)
        lags = rd.acf(x)
        assert lags[0] == pytest.approx(-(n - 1) / n, abs=1e-12)
        assert lags[1] == pytest.approx((n - 2) / n, abs=1e-12)


def test_acf_refuses_a_constant_or_short_series_and_nonfinite_values() -> None:
    """Constant, short or NaN input raises ``NotComputable``."""
    for bad, why in (
        (np.ones(30), "constant"),
        (np.arange(10.0), "not longer"),
        (np.r_[np.ones(29), np.nan], "non-finite"),
    ):
        with pytest.raises(rd.NotComputable, match=why):
            rd.acf(bad)


def naive_block_variance(x: list[float], b: int) -> float:
    """Compute ``b`` times the population variance of the block means.

    The blocks overlap. The function uses explicit loops.
    """
    means = [math.fsum(x[i : i + b]) / b for i in range(len(x) - b + 1)]
    center = math.fsum(means) / len(means)
    return b * math.fsum((m - center) ** 2 for m in means) / len(means)


def test_c3_block_variance_equals_a_naive_loop() -> None:
    """V*(b) by sliding windows and by cumulative sums equals the loop.

    Tolerance: relative 1e-12.

    Reference: ``naive_block_variance``. A series with a large offset checks
    that the centering in the tool is not what makes it agree: both forms are
    shift invariant.
    """
    rng = rng_for("c3")
    for n, b in ((60, 5), (101, 10), (500, 20), (7, 7)):
        x = rng.standard_normal(n) * 3.0 + 1000.0
        ref = naive_block_variance(x.tolist(), b)
        assert rd.block_variance(x, b) == pytest.approx(ref, rel=1e-12)
        assert rd.block_variances(x[None, :], b)[0] == pytest.approx(
            ref, rel=1e-12
        )
    with pytest.raises(rd.NotComputable, match="does not fit"):
        rd.block_variance(np.ones(4), 5)


# The factor beta_5 and the projection by the trigamma function.
def test_c4_beta_five_closed_values_slope_and_standard_error() -> None:
    """Check the closed values, the slope and the standard error of beta_5.

    The values are beta_5(0) = 1 exactly and beta_5(0.3) = 0.8685 +- 5e-5.
    The slope is -0.4 at 0 and matches a central difference. The
    delta-method SE at n = 500 is |slope| sqrt((1 - phi^2)/n).

    Reference: the plan's values (0.8685 from the polynomial 1 + 2(0.24 + 0.054
    + 0.0108 + 0.00162) = 1.61284 times 0.7/1.3). The central difference with h
    = 1e-5 has truncation about h^2 f'''/6 (1e-10) so 1e-7 is safe.
    """
    assert rd.beta_five(0.0) == 1.0
    assert rd.beta_five(0.3) == pytest.approx(0.8685, abs=5e-5)
    assert rd.beta_five_slope(0.0) == pytest.approx(-0.4, abs=1e-12)
    h = 1e-5
    for phi in (-0.2, 0.1, 0.3, 0.5):
        numeric = (rd.beta_five(phi + h) - rd.beta_five(phi - h)) / (2 * h)
        assert rd.beta_five_slope(phi) == pytest.approx(numeric, abs=1e-7)
    lags = 0.3 ** np.arange(1, 11)  # exactly geometric
    reading = rd.beta_reading(lags, 500)
    assert reading["se"] == pytest.approx(
        abs(rd.beta_five_slope(0.3)) * math.sqrt(0.91 / 500)
    )
    assert (
        reading["used"] and not reading["fires"]
    )  # 0.8685 + 2 SE is above the stress value
    strong = rd.beta_reading(
        0.5 ** np.arange(1, 11), 1000
    )  # beta_5(0.5) well below 0.8685
    assert strong["used"] and strong["fires"]
    broken = rd.beta_reading(
        np.array([0.5, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0]), 1000
    )
    assert not broken["used"] and not broken["fires"]


def test_c5_trigamma_identity_and_the_e_to_four_projection() -> None:
    """Check the trigamma identity and the projection from E = 2 draws.

    The identity gives psi'(1) - psi'(2) = 1 to 1e-12 and psi'(z) -
    psi'(z + 1) = 1/z^2.

    Reference: the identity (it follows from psi'(z) = sum_{k >= 0} 1/(z +
    k)^2). A log-SD of 1.5 at E = 2 projects to sqrt(2.25 - 1) = 1.118034; at E
    = 4 the projection is the value itself; a value below 1 at E = 2 has no
    projection (None, never NaN).
    """
    assert rd.trigamma(1.0) - rd.trigamma(2.0) == pytest.approx(1.0, abs=1e-12)
    for z in (0.5, 1.0, 2.0, 7.5):
        assert rd.trigamma(z) - rd.trigamma(z + 1.0) == pytest.approx(
            1.0 / z**2, rel=1e-12
        )
    assert rd.logsd_at_draws(1.5, 2) == pytest.approx(
        math.sqrt(1.25), rel=1e-12
    )
    assert rd.logsd_at_draws(1.5, 4) == pytest.approx(1.5, rel=1e-12)
    assert rd.logsd_at_draws(0.9, 2) is None


# Readings of the autocorrelation and the coverage.
def test_acf_readings_and_the_e2_coverage_rule_by_hand() -> None:
    """Check the acf(1) reading and the coverage rule by hand.

    The reading uses the thresholds 0.15 for n <= 500 and 0.11 above, and
    the case values. The coverage is interpolated in the lag-1 value.

    Reference: the coverage rule of the tool plan, applied by hand. H3c (case
    0.16, table 0.9402/0.9772 at phi = 0 and 0.9265/0.9715 at phi = 0.3): acf1
    0.10 and 0.13 are within the 0.15 threshold (phi = 0 rows apply), 0.16 is
    realistic. The coverage is ``cov0 + (cov0.3 - cov0) l/l_c`` from l = 0: at
    l = 0.08 (half the case value) 0.9402 - 0.5 x 0.0137 = 0.93335 and 0.9772 -
    0.5 x 0.0057 = 0.97435; at l = 0 or below it is cov0 (clamped); at l = 0.16
    it is cov0.3; above (0.20) it is "<= cov0.3 (beyond the tabulated stress)"
    with no extrapolation. H2a(ii) (case 0.09) at 0.10: both readings hold, phi
    = 0.3 governs, and 0.10 is beyond the case value. H1d is tabulated (case
    0.09, simulation case C6). Q-N and H1b: "coverage not tabulated", phi = 0
    reading only. acf1 = -0.2 gets neither reading. The false-trigger rate is
    ``2 norm.sf(thr sqrt(n))`` (scipy's tail, independent of the tool's
    ``erfc``). Tolerance 1e-12.
    """
    assert rd.acf_reading("H3c", 0.10, 500)[0].startswith("phi = 0 rows apply")
    assert rd.acf_reading("H3c", 0.16, 500)[0].startswith(
        "phi = 0.3 rows realistic"
    )
    assert rd.acf_reading("H3c", 0.13, 500)[0].startswith("phi = 0 rows apply")
    text, cov = rd.acf_reading("H3c", 0.08, 500)
    assert cov["cov95"] == pytest.approx(
        0.9402 + (0.9265 - 0.9402) * 0.5, abs=1e-12
    )
    assert cov["cov983"] == pytest.approx(
        0.9772 + (0.9715 - 0.9772) * 0.5, abs=1e-12
    )
    assert (
        "coverage 0.9334 (95%) / 0.9744 (98.3%)" in text
        and "interpolated from l = 0" in text
    )
    assert rd.coverage_at("H3c", 0.0)["cov95"] == 0.9402
    assert (
        rd.coverage_at("H3c", -0.3)["cov983"] == 0.9772
        and not rd.coverage_at("H3c", -0.3)["beyond"]
    )
    at_case = rd.coverage_at("H3c", 0.16)
    assert (
        at_case["cov95"] == pytest.approx(0.9265, abs=1e-12)
        and not at_case["beyond"]
    )
    text, cov = rd.acf_reading("H3c", 0.20, 500)
    assert (
        cov["beyond"]
        and "coverage <= 0.9265 (95%) / 0.9715 (98.3%) "
        "(beyond the tabulated stress)" in text
    )
    text, cov = rd.acf_reading("H2a(ii)", 0.10, 500)
    assert (
        text.startswith("phi = 0.3 rows realistic")
        and "both readings hold" in text
    )
    assert cov["beyond"] and cov["bound95"] == 0.9389
    assert rd.coverage_at("H1d", 0.045)["cov95"] == pytest.approx(
        0.9470 + (0.9439 - 0.9470) * 0.5
    )
    # H1d at 98.3% has cov0.3 (0.9800) > cov0 (0.9794). The anchor is cov0, so
    # the printed coverage is 0.9794 throughout, and "<= 0.9794" above the
    # case value. The coverage never rises with the lag.
    for lag in (0.0, 0.03, 0.09):
        assert rd.coverage_at("H1d", lag)["cov983"] == 0.9794
    assert (
        rd.coverage_at("H1d", 0.2)["bound983"] == 0.9794
        and rd.coverage_at("H1d", 0.2)["beyond"]
    )
    assert (
        "coverage <= 0.9439 (95%) / 0.9794 (98.3%) (beyond the tabulated "
        "stress)" in rd.acf_reading("H1d", 0.2, 500)[0]
    )
    for name in ("Q-N", "H1b", "H1c"):
        text, cov = rd.acf_reading(name, 0.05, 500)
        assert cov is None and "coverage not tabulated" in text
    assert "no case value" in rd.acf_reading("Q-N", 0.05, 500)[0]
    assert rd.acf_reading("H2b(i)", -0.2, 500)[0].startswith("acf1 below")
    assert set(rd.COVERAGE) == {
        "H2a(i)",
        "H2a(ii)",
        "H2b(i)",
        "H2b(ii)",
        "H3c",
        "H2c",
        "H2d",
        "H2e",
        "H1d",
    }
    for n, thr in ((300, 0.15), (500, 0.15), (1000, 0.11)):
        assert rd.lag_zero_false_trigger(n) == pytest.approx(
            2 * sps.norm.sf(thr * math.sqrt(n)), rel=1e-12
        )


def test_d2_variance_summary_and_the_a5_rule() -> None:
    """Check the V*(b) ratios and the trigger of the "A5 rule" on hand series.

    Reference: ``naive_block_variance`` for V*(5), V*(10), V*(20) of an AR(1)
    series with phi = 0.7 drawn from ``make_rng`` (E V*(10)/V*(5) = 1.43 there,
    so the rule fires at n = 500; the ratio has SD about 0.1). An alternating
    +-1 series has block means of +-0.2 at b = 5 (V*(5) = 0.2) and exactly 0 at
    b = 10 and 20, so both ratios are 0 and the rule is quiet. A zero series has
    no positive V*(5): ``NotComputable``. Tolerance 1e-12 relative.
    """
    rng = rng_for("d2-summary")
    n = 500
    e = rng.standard_normal(n)
    ar = np.zeros(n)
    for t in range(1, n):
        ar[t] = 0.7 * ar[t - 1] + e[t]
    out = rd.variance_summary(ar)
    ref = [naive_block_variance(ar.tolist(), b) for b in (5, 10, 20)]
    assert out["V5"] == pytest.approx(ref[0], rel=1e-12)
    assert out["ratio10"] == pytest.approx(ref[1] / ref[0], rel=1e-12)
    assert out["ratio20"] == pytest.approx(ref[2] / ref[0], rel=1e-12)
    assert out["fires"] is True
    quiet = rd.variance_summary(np.where(np.arange(60) % 2 == 0, 1.0, -1.0))
    assert quiet["fires"] is False
    with pytest.raises(rd.NotComputable, match="not positive"):
        rd.variance_summary(np.zeros(60))


def test_permutation_null_equals_a_naive_loop_with_the_induced_order() -> None:
    """The pooled null and the observed statistic equal explicit loops.

    The series have two different lengths.

    Reference: the contract is ``keys = rng.random((P, n_max))``; permutation
    ``p`` orders series ``i`` (first ``n_i`` states) by ``keys[p, :n_i]``. The
    test draws the same keys from an equal generator and computes every V* with
    ``naive_block_variance``. Tolerance 1e-12 relative on the log ratios (each
    V* is exact to 1e-12).
    """
    rng = rng_for("perm-data")
    s_long, s_short = rng.standard_normal(40), rng.standard_normal(25)
    n_perm = 12
    obs, null = rd.permutation_null(
        [s_long, s_short], n_perm, rng_for("perm-keys")
    )
    keys = rng_for("perm-keys").random((n_perm, 40))

    def log_ratio(series: list[float]) -> float:
        """``log V*(10)/V*(5)`` of a series, by the naive loop."""
        return math.log(
            naive_block_variance(series, 10) / naive_block_variance(series, 5)
        )

    ref_obs = (log_ratio(s_long.tolist()) + log_ratio(s_short.tolist())) / 2
    assert obs == pytest.approx(ref_obs, rel=1e-12)
    for p in range(n_perm):
        parts = []
        for s in (s_long, s_short):
            order = sorted(range(len(s)), key=lambda j: keys[p, j])
            parts.append(log_ratio([float(s[j]) for j in order]))
        assert null[p] == pytest.approx(sum(parts) / 2, rel=1e-12, abs=1e-14)
    with pytest.raises(rd.NotComputable, match="no primary series"):
        rd.permutation_null([], 5, rng_for("x"))


# Series of the individual criteria.
def test_leading_ranges_and_segment_ranges_by_hand() -> None:
    """Check the H2a(i) leading small-error segment, eligibility and range.

    A state is eligible if its segment has at least two horizons.

    Reference: three states, three horizons, decided by hand. State 0: small at
    all three, w = (0.1, 0.5, 0.2): range 0.4, eligible. State 1: small only at
    the first: not eligible (NaN). State 2: small at the first two and not the
    third: range |0.3 - 0.6| = 0.3. A state whose small flags are (1, 0, 1) has
    a leading segment of length 1 (the late small horizon is not an initial
    segment). The fixed segments of the 200-draw moments then give the half-draw
    ranges. Exact (max minus min of the same floats).
    """
    w = np.array(
        [[0.1, 0.5, 0.2], [0.2, 0.9, 0.9], [0.3, 0.6, 0.0], [0.4, 0.8, 0.1]]
    )
    small = np.array([[1, 1, 1], [1, 0, 0], [1, 1, 0], [1, 0, 1]], dtype=bool)
    ranges, eligible, leading = rd.leading_ranges(w, small)
    assert eligible.tolist() == [True, False, True, False]
    assert ranges[0] == 0.5 - 0.1 and ranges[2] == 0.6 - 0.3
    assert np.isnan(ranges[1]) and np.isnan(ranges[3])
    assert leading.tolist() == [
        [True, True, True],
        [True, False, False],
        [True, True, False],
        [True, False, False],
    ]
    half = rd.segment_ranges(np.array([[0.0, 0.25, 1.0]] * 4), leading)
    assert (
        half[0] == 1.0 and half[2] == 0.25 and half[1] == 0.0
    )  # length 1: range 0


def test_per_state_spearman_ties_constants_and_levels() -> None:
    """Check the per-state Spearman correlation of H2b(i) with average ranks.

    A constant row scores 0, and the tool counts it.

    Reference: ``scipy.stats.spearmanr`` per non-constant row; hand values for
    the rest: a nondecreasing row against increasing levels is +1; (1, 0, 0, 0)
    against 4 levels has average ranks (4, 2, 2, 2) so the correlation is the
    Pearson of (4,2,2,2) with (1,2,3,4) = -0.7746 (hand: covariance -1.5, sd
    0.866 and 1.118 give -0.7746); a constant row scores 0.
    """
    levels = np.array([0.005, 0.01, 0.02, 0.05])
    rows = np.array(
        [
            [0.1, 0.2, 0.3, 0.9],
            [1.0, 0.0, 0.0, 0.0],
            [0.5, 0.5, 0.5, 0.5],
            [0.0, 0.0, 0.0, 0.4],
            [0.9, 0.4, 0.2, 0.1],
        ]
    )
    out, n_constant = rd.per_state_spearman(levels, rows)
    assert n_constant == 1 and out[2] == 0.0
    assert out[0] == pytest.approx(1.0, abs=1e-15)
    assert out[1] == pytest.approx(-math.sqrt(0.6), abs=1e-12)
    for i in (0, 1, 3, 4):
        assert out[i] == pytest.approx(
            sps.spearmanr(levels, rows[i]).statistic, abs=1e-12
        )


def test_quadratic_controls_and_weight_helpers_by_hand() -> None:
    """Check the quadratic controls and the formulas for w* and u by hand.

    The quadratic controls use centered columns.

    Reference: hand arithmetic. Seeds (0,0), (2,4), (4,2) center to (-2,-2),
    (0,2), (2,0): the five columns of the first row are -2, -2, 4, 4, 4. Moments
    (E_C, E_P, C) = (2, 1, 0.5): curvature 2 + 1 - 1 = 2, u = (1 - 0.5)/2 =
    0.25. (2, 1, 1.5): curvature 0, so u is undefined (NaN) and the weight uses
    the package's 1e-300 guard: (1 - 1.5)/1e-300 clips to 0. (2, 3, 0):
    curvature 5, u = 3/5 = 0.6. (1, 4, 0): curvature 5, u = 0.8. A negative
    curvature (1, 0, 1) also gives w = 0. Exact.
    """
    q = rd.quadratic_controls(np.array([[0.0, 0.0], [2.0, 4.0], [4.0, 2.0]]))
    assert q[0].tolist() == [-2.0, -2.0, 4.0, 4.0, 4.0]
    e_c, e_p, c = (
        np.array([2.0, 2.0, 2.0, 1.0]),
        np.array([1.0, 1.0, 3.0, 4.0]),
        np.array([0.5, 1.5, 0.0, 0.0]),
    )
    u, curv = rd.unclipped_optimum(e_c, e_p, c)
    assert curv.tolist() == [2.0, 0.0, 5.0, 5.0]
    assert u[0] == 0.25 and np.isnan(u[1]) and u[2] == 0.6 and u[3] == 0.8
    w = rd.weight_from_moments(e_c, e_p, c)
    assert w.tolist() == [0.25, 0.0, 0.6, 0.8]
    assert rd.weight_from_moments(
        np.array([1.0]), np.array([0.0]), np.array([1.0])
    ).tolist() == [0.0]


# D3: the spread of the per-state MSE.
def test_d3_log_sd_hybrid_state_part_and_exclusions() -> None:
    """Check the log-SD, the count of non-positive values, and V_i(w).

    The log-SD uses ddof 1 and is compared with loops in the style of the
    ``statistics`` module.

    Reference: hand arithmetic. ln of (1, e, e^2, e^3) is (0, 1, 2, 3), whose
    sample SD is sqrt(5/3); a zero entry is excluded and counted. V_i(w) = w^2
    E_C + (1-w)^2 E_P + 2 w (1-w) C: at w = 0.25, E_C = 4, E_P = 8, C = 2:
    0.0625 x 4 + 0.5625 x 8 + 2 x 0.1875 x 2 = 0.25 + 4.5 + 0.75 = 5.5; at w =
    0.75: 0.5625 x 4 + 0.0625 x 8 + 0.75 = 2.25 + 0.5 + 0.75 = 3.5, so two draws
    with w = (0.25, 0.75) give the mean 4.5. Exact (dyadic); the SD to 1e-12
    relative.
    """
    sigma, bad = rd.log_sd(np.exp(np.arange(4.0)))
    assert sigma == pytest.approx(math.sqrt(5 / 3), rel=1e-12) and bad == 0
    sigma, bad = rd.log_sd(np.array([0.0, 1.0, math.e, math.e**2, math.e**3]))
    assert sigma == pytest.approx(math.sqrt(5 / 3), rel=1e-12) and bad == 1
    with pytest.raises(rd.NotComputable):
        rd.log_sd(np.array([0.0, 0.0, 1.0]))
    e_c, e_p, c = np.array([4.0]), np.array([8.0]), np.array([2.0])
    assert rd.hybrid_state_mse(np.array([0.25]), e_c, e_p, c).tolist() == [5.5]
    assert rd.hybrid_state_mse(
        np.array([[0.25, 0.75]]), e_c, e_p, c
    ).tolist() == [4.5]


# D4: split-half reliability and attenuation.
def test_d4_interior_attenuation_on_a_hand_world() -> None:
    """Check the attenuation A from the delta method on a hand world.

    The states have known v and var(y~). The test also checks the exclusion
    of states where the delta method is not valid.

    Reference: controls are all 0 (the residual is the centered logit), so
    var(y~) is the population variance of ``log(w/(1 - w))`` over the valid
    states and A^2 = 1 - mean(v)/var(y~) with v = s^2/(w (1 - w))^2, s = |u_A -
    u_B|/2, written here from the definition. Ten interior states, of which the
    last has w = 0.05 and s = 0.03: w - 3 s < 0, so it is excluded (one of ten);
    two more states are at w = 0 and w = 1 (not interior). The all-interior
    variance differs from the valid one. Tolerance 1e-12 relative (a few
    operations).
    """
    w = np.r_[np.linspace(0.3, 0.7, 9), 0.05, 0.0, 1.0]
    s = np.r_[
        [0.01, 0.02, 0.015, 0.01, 0.02, 0.01, 0.02, 0.015, 0.01], 0.03, 0.0, 0.0
    ]
    u_a, u_b = w - s, w + s
    q = np.zeros((12, 5))
    lam = np.arange(12.0)
    out = rd.interior_attenuation(u_a, u_b, w, q, lam)
    assert (
        out["n_interior"],
        out["n_domain"],
        out["n_valid"],
        out["n_excluded_delta"],
    ) == (10, 10, 9, 1)
    ok = list(range(9))
    logit = np.log(w[:10] / (1 - w[:10]))
    centered = logit - logit.mean()  # residualization on the ten-state domain
    var_valid = np.mean((centered[ok] - centered[ok].mean()) ** 2)
    var_all = np.mean((centered - centered.mean()) ** 2)
    mean_v = np.mean(s[ok] ** 2 / (w[ok] * (1 - w[ok])) ** 2)
    assert out["A"] == pytest.approx(
        math.sqrt(1 - mean_v / var_valid), rel=1e-12
    )
    assert out["A_all"] == pytest.approx(
        math.sqrt(1 - mean_v / var_all), rel=1e-12
    )
    assert out["bias_at_edge"] == pytest.approx(0.1 * (1 - out["A"]), rel=1e-12)
    assert (
        out["n_undefined_halves"] == 0
        and out["spearman_brown"]["n_states"] == 10
    )
    nan_halves = u_a.copy()
    nan_halves[2] = np.nan
    assert (
        rd.interior_attenuation(nan_halves, u_b, w, q, lam)[
            "n_undefined_halves"
        ]
        == 1
    )
    with pytest.raises(rd.NotComputable, match="too few"):
        rd.interior_attenuation(u_a[:5], u_b[:5], w[:5], q[:5], lam[:5])


def test_d4_spearman_brown_value_and_negative_reliability_gives_none() -> None:
    """Check the Spearman-Brown value 2 r/(1 + r).

    Here r is the correlation of the two half logits.

    Reference: ``np.corrcoef`` of the two half logits written in the test (with
    controls 0 the residual of each is its centered value, which a correlation
    ignores). A world whose half-draw noise exceeds the signal (s = 0.08 on w in
    (0.4, 0.6): mean v = 0.10, var y~ = 0.055) has negative reliability and A =
    None, never NaN. Tolerance 1e-12 relative.
    """
    rng = rng_for("d4-sb")
    n = 40
    w = rng.uniform(0.3, 0.7, n)
    u_a, u_b = w + 0.03 * rng.standard_normal(
        n
    ), w + 0.03 * rng.standard_normal(n)
    out = rd.interior_attenuation(
        u_a, u_b, w, np.zeros((n, 5)), np.arange(float(n))
    )
    sb = out["spearman_brown"]
    r_ab = np.corrcoef(np.log(u_a / (1 - u_a)), np.log(u_b / (1 - u_b)))[0, 1]
    assert sb["r_ab"] == pytest.approx(r_ab, rel=1e-12)
    assert sb["reliability"] == pytest.approx(2 * r_ab / (1 + r_ab), rel=1e-12)
    assert sb["A"] == pytest.approx(math.sqrt(2 * r_ab / (1 + r_ab)), rel=1e-12)
    w = rng.uniform(0.4, 0.6, n)
    wide = rd.interior_attenuation(
        w + 0.08, w - 0.08, w, np.zeros((n, 5)), np.arange(float(n))
    )
    assert wide["A"] is None and wide["reliability"] < 0


def test_d4_zero_reliability_by_hand() -> None:
    """Check the reliability of the zero indicator by hand.

    The reliability comes from the split-half covariance, in the
    Spearman-Brown form and in the Pearson form.

    Reference: counts by hand on 10 states. Zero in half A: states 0, 1, 2; in
    half B: 0, 1, 3; in the 200-draw weight: 0, 1. Cov = P(both) - P(A) P(B) =
    0.2 - 0.09 = 0.11; Var(200) = 0.2 x 0.8 = 0.16; r_100 = 0.6875;
    Spearman-Brown 2 r/(1 + r) = 1.375/1.6875 = 0.814815; the Pearson form r =
    0.11/0.21 = 0.5238, reliability 1.0476/1.5238 = 0.6875. A constant 200-draw
    indicator is not computable. Tolerance 1e-12.
    """

    def weights(zeros: list[int]) -> np.ndarray:
        """Return weights of 0.5 with exact zeros at the given states."""
        w = np.full(10, 0.5)
        w[zeros] = 0.0
        return w

    out = rd.zero_reliability(
        weights([0, 1, 2]), weights([0, 1, 3]), weights([0, 1])
    )
    assert out["r100"] == pytest.approx(0.6875, rel=1e-12)
    assert out["reliability"] == pytest.approx(1.375 / 1.6875, rel=1e-12)
    assert out["A"] == pytest.approx(math.sqrt(1.375 / 1.6875), rel=1e-12)
    assert out["pearson_r"] == pytest.approx(0.11 / 0.21, rel=1e-12)
    assert out["pearson_reliability"] == pytest.approx(
        2 * (0.11 / 0.21) / (1 + 0.11 / 0.21), rel=1e-12
    )
    with pytest.raises(rd.NotComputable, match="constant"):
        rd.zero_reliability(weights([0]), weights([1]), weights([]))


# D5 and D6: finite-M bias by split-half Richardson extrapolation.
def d5_script_model(seed: int, n: int, frac_sep: float, c: float):
    """Generate the states and the three estimates of ``m5_d5split.py``.

    This is a new implementation of the generator of that script.
    """
    rng = make_rng(seed, "m5_d5split", frac_sep, c)
    base = rng.uniform(0.05, 0.6, n)
    base[rng.random(n) < 0.3] = 0.0
    spread = rng.exponential(0.15, (n, 3)) * rng.choice([-1, 1], (n, 3))
    spread[rng.random(n) < frac_sep] = 0.0
    w = np.clip(base[:, None] + spread, 0, 1)
    s = 0.017 * np.exp(0.5 * rng.standard_normal(n))
    chol = np.linalg.cholesky(np.full((3, 3), c) + (1 - c) * np.eye(3))
    e_a = rng.standard_normal((n, 3)) @ chol.T * s[:, None] * np.sqrt(2)
    e_b = rng.standard_normal((n, 3)) @ chol.T * s[:, None] * np.sqrt(2)
    f = lambda e: np.clip(w + e, 0, 1)  # noqa: E731
    return f(e_a), f(e_b), f((e_a + e_b) / 2)


def test_c6_d5_shift_and_richardson_match_the_script_model() -> None:
    """Delta_sh and B on the ``m5_d5split.py`` model equal the script formula.

    The model uses seed 20261017.

    Reference: the script's expression ``(med rg(a) + med rg(b))/2 - med rg(m)``
    on arrays drawn by the re-implemented generator (master seed 20261017
    through ``make_rng``, so the arrays are this model's, not the script's own
    draws); ``rg`` is max minus min over the three horizons. Delta_sh matches to
    1e-12 relative (medians of identical floats: exact). B = Delta_sh/(sqrt 2 -
    1) matches to 1e-12. The script prints the constant as the rounded 2.414,
    which differs from 1/(sqrt 2 - 1) = 2.41421356 by 8.8e-5 relative; that
    rounding is what the second assertion bounds (1e-4), so the script's own B
    and the tool's agree to the rounding of its constant, not to 1e-12. This
    difference is an open question.
    """
    rg = lambda x: x.max(1) - x.min(1)  # noqa: E731
    for c, sep in ((0.0, 0.6), (0.5, 0.2), (0.9, 0.6)):
        a, b, m = d5_script_model(20261017, 650, sep, c)
        ref = 0.5 * (np.median(rg(a)) + np.median(rg(b))) - np.median(rg(m))
        shift = rd.split_half_shift(
            float(np.median(rg(a))),
            float(np.median(rg(b))),
            float(np.median(rg(m))),
        )
        assert shift == pytest.approx(ref, rel=1e-12, abs=1e-15)
        assert rd.RICHARDSON * shift == pytest.approx(
            ref / (math.sqrt(2) - 1), rel=1e-12, abs=1e-15
        )
        assert rd.RICHARDSON * shift == pytest.approx(
            2.414 * ref, rel=1e-4, abs=1e-15
        )


def test_c6_v4_order_is_recovered_exactly_on_the_power_law() -> None:
    """The order estimate p-hat equals p on the power law, exactly.

    The law is m(M) = c (M^-p - 800^-p) at M = 50 and 200. An order outside
    [0.3, 1.5] or a non-positive shift is "order not determined" (None),
    never a number.

    Reference: the algebra (M1^-p - M2^-p)/(M2^-p - M3^-p) = 4^p for M = 50,
    200, 800. Tolerance 1e-12 relative (a log of a ratio of differences of
    numbers of order 1).
    """
    for p in (0.31, 0.5, 0.8, 1.2, 1.49):
        m = lambda M: 0.7 * (M**-p - 800.0**-p)  # noqa: E731
        got, note = rd.v4_order(m(50), m(200))
        assert got == pytest.approx(p, rel=1e-12) and note == "order determined"
    for p in (0.2, 1.6):
        m = lambda M: 0.7 * (M**-p - 800.0**-p)  # noqa: E731
        assert rd.v4_order(m(50), m(200))[0] is None
    assert rd.v4_order(0.1, 0.0)[0] is None and rd.v4_order(0.1, 0.2)[0] is None


def test_c6_three_way_reading_is_exact_on_dyadic_inputs() -> None:
    """Check the three-way reading and its boundaries on dyadic numbers.

    With dyadic numbers, each sum is exact.

    Reference: the definition. limit = 0.5. (bias 0, se 0.125): 0.25 < 0.5,
    below. (0.25, 0.125): |b| + 2se = 0.5 is not < 0.5, and |b| - 2se = 0 < 0.5:
    not determined. (0.75, 0.125): |b| - 2se = 0.5 >= 0.5: not below (the
    boundary belongs to "not below"). (-0.75, 0.125) the same (sign). (0.5,
    0.5): not determined.
    """
    assert rd.three_way_reading(0.0, 0.125, 0.5) == "below 10%"
    assert rd.three_way_reading(0.25, 0.125, 0.5) == "not determined"
    assert rd.three_way_reading(0.75, 0.125, 0.5) == "not below 10%"
    assert rd.three_way_reading(-0.75, 0.125, 0.5) == "not below 10%"
    assert rd.three_way_reading(0.5, 0.5, 0.5) == "not determined"


def test_full_halfwidth_projection_and_observed() -> None:
    """Check the full-run half-width ``hw_full``, observed or projected.

    On a full run, hw_full is the observed value. Otherwise it is the run value
    times sqrt(n_run/n_full) times 1.014 when B goes from 500 to 2000.

    Reference: section M3 of the mathematics note (0.717 = sqrt(0.5) x 1.014
    for the test states; sqrt(0.3) x 1.014 = 0.555 for the sweep). Another B
    gives the n factor only, and the note says so. Tolerance 1e-12.
    """
    cfg = {
        "name": "pilot",
        "n_test": 500,
        "n_test_sweep": 300,
        "bootstrap_resamples": 500,
    }
    hw, how = rd.full_halfwidth(0.1, cfg, "n_test")
    assert (
        hw == pytest.approx(0.1 * math.sqrt(0.5) * 1.014, rel=1e-12)
        and "x1.014" in how
    )
    assert rd.full_halfwidth(0.1, cfg, "n_test_sweep")[0] == pytest.approx(
        0.1 * math.sqrt(0.3) * 1.014, rel=1e-12
    )
    hw, how = rd.full_halfwidth(
        0.1, {**cfg, "bootstrap_resamples": 300}, "n_test"
    )
    assert (
        hw == pytest.approx(0.1 * math.sqrt(0.5), rel=1e-12)
        and "B factor 1" in how
    )
    assert rd.full_halfwidth(0.1, {**cfg, "name": "full"}, "n_test") == (
        0.1,
        "observed (full preset)",
    )


def test_c7_near_clip_share_and_the_split_half_mean_bias_on_a_constructed_set() -> (
    None
):
    """Check the near-bound rule and the Richardson bias of a mean change.

    A hand count decides both values.

    Reference: five states with u = (0.05, 0.5, 0.97, 0.3, -0.2) and s = (0.02,
    0.1, 0.02, 0.1, 0.05). Near a bound means min(|u|, |1 - u|) <= 2 s: state 0:
    min(0.05, 0.95) = 0.05 <= 0.04? no; state 1: 0.5 <= 0.2? no; state 2:
    min(0.97, 0.03) = 0.03 <= 0.04: yes; state 3: 0.3 <= 0.2? no; state 4:
    min(0.2, 1.2) = 0.2 <= 0.1? no (u far outside [0, 1]: its clipped weight
    does not move). So f_b = 1/5. The bias: mean paired changes of the halves
    0.30 and 0.20 and of the 200 draws 0.20 give Delta_sh = 0.25 - 0.20 = 0.05
    and B = 0.05/(sqrt 2 - 1). Tolerance 1e-12.
    """
    u = np.array([0.05, 0.5, 0.97, 0.3, -0.2])
    s = np.array([0.02, 0.1, 0.02, 0.1, 0.05])
    near = rd.near_clip(u, s)
    assert (
        near.tolist() == [False, False, True, False, False]
        and near.mean() == 0.2
    )
    shift = rd.split_half_shift(0.30, 0.20, 0.20)
    assert shift == pytest.approx(0.05, abs=1e-15)
    assert rd.RICHARDSON * shift == pytest.approx(
        0.05 / (math.sqrt(2) - 1), rel=1e-12
    )


# The synthetic world: a dump and the results tree that matches it.
LT, N, NS, NV = 30, 80, 50, 12
HORIZONS = np.array([7, 15, 30, 60, 120])
REF = 2
RHOS = [0.005, 0.01, 0.02, 0.05]
LIB = [1000, 3162, 10000, 31623, 100000]
CFG = {
    "name": "pilot",
    "steps_per_lyapunov": LT,
    "core_noise": 0.01,
    "core_library": 10000,
    "library_sizes": LIB,
    "noise_levels": RHOS,
    "library_sweep_noises": [0.01, 0.02],
    "linear_regime_rms": 0.5,
    "n_test": N,
    "n_test_sweep": NS,
    "bootstrap_resamples": 500,
    "bootstrap_block": 5,
    "seed_id": "DEV-1",
}


def make_moments(rng: np.random.Generator, n: int, n_h: int):
    """Make realizable second moments with a positive curvature.

    The moments satisfy |C| < sqrt(E_C E_P).
    """
    scale = 0.02 * np.exp(rng.normal(0, 1, (n, 1)))
    grow = np.array([1.0, 3.0, 8.0, 30.0, 300.0])[:n_h]
    e_c = scale * grow * np.exp(rng.normal(0, 1.0, (n, n_h)))
    e_p = scale * grow * np.exp(rng.normal(0, 1.0, (n, n_h)))
    c = rng.uniform(-0.5, 0.9, (n, n_h)) * np.sqrt(e_c * e_p)
    return e_c, e_p, c


def make_halves(rng: np.random.Generator, full: np.ndarray):
    """Make two halves within 2% of ``full``, with (A + B)/2 = full."""
    u = rng.uniform(-0.02, 0.02, full.shape)
    return full * (1.0 + u), full * (1.0 - u)


def oracle_w(e_c, e_p, c):
    """Compute w* = clip((E_P - C)/(E_C + E_P - 2 C), 0, 1) in the test."""
    return np.clip((e_p - c) / (e_c + e_p - 2.0 * c), 0.0, 1.0)


def make_group(rng: np.random.Generator, n: int) -> dict[str, np.ndarray]:
    """Make one sweep group of the synthetic world.

    The group has the H_ref moments, their halves, the weight and the error
    correlation.
    """
    e_c, e_p, c = (a[:, 0] for a in make_moments(rng, n, 1))
    out = {
        "E_C": e_c,
        "E_P": e_p,
        "C": c,
        "w_star_href": oracle_w(e_c, e_p, c),
        "err_corr_href": rng.uniform(-1, 1, n),
        "abs_C": np.abs(c),
        "half_n_draws": np.array([100, 100]),
    }
    for name, v in (("E_C", e_c), ("E_P", e_p), ("C", c)):
        out[f"{name}_A"], out[f"{name}_B"] = make_halves(rng, v)
    return out


SIZES = np.array([1000.0, 3162.0, 10000.0, 31623.0, 100000.0])
PILOT_MEDIANS = (
    np.array(
        [
            0.14651918315989704,
            0.08488592337852721,
            0.06098987595134838,
            0.038825529065113606,
            0.031406274510113026,
        ]
    )
    ** 2
)
"""Squared ``median_seed_by_n_lib`` of the DEV-0 pilot P1, Lorenz-63, rho = 1%.

It is an input with the shape of the pilot data.
"""
PILOT_MU = 0.4894689705779842
KAPPA = np.linspace(0.6, 2.5, 5)


def gamma_columns(
    rng: np.random.Generator,
    medians: np.ndarray,
    n: int,
    kappa: np.ndarray = KAPPA,
) -> np.ndarray:
    """Make ``n`` states of five columns with Gamma(kappa_j) shapes.

    The columns have the given medians. This is the Gamma world of the
    mathematics note on the H1a influence series.
    """
    q = sps.gamma.ppf(0.5, kappa)
    return (
        medians[None, :]
        * sps.gamma.rvs(kappa, size=(n, 5), random_state=rng)
        / q
    )


def make_h1_arrays(rng: np.random.Generator) -> dict:
    """Make the ``h1a/`` and ``h1c/`` groups of dump schema /2 for the world.

    The groups use NS sweep states and N test states.
    """
    out = {
        "h1a/noise_levels": np.array([0.01, 0.02]),
        "h1a/n_lib": SIZES,
        "h1a/local_dim": 1.0 / (PILOT_MU * rng.gamma(19.0, size=NS) / 19.0),
        "h1a/inverse_dim": PILOT_MU * rng.gamma(19.0, size=NS) / 19.0,
    }
    for rho, scale in ((0.01, 1.0), (0.02, 1.2)):
        out[f"h1a/rho={rho:g}/seed_sq"] = gamma_columns(
            rng, PILOT_MEDIANS * scale, NS, np.full(5, 12.0)
        )  # tight columns: n = 50
    out["h1c/thresholds"] = np.array([0.1, 0.2, 0.3, 0.5])
    for name in ("PLP", "CP"):
        eligible = rng.random(N) < 0.85
        ratio = np.where(eligible, np.exp(rng.normal(-0.3, 0.3, N)), np.nan)
        out[f"h1c/{name}/ratio"], out[f"h1c/{name}/eligible"] = ratio, eligible
    return out


def build_world(rng: np.random.Generator) -> tuple[dict, dict, dict]:
    """Build a dump, the results tree that matches it, and hand extras.

    The dump is a dict.

    Every statistic placed in the results tree is computed here by a route
    independent of the tool: loops for the ranges, scipy's spearmanr per row,
    ``np.corrcoef`` of ``lstsq`` residuals for the partial correlations,
    ``np.polyfit`` for the slope.
    """
    d: dict[str, np.ndarray] = {}
    d["meta/schema"] = np.array("lpcstudy.states/2")
    d["meta/system"], d["meta/seed_id"], d["meta/preset"] = (
        np.array("lorenz63"),
        np.array("DEV-1"),
        np.array("pilot"),
    )
    for k, v in (
        ("n_oracle_draws", 200),
        ("n_eval_draws", 2),
        ("steps_per_lyapunov", LT),
        ("reference_horizon", 30),
    ):
        d[f"meta/{k}"] = np.array(v)
    d["core/horizons"], d["core/ref_index"] = HORIZONS, np.array(REF)
    e_c, e_p, c = make_moments(rng, N, 5)
    for name, v in (("E_C", e_c), ("E_P", e_p), ("C", c)):
        d[f"core/{name}"] = v
        d[f"core/{name}_A"], d[f"core/{name}_B"] = make_halves(rng, v)
    d["core/w_star"] = oracle_w(e_c, e_p, c)
    d["core/w_star_A"] = oracle_w(
        d["core/E_C_A"], d["core/E_P_A"], d["core/C_A"]
    )
    d["core/w_star_B"] = oracle_w(
        d["core/E_C_B"], d["core/E_P_B"], d["core/C_B"]
    )
    d["core/Lambda_bar"] = rng.uniform(0.0, 0.05, N)
    d["core/eps_s"], d["core/delta"] = np.exp(rng.normal(-4, 0.3, N)), np.exp(
        rng.normal(-4, 0.3, N)
    )
    d["core/g_H_ref"] = np.exp(rng.normal(1, 0.5, N))
    d["core/N"] = np.exp(rng.normal(-2, 0.7, N))
    # The deployable profile of E = 2 draws: strictly increasing transforms of
    # noisy proxies of the oracle quantities (log(x/rho), log(x/rho),
    # x steps_per_lyapunov, log(x + c)).
    proxy = [
        d["core/eps_s"],
        d["core/delta"],
        d["core/Lambda_bar"],
        d["core/N"],
    ]
    prof = np.empty((N, 2, 4))
    for draw in range(2):
        noisy = [v * np.exp(rng.normal(0, 0.4, N)) for v in proxy]
        prof[:, draw, 0] = np.log(noisy[0] / 0.01)
        prof[:, draw, 1] = np.log(noisy[1] / 0.01)
        prof[:, draw, 2] = noisy[2] * LT
        prof[:, draw, 3] = np.log(noisy[3] + 1e-3)
    d["core/profile"] = prof
    d.update(make_h1_arrays(rng))
    for rule in ("A0", "A1", "A2", "A3", "A4", "A5", "A4o", "A*"):
        d[f"core/state_mse/{rule}"] = np.exp(rng.normal(-3, 1.0, (N, 5)))
    for rule in ("A2", "A3", "A4", "A5"):
        d[f"core/weight_href/{rule}"] = rng.uniform(0, 1, (N, 2))
    groups = {(r, 10000) for r in RHOS} | {
        (r, n) for r in (0.01, 0.02) for n in LIB
    }
    for rho, n_lib in sorted(groups):
        for k, v in make_group(rng, NS).items():
            d[f"sweep/rho={rho:g}|n_lib={n_lib}/{k}"] = v
    d["v4/M"], d["v4/horizons"] = np.array([50, 200, 800]), np.array(
        [30, 60, 120]
    )
    w_ref = rng.uniform(0, 1, (NV, 3))
    w_hat = np.clip(
        w_ref[None]
        + rng.normal(0, 0.03, (3, NV, 3)) * np.array([2, 1, 0])[:, None, None],
        0,
        1,
    )
    d["v4/w_hat"], d["v4/w_ref"], d["v4/signed_dev"] = (
        w_hat,
        w_ref,
        w_hat - w_ref[None],
    )
    d["v4/half_width"] = np.abs(rng.normal(0.02, 0.005, (3, NV, 3)))
    d["v4/extra_href_equal"], d["v4/extra_href_diff"] = np.array(
        True
    ), np.array(0)
    for kind in ("oracle", "deployable"):
        for target in rd.QN_TARGETS:
            y = (
                (rng.random(N) < 0.3).astype(float)
                if target == "w_zero_indicator"
                else rng.normal(0, 1, N)
            )
            dom = (
                rng.random(N) < 0.85
                if target == "logit_w_interior"
                else np.ones(N, bool)
            )
            y = np.where(dom, y, 0.0)
            d[f"qn/{kind}/{target}/y"], d[f"qn/{kind}/{target}/domain"] = y, dom
            d[f"qn/{kind}/{target}/pred3"] = 0.4 * y + rng.normal(0, 0.5, N)
            d[f"qn/{kind}/{target}/pred4"] = 0.6 * y + rng.normal(0, 0.5, N)
    res = build_results(d)
    return d, res, {}


def r2(y, f):
    """Compute R^2 = 1 - SS_res/SS_tot in the test."""
    return 1.0 - np.sum((y - f) ** 2) / np.sum((y - y.mean()) ** 2)


def chi2_4_cdf(x: float) -> float:
    """Compute the chi-square CDF with 4 degrees of freedom in closed form.

    The closed form is ``1 - exp(-x/2) (1 + x/2)``.
    """
    return 1.0 - math.exp(-x / 2.0) * (1.0 + x / 2.0)


def chi2_4_ppf(p: float) -> float:
    """Compute the quantile by bisection on the closed-form CDF (no scipy)."""
    lo, hi = 0.0, 200.0
    for _ in range(200):
        mid = 0.5 * (lo + hi)
        lo, hi = (mid, hi) if chi2_4_cdf(mid) < p else (lo, mid)
    return 0.5 * (lo + hi)


def chi2_4_pdf(x: float) -> float:
    """Compute the chi-square density ``x exp(-x/2)/4`` with 4 degrees."""
    return x * math.exp(-x / 2.0) / 4.0


def lm_block(
    rho: float,
    n: int,
    above: float,
    late: float,
    iters: float = 7.0,
    nodec: float = 0.0,
) -> dict:
    """Make an ``lm`` summary block in the production schema.

    Its median is exactly the prediction of the chi-square relation for
    ``above``, so the relation check has z = 0.
    """
    q = chi2_4_ppf(0.5 / (1.0 - (above - 0.001)))
    return {
        "n_estimates": n,
        "noise": rho,
        "gof_dof": 4,
        "median_residual": q * rho**2,
        "p95_residual": 9.49 * rho**2,
        "median_iterations": iters,
        "fraction_no_decrease": nodec,
        "nonfinite_residuals": 0,
        "fraction_late_progress": late,
        "fraction_above_chi2": above,
    }


def lm_cell(
    rho: float, n_oracle: int, n_eval: int = 0, system: str = "lorenz63"
) -> dict:
    """Make a cell with values in the middle of the pilot band.

    The core cell also has an eval kind.
    """
    band = rd.LM_BANDS[system][rho]
    above, late = sum(band["above"]) / 2, sum(band["late"]) / 2
    empty = {
        "n_estimates": 0,
        "noise": rho,
        "gof_dof": 4,
        "median_residual": None,
        "p95_residual": None,
        "median_iterations": None,
        "fraction_no_decrease": None,
        "nonfinite_residuals": 0,
        "fraction_late_progress": None,
        "fraction_above_chi2": None,
    }
    oracle = lm_block(rho, n_oracle, above, late)
    ev = lm_block(rho, n_eval, above, late) if n_eval else dict(empty)
    return {
        "lm": {
            **oracle,
            "by_kind": {"oracle": oracle, "eval": ev, "check": dict(empty)},
        }
    }


def lm_cells() -> dict:
    """Make the cells of the world.

    The cells are the core, the noise sweep at the core library, and the
    library sweeps.
    """
    cells = {"base|rho=0.01|n_lib=10000|core": lm_cell(0.01, 280000, 2800)}
    for rho in (0.005, 0.02, 0.05):
        cells[f"base|rho={rho:g}|n_lib=10000|sweep"] = lm_cell(rho, 60000)
    for rho in (0.01, 0.02):
        for n_lib in (1000, 3162, 31623, 100000):
            cells[f"base|rho={rho:g}|n_lib={n_lib}|sweep"] = lm_cell(rho, 60000)
    return cells


def h1a_leaves(d: dict) -> dict:
    """Compute the H1a leaves by the production fit and plain NumPy.

    The production fit is ``h1._fit_seed_law``.
    """
    inverse_all = d["h1a/inverse_dim"]
    keep = np.isfinite(inverse_all)
    for rho in d["h1a/noise_levels"]:
        keep &= np.all(np.isfinite(d[f"h1a/rho={rho:g}/seed_sq"]), axis=1)
    inverse = inverse_all[keep]
    leaves = {
        "inverse_dim_reference": float(inverse.mean()),
        "n_states": int(keep.sum()),
        "n_excluded_nonfinite": int((~keep).sum()),
        "by_noise": {},
    }
    for rho in d["h1a/noise_levels"]:
        sq = d[f"h1a/rho={rho:g}/seed_sq"][keep]
        medians = np.median(sq, axis=0)
        two_over_d, _ = _fit_seed_law(d["h1a/n_lib"], medians)
        fitted = two_over_d / 2.0
        ratio = fitted / leaves["inverse_dim_reference"]
        leaves["by_noise"][f"{rho:g}"] = {
            "fitted_inverse_dim": fitted,
            "ci_inverse_dim": [fitted - 0.08, fitted + 0.08],
            "ratio": ratio,
            "ratio_ci": [ratio - 0.15, ratio + 0.15],
            "n_exponent_at_bound": {"point": 0, "resamples": 0},
            "median_seed_by_n_lib": {
                str(int(n)): float(np.sqrt(m))
                for n, m in zip(d["h1a/n_lib"], medians)
            },
        }
    return leaves


def build_results(d: dict) -> dict:
    """Compute the results leaves that the tool computes again.

    The routes are independent of the tool (see ``build_world``).
    """
    sysd: dict = {}
    w, e_c, e_p = d["core/w_star"], d["core/E_C"], d["core/E_P"]
    cols = [2, 3, 4]
    ranges = []
    for i in range(N):
        seg = []
        for j in cols:
            if math.sqrt(e_c[i, j]) <= 0.5 and math.sqrt(e_p[i, j]) <= 0.5:
                seg.append(float(w[i, j]))
            else:
                break
        ranges.append(max(seg) - min(seg) if len(seg) >= 2 else None)
    elig = [r for r in ranges if r is not None]
    sysd["H2a"] = {
        "median_range": float(np.median(elig)),
        "range_ci": [0.05, 0.15],
        "part_ii": {},
    }
    w_ref = w[:, REF]
    lam = d["core/Lambda_bar"] * LT
    x1, x2 = np.log(d["core/eps_s"] / 0.01), np.log(d["core/delta"] / 0.01)
    x1, x2 = x1 - x1.mean(), x2 - x2.mean()
    q = np.column_stack([x1, x2, x1**2, x2**2, x1 * x2])

    def partial(target, rows):
        """Compute the partial correlation of ``target`` with ``lam``.

        It uses the given rows, the residuals and ``corrcoef``.
        """
        design = np.column_stack([np.ones(rows.sum()), q[rows]])
        res = []
        for v in (target[rows], lam[rows]):
            res.append(v - design @ np.linalg.lstsq(design, v, rcond=None)[0])
        return float(np.corrcoef(res[0], res[1])[0, 1])

    zero, one = w_ref == 0.0, w_ref == 1.0
    interior = ~zero & ~one
    parts = {
        "zero": (zero.astype(float), np.ones(N, bool)),
        "interior": (
            np.log(
                np.where(interior, w_ref, 0.5)
                / (1 - np.where(interior, w_ref, 0.5))
            ),
            interior,
        ),
    }
    if 20 * one.sum() > N:
        parts["one"] = (one.astype(float), np.ones(N, bool))
    for name, (target, rows) in parts.items():
        sysd["H2a"]["part_ii"][name] = {"partial_corr": partial(target, rows)}
    levels = np.array(RHOS)
    rows_w = np.column_stack(
        [d[f"sweep/rho={r:g}|n_lib=10000/w_star_href"] for r in RHOS]
    )
    spear = []
    for row in rows_w:
        spear.append(
            0.0 if np.ptp(row) == 0 else sps.spearmanr(levels, row).statistic
        )
    sysd["H2b"] = {
        "noise": {
            "mean_state_spearman": float(np.mean(spear)),
            "n_constant_states": int(sum(np.ptp(r) == 0 for r in rows_w)),
        },
        "library_change": {
            "mean_change": float(
                np.mean(
                    d["sweep/rho=0.01|n_lib=10000/w_star_href"]
                    - d["sweep/rho=0.01|n_lib=1000/w_star_href"]
                )
            ),
            "ci": [0.01, 0.05],
        },
    }
    mse = {
        r: d[f"core/state_mse/{r}"][:, REF]
        for r in ("A0", "A1", "A2", "A3", "A4", "A5")
    }
    sysd["H3c"] = {"A5_over_A4_mse": float(mse["A5"].mean() / mse["A4"].mean())}
    sysd["H2c"] = {
        "best_single": "A1",
        "A4_minus_A2": {"mean": float(np.mean(mse["A4"] - mse["A2"]))},
        "A4_minus_A1": {"mean": float(np.mean(mse["A4"] - mse["A1"]))},
    }
    sysd["H2d"] = {
        "in_distribution_excess": float(
            mse["A4"].mean() / mse["A3"].mean() - 1.0
        )
    }
    sysd["H2e"] = {"by_noise": {}}
    for rho in (0.01, 0.02):
        diff = (
            d[f"sweep/rho={rho:g}|n_lib=100000/err_corr_href"]
            - d[f"sweep/rho={rho:g}|n_lib=1000/err_corr_href"]
        )
        sysd["H2e"]["by_noise"][f"{rho:g}"] = {
            "median_change": float(np.median(diff))
        }
    sysd["Q-N"] = {}
    for kind in ("oracle", "deployable"):
        sysd["Q-N"][kind] = {}
        for target in rd.QN_TARGETS:
            y, dom = d[f"qn/{kind}/{target}/y"], d[f"qn/{kind}/{target}/domain"]
            f3, f4 = (
                d[f"qn/{kind}/{target}/pred3"],
                d[f"qn/{kind}/{target}/pred4"],
            )
            sysd["Q-N"][kind][target] = {
                "delta_r2": float(r2(y[dom], f4[dom]) - r2(y[dom], f3[dom]))
            }
    with np.errstate(divide="ignore"):
        x = np.log(d["core/g_H_ref"] * d["core/delta"])
    y = 0.5 * np.log(np.maximum(e_p[:, REF], 1e-12))
    keep = np.isfinite(x) & np.isfinite(y)
    sysd["H1b"] = {
        "PLP": {
            "slope": float(np.polyfit(x[keep], y[keep], 1)[0]),
            "n_excluded_nonfinite": int((~keep).sum()),
            "n_floored": int((e_p[:, REF][keep] < 1e-12).sum()),
        }
    }
    sysd["handling"] = {"cells": lm_cells()}
    sysd["H1a"] = h1a_leaves(d)
    sysd["H1c"] = {}
    for name in ("PLP", "CP"):
        ratio, eligible = d[f"h1c/{name}/ratio"], d[f"h1c/{name}/eligible"]
        kept = ratio[eligible & np.isfinite(ratio)]
        sysd["H1c"][name] = {
            "median_ratio": float(np.median(kept)),
            "n_states": int(kept.size),
            "n_ineligible_states": int((~eligible).sum()),
            "n_excluded_nonfinite": int((eligible & ~np.isfinite(ratio)).sum()),
        }
    sysd["H1d"] = {"rows": {}}
    for name, col, oracle in rd.H1D_ROWS:
        proxy, truth = d["core/profile"][:, 0, col], d[f"core/{oracle}"]
        keep = np.isfinite(proxy) & np.isfinite(truth)
        sysd["H1d"]["rows"][name] = {
            "spearman": float(
                sps.spearmanr(proxy[keep], truth[keep]).statistic
            ),
            "n_excluded_nonfinite": int((~keep).sum()),
        }
    return {
        "config": dict(CFG),
        "provenance": {
            "seed_id": "DEV-1",
            "seed_kind": "development",
            "commit": "synthetic",
            **copy.deepcopy(STACK),
        },
        "systems": {"lorenz63": sysd},
    }


def write_run(tmp_path: Path, d: dict, res: dict) -> Path:
    """Write ``results.json`` and ``states/lorenz63.npz``.

    Returns
    -------
    Path
        The run directory.
    """
    tmp_path.mkdir(parents=True, exist_ok=True)
    (tmp_path / "results.json").write_text(json.dumps(res))
    (tmp_path / "states").mkdir(exist_ok=True)
    np.savez(tmp_path / "states" / "lorenz63.npz", **d)
    return tmp_path


def test_a_full_run_on_a_consistent_world_reproduces_every_leaf_and_lists_h1a_h1c(
    tmp_path, capsys
) -> None:
    """Run the tool end to end on the consistent world.

    The report is labeled DEVELOPMENT, and each recomputed leaf is MATCH.
    The only "not computable" line is the pilot-equivalent V4 of D5, because
    the world has 12 V4 states, not 40. Thus the exit code is 2. The tool
    computes H1a and H1c from the schema /2 groups of the world.

    Reference: the results tree of ``build_world``, computed in this file by
    independent routes. The run must print D1 to D6 for the system and the
    run-level D1/D2 lines, compute the primaries (H2a(i), H2a(ii) zero and
    interior (and one if triggered), H2b(i), H2b(ii), H3c) and H1d, and record
    the seed and options in the JSON and prominently in the text.
    """
    d, res, _ = build_world(rng_for("world"))
    run_dir = write_run(tmp_path, d, res)
    json_path = tmp_path / "out.json"
    code = rd.main(
        [
            str(run_dir),
            "--resamples",
            "100",
            "--permutations",
            "50",
            "--json",
            str(json_path),
        ]
    )
    out = capsys.readouterr().out
    assert out.splitlines()[0].startswith(
        "DEVELOPMENT (DEV-1): conditional on one realization"
    )
    assert "needs owner review before freeze" in out
    for header in (
        "D1 influence series",
        "D2 block-length",
        "D3 log-SD",
        "D4 split-half",
        "D5 finite-M bias",
        "D6 H2b(ii)",
        "Run level (all systems)",
    ):
        assert header in out
    assert "MISMATCH" not in out and "INTERNAL ERROR" not in out, out
    nc = [
        line.strip()
        for line in out.splitlines()
        if line.strip().startswith("not computable:")
        and "items" not in line
        and "item(s)" not in line
    ]
    assert [line.split(":")[1].strip() for line in nc] == [
        "lorenz63 D5 pilot-equivalent V4"
    ]  # the world has 12 V4 states, not 40.
    # The tool computes H1a and H1c from the schema /2 groups of the world.
    assert (
        out.count(": MATCH") >= 28
    )  # 20 earlier leaves, H1d: 4 rho + 4 exclusion counts
    assert code == 2
    data = json.loads(json_path.read_text())
    names = set(data["lorenz63"]["D1"])
    assert {
        "H2a(i)",
        "H2a(ii) zero",
        "H2a(ii) interior",
        "H2b(i)",
        "H2b(ii)",
        "H3c",
        "H1d analog_seed",
        "H1d estimation_seed",
        "H1d growth",
        "H1d nhat",
        "H1a rho=0.01",
        "H1a rho=0.02",
        "H1c PLP",
        "H1c CP",
    } <= names
    assert data["lorenz63"]["D1"]["H1a rho=0.01"]["primary"] is True
    assert data["lorenz63"]["D1"]["H1c PLP"]["primary"] is False
    assert data["lorenz63"]["D1"]["H1a rho=0.02"]["domain"] <= NS
    assert (
        "coverage not tabulated (no WU-0006 case for H1a); phi = 0 reading only"
        in out
    )
    assert data["lorenz63"]["D1"]["H3c"]["primary"] is True
    assert data["lorenz63"]["D1"]["H1d growth"]["primary"] is False
    assert (
        data["lorenz63"]["D1"]["H3c"]["domain"] == N
        and data["lorenz63"]["D1"]["H2b(i)"]["domain"] == NS
    )
    assert (
        2 <= data["lorenz63"]["D1"]["H2a(i)"]["domain"] < N
    )  # the eligible states
    assert data["lorenz63"]["D5"]["reading"] in (
        "below 10%",
        "not below 10%",
        "not determined",
    )
    assert data["options"] == {
        "seed": rd.TOOL_SEED,
        "resamples": 100,
        "permutations": 50,
        "default": False,
    }
    assert (
        "NON-DEFAULT OPTIONS" in out
        and "owner question" in out
        and "not allowed" in out
    )
    assert data["run_level"]["n_series"] == len(data["lorenz63"]["D1"])
    summary = out[out.index("Summary") :]
    assert "not computable by name" not in summary
    assert (
        "NON-DEFAULT OPTION: seed 20261018, resamples 100, permutations 50"
        in summary
    )


def test_a_perturbed_results_leaf_is_a_mismatch_with_exit_1(
    tmp_path, capsys
) -> None:
    """A results leaf 1e-6 relative from the dump value is a MISMATCH.

    Reference: the unperturbed run is MATCH (previous test); the H3c ratio is
    changed by 1e-6 of itself, 10^6 times the 1e-12 tolerance. Exit 1 takes
    precedence over a "not computable".
    """
    d, res, _ = build_world(rng_for("world"))
    res["systems"]["lorenz63"]["H3c"]["A5_over_A4_mse"] *= 1.000001
    del d[
        "core/Lambda_bar"
    ]  # also makes H2a(ii) not computable: 1 must still win over 2
    code = rd.main(
        [
            str(write_run(tmp_path, d, res)),
            "--resamples",
            "100",
            "--permutations",
            "50",
        ]
    )
    out = capsys.readouterr().out
    assert "check H3c A5/A4 ratio: dump" in out and "(|diff| " in out
    assert (
        out.count(": MISMATCH") == 1
        and "MISMATCH: 1 item(s)" in out
        and code == 1
    )


def test_a_missing_array_prints_not_computable_and_every_other_diagnostic_still_runs(
    tmp_path, capsys
) -> None:
    """A missing array makes only the diagnostics that read it not computable.

    The test removes ``core/E_C_A`` (read by D4) and ``core/w_star_B`` (read by
    D5 and the H2a(i) series). The report lists each of those diagnostics
    with the name of the array. The other diagnostics still print. Exit 2.

    Reference: the schema dependencies in the tool's docstring. Nothing is
    skipped silently.
    """
    d, res, _ = build_world(rng_for("world"))
    del d["core/E_C_A"]
    del d["core/w_star_B"]
    code = rd.main(
        [
            str(write_run(tmp_path, d, res)),
            "--resamples",
            "100",
            "--permutations",
            "50",
        ]
    )
    out = capsys.readouterr().out
    assert (
        "not computable: lorenz63 D4 inputs: array 'core/E_C_A' is not in"
        in out
    )
    assert (
        "not computable: lorenz63 D5 inputs: array 'core/w_star_B' is not in"
        in out
    )
    assert "D3 log-SD" in out and "H3c" in out and "MISMATCH" not in out
    assert code == 2


def test_a_system_without_a_dump_file_is_listed_and_a_non_dev_seed_is_refused(
    tmp_path, capsys
) -> None:
    """Check a system without a dump file and a seed id that is not DEV-n.

    Without ``states/<system>.npz``, the system is "not computable" (exit 2).
    The tool refuses a seed id that is not ``DEV-n`` before it reads the dump
    (exit 2, message on stderr).

    Reference: the contract of the module docstring.
    """
    d, res, _ = build_world(rng_for("world"))
    (tmp_path / "results.json").write_text(json.dumps(res))
    assert rd.main([str(tmp_path)]) == 2
    assert "lorenz63 (D1 to D6): " in capsys.readouterr().out
    for bad in ("CONF-1", "dev-1", "DEV-", None):
        tree = {
            **res,
            "provenance": {"seed_id": bad},
            "config": {**res["config"], "seed_id": bad},
        }
        run_dir = write_run(tmp_path, d, tree)
        assert rd.main([str(run_dir)]) == 2
        captured = capsys.readouterr()
        assert captured.out == "" and "refused" in captured.err


def test_constant_h2b_states_and_nonfinite_h1b_states_are_counted_against_the_results(
    tmp_path, capsys
) -> None:
    """Compare the H2b(i) count of constant states and the H1b exclusions.

    The tool computes the count of the tie convention of H2b(i) and the
    non-finite exclusions of H1b again, and compares them.

    Reference: by hand. Making state 0's weight the same at all four noise
    levels (so its rank denominator is 0) gives n_constant_states = 1 (the world
    has none otherwise); making state 1's PLP gain 0 gives log(0) = -inf, one
    excluded state. The results leaves written to match are MATCH; the same
    leaves left at 0 are a MISMATCH (exact integer comparison, tolerance 0).
    """
    d, res, _ = build_world(rng_for("world"))
    for r in RHOS:
        d[f"sweep/rho={r:g}|n_lib=10000/w_star_href"][0] = 0.25
    d["core/g_H_ref"][1] = 0.0
    sysd = build_results(d)["systems"]["lorenz63"]
    assert sysd["H2b"]["noise"]["n_constant_states"] == 1
    res["systems"]["lorenz63"]["H2b"]["noise"] = sysd["H2b"]["noise"]
    assert sysd["H1b"]["PLP"]["n_excluded_nonfinite"] == 1
    res["systems"]["lorenz63"]["H1b"]["PLP"] = sysd["H1b"]["PLP"]
    rd.main(
        [
            str(write_run(tmp_path, d, res)),
            "--resamples",
            "50",
            "--permutations",
            "20",
        ]
    )
    out = capsys.readouterr().out
    assert (
        "check H2b(i) constant states (scored 0 by the tie convention): dump 1 "
        "vs results 1" in out
    )
    assert (
        "check H1b PLP states excluded as non-finite: dump 1 vs results 1"
        in out
    )
    res["systems"]["lorenz63"]["H2b"]["noise"]["n_constant_states"] = 0
    code = rd.main(
        [
            str(write_run(tmp_path / "b", d, res)),
            "--resamples",
            "50",
            "--permutations",
            "20",
        ]
    )
    assert "dump 1 vs results 0" in capsys.readouterr().out and code == 1


def test_a_dump_of_another_run_is_refused_or_a_mismatch(
    tmp_path, capsys
) -> None:
    """Check a dump from a different run.

    A dump whose ``meta/seed_id`` differs from that of the run is REFUSED
    (exit 2, stderr). A different ``meta/preset`` is a MISMATCH (exit 1). A
    dump without ``meta/preset`` is "not computable".

    Reference: the contract that each recorded seed id agrees and is DEV-n,
    and the provenance check of the dump.
    """
    d, res, _ = build_world(rng_for("world"))
    d["meta/seed_id"] = np.array("DEV-2")
    code = rd.main(
        [
            str(write_run(tmp_path, d, res)),
            "--resamples",
            "100",
            "--permutations",
            "50",
        ]
    )
    captured = capsys.readouterr()
    assert code == 2 and captured.out == ""
    assert (
        "the dump of lorenz63 records seed id 'DEV-2' but the run records "
        "'DEV-1'" in captured.err
    )
    d, res, _ = build_world(rng_for("world"))
    del d["meta/seed_id"]
    assert rd.main([str(write_run(tmp_path / "n", d, res))]) == 2
    assert "records no seed id" in capsys.readouterr().err
    d, res, _ = build_world(rng_for("world"))
    d["meta/preset"] = np.array("full")
    code = rd.main(
        [
            str(write_run(tmp_path / "p", d, res)),
            "--resamples",
            "100",
            "--permutations",
            "50",
        ]
    )
    assert (
        "MISMATCH: lorenz63: meta/preset is 'full' in the dump but 'pilot' in "
        "results.json" in capsys.readouterr().out
        and code == 1
    )
    d, res, _ = build_world(rng_for("world"))
    del d["meta/preset"]
    assert (
        rd.main(
            [
                str(write_run(tmp_path / "b", d, res)),
                "--resamples",
                "100",
                "--permutations",
                "50",
            ]
        )
        == 2
    )
    assert "array 'meta/preset' is not in" in capsys.readouterr().out


def test_every_recorded_seed_id_must_be_present_agree_and_be_a_development_id(
    tmp_path, capsys
) -> None:
    """The tool requires config.seed_id, provenance.seed_id and seed_kind.

    Each recorded seed id must be present, agree, and be a development id.

    Reference: the contract. A disagreeing pair (DEV-1 and DEV-2), a missing
    provenance id, a missing config id, ``seed_kind`` 'confirmatory' or absent
    are each refused (exit 2, nothing on stdout); the consistent tree is
    accepted.
    """
    d, res, _ = build_world(rng_for("world"))
    cases = {
        "disagree": {"config": {**res["config"], "seed_id": "DEV-2"}},
        "no provenance id": {"provenance": {"seed_kind": "development"}},
        "no config id": {
            "config": {k: v for k, v in res["config"].items() if k != "seed_id"}
        },
        "confirmatory kind": {
            "provenance": {**res["provenance"], "seed_kind": "confirmatory"}
        },
        "no kind": {"provenance": {"seed_id": "DEV-1", "commit": "x"}},
    }
    for name, change in cases.items():
        run_dir = write_run(
            tmp_path / name.replace(" ", "_"), d, {**res, **change}
        )
        assert rd.main([str(run_dir)]) == 2, name
        captured = capsys.readouterr()
        assert captured.out == "" and "refused" in captured.err, name
    assert rd.run_seed_id(res) == "DEV-1"


def test_a_wrong_schema_is_not_computable(tmp_path, capsys) -> None:
    """The tool refuses a dump with an unknown schema version for its system.

    It never reads such a dump as schema 1.
    """
    d, res, _ = build_world(rng_for("world"))
    d["meta/schema"] = np.array("lpcstudy.states/4")
    assert rd.main([str(write_run(tmp_path, d, res))]) == 2
    assert (
        "schema 'lpcstudy.states/4' is not one of ('lpcstudy.states/1', "
        "'lpcstudy.states/2', 'lpcstudy.states/3')" in capsys.readouterr().out
    )
    d["meta/schema"] = np.array(
        "lpcstudy.states/2"
    )  # /2 keeps every /1 key: accepted
    assert (
        rd.main(
            [
                str(write_run(tmp_path / "b", d, res)),
                "--resamples",
                "50",
                "--permutations",
                "20",
            ]
        )
        == 2
    )
    assert "is not one of" not in capsys.readouterr().out


def test_check_matches_within_the_relative_tolerance_and_needs_equality_at_zero() -> (
    None
):
    """Check the rule of ``check``: ``|dump - leaf| <= tol |leaf|``.

    A leaf of exactly 0 needs equality. A missing leaf is "not computable".

    Reference: the definition. 1.0 against 1.0 + 5e-13 passes at 1e-12 and fails
    at 1e-13; 0 against 1e-300 fails at any tol (no floor).
    """
    rep = rd.Report()
    ctx = rd.Context(
        "s",
        rd.Dump({}, "mem"),
        {"a": {"b": 1.0}, "z": {"c": 0.0}},
        {},
        rep,
        1,
        2,
        2,
    )
    rd.check(ctx, "ok", 1.0 + 5e-13, ("a", "b"), 1e-12)
    rd.check(ctx, "tight", 1.0 + 5e-13, ("a", "b"), 1e-13)
    rd.check(ctx, "zero", 1e-300, ("z", "c"), 1e-6)
    rd.check(ctx, "absent", 1.0, ("a", "q"), 1e-6)
    assert (
        len(rep.defects) == 2
        and "tight" in rep.defects[0]
        and "zero" in rep.defects[1]
    )
    assert (
        len(rep.incomplete) == 1
        and "results leaf a/q is absent" in rep.incomplete[0]
    )
    assert rep.exit_code() == 1


def test_the_tool_draws_randomness_only_through_make_rng() -> None:
    """The tool draws randomness only through ``make_rng``.

    A scan of the tool source finds no ``default_rng``, ``random.`` or
    ``PRNGKey``. Its generators come from ``make_rng(seed, system, label)``,
    and equal seeds give equal reports.

    Reference: the plan's rule (randomness only via ``lpcstudy.data.make_rng``);
    the scan is of the tool's source text. Determinism: two ``bootstrap_se``
    calls from equal ``make_rng`` generators agree.
    """
    source = (ROOT / "tools" / "rehearsal_diagnostics.py").read_text()
    for forbidden in (
        "default_rng(",
        "random.seed",
        "np.random.rand",
        "PRNGKey",
        "import random",
    ):
        assert forbidden not in source
    stat = lambda idx: float(np.mean(idx))  # noqa: E731
    first = rd.bootstrap_se(stat, 60, 20, 5, make_rng(1, "a"))
    assert first == rd.bootstrap_se(stat, 60, 20, 5, make_rng(1, "a"))
    assert first != rd.bootstrap_se(stat, 60, 20, 5, make_rng(2, "a"))
    with pytest.raises(rd.NotComputable):
        rd.bootstrap_se(lambda idx: float("nan"), 60, 20, 5, make_rng(1, "a"))


def test_d5_v4_levels_by_hand(tmp_path) -> None:
    """Check the V4 levels on a constructed dump by hand.

    The test checks the ranges, shifts, order, 2 m(200) and deviations.

    Tolerance: relative 1e-12 (the only rounding is a log).

    Reference, by hand: two eligible V4 states (all three horizons small), with
    ``w_hat`` at M = 50, 200, 800 for horizons 1, 2 and 4 LT (LT is a Lyapunov
    time):

    * M = 800: rows (0.2, 0.3, 0.5) and (0.4, 0.4, 0.4), so ranges 0.3 and 0 and
      median 0.15.
    * M = 200: rows (0.1, 0.4, 0.6) and (0.4, 0.5, 0.4), so ranges 0.5 and 0.1
      and median 0.3.
    * M = 50: rows (0.0, 0.5, 0.9) and (0.3, 0.8, 0.3), so ranges 0.9 and 0.5
      and median 0.7.

    So m(200) = 0.15 and m(50) = 0.55. The order is p = log_4((0.55 -
    0.15)/0.15) = log_4(2.6667) = 0.7075, and 2 m(200) = 0.30. The third state
    is not eligible (large E_C at 1 LT) and must not count.
    """
    n_v4 = 3
    d: dict[str, np.ndarray] = {
        "core/horizons": HORIZONS,
        "core/E_C": np.full((n_v4, 5), 0.01),
        "core/E_P": np.full((n_v4, 5), 0.01),
        "v4/M": np.array([50, 200, 800]),
        "v4/horizons": np.array([30, 60, 120]),
        "v4/extra_href_equal": np.array(False),
        "v4/extra_href_diff": np.array(7),
    }
    d["core/E_C"][
        2, 2:
    ] = 9.0  # state 2 is not small at 1 LT: no leading segment
    w_hat = np.zeros((3, n_v4, 3))
    w_hat[2] = [[0.2, 0.3, 0.5], [0.4, 0.4, 0.4], [0.5, 0.5, 0.5]]
    w_hat[1] = [[0.1, 0.4, 0.6], [0.4, 0.5, 0.4], [0.0, 1.0, 0.0]]
    w_hat[0] = [[0.0, 0.5, 0.9], [0.3, 0.8, 0.3], [0.0, 1.0, 0.0]]
    d["v4/w_hat"] = w_hat
    d["v4/signed_dev"] = w_hat - w_hat[2][None]
    d["v4/half_width"] = np.full((3, n_v4, 3), 0.02)
    rep = rd.Report()
    ctx = rd.Context(
        "s", rd.Dump(d, "mem"), {}, {"linear_regime_rms": 0.5}, rep, 1, 10, 10
    )
    out = rd._d5_v4(ctx)
    assert out["n_eligible"] == 2
    assert out["shift_a"] == pytest.approx(0.55, rel=1e-12) and out[
        "shift_b"
    ] == pytest.approx(0.15, rel=1e-12)
    assert out["order"] == pytest.approx(
        math.log((0.55 - 0.15) / 0.15, 4), rel=1e-12
    )
    assert out["bias_v4"] == pytest.approx(0.30, rel=1e-12)
    text = "\n".join(rep.lines)
    assert "WARNING extra_href_equal FALSE (7 differing" in text
    assert (
        "[uses the 2 and 4 LT columns; EXTRA_HREF_EQUAL FALSE]" in text
    )  # beside the reading
    assert out["signed_mean_dev_href"][800] == 0.0


def test_d6_on_a_constructed_pair_of_library_cells(tmp_path) -> None:
    """D6 end to end on two cells whose moments are decided by hand.

    Reference: with E_C = 2, E_P = 1, C = 0.5 (so c = 2, u = 0.25) for every
    state in the 10^3 cell, and E_P = 2 (u = 0.75) in the 10^4 cell; the halves
    differ from the full moments by +-0.1 in C: C_A = 0.5 + 0.1, C_B = 0.5 - 0.1
    for the 10^3 cell and the same for 10^4. Hand values: 10^3: full u = 0.25;
    half A: (1 - 0.6)/(2 + 1 - 1.2) = 0.4/1.8; half B: (1 - 0.4)/(3 - 0.8) =
    0.6/2.2. 10^4 (E_C = 2, E_P = 2, C = 0.5, c = 3): u = 1.5/3 = 0.5; half A:
    (2 - 0.6)/(4 - 1.2) = 0.5; half B: (2 - 0.4)/(4 - 0.8) = 0.5. So change(200)
    = 0.25, change A = 0.5 - 0.4/1.8, change B = 0.5 - 0.6/2.2; Delta_sh = (A +
    B)/2 - 0.25 and B_hat = Delta_sh/(sqrt 2 - 1), the same for each state (SE
    0). f_b: s = |u_A - u_B|/2 is 0.0 for the 10^4 cell (0.5 both) and |0.2222 -
    0.2727|/2 = 0.02525 for the 10^3 cell, and no u is within 2 s of 0 or 1, so
    f_b = 0 in both. Tolerance 1e-12 relative.
    """
    n = 12
    d: dict[str, np.ndarray] = {}
    for n_lib, e_p in ((1000, 1.0), (10000, 2.0)):
        g = f"sweep/rho=0.01|n_lib={n_lib}"
        e_c, c = np.full(n, 2.0), np.full(n, 0.5)
        d[f"{g}/E_C"], d[f"{g}/E_P"], d[f"{g}/C"] = e_c, np.full(n, e_p), c
        for tag, dc in (("A", 0.1), ("B", -0.1)):
            d[f"{g}/E_C_{tag}"], d[f"{g}/E_P_{tag}"], d[f"{g}/C_{tag}"] = (
                e_c,
                np.full(n, e_p),
                c + dc,
            )
        d[f"{g}/w_star_href"] = np.clip(
            (e_p - c) / (2.0 + e_p - 2.0 * c), 0.0, 1.0
        )
    rep = rd.Report()
    cfg = {
        "core_noise": 0.01,
        "bootstrap_block": 5,
        "name": "pilot",
        "n_test_sweep": 300,
        "bootstrap_resamples": 500,
    }
    res = {"H2b": {"library_change": {"mean_change": 0.25, "ci": [0.0, 0.1]}}}
    ctx = rd.Context("s", rd.Dump(d, "mem"), res, cfg, rep, 3, 20, 10)
    rd.section_d6(ctx)
    out = rep.data["s"]["D6"]
    a, b = 0.5 - 0.4 / 1.8, 0.5 - 0.6 / 2.2
    shift = 0.5 * (a + b) - 0.25
    assert out["delta_sh"] == pytest.approx(shift, rel=1e-12)
    assert out["bias_order_half"] == pytest.approx(
        shift / (math.sqrt(2) - 1), rel=1e-12
    )
    assert out["se"] == pytest.approx(0.0, abs=1e-15)
    assert out["f_b"][1000]["f_b"] == 0.0 and out["f_b"][10000]["f_b"] == 0.0
    assert out["reading"] in ("below 10%", "not below 10%", "not determined")
    assert not rep.defects, rep.defects


def test_dump_loads_an_npz_without_pickles_and_names_the_missing_array(
    tmp_path,
) -> None:
    """``Dump.load`` reads an ``.npz`` file with ``allow_pickle=False``.

    The file has string and numeric arrays.

    Reference: the arrays that were saved. A missing key raises ``Missing``
    naming the key and the file.
    """
    path = tmp_path / "x.npz"
    np.savez(
        path,
        **{
            "meta/schema": np.array("lpcstudy.states/1"),
            "core/x": np.arange(3.0),
        },
    )
    dump = rd.Dump.load(path)
    assert dump.scalar("meta/schema") == "lpcstudy.states/1" and dump[
        "core/x"
    ].tolist() == [0.0, 1.0, 2.0]
    assert dump.has("core/x") and not dump.has("core/y")
    with pytest.raises(rd.Missing, match="array 'core/y' is not in"):
        dump["core/y"]


# More checks of D1 to D6: weighted Spearman, failures and bounds.
def weighted_spearman(w: np.ndarray, x: np.ndarray, y: np.ndarray) -> float:
    """Compute the Spearman correlation at a weighted measure.

    It is the Pearson correlation of the weighted mid-distribution functions.

    ``F(x_j) = sum_i w_i (1{x_i < x_j} + 1{x_i = x_j}/2)``, likewise ``G``; the
    weighted Pearson correlation of ``(F, G)`` written with weighted means (it
    does not assume they are 1/2).
    """
    cx = (x[:, None] < x[None, :]) + 0.5 * (x[:, None] == x[None, :])
    cy = (y[:, None] < y[None, :]) + 0.5 * (y[:, None] == y[None, :])
    a, b = w @ cx, w @ cy
    ma, mb = w @ a, w @ b
    return float(
        (w @ (a * b) - ma * mb)
        / np.sqrt((w @ (a * a) - ma**2) * (w @ (b * b) - mb**2))
    )


def test_r2_spearman_influence_equals_gateaux_derivative_with_and_without_ties() -> (
    None
):
    """Psi of the H1d Spearman correlation equals the Gateaux derivative.

    The derivative is that of the weighted-rank correlation, with n = 50. The
    test uses a sample without ties, a sample with many ties, and a domain.

    Reference: ``weighted_spearman`` above (weighted mid-distribution
    functions; the ranks move with the weights, so the derivative includes the
    rank-change terms). The value equals ``scipy.stats.spearmanr`` to 1e-12;
    sum psi = 0 within 1e-12 of sum |psi| (the rules of check c1); the result
    is unchanged, exactly, by strictly increasing transforms of either variable
    (the transforms of ``core/profile``). Tolerance of the derivative as in c1.
    """
    rng = rng_for("r2-spearman")
    n = 50
    x = rng.standard_normal(n)
    y = 0.6 * x + 0.8 * rng.standard_normal(n)
    for xs, ys in (
        (x, y),
        (np.round(x, 1), np.round(y, 0)),
    ):  # the second has ties
        psi, rho = rd.psi_spearman(xs, ys)
        assert rho == pytest.approx(sps.spearmanr(xs, ys).statistic, abs=1e-12)
        assert_gateaux(psi, gateaux(lambda w: weighted_spearman(w, xs, ys), n))
    ties = np.round(x, 1)
    assert len(np.unique(ties)) < n
    dom = rng.random(n) < 0.8
    rows = np.flatnonzero(dom)
    psi, rho = rd.psi_spearman(x, y, dom)
    assert np.all(psi[~dom] == 0.0)
    assert_gateaux(
        psi[rows],
        gateaux(lambda w: weighted_spearman(w, x[rows], y[rows]), len(rows)),
    )
    again, rho2 = rd.psi_spearman(np.exp(3 * x), np.log(y - y.min() + 1.0))
    base_psi, base_rho = rd.psi_spearman(x, y)
    assert rho2 == base_rho and np.array_equal(again, base_psi)
    with pytest.raises(rd.NotComputable, match="Spearman"):
        rd.psi_spearman(np.ones(10), np.arange(10.0))


def test_r1_a_non_finite_half_width_is_not_computable_and_never_reads_below_10(
    tmp_path, capsys
) -> None:
    """A non-finite interval makes the D5 and D6 readings "not computable".

    The interval is (-inf, inf) from failed resamples, or NaN. No reading is
    "below 10%", and the exit code is 2.

    Reference: a probe. ``three_way_reading(0.03, 0.004, 0.1 * inf)`` must not
    read "below 10%". Every non-finite input raises
    ``NotComputable``, as does ``full_halfwidth`` of an infinite or NaN
    half-width. End to end the world's H2a range interval is [-inf, inf] and its
    H2b(ii) interval [nan, nan]: both readings are "not computable: ...
    half-width not finite", the shifts and SEs are still printed, and "may be
    stated below 10%" never appears.
    """
    for bad in (math.inf, math.nan):
        with pytest.raises(rd.NotComputable, match="non-finite"):
            rd.three_way_reading(0.03, 0.004, 0.1 * bad)
        with pytest.raises(rd.NotComputable, match="non-finite"):
            rd.three_way_reading(bad, 0.004, 0.01)
        with pytest.raises(rd.NotComputable, match="half-width"):
            rd.full_halfwidth(bad, {"name": "pilot", "n_test": 500}, "n_test")
    d, res, _ = build_world(rng_for("world"))
    res["systems"]["lorenz63"]["H2a"]["range_ci"] = [-math.inf, math.inf]
    res["systems"]["lorenz63"]["H2b"]["library_change"]["ci"] = [
        math.nan,
        math.nan,
    ]
    code = rd.main(
        [
            str(write_run(tmp_path, d, res)),
            "--resamples",
            "100",
            "--permutations",
            "50",
        ]
    )
    out = capsys.readouterr().out
    assert "D5 reading: half-width not finite: interval [-inf, inf]" in out
    assert "D6 reading: half-width not finite: interval [nan, nan]" in out
    assert (
        "reading: below 10%" not in out and "may be stated below 10%" not in out
    )
    assert "Delta_sh" in out and "SE " in out and code == 2


def build_d5_dump(n: int = 300):
    """Build a dump for the whole D5 estimator.

    The dump holds the ``m5_d5split.py`` model as ``w_star``, ``w_star_A`` and
    ``w_star_B`` at 1, 2 and 4 Lyapunov times (LT). Some states are
    ineligible (not small at 1 LT), some are not contiguous (small only at
    1 LT and 4 LT), and some are short (small at 1 and 2 LT).
    """
    a, b, m = d5_script_model(20261017, n, 0.3, 0.5)
    e_c, e_p = np.full((n, 3), 0.01), np.full((n, 3), 0.01)
    idx = np.arange(n)
    e_c[idx % 7 == 0, 0] = 0.9
    e_c[idx % 11 == 1, 1] = 0.9
    e_p[idx % 13 == 2, 2] = 0.9
    d = {
        "core/horizons": np.array([30, 60, 120]),
        "core/ref_index": np.array(0),
        "meta/steps_per_lyapunov": np.array(30),
        "core/E_C": e_c,
        "core/E_P": e_p,
        "core/w_star": m,
        "core/w_star_A": a,
        "core/w_star_B": b,
    }
    return d, (a, b, m, e_c, e_p)


def loop_d5(a, b, m, e_c, e_p) -> tuple[float, float, int, float]:
    """Compute the D5 estimator by explicit loops.

    The loops find the leading segment, the eligibility and the three
    medians.
    """
    n = len(m)

    def segment(i: int) -> int:
        """Return the length (0 to 3) of the small-error run at the start."""
        length = 0
        while (
            length < 3
            and math.sqrt(e_c[i, length]) <= 0.5
            and math.sqrt(e_p[i, length]) <= 0.5
        ):
            length += 1
        return length

    rows = [i for i in range(n) if segment(i) >= 2]

    def med(w) -> float:
        """Return the median over eligible states of the segment range of w."""
        return float(
            np.median(
                [
                    max(w[i, : segment(i)]) - min(w[i, : segment(i)])
                    for i in rows
                ]
            )
        )

    shift = 0.5 * (med(a) + med(b)) - med(m)
    return shift, shift / (math.sqrt(2.0) - 1.0), len(rows), med(m)


def test_r3_the_whole_d5_estimator_equals_an_independent_loop_value() -> None:
    """The whole D5 estimator equals an independent loop.

    The test covers the eligibility, the fixed segments, the half-draw ranges
    and the medians over the eligible states.

    Reference: ``loop_d5`` (explicit loops over states: the leading small-error
    segment from the 200-draw moments, eligible if and only if it has at least
    two horizons, the range of each of the three weight sets over that fixed
    segment, medians over the eligible states, ``Delta_sh = (med A + med B)/2 -
    med 200`` and ``B = Delta_sh/(sqrt 2 - 1)``), on the model of
    ``m5_d5split.py`` placed in a dump with ineligible, non-contiguous and
    short states (the generator is this file's ``make_rng`` implementation, not
    the stream of the script. The plan asks to "match the script", but this
    cannot hold bitwise when all randomness comes from ``make_rng``). Tolerance
    1e-12 relative (medians of the same floats; the Richardson factor is one
    division).
    """
    d, parts = build_d5_dump()
    shift, bias, n_eligible, med_full = loop_d5(*parts)
    assert (
        150 < n_eligible < 270
    )  # the construction removes some states and keeps most
    rep = rd.Report()
    cfg = {
        "linear_regime_rms": 0.5,
        "bootstrap_block": 5,
        "name": "pilot",
        "n_test": 300,
        "bootstrap_resamples": 500,
    }
    res = {"H2a": {"median_range": med_full, "range_ci": [0.1, 0.3]}}
    ctx = rd.Context("s", rd.Dump(d, "mem"), res, cfg, rep, 7, 100, 10)
    rd.section_d5(ctx)
    out = rep.data["s"]["D5"]
    assert out["n_eligible"] == n_eligible
    assert out["delta_sh"] == pytest.approx(shift, rel=1e-12, abs=1e-15)
    assert out["bias_order_half"] == pytest.approx(bias, rel=1e-12, abs=1e-15)
    assert out["reading"] in ("below 10%", "not below 10%", "not determined")
    assert (
        not rep.defects
    )  # the median range of the dump is the results leaf, exactly
    assert any(
        "D5 V4 check" in line for line in rep.incomplete
    )  # the V4 arrays are absent here
    # An infinite interval: the tool still computes and prints the shift, and
    # the reading is not computable.
    res["H2a"]["range_ci"] = [-math.inf, math.inf]
    rep2 = rd.Report()
    rd.section_d5(
        rd.Context("s", rd.Dump(d, "mem"), res, cfg, rep2, 7, 100, 10)
    )
    out2 = rep2.data["s"]["D5"]
    assert out2["delta_sh"] == out["delta_sh"] and "reading" not in out2
    assert any(
        "D5 reading: half-width not finite" in line for line in rep2.incomplete
    )
    assert any(
        "D5 V4 check" in line for line in rep2.incomplete
    )  # the V4 check still ran


def test_r4_the_reproduction_floor_removes_false_mismatches_and_hides_no_real_one() -> (
    None
):
    """The reproduction floor removes false mismatches and hides no real one.

    Near Delta R^2 = 0, ``mean(gain)/SST`` of the tool and ``R^2(F4) -
    R^2(F3)`` of the package differ by round-off (about 1e-14 absolute). The
    check is ``tol max(|leaf|, scale)`` with ``scale = max(|R^2_3|,
    |R^2_4|)``.

    Reference: 200 probes (n = 500, |Delta R^2| about 1e-4, ``make_rng``): the
    old bound ``1e-12 |leaf|`` is exceeded on some (so the probe is exercising
    the case), and the bound with the scale on none. Mutation test: a leaf off
    by a relative 1e-6 (7e-11 absolute at 7e-5, against an allowed 4e-13), by
    1e-9 absolute, or by 1% is a MISMATCH; off by 1e-14 absolute is a MATCH;
    the same for the class with tolerance 1e-9 and scale 1 (a partial
    correlation): 1e-6 mismatches, 1e-11 matches.
    """
    rng = rng_for("r4")
    old_fail = new_fail = 0
    for _ in range(200):
        y = rng.standard_normal(500)
        f3 = 0.5 * y + 0.5 * rng.standard_normal(500)
        f4 = f3 + 0.01 * rng.standard_normal(500)
        mine = rd.psi_delta_r2(y, f3, f4)[1]
        sst = np.sum((y - y.mean()) ** 2)
        r3, r4 = (
            1 - np.sum((y - f3) ** 2) / sst,
            1 - np.sum((y - f4) ** 2) / sst,
        )
        leaf = r4 - r3
        old_fail += abs(mine - leaf) > 1e-12 * abs(leaf)
        new_fail += abs(mine - leaf) > 1e-12 * max(abs(leaf), abs(r3), abs(r4))
    assert old_fail >= 1 and new_fail == 0

    def verdict(mine: float, leaf: float, tol: float, scale: float) -> bool:
        """Return True if ``check`` accepts ``mine`` against ``leaf``."""
        rep = rd.Report()
        ctx = rd.Context(
            "s", rd.Dump({}, "mem"), {"a": {"b": leaf}}, {}, rep, 1, 2, 2
        )
        rd.check(ctx, "x", mine, ("a", "b"), tol, scale=scale)
        return not rep.defects

    leaf = 7e-5
    assert verdict(leaf + 1e-14, leaf, 1e-12, 0.4)
    for off in (leaf * 1e-6, 1e-9, leaf * 0.01):
        assert not verdict(leaf + off, leaf, 1e-12, 0.4)
    assert verdict(0.3 + 1e-11, 0.3, 1e-9, 1.0) and not verdict(
        0.3 + 1e-6, 0.3, 1e-9, 1.0
    )
    assert verdict(1e-12, 0.0, 1e-9, 1.0) and not verdict(1e-6, 0.0, 1e-9, 1.0)


def test_r4_a_near_zero_delta_r2_in_the_world_is_a_match_and_a_one_percent_error_is_not(
    tmp_path, capsys
) -> None:
    """Run end to end with a Q-N target whose gain is about 1e-5.

    The test computes the leaf by its own route.

    Reference: ``r2(F4) - r2(F3)`` (this file). The run reports MATCH for it,
    and the same run with the leaf off by 1% of itself reports MISMATCH (exit
    1).
    """
    d, res, _ = build_world(rng_for("world"))
    y = d["qn/oracle/log_horizon/y"]
    rng = rng_for("r4-world")
    d["qn/oracle/log_horizon/pred3"] = 0.5 * y + 0.5 * rng.standard_normal(N)
    d["qn/oracle/log_horizon/pred4"] = d[
        "qn/oracle/log_horizon/pred3"
    ] + 0.002 * rng.standard_normal(N)
    res = build_results(d)
    leaf = res["systems"]["lorenz63"]["Q-N"]["oracle"]["log_horizon"][
        "delta_r2"
    ]
    assert 0 < abs(leaf) < 1e-3
    rd.main(
        [
            str(write_run(tmp_path, d, res)),
            "--resamples",
            "50",
            "--permutations",
            "20",
        ]
    )
    assert "MISMATCH" not in capsys.readouterr().out
    res["systems"]["lorenz63"]["Q-N"]["oracle"]["log_horizon"]["delta_r2"] = (
        leaf * 1.01
    )
    code = rd.main(
        [
            str(write_run(tmp_path / "b", d, res)),
            "--resamples",
            "50",
            "--permutations",
            "20",
        ]
    )
    assert (
        "check Q-N oracle log_horizon delta R^2" in capsys.readouterr().out
        and code == 1
    )


def test_r2_h1d_leaf_mutation_is_a_mismatch(tmp_path, capsys) -> None:
    """A change of 1e-6 in the H1d Spearman leaf is a MISMATCH.

    The reproduction check of H1d reads ``H1d/rows/<name>/spearman``.

    Reference: the unperturbed leaf is the test's ``scipy.stats.spearmanr`` of
    the proxy with the oracle (MATCH in the full-run test); perturbing it by
    1e-6 is 10^6 times the 1e-12 bound.
    """
    d, res, _ = build_world(rng_for("world"))
    res["systems"]["lorenz63"]["H1d"]["rows"]["growth"]["spearman"] += 1e-6
    code = rd.main(
        [
            str(write_run(tmp_path, d, res)),
            "--resamples",
            "50",
            "--permutations",
            "20",
        ]
    )
    out = capsys.readouterr().out
    assert (
        "check H1d growth Spearman" in out
        and out.count(": MISMATCH") == 1
        and code == 1
    )


def test_r5_a_failure_inside_a_section_names_what_is_skipped_and_continues(
    capsys,
) -> None:
    """A failure in a section names what it skips, and the section continues.

    D3: a missing weight array loses only the state part of that rule, and the
    report names it. The log-SD of the rule and the other rules still print.
    The report gives the count of non-positive values of the state part. D6:
    the report names a missing ``bootstrap_block``. The shifts and f_b still
    print, and the tool makes no reading.

    Reference: the contract (every skipped item is named "not computable" with
    its reason).
    """
    n = 40
    rng = rng_for("r5")
    d = {
        "meta/n_eval_draws": np.array(2),
        "core/ref_index": np.array(0),
        "core/E_C": 1.0 + rng.random((n, 1)),
        "core/E_P": 1.0 + rng.random((n, 1)),
        "core/C": 0.2 * rng.random((n, 1)),
    }
    for rule in ("A1", "A2", "A3", "A4", "A5"):
        d[f"core/state_mse/{rule}"] = np.exp(rng.normal(-3, 1, (n, 1)))
    for rule in ("A2", "A4", "A5"):  # A3's weights are absent
        d[f"core/weight_href/{rule}"] = rng.random((n, 2))
    rep = rd.Report()
    rd.section_d3(rd.Context("s", rd.Dump(d, "mem"), {}, {}, rep, 1, 2, 2))
    text = "\n".join(rep.lines)
    assert (
        "not computable: s D3 A3 state part: array 'core/weight_href/A3' is "
        "not in" in text
    )
    for rule in ("A1", "A2", "A3", "A4", "A5"):
        assert f"  {rule}: log-SD" in text
    assert set(rep.data["s"]["D3"]["rules"]) == {"A1", "A2", "A3", "A4", "A5"}
    # The tool counts a zero state part and keeps it: A1 with E_P = 0 on one
    # state.
    d["core/E_P"][3, 0] = 0.0
    rep = rd.Report()
    rd.section_d3(rd.Context("s", rd.Dump(d, "mem"), {}, {}, rep, 1, 2, 2))
    assert rep.data["s"]["D3"]["rules"]["A1"]["state_part_n_nonpositive"] == 1
    assert "1 non-positive state-part values excluded" in "\n".join(rep.lines)
    world, res, _ = build_world(rng_for("world"))
    cfg = {k: v for k, v in CFG.items() if k != "bootstrap_block"}
    rep = rd.Report()
    rd.section_d6(
        rd.Context(
            "lorenz63",
            rd.Dump(world, "mem"),
            res["systems"]["lorenz63"],
            cfg,
            rep,
            1,
            50,
            10,
        )
    )
    text = "\n".join(rep.lines)
    assert (
        "D6 block length: results leaf bootstrap_block is absent"
        in text.replace("lorenz63 ", "")
    )
    assert "Delta_sh" in text and "n_lib 1000: f_b" in text
    assert "point reading" not in text and "0.1 hw_full" not in text


def test_r6_unexpected_exceptions_exit_2_with_the_partial_report(
    tmp_path, capsys, monkeypatch
) -> None:
    """An unexpected exception exits 2 and prints the partial report.

    A corrupt archive and an unexpected exception exit 2, not with the
    MISMATCH code. The report shows the results so far and an INTERNAL ERROR
    line that names the place.

    Reference: a garbage ``.npz`` raises inside ``np.load``; a
    patched ``run_level_lines`` raises ``RuntimeError`` after the systems were
    done: the header, the system block and the exception line are all printed.
    """
    d, res, _ = build_world(rng_for("world"))
    run_dir = write_run(tmp_path, d, res)
    (run_dir / "states" / "lorenz63.npz").write_bytes(
        b"this is not a zip archive"
    )
    code = rd.main([str(run_dir)])
    out = capsys.readouterr().out
    assert code == 2 and out.startswith("DEVELOPMENT (DEV-1)")
    assert (
        "INTERNAL ERROR: lorenz63 (D1 to D6):" in out and "MISMATCH" not in out
    )
    run_dir = write_run(tmp_path / "b", d, res)

    def boom(rep):
        """Replace ``run_level_lines`` and fail after the systems are done."""
        raise RuntimeError("simulated defect")

    monkeypatch.setattr(rd, "run_level_lines", boom)
    code = rd.main([str(run_dir), "--resamples", "50", "--permutations", "20"])
    out = capsys.readouterr().out
    assert code == 2 and "=== lorenz63 ===" in out and "D6 H2b(ii)" in out
    assert "INTERNAL ERROR: run: RuntimeError: simulated defect" in out
    assert "the report above is partial" in out


def test_r7_run_level_lines_reproduce_the_plans_probabilities() -> None:
    """The run-level D2 line gives the probabilities of the plan.

    P(at least one) = 1 - prod(1 - r_i) over the primary series. It is 0.97
    for the 18 series of the pilot (12 at n = 500, 6 at n = 300), and 0.83
    for the 18 series of the full preset at n = 1000.

    Reference: the numbers of the plan and the per-series rates 0.164,
    0.210, 0.094, hand products. The D1 line counts every series, not only
    primaries.
    """

    def log_of(
        ns: list[int], fired: list[bool], within: list[bool]
    ) -> rd.Report:
        """Make a report with the given lengths and flags in its series log.

        The flags are the trigger flags and the within-threshold flags.
        """
        rep = rd.Report()
        for k, (n, f, w) in enumerate(zip(ns, fired, within)):
            rep.series_log.append(
                {
                    "system": "s",
                    "name": f"series {k}",
                    "n": n,
                    "primary": True,
                    "acf1": 0.0 if w else 0.3,
                    "within": w,
                    "fires": f,
                }
            )
        rep.series_log.append(
            {
                "system": "s",
                "name": "other",
                "n": 500,
                "primary": False,
                "acf1": 0.5,
                "within": False,
                "fires": None,
            }
        )
        rd.run_level_lines(rep)
        return rep

    pilot = log_of([500] * 12 + [300] * 6, [False] * 17 + [True], [True] * 18)
    assert round(pilot.data["run_level"]["predicted_at_least_one"], 2) == 0.97
    assert pilot.data["run_level"]["predicted_at_least_one"] == pytest.approx(
        1 - 0.836**12 * 0.79**6, rel=1e-12
    )
    text = "\n".join(pilot.lines)
    assert (
        "D2: the A5 rule fired on 1 of the 18 computed primary series (18 "
        "computed of 18 expected; "
        "at least one fired: yes)" in text
    )
    assert "18 of 19 computed series" in text
    assert "NOT every computed series is within: s other (+0.500)" in text
    full = log_of([1000] * 18, [False] * 18, [True] * 18)
    assert round(full.data["run_level"]["predicted_at_least_one"], 2) == 0.83
    assert "at least one fired: no" in "\n".join(full.lines)
    odd = log_of([80] * 3, [False] * 3, [True] * 3)
    assert odd.data["run_level"]["predicted_at_least_one"] is None
    assert "not tabulated for these n" in "\n".join(odd.lines)
    empty = rd.Report()
    rd.run_level_lines(empty)
    assert (
        empty.incomplete
        and "no series had an autocorrelation" in empty.incomplete[0]
    )


def test_r13_run_level_lines_do_not_read_favorably_over_gaps() -> None:
    """With series not computed, the run-level lines speak only of the computed
    ones.

    The run-level D1 and D2 sentences name the gaps and never say "none fired"
    over an empty set.

    Reference: a probe. One computed primary series is within
    its threshold and not firing, while an H2b(i) series and H1a are not
    computed: D1 says the phi = 0 rows apply "to these computed series only" and
    names both gaps; D2 names the uncomputed primary. With no primary series
    computed, D2 is "not computable" ("0 of 0") and makes no statement.
    """
    rep = rd.Report()
    rep.series_log.append(
        {
            "system": "s",
            "name": "H3c",
            "n": 500,
            "primary": True,
            "acf1": 0.0,
            "within": True,
            "fires": False,
        }
    )
    rep.uncomputed += [("s H2b(i)", True), ("H1a (all systems)", False)]
    rd.run_level_lines(rep)
    text = "\n".join(rep.lines)
    assert (
        "to these computed series only" in text
        and "every series is within" not in text
    )
    assert "not computed, so not read here: s H2b(i), H1a (all systems)" in text
    assert (
        "(1 computed of 2 expected; at least one fired: no; primary series not "
        "computed: s H2b(i))" in text
    )
    assert not rep.incomplete
    clean = rd.Report()
    clean.series_log.append(
        {
            "system": "s",
            "name": "H3c",
            "n": 500,
            "primary": True,
            "acf1": 0.0,
            "within": True,
            "fires": False,
        }
    )
    rd.run_level_lines(clean)
    assert (
        "every one of the 1 computed series is within (the phi = 0 rows apply "
        "to these series "
        "only)" in "\n".join(clean.lines)
    )
    bare = rd.Report()
    bare.series_log.append(
        {
            "system": "s",
            "name": "H2c A4-A2",
            "n": 500,
            "primary": False,
            "acf1": 0.0,
            "within": True,
            "fires": None,
        }
    )
    bare.uncomputed.append(("s H3c", True))
    rd.run_level_lines(bare)
    assert any(
        "run-level D2: 0 of 0 primary series were computed" in line
        for line in bare.incomplete
    )
    assert "no statement (no primary series computed)" in "\n".join(bare.lines)
    assert "none fired" not in "\n".join(bare.lines)


def test_r9_default_options_are_not_flagged_and_the_notice_is_always_printed(
    tmp_path, capsys
) -> None:
    """Default options get no flag, and the tool always prints the notice.

    With the default seed, resamples and permutations, the report has no
    "NON-DEFAULT" flag and ``options.default`` is True. The NOTICE (seed,
    options, "not allowed", owner question) prints in both cases.

    Reference: the owner question on the diagnostic seed and the options. The
    decision is the owner's. Only the wording and the record are the tool's.
    """
    d, res, _ = build_world(rng_for("world"))
    json_path = tmp_path / "o.json"
    rd.main([str(write_run(tmp_path, d, res)), "--json", str(json_path)])
    out = capsys.readouterr().out
    assert (
        "NOTICE: every reading below is computed with tool seed 20261018" in out
    )
    assert (
        "NON-DEFAULT" not in out
        and "is not allowed" in out
        and "owner question" in out
    )
    assert json.loads(json_path.read_text())["options"] == {
        "seed": 20261018,
        "resamples": 2000,
        "permutations": 1000,
        "default": True,
    }


def test_r10_e6_f_b_bins_pooled_s_and_the_wu0008_bound_by_hand() -> None:
    """Check the bins of ``f_b``, the pooled ``s`` and the bias bound by hand.

    The test computes ``f_b`` for each bin and each cell, with ``s_i`` and with
    the pooled ``s_bin``, and the larger governs. The near rule is
    ``min(|u|, |1 - u|) <= 2 s``. The bias bound is ``0.40 (1/n) sum_near s``.
    The ten states hit every bin and every edge.

    Reference: by hand. (w, u, s): 0 (0.0, -0.3, 0.05): 0.3 <= 0.1? no; 1 (0.0,
    0.0, 0): 0 <= 0 yes; 2 (0.05, 0.05, 0.01): 0.05 <= 0.02 no; 3 (0.1, 0.1,
    0.04): 0.1 <= 0.08 no (and in the closed bin [0.1, 0.9]); 4 (0.5, 0.5, 0.3):
    0.5 <= 0.6 yes; 5 (0.9, 0.9, 0.04): min(0.9, 0.1) = 0.1 <= 0.08 no (closed
    edge); 6 (0.95, 0.95, 0.03): 0.05 <= 0.06 yes; 7 (1.0, 1.2, 0.01): min(1.2,
    0.2) = 0.2 <= 0.02 no; 8 (1.0, 1.0, 0): 0 <= 0 yes; 9 undefined (excluded,
    counted). With s_i: near = {1, 4, 6, 8}, f_b = 4/9. Pooled s_bin = sqrt(mean
    s^2): w = 0: sqrt(0.00125); (0, 0.1): 0.01; [0.1, 0.9] (states 3, 4, 5):
    sqrt(0.0932/3) = 0.17626; (0.9, 1): 0.03; w = 1: sqrt(0.00005). With s_bin
    the near states are {1, 3, 5, 6, 8}: f_b = 5/9, which governs. Bins (n, f
    with s_i, f with s_bin): w=0 (2, 1/2, 1/2); 0<w<0.1 (1, 0, 0); 0.1<=w<=0.9
    (3, 1/3, 2/3); 0.9<w<1 (1, 1, 1); w=1 (2, 1/2, 1/2). Bound 0.40 (1/9)
    sum_near s: with s_i (0 + 0.3 + 0.03 + 0) = 0.4 x 0.33/9; with s_bin
    (0.035355 + 0.17626 + 0.17626 + 0.03 + 0.0070711) = 0.4 x 0.42494/9; the
    larger is reported. Tolerance 1e-12 (a few operations).
    """
    w = np.array([0.0, 0.0, 0.05, 0.1, 0.5, 0.9, 0.95, 1.0, 1.0, 0.3])
    u = np.array([-0.3, 0.0, 0.05, 0.1, 0.5, 0.9, 0.95, 1.2, 1.0, np.nan])
    s = np.array([0.05, 0.0, 0.01, 0.04, 0.3, 0.04, 0.03, 0.01, 0.0, 0.0])
    out = rd.f_b_by_bin(w, u, u - s, u + s)
    assert out["n_undefined"] == 1 and out["n_defined"] == 9
    assert out["f_b_state"] == pytest.approx(4 / 9) and out[
        "f_b_pooled"
    ] == pytest.approx(5 / 9)
    assert out["f_b"] == pytest.approx(5 / 9) and out["governs"] == "s_bin"
    s_bin = {
        "w=0": math.sqrt(0.00125),
        "0<w<0.1": 0.01,
        "0.1<=w<=0.9": math.sqrt(0.0932 / 3),
        "0.9<w<1": 0.03,
        "w=1": math.sqrt(0.00005),
    }
    expect = {
        "w=0": (2, 1 / 2, 1 / 2),
        "0<w<0.1": (1, 0.0, 0.0),
        "0.1<=w<=0.9": (3, 1 / 3, 2 / 3),
        "0.9<w<1": (1, 1.0, 1.0),
        "w=1": (2, 1 / 2, 1 / 2),
    }
    for label, (n, f_state, f_pool) in expect.items():
        row = out["bins"][label]
        assert row["n"] == n and row["s_bin"] == pytest.approx(
            s_bin[label], rel=1e-12
        )
        assert row["f_b_state"] == pytest.approx(f_state) and row[
            "f_b_pooled"
        ] == pytest.approx(f_pool)
        assert row["f_b"] == pytest.approx(max(f_state, f_pool))
    bound_state = 0.40 * (0.0 + 0.3 + 0.03 + 0.0) / 9
    bound_pool = (
        0.40
        * (s_bin["w=0"] + 2 * s_bin["0.1<=w<=0.9"] + 0.03 + s_bin["w=1"])
        / 9
    )
    assert out["bound_state"] == pytest.approx(bound_state, rel=1e-12)
    assert out["bound_pooled"] == pytest.approx(bound_pool, rel=1e-12)
    assert out["bound"] == pytest.approx(
        max(bound_state, bound_pool), rel=1e-12
    )
    with pytest.raises(rd.NotComputable, match="no state"):
        rd.f_b_by_bin(
            w[:1], np.array([np.nan]), np.array([0.0]), np.array([0.0])
        )


def test_e6_the_paired_bound_is_the_sum_of_the_two_cells_without_cancellation() -> (
    None
):
    """D6 prints the paired bound as the sum of the bounds of the two cells.

    Reference: the two cells of the constructed D6 world of ``test_d6_...`` have
    f_b = 0 and bound 0 (u = 0.25 and 0.5 are far from a bound relative to s),
    so the paired bound is 0 = 0 + 0; a cell with a near state adds its bound
    (hand: u = 0.01, s = 0.02: near, bound 0.40 x 0.02 / n).
    """
    n = 10
    d: dict[str, np.ndarray] = {}
    for n_lib, e_p in ((1000, 1.0), (10000, 1.0)):
        g = f"sweep/rho=0.01|n_lib={n_lib}"
        e_c, c = np.full(n, 2.0), np.full(n, 0.5)
        d[f"{g}/E_C"], d[f"{g}/E_P"], d[f"{g}/C"] = e_c, np.full(n, e_p), c
        for tag, dc in (("A", 0.1), ("B", -0.1)):
            d[f"{g}/E_C_{tag}"], d[f"{g}/E_P_{tag}"], d[f"{g}/C_{tag}"] = (
                e_c,
                np.full(n, e_p),
                c + dc,
            )
        d[f"{g}/w_star_href"] = np.clip(
            (e_p - c) / (2.0 + e_p - 2.0 * c), 0.0, 1.0
        )
    # A state of the 10^4 cell near the bound: C = E_P - 0.01 c-wise gives
    # u = 0.01/c.
    g = "sweep/rho=0.01|n_lib=10000"
    for tag in ("", "_A", "_B"):
        d[f"{g}/C{tag}"][0] = 0.99 + (
            0.01 if tag == "_A" else (-0.01 if tag == "_B" else 0.0)
        )
    d[f"{g}/w_star_href"][0] = np.clip(
        (1.0 - 0.99) / (2.0 + 1.0 - 2.0 * 0.99), 0.0, 1.0
    )
    rep = rd.Report()
    cfg = {
        "core_noise": 0.01,
        "bootstrap_block": 5,
        "name": "pilot",
        "n_test_sweep": 300,
        "bootstrap_resamples": 500,
    }
    res = {"H2b": {"library_change": {"mean_change": 0.0, "ci": [0.0, 0.1]}}}
    rd.section_d6(rd.Context("s", rd.Dump(d, "mem"), res, cfg, rep, 3, 20, 10))
    fb = rep.data["s"]["D6"]["f_b"]
    assert fb[1000]["bound"] == 0.0
    # State 0: u = (1 - 0.99)/(2 + 1 - 1.98) = 0.01/1.02. The halves have
    # C = 1.0 and 0.98, so u_A = 0/...
    u_full = 0.01 / 1.02
    u_a = (1.0 - 1.0) / (3.0 - 2.0)
    u_b = (1.0 - 0.98) / (3.0 - 1.96)
    s0 = abs(u_a - u_b) / 2
    assert min(abs(u_full), abs(1 - u_full)) <= 2 * s0  # near, by hand
    assert fb[10000]["bound_state"] >= 0.40 * s0 / 10 * (1 - 1e-12)
    assert rep.data["s"]["D6"]["bound_paired"] == pytest.approx(
        fb[1000]["bound"] + fb[10000]["bound"], rel=1e-12
    )


# Pilot-equivalent V4, option flags, the JSON output and failure counts.
def v4_dump(n_v4: int) -> dict:
    """Make a V4 block of ``n_v4`` states with known half-widths.

    All states are eligible at 1, 2 and 4 LT.
    """
    rng = rng_for(f"v4-{n_v4}")
    w_hat = rng.uniform(0.2, 0.8, (3, n_v4, 3))
    return {
        "core/horizons": HORIZONS,
        "core/E_C": np.full((n_v4, 5), 0.01),
        "core/E_P": np.full((n_v4, 5), 0.01),
        "v4/M": np.array([50, 200, 800]),
        "v4/horizons": np.array([30, 60, 120]),
        "v4/w_hat": w_hat,
        "v4/signed_dev": w_hat - w_hat[2][None],
        "v4/half_width": rng.uniform(0.01, 0.05, (3, n_v4, 3)),
        "v4/extra_href_equal": np.array(True),
        "v4/extra_href_diff": np.array(0),
    }


def test_e5_pilot_equivalent_v4_is_the_median_of_the_first_40_states_or_not_computable() -> (
    None
):
    """The pilot-equivalent V4 is the median of the first 40 states.

    With 45 V4 states, the first-40 value equals ``np.median`` of the first 40
    per-state half-widths exactly, and differs from the all-states value.
    With 39 states it is "not computable", and the label says nothing about
    40. The all-states value always prints.

    Reference: ``np.median`` on the arrays the test put in (exact: the same
    floats).
    """
    for n_v4, has_40 in ((45, True), (39, False)):
        d = v4_dump(n_v4)
        rep = rd.Report()
        ctx = rd.Context(
            "s",
            rd.Dump(d, "mem"),
            {},
            {"linear_regime_rms": 0.5},
            rep,
            1,
            10,
            10,
        )
        out = rd._d5_v4(ctx)
        text = "\n".join(rep.lines)
        for i, m in enumerate((50, 200, 800)):
            row = out["median_half_width"][m]
            assert row["all"] == float(np.median(d["v4/half_width"][i, :, 0]))
            if has_40:
                assert row["first_40"] == float(
                    np.median(d["v4/half_width"][i, :40, 0])
                )
                assert row["first_40"] != row["all"]
            else:
                assert row["first_40"] is None
        assert (
            "pilot-equivalent V4 (median over the first 40 V4 states" in text
        ) is has_40
        assert any(
            "D5 pilot-equivalent V4: only 39 V4 states" in line
            for line in rep.incomplete
        ) is (not has_40)
        assert (
            f"over all {n_v4} V4 states" in text
            and "first 40, the pilot" not in text
        )


def test_e8_non_default_options_are_flagged_beside_each_affected_reading(
    tmp_path, capsys
) -> None:
    """The report flags a non-default option beside each affected reading.

    With a non-default seed, resamples or permutations, the D2 permutation
    line, the D5 and D6 SE and reading lines, and the summary say
    "non-default option". The default report has no flag.

    Reference: the contract of the tool plan. The seed affects D2, D5 and D6,
    the resamples D5 and D6, and the permutations D2. A changed permutations
    count alone flags D2 and not D5/D6.
    """
    d, res, _ = build_world(rng_for("world"))
    rd.main(
        [
            str(write_run(tmp_path, d, res)),
            "--seed",
            "5",
            "--resamples",
            "100",
            "--permutations",
            "50",
        ]
    )
    out = capsys.readouterr().out
    lines = out.splitlines()

    def flagged(prefix: str) -> list[str]:
        """Return the report lines that contain ``prefix``."""
        return [ln for ln in lines if prefix in ln or ln.startswith(prefix)]

    for prefix in ("pooled mean log V*(10)/V*(5)", "  Delta_sh", "  reading: "):
        got = [ln for ln in lines if ln.startswith(prefix)] or flagged(prefix)
        assert got and all(
            "[non-default option: seed 5" in ln for ln in got
        ), prefix
    assert any("resamples 100" in ln for ln in flagged("  Delta_sh"))
    assert "NON-DEFAULT OPTION: seed 5, resamples 100, permutations 50" in out
    ctx = rd.Context(
        "s", rd.Dump({}, "mem"), {}, {}, rd.Report(), rd.TOOL_SEED, 2000, 50
    )
    assert ctx.option_flag("d2") == " [non-default option: permutations 50]"
    assert ctx.option_flag("d5") == "" and ctx.option_flag("d6") == ""
    ctx = rd.Context(
        "s", rd.Dump({}, "mem"), {}, {}, rd.Report(), rd.TOOL_SEED, 100, 1000
    )
    assert ctx.option_flag("d5") == " [non-default option: resamples 100]"
    assert ctx.option_flag("d2") == ""


def test_r14_a_failed_json_write_exits_2_with_a_message_and_keeps_the_mismatch_code(
    tmp_path, capsys
) -> None:
    """A failed JSON write exits 2 with a message and keeps the MISMATCH code.

    ``--json`` into a folder that does not exist prints one stderr line and
    does not crash. A traceback would exit 1, the MISMATCH code. The report
    is already on stdout. The exit code is 2 for a run without a mismatch,
    and 1 for a run with one.

    Reference: a probe.
    """
    d, res, _ = build_world(rng_for("world"))
    bad = tmp_path / "missing" / "out.json"
    code = rd.main(
        [
            str(write_run(tmp_path / "a", d, res)),
            "--resamples",
            "50",
            "--permutations",
            "20",
            "--json",
            str(bad),
        ]
    )
    captured = capsys.readouterr()
    assert (
        code == 2
        and "cannot write" in captured.err
        and "FileNotFoundError" in captured.err
    )
    assert "Run level (all systems)" in captured.out
    res["systems"]["lorenz63"]["H3c"]["A5_over_A4_mse"] *= 1.001
    code = rd.main(
        [
            str(write_run(tmp_path / "b", d, res)),
            "--resamples",
            "50",
            "--permutations",
            "20",
            "--json",
            str(bad),
        ]
    )
    assert code == 1 and "cannot write" in capsys.readouterr().err


def test_r15_the_q_n_scale_does_not_collapse_when_both_r2_are_near_zero() -> (
    None
):
    """The Q-N scale does not collapse when both R^2 values are near zero.

    The target has no skill: F3 is the mean of y plus small noise, and R^2 is
    about -3e-5. The scale ``max(|R^2_3|, |R^2_4|)`` gives false mismatches on
    some correct cases. The scale of the tool is the ``max`` of those values
    and of ``SS_3/SST`` and ``SS_4/SST``, the sizes of the terms. It gives
    none.

    Reference: 200 probes (n = 500, ``make_rng``): production's ``(1 - SS_4/SST)
    - (1 - SS_3/SST)`` against the tool's ``psi_delta_r2`` value, bound ``1e-12
    max(|leaf|, scale)``. The mutation test of ``test_r4_...`` (7e-11, 1e-9, 1%)
    still detects with this scale, since the floor stays about 1e-12 absolute.
    """
    rng = rng_for("r15")
    old_fail = new_fail = 0
    for _ in range(200):
        y = rng.standard_normal(500)
        f3 = y.mean() + 0.005 * rng.standard_normal(500)
        f4 = f3 + 0.003 * rng.standard_normal(500)
        mine = rd.psi_delta_r2(y, f3, f4)[1]
        sst = np.sum((y - y.mean()) ** 2)
        ss3, ss4 = np.sum((y - f3) ** 2) / sst, np.sum((y - f4) ** 2) / sst
        leaf = (1 - ss4) - (1 - ss3)
        old = max(abs(1 - ss3), abs(1 - ss4))
        new = max(old, ss3, ss4)
        old_fail += abs(mine - leaf) > 1e-12 * max(abs(leaf), old)
        new_fail += abs(mine - leaf) > 1e-12 * max(abs(leaf), new)
    assert new_fail == 0 and old_fail >= 1


def test_r16_a_reading_needs_fewer_failed_resamples_than_the_production_threshold() -> (
    None
):
    """A reading needs fewer failed resamples than the production threshold.

    The D5 or D6 reading is "not computable" when the failed resamples reach
    the count at which the production interval at 1 - 0.05/3 is infinite:
    5 of 500, and 17 of 2000.

    Reference: ``lpcstudy.statistics.percentile_interval`` itself (an
    independent implementation of the threshold): with F failures among B
    values its bounds are infinite if and only if F reaches the tool's
    ``failure_threshold(B)``; hand values 5 and 17. A reading with one fewer
    failure is made.
    """
    from lpcstudy.statistics import percentile_interval

    assert rd.failure_threshold(500) == 5 and rd.failure_threshold(2000) == 17
    for b in (500, 2000):
        thr = rd.failure_threshold(b)
        for failed, infinite in ((thr - 1, False), (thr, True)):
            values = np.arange(float(b))
            values[:failed] = np.nan
            lo, hi, n_failed = percentile_interval(values, rd.PRIMARY_LEVEL)
            assert n_failed == failed and (not math.isfinite(lo)) is infinite
    cfg = {"name": "pilot", "n_test": 500, "bootstrap_resamples": 500}
    res = {"H2a": {"range_ci": [0.1, 0.3]}}
    ctx = rd.Context(
        "s", rd.Dump({}, "mem"), res, cfg, rd.Report(), rd.TOOL_SEED, 500, 10
    )
    got = rd.budget_reading(
        ctx, 0.01, 0.002, 4, ("H2a", "range_ci"), "n_test", "d5"
    )
    assert got["reading"] in ("below 10%", "not below 10%", "not determined")
    with pytest.raises(
        rd.NotComputable, match="5 of 500 bootstrap resamples failed"
    ):
        rd.budget_reading(
            ctx, 0.01, 0.002, 5, ("H2a", "range_ci"), "n_test", "d5"
        )
    with pytest.raises(rd.NotComputable, match="not available"):
        rd.budget_reading(
            ctx, 0.01, 0.002, None, ("H2a", "range_ci"), "n_test", "d5"
        )


# C4: the LM fit readings against their bands.
def test_e1_band_table_equals_the_note_entry_by_entry_and_the_full_ends() -> (
    None
):
    """``LM_BANDS`` is a copy of the band table of section M6.

    Section M6 of the mathematics note gives the table (pilot, oracle kind).

    Reference: the note itself, parsed here from its markdown table (system,
    rho, the two fraction intervals, the no-decrease upper end, the iteration
    range). The full-preset bands: upper ends as the pilot, lower ends 0.0005
    and 0, iterations at most pilot + 1. Other presets, systems and rho are "not
    computable".
    """
    import re

    note = (
        ROOT / "docs" / "archive" / "notes" / "2026-10-14-math-wu0003.md"
    ).read_text()
    section = note[
        note.index("**Pilot bands**") : note.index(
            "**Readings.**", note.index("**Pilot bands**")
        )
    ]
    names = {"Lorenz-63": "lorenz63", "Rössler": "rossler", "Chua": "chua"}
    rows = re.findall(
        r"^\| (Lorenz-63|Rössler|Chua) \| ([0-9.]+)%[^|]*\| \[([0-9.]+), "
        r"([0-9.]+)\] "
        r"\| \[([0-9.]+), ([0-9.]+)\] \| ≤ ([0-9.e-]+)[^|]*\| (\d)–(\d) \|$",
        section,
        re.M,
    )
    assert len(rows) == 12
    seen = set()
    for system, rho, a_lo, a_hi, l_lo, l_hi, nodec, i_lo, i_hi in rows:
        band = rd.LM_BANDS[names[system]][float(rho) / 100.0]
        assert band == {
            "above": (float(a_lo), float(a_hi)),
            "late": (float(l_lo), float(l_hi)),
            "nodec": float(nodec),
            "iters": (int(i_lo), int(i_hi)),
        }
        seen.add((names[system], float(rho) / 100.0))
    assert seen == {(sy, r) for sy in rd.LM_BANDS for r in rd.LM_BANDS[sy]}
    full = rd.lm_band_for("rossler", 0.02, "full")
    assert full == {
        "above": (0.0005, 0.0027),
        "late": (0.0, 0.0065),
        "nodec": 6.7e-4,
        "iters": (0.0, 10),
    }
    assert rd.lm_band_for("chua", 0.05, "pilot") == rd.LM_BANDS["chua"][0.05]
    for bad in (
        ("lorenz63", 0.03, "pilot"),
        ("lorenz96", 0.01, "pilot"),
        ("lorenz63", 0.01, "smoke"),
    ):
        with pytest.raises(rd.NotComputable):
            rd.lm_band_for(*bad)


def test_e1_poisson_interval_matches_an_independent_pmf_sum() -> None:
    """Check the 99% Poisson interval of the eval kind against a pmf sum.

    The interval is ``[ppf(0.005, n lo), ppf(0.995, n hi)]``.

    Reference: the smallest k with ``cdf(k) >= p`` from the pmf summed with
    ``lgamma`` here (not scipy); the hand case mean 4 (n = 1000, lo = hi =
    0.004) is [0, 10] (cdf(0) = 0.0183 > 0.005; cdf(9) = 0.9919 < 0.995 <=
    cdf(10) = 0.9972). A band whose lower end is 0 has lower count 0.
    """

    def ppf(p: float, mean: float) -> int:
        """Return the smallest k whose Poisson cdf reaches ``p``.

        The cdf is the pmf summed with ``lgamma``.
        """
        total = 0.0
        for k in range(1000):
            total += math.exp(-mean + k * math.log(mean) - math.lgamma(k + 1))
            if total >= p:
                return k
        raise AssertionError

    assert rd.poisson_count_interval(1000, 0.004, 0.004) == (0.0, 10.0)
    for n, lo, hi in (
        (2800, 0.0099, 0.041),
        (4000, 0.0005, 0.0023),
        (2800, 0.0, 0.0001),
    ):
        low, high = rd.poisson_count_interval(n, lo, hi)
        assert high == ppf(0.995, n * hi)
        assert low == (0.0 if lo == 0 else ppf(0.005, n * lo))


def test_e2_chi2_relation_matches_closed_forms_and_passes_at_half_the_band_fails_at_double() -> (
    None
):
    """Check the chi-square relation against closed forms.

    The relation is ``Q = chi2.ppf(0.5/(1 - (f - 0.001)))`` and ``SE_iid =
    sqrt(0.25/n)/chi2.pdf(Q)``.

    Reference: the chi-square law with 4 dof in closed form (CDF ``1 -
    e^(-x/2)(1 + x/2)``, pdf ``(x/4) e^(-x/2)``, quantile by bisection), to
    1e-12 relative. With the median at the prediction plus 0.5 x (4 SE) the
    check passes; at plus 2 x (4 SE) it fails; the sign does not matter.
    """
    for f, n in ((0.0237, 280000), (0.0005, 60000), (0.0225, 2800)):
        q = chi2_4_ppf(0.5 / (1.0 - (f - 0.001)))
        se = math.sqrt(0.25 / n) / chi2_4_pdf(q)
        rel = rd.chi2_relation(q, f, n)
        assert rel["predicted"] == pytest.approx(q, rel=1e-12) and rel[
            "se_iid"
        ] == pytest.approx(se, rel=1e-12)
        assert rel["ok"] and abs(rel["z"]) < 1e-9
        for factor, ok in ((0.5, True), (2.0, False)):
            for sign in (1, -1):
                assert (
                    rd.chi2_relation(q + sign * factor * 4 * se, f, n)["ok"]
                    is ok
                )
    assert math.sqrt(0.25 / 280000) / chi2_4_pdf(
        chi2_4_ppf(0.5 / (1 - 0.0227))
    ) * 4 == pytest.approx(
        0.025, abs=0.002
    )  # the "0.025" of the note for the core oracle
    with pytest.raises(rd.NotComputable):
        rd.chi2_relation(3.4, 1.5, 100)


def test_e3_nlib_summaries_must_be_bitwise_equal_and_one_ulp_is_a_defect(
    tmp_path, capsys
) -> None:
    """The library-sweep cells at one rho have bitwise equal ``lm`` summaries.

    A difference of one unit in the last place (ulp) is a defect.

    Reference: construction (the world's cells are copies of one block per rho).
    A change of one ulp (``np.nextafter``) of ``median_residual`` of one cell,
    or of a nested ``by_kind`` leaf, is a DEFECT line naming rho, the sizes and
    the leaf, and exit 1 even through ``main``; 0.0 against -0.0 also differs;
    the core cell (other composition) is not compared.
    """
    cells = lm_cells()
    checked, defects = rd.nlib_exact_check(cells)
    assert len(checked) == 2 and not defects
    one_ulp = float(
        np.nextafter(
            cells["base|rho=0.02|n_lib=3162|sweep"]["lm"]["median_residual"],
            1.0,
        )
    )
    cells["base|rho=0.02|n_lib=3162|sweep"]["lm"]["median_residual"] = one_ulp
    _, defects = rd.nlib_exact_check(cells)
    assert (
        len(defects) == 1
        and "rho=0.02" in defects[0]
        and "median_residual" in defects[0]
    )
    assert "n_lib 1000 and 3162" in defects[0]
    cells = lm_cells()
    kind = cells["base|rho=0.01|n_lib=100000|sweep"]["lm"]["by_kind"]["oracle"]
    kind["fraction_no_decrease"] = -0.0
    _, defects = rd.nlib_exact_check(cells)
    assert len(defects) == 1 and "fraction_no_decrease" in defects[0]
    cells = lm_cells()
    cells["base|rho=0.01|n_lib=10000|core"]["lm"][
        "median_residual"
    ] *= 2  # not compared
    assert rd.nlib_exact_check(cells)[1] == []
    d, res, _ = build_world(rng_for("world"))
    res["systems"]["lorenz63"]["handling"]["cells"][
        "base|rho=0.02|n_lib=3162|sweep"
    ]["lm"]["median_residual"] = one_ulp
    code = rd.main(
        [
            str(write_run(tmp_path, d, res)),
            "--resamples",
            "50",
            "--permutations",
            "20",
        ]
    )
    assert (
        "DEFECT: lorenz63 C4 N_lib: rho=0.02" in capsys.readouterr().out
        and code == 1
    )


def test_e4_a_value_outside_its_band_is_a_finding_and_a_missing_input_is_not_computable() -> (
    None
):
    """A value outside its band is a FINDING, and a missing input is not.

    A value outside a band or the relation is a FINDING (information, exit 0
    for the section alone). A missing input is "not computable" (exit 2).

    Reference: the world's in-band cells give no finding (and the relation z =
    0). Oracle ``fraction_above_chi2`` of 0.3 at rho = 1% (band [0.011, 0.047])
    is a finding. A median at the prediction plus 2 x (4 SE) is also a
    finding. The eval kind uses the Poisson interval: a count just
    inside passes and one beyond fails. A full-preset run takes the full ends.
    Missing leaves, a missing cell, the smoke preset and a null median are not
    computable.
    """
    sysres = {"handling": {"cells": lm_cells()}}
    cfg = dict(CFG)
    rep = rd.Report()
    rd.section_c4(rep, "lorenz63", sysres, cfg)
    assert not rep.findings and not rep.incomplete and rep.exit_code() == 0
    assert (
        "N_lib check (rho=0.01: n_lib 1000, 3162, 31623, 100000): lm summaries "
        "bitwise equal" in "\n".join(rep.lines)
    )
    cells = lm_cells()
    core = cells["base|rho=0.01|n_lib=10000|core"]["lm"]["by_kind"]
    core["oracle"]["fraction_above_chi2"] = 0.3
    n = core["eval"]["n_estimates"]
    above_hi = rd.poisson_count_interval(n, 0.011, 0.047)[1]
    late_hi = rd.poisson_count_interval(n, 0.012, 0.049)[1]
    core["eval"]["fraction_late_progress"] = (
        late_hi + 1
    ) / n  # one beyond the interval
    core["eval"]["fraction_above_chi2"] = (
        above_hi / n
    )  # exactly on the end of the interval
    rep = rd.Report()
    rd.section_c4(rep, "lorenz63", {"handling": {"cells": cells}}, cfg)
    text = "\n".join(rep.lines)
    assert rep.exit_code() == 0 and not rep.incomplete and not rep.defects
    assert any(
        "oracle fraction_above_chi2 0.3 outside" in f for f in rep.findings
    )
    assert any("eval fraction_late_progress" in f for f in rep.findings)
    assert not any("eval fraction_above_chi2" in f for f in rep.findings)
    assert "FINDING (outside)" in text and "count" in text
    full = rd.Report()
    rd.section_c4(full, "lorenz63", sysres, {**cfg, "name": "full"})
    assert not full.incomplete  # in-band values are also in the full band
    for broken in ("no cell", "null median", "no lm", "smoke"):
        cells = lm_cells()
        c = dict(cfg)
        if broken == "no cell":
            del cells["base|rho=0.02|n_lib=10000|sweep"]
        elif broken == "null median":
            cells["base|rho=0.01|n_lib=10000|core"]["lm"]["by_kind"]["oracle"][
                "median_residual"
            ] = None
        elif broken == "no lm":
            del cells["base|rho=0.05|n_lib=10000|sweep"]["lm"]
        else:
            c["name"] = "smoke"
        rep = rd.Report()
        rd.section_c4(rep, "lorenz63", {"handling": {"cells": cells}}, c)
        assert rep.incomplete and rep.exit_code() == 2, broken
    rep = rd.Report()
    attempt_result = rd.attempt(
        rep, "x", rd.section_c4, rep, "lorenz63", {}, cfg
    )
    assert attempt_result is None and "handling/cells" in rep.incomplete[0]


# H1a and H1c influence series.
def model_log(x: np.ndarray, th: np.ndarray) -> np.ndarray:
    """Compute the H1a fit model ``log(e^(a - b x) + e^c)``."""
    return np.log(np.exp(th[0] - th[1] * x) + np.exp(th[2]))


def gradient_of_F(th: np.ndarray, y: np.ndarray) -> np.ndarray:
    """Compute the gradient of ``F = 1/2 sum (g - y)^2`` for the fit model.

    The derivatives of ``g`` are ``(p, -x p, 1 - p)`` with
    ``p = e^(a - b x)/(e^(a - b x) + e^c)``.
    """
    x = np.log(SIZES)
    p = 1.0 / (1.0 + np.exp(th[2] - th[0] + th[1] * x))
    jac = np.column_stack([p, -x * p, 1.0 - p])
    return jac.T @ (model_log(x, th) - y)


def tight_reference(y: np.ndarray, start: np.ndarray) -> np.ndarray:
    """Find the minimizer of ``F`` to machine precision by a different route.

    The route is ``fsolve`` on the gradient, then Newton steps with a central
    difference of the gradient as the Hessian. Only the rate of convergence
    depends on that Hessian. The fixed point is where the exact gradient is
    zero.
    """
    import warnings

    from scipy.optimize import fsolve

    with (
        warnings.catch_warnings()
    ):  # fsolve cannot meet xtol = 1e-14; the Newton steps finish
        warnings.simplefilter("ignore", RuntimeWarning)
        th = fsolve(gradient_of_F, start, args=(y,), xtol=1e-14)
    for _ in range(4):
        hess = np.empty((3, 3))
        for k in range(3):
            e = np.zeros(3)
            e[k] = 1e-6
            hess[:, k] = (
                gradient_of_F(th + e, y) - gradient_of_F(th - e, y)
            ) / 2e-6
        th = th - np.linalg.solve(hess, gradient_of_F(th, y))
    return th


def weights_by_differences(
    medians: np.ndarray, theta: np.ndarray, h: float = 1e-5
) -> np.ndarray:
    """Compute ``A_j = (1/2) d b*/d log m_j`` by central differences."""
    y = np.log(medians)
    out = np.empty(5)
    for j in range(5):
        e = np.zeros(5)
        e[j] = h
        up, down = tight_reference(y + e, theta), tight_reference(y - e, theta)
        out[j] = 0.5 * (up[1] - down[1]) / (2 * h)
    return out


def tool_fit(medians: np.ndarray) -> np.ndarray:
    """Return the tight refit of the tool, started from the production fit."""
    return rd.h1a_fit_tight(
        np.log(SIZES), np.log(medians), rd.production_fit(SIZES, medians)
    )


RESIDUAL_MEDIANS = PILOT_MEDIANS * np.exp(
    np.array([0.10, -0.12, 0.09, -0.07, 0.11])
)
"""A cell with large residuals, where the curvature term matters.

The residuals are 0.1 in log, as in the worst pilot cells.
"""


def test_a1_a2_fit_weights_sum_to_zero_and_equal_differences_of_the_tight_fit() -> (
    None
):
    """The fit weights sum to zero and equal differences of the tight fit.

    Check a1 is ``|sum_j A_j| <= 1e-11 max|A|``. Check a2 compares ``A_j``
    with central differences of a tight fit, h = 1e-5 in log m_j, to
    ``<= 1e-8 max|A|``.

    Reference: the identity sum A = 0 (a common shift of y is absorbed by (a,
    c)); and the fit differentiated numerically by ``tight_reference`` (fsolve
    + Newton on the exact gradient written in this file, not the tool's
    solver). The tolerances come from the mathematics note on the H1a influence
    series: cond(H) u is about 1.5e-12 for a1, and the truncation and the
    round-off are each about 1e-10 for a2. Two cells: the pilot cell and one
    with residuals of 0.1 in log.
    """
    for medians in (PILOT_MEDIANS, RESIDUAL_MEDIANS):
        theta = tool_fit(medians)
        assert (
            abs(theta[1] - tight_reference(np.log(medians), theta)[1]) < 1e-12
        )
        fit = rd.h1a_fit_weights(SIZES, medians, theta)
        assert abs(fit["A"].sum()) <= 1e-11 * np.max(np.abs(fit["A"]))
        ref = weights_by_differences(medians, theta)
        assert np.max(np.abs(fit["A"] - ref)) <= 1e-8 * np.max(np.abs(ref))


def test_a5_dropping_the_residual_curvature_term_fails_a2() -> None:
    """Without the residual curvature term, the fit weights fail check a2.

    On an input with the shape of the pilot data, the Gauss-Newton Hessian
    (``curvature=False``) has an error of at least 1.5e-2 of max|A|. The
    exact Hessian has an error of less than 1e-8. The plan asks for this
    mutation test.
    """
    medians = RESIDUAL_MEDIANS
    theta = tool_fit(medians)
    ref = weights_by_differences(medians, theta)
    log_n, y = np.log(SIZES), np.log(medians)
    jac = rd.h1a_jacobian(log_n, theta)
    for curvature, bad in ((True, False), (False, True)):
        hess = rd.h1a_hessian(log_n, y, theta, curvature)
        weights = 0.5 * np.linalg.solve(hess, jac.T)[1]
        err = np.max(np.abs(weights - ref)) / np.max(np.abs(ref))
        assert bool(err >= 1.5e-2) is bad, (curvature, err)


def test_a3_psi_equals_the_population_gateaux_derivative_on_the_gamma_world() -> (
    None
):
    """Psi equals the population Gateaux derivative on the Gamma world.

    The statistic is ``T(F) = (1/2) b*(F)/mu(F)``.

    Reference: the Gamma world of section 3.1 of the mathematics note on the
    H1a influence series, built again with ``make_rng``. Column j has the law
    ``m_j G_j/med(G_j)`` with ``G_j ~ Gamma(kappa_j)``, so the medians are the
    pilot's; contamination at a state x: ``median_j(eps) = Q_j((1/2 - eps 1{x_j
    < m_j})/(1 - eps))`` (exact ``gamma.ppf``), ``mu(eps) = (1 - eps) mu + eps
    v_x``; central difference h = 1e-5 of the tight fit (``tight_reference``).
    The analytic ``psi`` uses the true densities ``g_j = q f(q)`` of ``log
    X_j`` at its median. Tolerance 1e-8 of max|psi|: the truncation is 2.15e-9
    (from the note), and the round-off is 1e-10.
    """
    rng = rng_for("a3")
    medians, mu = PILOT_MEDIANS, PILOT_MU
    q = sps.gamma.ppf(0.5, KAPPA)
    g_true = q * sps.gamma.pdf(q, KAPPA)
    theta = tool_fit(medians)
    weights = rd.h1a_fit_weights(SIZES, medians, theta)["A"]
    ratio = 0.5 * theta[1] / mu
    rows = gamma_columns(rng, medians, 25)
    inv = mu * rng.gamma(19.0, size=25) / 19.0
    psi = rd.h1a_psi(rows, inv, medians, mu, weights, g_true, ratio)
    h = 1e-5

    def functional(eps: float, x: np.ndarray, v: float) -> float:
        """Compute ``(1/2) b*/mu`` after the law is contaminated at a point."""
        p = (0.5 - eps * (x < medians)) / (1.0 - eps)
        contaminated = medians * sps.gamma.ppf(p, KAPPA) / q
        th = tight_reference(np.log(contaminated), theta)
        return 0.5 * th[1] / ((1 - eps) * mu + eps * v)

    numeric = np.array(
        [
            (functional(h, rows[i], inv[i]) - functional(-h, rows[i], inv[i]))
            / (2 * h)
            for i in range(25)
        ]
    )
    assert np.max(np.abs(numeric - psi)) <= 1e-8 * np.max(np.abs(psi))


def test_a4_hand_case_with_one_tie_at_the_median() -> None:
    """Psi equals the hand formula on seven states with one tie at the median.

    Seven is odd, so a state equals each column median. With A, g, R and mu
    given, ``psi`` equals the formula written out in loops, to 1e-12
    relative.

    Reference: ``psi_i = (sum_j A_j s_ij/g_j - R (v_i - mu))/mu`` with ``s =
    +1/2`` above the column median, ``-1/2`` below and 0 at it (the tie of an
    odd sample). Column 0 is (7, 1, 4, 2, 6, 3, 5): median 4, attained by state
    2.
    """
    sq = np.array(
        [
            [7, 1, 3, 9, 2],
            [1, 2, 8, 8, 3],
            [4, 3, 1, 7, 4],
            [2, 4, 2, 6, 5],
            [6, 5, 7, 5, 6],
            [3, 6, 6, 4, 7],
            [5, 7, 5, 3, 1],
        ],
        dtype=float,
    )
    inv = np.array([0.40, 0.50, 0.45, 0.60, 0.35, 0.55, 0.50])
    weights = np.array([0.3, -0.2, 0.1, 0.25, -0.45])
    density = np.array([0.5, 0.8, 0.4, 0.6, 0.7])
    medians = np.median(sq, axis=0)
    ratio, mu = 0.9, inv.mean()
    psi = rd.h1a_psi(sq, inv, medians, mu, weights, density, ratio)
    for i in range(7):
        total = 0.0
        for j in range(5):
            s = (
                0.5
                if sq[i, j] > medians[j]
                else (-0.5 if sq[i, j] < medians[j] else 0.0)
            )
            total += weights[j] * s / density[j]
        assert psi[i] == pytest.approx(
            (total - ratio * (inv[i] - mu)) / mu, rel=1e-12
        )
    assert sq[2, 0] == medians[0]  # the tie that scores 0


def test_a6_every_not_computable_condition_is_triggered_and_named() -> None:
    """Each "not computable" condition of H1a raises with its reason.

    The conditions are an exponent at a bound, a refit that differs,
    ``lambda_min <= 0``, ``cond > 1e8``, a zero density spread and too few
    states. Each raises ``NotComputable`` and names the reason.

    Reference: constructed inputs whose violation is asserted first (the Hessian
    eigenvalues and condition number are computed in the test with numpy). The
    refit condition injects a production fit 1e-3 away from the minimizer (the
    tolerance is 4e-5 of the interval scale 0.5, that is 2e-5).
    """
    rng = rng_for("a6")
    rows = gamma_columns(rng, PILOT_MEDIANS, 60)
    inv = PILOT_MU * rng.gamma(19.0, size=60) / 19.0
    ok = rd.h1a_cell(rows, inv, SIZES, 0.5, 0)
    assert ok["refit_diff"] < 4e-5 * 0.5
    with pytest.raises(rd.NotComputable, match="exponent at a bound"):
        rd.h1a_cell(rows, inv, SIZES, 0.5, 1)
    at_bound = lambda sizes, medians: np.array([0.0, 0.01, -10.0])  # noqa: E731
    with pytest.raises(rd.NotComputable, match="exponent at a bound"):
        rd.h1a_cell(rows, inv, SIZES, 0.5, 0, production=at_bound)
    off = lambda sizes, medians: rd.production_fit(sizes, medians) + np.array(
        [0.0, 2e-3, 0.0]
    )  # noqa: E731
    with pytest.raises(
        rd.NotComputable,
        match=r"refit differs: \|b\*/2 - fitted_inverse_dim\| = 0.001",
    ):
        rd.h1a_cell(rows, inv, SIZES, 0.5, 0, production=off)
    log_n = np.log(SIZES)
    theta = np.array([0.0, 1.0, 0.0])
    y = model_log(log_n, theta) + np.array([0.0, 0.0, 5.0, 0.0, 0.0])
    assert np.linalg.eigvalsh(rd.h1a_hessian(log_n, y, theta))[0] < 0
    with pytest.raises(rd.NotComputable, match="not positive definite"):
        rd.h1a_fit_weights(SIZES, np.exp(y), theta)
    theta = np.array(
        [0.0, 0.3, -14.0]
    )  # p = 1 - 1e-6: the floor column of J nearly vanishes
    hess = rd.h1a_hessian(log_n, model_log(log_n, theta), theta)
    assert np.linalg.eigvalsh(hess)[0] > 0 and np.linalg.cond(hess) > 1e8
    with pytest.raises(rd.NotComputable, match="ill conditioned"):
        rd.h1a_fit_weights(SIZES, np.exp(model_log(log_n, theta)), theta)
    theta = np.array(
        [0.0, 0.3, -50.0]
    )  # p = 1 everywhere: the floor is not identified at all
    with pytest.raises(
        rd.NotComputable, match="not positive definite|ill conditioned"
    ):
        rd.h1a_fit_weights(SIZES, np.exp(model_log(log_n, theta)), theta)
    with pytest.raises(rd.NotComputable, match="spread of a column is zero"):
        rd.sbg_density(np.zeros(30))
    with pytest.raises(rd.NotComputable, match="too few"):
        rd.sbg_density(np.arange(7.0))
    assert rd.HALL_SHEATHER == pytest.approx(0.97157, abs=5e-6)
    h = rd.HALL_SHEATHER * 300 ** (-1 / 3)
    z = sps.norm.ppf(
        1 - 0.025
    )  # 1.96: the constant is z^(2/3) (1.5 phi(0)^2)^(1/3)
    assert rd.HALL_SHEATHER == pytest.approx(
        z ** (2 / 3) * (1.5 * sps.norm.pdf(0) ** 2) ** (1 / 3), rel=1e-4
    )
    assert 0 < 0.5 - h


def test_a6_end_to_end_a_flagged_cell_is_not_computable_and_the_rest_runs(
    tmp_path, capsys
) -> None:
    """An H1a cell with the exponent at a bound is not computable.

    The leaf ``n_exponent_at_bound.point = 1`` of one rho makes that cell
    "not computable". The report names it, also in the summary. The other
    rho and H1c still run. Exit 2.
    """
    d, res, _ = build_world(rng_for("world"))
    res["systems"]["lorenz63"]["H1a"]["by_noise"]["0.02"][
        "n_exponent_at_bound"
    ]["point"] = 1
    code = rd.main(
        [
            str(write_run(tmp_path, d, res)),
            "--resamples",
            "50",
            "--permutations",
            "20",
            "--json",
            str(tmp_path / "j.json"),
        ]
    )
    out = capsys.readouterr().out
    assert "not computable: lorenz63 H1a rho=0.02: exponent at a bound" in out
    data = json.loads((tmp_path / "j.json").read_text())
    assert (
        "H1a rho=0.01" in data["lorenz63"]["D1"]
        and "H1a rho=0.02" not in data["lorenz63"]["D1"]
    )
    assert "H1c PLP" in data["lorenz63"]["D1"]
    assert "not computable by name: lorenz63 H1a rho=0.02." in out and code == 2


def test_a7_reproduction_mismatches_are_defects_and_the_series_is_not_used(
    tmp_path, capsys
) -> None:
    """A reproduction mismatch of H1a or H1c is a defect.

    The tool computes again from the dump the leaves ``median_seed_by_n_lib``
    (bitwise),
    ``inverse_dim_reference``, ``fitted_inverse_dim`` (through the production
    fit, bitwise) and the H1c median. A change of one ulp of the median or of
    the fit is a MISMATCH (exit 1), and the tool does not use the series of
    that cell. The world without changes is all MATCH (full-run test).

    Reference: ``np.nextafter`` on the leaves the test built by the production
    ``_fit_seed_law``.
    """
    d, res, _ = build_world(rng_for("world"))
    h1a = res["systems"]["lorenz63"]["H1a"]["by_noise"]["0.01"]
    h1a["fitted_inverse_dim"] = float(
        np.nextafter(h1a["fitted_inverse_dim"], 1.0)
    )
    res["systems"]["lorenz63"]["H1c"]["CP"]["median_ratio"] = float(
        np.nextafter(
            res["systems"]["lorenz63"]["H1c"]["CP"]["median_ratio"], 5.0
        )
    )
    json_path = tmp_path / "j.json"
    code = rd.main(
        [
            str(write_run(tmp_path, d, res)),
            "--resamples",
            "50",
            "--permutations",
            "20",
            "--json",
            str(json_path),
        ]
    )
    out = capsys.readouterr().out
    # The fitted_inverse_dim leaf (the ratio leaf has no change, so it still
    # matches) and the CP median.
    assert code == 1 and out.count(": MISMATCH") == 2
    names = set(json.loads(json_path.read_text())["lorenz63"]["D1"])
    assert (
        "H1a rho=0.01" not in names
        and "H1a rho=0.02" in names
        and "H1c PLP" in names
    )


def test_a8_h1c_sign_type_hand_case_on_the_compacted_eligible_array() -> None:
    """The H1c sign-type series is the rank score of the eligible states.

    Eleven eligible finite ratios (odd) have a three-fold tie at the median,
    with three ineligible states between them. The series is the rank score
    of the compacted eligible array, exactly.

    Reference: by hand. Kept values in time order (2, 4, 9, 4, 1, 6, 4, 8, 3, 5,
    7): sorted 1, 2, 3, 4, 4, 4, 5, 6, 7, 8, 9, median 4 (the 6th). Score ``1{r
    < 4} + 1/2 1{r = 4} - 1/2``: (+.5, 0, -.5, 0, +.5, -.5, 0, -.5, +.5, -.5,
    -.5). The leaves (median 4, 11 kept, 3 ineligible) are MATCH.
    """
    kept = np.array([2.0, 4.0, 9.0, 4.0, 1.0, 6.0, 4.0, 8.0, 3.0, 5.0, 7.0])
    ratio = np.full(14, np.nan)
    eligible = np.zeros(14, bool)
    positions = [0, 1, 3, 4, 5, 7, 8, 9, 10, 12, 13]
    ratio[positions] = kept
    eligible[positions] = True
    d = {
        f"h1c/{name}/{k}": v
        for name in ("PLP", "CP")
        for k, v in (("ratio", ratio), ("eligible", eligible))
    }
    leaf = {
        "median_ratio": 4.0,
        "n_states": 11,
        "n_ineligible_states": 3,
        "n_excluded_nonfinite": 0,
    }
    rep = rd.Report()
    ctx = rd.Context(
        "s",
        rd.Dump(d, "mem"),
        {"H1c": {"PLP": leaf, "CP": leaf}},
        {},
        rep,
        1,
        2,
        2,
    )
    out = rd.series_h1c(ctx)
    expect = np.array(
        [0.5, 0.0, -0.5, 0.0, 0.5, -0.5, 0.0, -0.5, 0.5, -0.5, -0.5]
    )
    assert [s.name for s in out] == ["H1c PLP", "H1c CP"] and not out[0].primary
    assert (
        np.array_equal(out[0].values, expect)
        and out[0].domain == 11
        and out[0].n == 11
    )
    assert not rep.defects and not rep.incomplete
    ten = np.full(14, np.nan)
    ten[:9] = np.arange(9.0)
    d["h1c/PLP/ratio"], d["h1c/PLP/eligible"] = ten, np.isfinite(ten)
    rep = rd.Report()
    ctx = rd.Context(
        "s",
        rd.Dump(d, "mem"),
        {"H1c": {"PLP": leaf, "CP": leaf}},
        {},
        rep,
        1,
        2,
        2,
    )
    got = rd.series_h1c(ctx)
    assert [s.name for s in got] == ["H1c CP"]
    assert any(
        "H1c PLP" in line and "9 eligible finite ratios" in line
        for line in rep.incomplete
    )


def test_a9_the_predicted_rates_for_24_series_are_0_993_and_0_91_and_the_acf_rate_0_11() -> (
    None
):
    """Check the predicted familywise rates for the 24 series.

    The run-level D2 line prints N and ``1 - prod(1 - r_i)`` for the 24 series
    (the 18 primary series plus 6 of H1a). The value is 0.993 for the pilot
    set (12 at n = 500, 6 at 300, and 6 H1a at the nominal sweep size 300),
    and 0.91 for the full set (24 at n = 1000). The D1 line predicts that
    P(some |acf(1)| above its threshold) is about 0.11 at the pilot. It is
    0.064 for the 18 primary series (section M4.2 of the mathematics note).

    Reference: the products by hand from the per-series rates 0.164, 0.210,
    0.094. H1a is looked up at ``n_rate`` (its nominal size), not at its
    compacted length.
    """

    def log_of(spec: list[tuple[int, int | None]]) -> rd.Report:
        """Make a report whose series log has the given (n, n_rate) pairs.

        All series are primary and quiet.
        """
        rep = rd.Report()
        for k, (n, n_rate) in enumerate(spec):
            rep.series_log.append(
                {
                    "system": "s",
                    "name": f"series {k}",
                    "n": n,
                    "n_rate": n_rate,
                    "primary": True,
                    "acf1": 0.0,
                    "within": True,
                    "fires": False,
                }
            )
        rd.run_level_lines(rep)
        return rep

    pilot = log_of([(500, None)] * 12 + [(300, None)] * 6 + [(297, 300)] * 6)
    rate = pilot.data["run_level"]["predicted_at_least_one"]
    assert (
        rate == pytest.approx(1 - 0.836**12 * 0.79**12, rel=1e-12)
        and round(rate, 3) == 0.993
    )
    assert "for these 24 series 0.993" in "\n".join(pilot.lines)
    assert pilot.data["run_level"]["predicted_acf_any"] == pytest.approx(
        hand_acf_any([500] * 12 + [300] * 6 + [297] * 6), rel=1e-12
    )
    eighteen = log_of([(500, None)] * 12 + [(300, None)] * 6)
    assert eighteen.data["run_level"]["predicted_acf_any"] == pytest.approx(
        hand_acf_any([500] * 12 + [300] * 6), rel=1e-12
    )
    full = log_of([(1000, None)] * 24)
    assert round(full.data["run_level"]["predicted_at_least_one"], 2) == 0.91


def test_h1a_h1c_are_named_when_the_dump_is_schema_1_without_their_groups(
    tmp_path, capsys
) -> None:
    """Without the H1a and H1c groups, the report names both criteria.

    In a dump without the ``h1a/`` and ``h1c/`` groups (schema /1), both
    criteria are "not computable" by name in the summary, with the sentence
    on what the rehearsal cannot diagnose. Exit 2. All else runs.
    """
    d, res, _ = build_world(rng_for("world"))
    d = {k: v for k, v in d.items() if not k.startswith(("h1a/", "h1c/"))}
    code = rd.main(
        [
            str(write_run(tmp_path, d, res)),
            "--resamples",
            "50",
            "--permutations",
            "20",
        ]
    )
    out = capsys.readouterr().out
    summary = out[out.index("Summary") :]
    assert "not computable by name: lorenz63 H1a, lorenz63 H1c." in summary
    assert (
        "cannot say whether the phi = 0 or the phi = 0.3 coverage applies"
        in summary
    )
    assert (
        "array 'h1a/noise_levels' is not in" in out
        and "array 'h1c/PLP/ratio' is not in" in out
    )
    assert code == 2 and "D3 log-SD" in out


def test_h1a_h1c_coverage_labels() -> None:
    """The D1 reading of H1a and H1c says "coverage not tabulated".

    The reading uses only the rows for phi = 0. The tool does not borrow the
    case value 0.19 of simulation case C3: no case value, no interpolation.
    """
    for name, text in (
        (
            "H1a",
            "coverage not tabulated (no WU-0006 case for H1a); phi = 0 reading "
            "only",
        ),
        ("H1c", "coverage not tabulated; phi = 0 reading only"),
    ):
        reading, cov = rd.acf_reading(name, 0.1, 500)
        assert (
            cov is None
            and reading.endswith(text)
            and "no case value" in reading
        )
        assert rd.CASE_VALUE.get(name) is None


# Required inputs of C4, and the D2 owner flag over gaps.
def c4_run(cells: dict, cfg: dict | None = None) -> rd.Report:
    """Run section C4 on the given cells and return the report."""
    rep = rd.Report()
    rd.section_c4(
        rep,
        "lorenz63",
        {"handling": {"cells": cells}},
        dict(CFG if cfg is None else cfg),
    )
    return rep


def test_r17_a_required_kind_without_estimates_is_not_computable() -> None:
    """A required kind without estimates is not computable.

    The oracle kind of each target cell and the eval kind of the core cell are
    required. An absent or zero ``n_estimates`` is "not computable" (exit 2).
    The tool skips the eval kind of the sweep cells, in one stated line.

    Reference: three probes (core oracle 0, core eval 0, core
    oracle key deleted).
    """
    core = "base|rho=0.01|n_lib=10000|core"
    for kind, change, word in (
        ("oracle", 0, "is 0"),
        ("eval", 0, "is 0"),
        ("oracle", None, "absent"),
    ):
        cells = lm_cells()
        if change is None:
            del cells[core]["lm"]["by_kind"][kind]["n_estimates"]
        else:
            cells[core]["lm"]["by_kind"][kind]["n_estimates"] = change
        rep = c4_run(cells)
        assert rep.exit_code() == 2, kind
        assert any(
            f"{core} {kind}" in line
            and word in line
            and "required kind" in line
            for line in rep.incomplete
        ), (kind, rep.incomplete)
    cells = lm_cells()
    cells["base|rho=0.05|n_lib=10000|sweep"]["lm"]["by_kind"]["oracle"][
        "n_estimates"
    ] = 0
    assert any(
        "base|rho=0.05|n_lib=10000|sweep oracle" in line
        for line in c4_run(cells).incomplete
    )
    rep = c4_run(lm_cells())
    assert not rep.incomplete and rep.exit_code() == 0
    assert (
        "eval kind of the 3 sweep cell(s): not part of the design"
        in "\n".join(rep.lines)
    )


def test_r18_expected_library_sweep_cells_are_derived_from_the_configuration() -> (
    None
):
    """The tool derives the expected library-sweep cells from the configuration.

    Each ``library_sweep_noises`` x ``library_sizes`` cell, except the core
    cell, must exist with an ``lm`` summary. Each absent cell is "not
    computable", also when the group becomes a single cell. The report
    states a rho that has a single library size by design, and does not skip
    it.

    Reference: probes (delete the n_lib = 31623 cell; delete the
    ``lm`` of three of the five rho = 0.02 cells; a group reduced to one cell).
    """
    cells = lm_cells()
    del cells["base|rho=0.02|n_lib=31623|sweep"]
    rep = c4_run(cells)
    assert rep.exit_code() == 2
    assert any(
        "expected cell base|rho=0.02|n_lib=31623|sweep is absent" in x
        for x in rep.incomplete
    )
    cells = lm_cells()
    for n in (1000, 3162, 100000):
        del cells[f"base|rho=0.02|n_lib={n}|sweep"]["lm"]
    rep = c4_run(cells)
    assert sum("has no lm summary" in x for x in rep.incomplete) == 3
    cells = lm_cells()
    for n in (1000, 3162, 31623):
        del cells[f"base|rho=0.01|n_lib={n}|sweep"]
    rep = c4_run(
        cells
    )  # rho = 0.01 is left with one cell (100000): three absences, no silence
    assert (
        sum("rho=0.01" in x and "is absent" in x for x in rep.incomplete) == 3
    )
    assert rep.exit_code() == 2
    small = {
        **CFG,
        "library_sizes": [1000, 10000],
        "library_sweep_noises": [0.01],
        "noise_levels": [0.01],
    }
    cells = {
        "base|rho=0.01|n_lib=10000|core": lm_cell(0.01, 280000, 2800),
        "base|rho=0.01|n_lib=1000|sweep": lm_cell(0.01, 60000),
    }
    rep = c4_run(cells, small)
    assert not rep.incomplete and rep.exit_code() == 0
    assert (
        "N_lib check (rho=0.01): one library size by design, nothing to compare"
        in "\n".join(rep.lines)
    )
    assert not c4_run(lm_cells()).incomplete


def test_r19_the_d2_owner_flag_does_not_read_clean_over_gaps_and_carries_the_option_flag(
    monkeypatch,
) -> None:
    """The D2 owner flag does not read clean over gaps.

    The flag of each system says only "no reading fired" when the tool
    computed each primary series and the permutation null. Over gaps it says
    "among the computed readings; not computed: ...". With nothing computed
    it says "not determined". It always carries the non-default-option flag.

    Reference: probes. The readings are made quiet by patching the
    three triggers, so the wording is what is tested.
    """
    d, res, _ = build_world(rng_for("world"))
    monkeypatch.setattr(
        rd,
        "variance_summary",
        lambda v, _f=rd.variance_summary: {**_f(v), "fires": False},
    )
    real_beta = rd.beta_reading
    monkeypatch.setattr(
        rd,
        "beta_reading",
        lambda lags, n: {**real_beta(lags, n), "fires": False},
    )
    monkeypatch.setattr(
        rd,
        "_permutation_reading",
        lambda ctx, prim: {"fires": False, "n_series": len(prim)},
    )

    def flag(dump: dict, seed: int = rd.TOOL_SEED) -> str:
        """Return the D2 owner-flag line for a dump and a seed."""
        rep = rd.Report()
        ctx = rd.Context(
            "lorenz63",
            rd.Dump(dump, "mem"),
            res["systems"]["lorenz63"],
            dict(CFG),
            rep,
            seed,
            rd.DEFAULT_RESAMPLES,
            rd.DEFAULT_PERMUTATIONS,
        )
        rd.section_d1_d2(ctx)
        return [line for line in rep.lines if "D2 owner flag" in line][0]

    assert flag(d).endswith("lorenz63: no reading fired")
    assert flag(d, seed=5).endswith(
        "no reading fired [non-default option: seed 5]"
    )
    gap = {
        k: v for k, v in d.items() if k != "core/state_mse/A5"
    }  # H3c cannot be built
    assert (
        "no reading fired among the computed readings; not computed: lorenz63 "
        "H3c" in flag(gap)
    )
    nothing = flag({})
    assert (
        "not determined (no D2 reading was computed)" in nothing
        and "no reading fired" not in nothing
    )
    monkeypatch.setattr(
        rd,
        "_permutation_reading",
        lambda ctx, prim: (_ for _ in ()).throw(rd.NotComputable("simulated")),
    )
    assert "not computed: lorenz63 permutation null" in flag(d)


def test_r20_the_chi2_relation_exists_only_for_a_share_below_one_half() -> None:
    """The chi-square relation exists only for a share below one half.

    ``chi2_relation`` needs ``0.5/(1 - share) < 1``, that is ``f - 0.001 <
    0.5``. The values f = 0.501, 0.6 and 1.5 are "not computable" (never NaN,
    never a FINDING). Just below the limit the relation is defined.

    Reference: the quantile's domain. At the cell level an oracle
    ``fraction_above_chi2`` of 0.6 gives a band FINDING and a "not computable"
    relation line, with no ``nan`` in the report.
    """
    for f in (0.501, 0.6, 1.5):
        with pytest.raises(
            rd.NotComputable, match="exists only for a share below 1/2"
        ):
            rd.chi2_relation(3.4, f, 1000)
    rel = rd.chi2_relation(3.4, 0.4995, 1000)
    assert math.isfinite(rel["predicted"]) and math.isfinite(rel["z"])
    cells = lm_cells()
    cells["base|rho=0.05|n_lib=10000|sweep"]["lm"]["by_kind"]["oracle"][
        "fraction_above_chi2"
    ] = 0.6
    rep = c4_run(cells)
    text = "\n".join(rep.lines)
    assert "nan" not in text.lower()
    assert any(
        "relation" in x and "exists only for a share below 1/2" in x
        for x in rep.incomplete
    )
    assert (
        any("fraction_above_chi2 0.6 outside" in x for x in rep.findings)
        and rep.exit_code() == 2
    )


# Coverage that does not rise with the lag, and the indicator parts.
def test_i1_the_printed_coverage_never_rises_with_the_lag_and_only_h1d_983_changes() -> (
    None
):
    """The printed coverage never rises with the lag.

    For each criterion and both levels, the coverage does not increase with
    the lag-1 value. It goes from cov0 at l <= 0 to the anchor
    ``min(cov0, cov0.3)`` at the case value and above. Only H1d at 98.3% has
    an anchor that differs from cov0.3 of the table.

    Reference: the coverage table of the simulation in
    ``tests/slow/wu0006_harness.py``, read here as numbers, and the premise of
    the coverage rule that coverage does not rise with the lag. A grid of lags
    from -0.1 to 0.6; exact equality at the anchors.
    """
    table = rd.COVERAGE
    changed = []
    for name, ((c0_95, c0_98), (c3_95, c3_98)) in table.items():
        case = rd.CASE_VALUE[name]
        grid = np.linspace(-0.1, 0.6, 71)
        for level, c0, c3 in (
            ("cov95", c0_95, c3_95),
            ("cov983", c0_98, c3_98),
        ):
            values = [rd.coverage_at(name, lag)[level] for lag in grid]
            assert all(b <= a + 1e-15 for a, b in zip(values, values[1:])), (
                name,
                level,
            )
            assert values[0] == c0 and values[-1] == min(c0, c3)
            if c3 > c0:
                changed.append((name, level))
            assert rd.coverage_at(name, case)[level] == pytest.approx(
                min(c0, c3), abs=1e-15
            )
    assert changed == [("H1d", "cov983")]


def test_i2_the_one_part_takes_c7_and_is_primary_and_the_indicator_parts_say_so(
    tmp_path, capsys
) -> None:
    """The indicator parts of H2a(ii) borrow the coverage of simulation case C7.

    The zero and "one" parts print "C7 borrowed (indicator part)" and the C7
    coverage. The interior part does not. A triggered "one" part is a primary
    series.

    Reference: the world's w* has more than 5% at 1 (the run prints an "H2a(ii)
    one" series, as ``build_world`` also puts its leaf in the results); C7 is
    0.9443/0.9794 -> 0.9389/0.9762 with case value 0.09, so an acf1 of 0.045
    prints 0.94160 / 0.97780 (half way).
    """
    d, res, _ = build_world(rng_for("world"))
    json_path = tmp_path / "o.json"
    rd.main(
        [
            str(write_run(tmp_path, d, res)),
            "--resamples",
            "50",
            "--permutations",
            "20",
            "--json",
            str(json_path),
        ]
    )
    out = capsys.readouterr().out
    lines = out.splitlines()
    readings = {}
    for i, line in enumerate(lines):
        for part in ("zero", "one", "interior"):
            if line.startswith(f"  H2a(ii) {part} ") and "domain=" in line:
                readings[part] = lines[i + 1]
    assert set(readings) == {"zero", "one", "interior"}
    assert (
        "C7 borrowed (indicator part)" in readings["zero"]
        and "C7 borrowed (indicator part)" in readings["one"]
    )
    assert "C7 borrowed" not in readings["interior"]
    data = json.loads(json_path.read_text())["lorenz63"]["D1"]
    assert data["H2a(ii) one"]["primary"] is True
    cov = rd.coverage_at("H2a(ii)", 0.045)
    assert (cov["cov95"], cov["cov983"]) == (
        pytest.approx(0.9416),
        pytest.approx(0.9778),
    )


def hand_acf_any(ns: list[int]) -> float:
    """Compute the probability that some |acf(1)| exceeds its threshold.

    The value is ``1 - prod(1 - p_i)`` with ``p_i = 2 norm.sf(thr_i
    sqrt(n_i))``, under no dependence. The threshold is 0.15 for n <= 500 and
    0.11 above. The normal tail of scipy is independent of ``erfc`` in the
    tool.
    """
    return 1.0 - math.prod(
        1.0 - 2.0 * sps.norm.sf((0.15 if n <= 500 else 0.11) * math.sqrt(n))
        for n in ns
    )


def test_i2_the_27_series_rates_are_0_996_pilot_0_93_full_and_0_116_acf() -> (
    None
):
    """Check the predicted rates for 27 series.

    With the three "one" parts triggered, N = 27. The tool prints N and
    ``1 - prod(1 - r_i)``.

    Reference: the products by hand from r = 0.164 (n = 500), 0.210 (300), 0.094
    (1000): pilot 15 series at 500, 6 at 300 (H2b) and 6 H1a at the nominal 300:
    1 - 0.836^15 x 0.79^12 = 0.996; full 27 at 1000: 1 - 0.906^27 = 0.93; the
    acf rate at the pilot is about 0.116.
    """

    def log_of(spec) -> rd.Report:
        """Make a report whose series log has the given (n, n_rate) pairs.

        All series are primary and quiet.
        """
        rep = rd.Report()
        for k, (n, n_rate) in enumerate(spec):
            rep.series_log.append(
                {
                    "system": "s",
                    "name": f"series {k}",
                    "n": n,
                    "n_rate": n_rate,
                    "primary": True,
                    "acf1": 0.0,
                    "within": True,
                    "fires": False,
                }
            )
        rd.run_level_lines(rep)
        return rep

    pilot = log_of([(500, None)] * 15 + [(300, None)] * 6 + [(297, 300)] * 6)
    rate = pilot.data["run_level"]["predicted_at_least_one"]
    assert (
        rate == pytest.approx(1 - 0.836**15 * 0.79**12, rel=1e-12)
        and round(rate, 3) == 0.996
    )
    assert "for these 27 series 0.996" in "\n".join(pilot.lines)
    assert pilot.data["run_level"]["predicted_acf_any"] == pytest.approx(
        hand_acf_any([500] * 15 + [300] * 6 + [297] * 6), rel=1e-12
    )
    full = log_of([(1000, None)] * 27)
    assert round(full.data["run_level"]["predicted_at_least_one"], 2) == 0.93
    assert full.data["run_level"]["predicted_acf_any"] == pytest.approx(
        hand_acf_any([1000] * 27), rel=1e-12
    )
    # The figures of the plan, to 4 digits.
    for ns, expected in (
        ([500] * 15 + [300] * 12, 0.1175),
        ([1000] * 27, 0.0135),
        ([1000] * 18, 0.0090),
        ([1000] * 24, 0.0120),
    ):
        assert round(hand_acf_any(ns), 4) == expected


# Parts that cannot be computed, the H1a reference leaf, and the density.
def quiet_d2(monkeypatch) -> None:
    """Make the three D2 triggers quiet, so that the test checks the wording."""
    monkeypatch.setattr(
        rd,
        "variance_summary",
        lambda v, _f=rd.variance_summary: {**_f(v), "fires": False},
    )
    real_beta = rd.beta_reading
    monkeypatch.setattr(
        rd,
        "beta_reading",
        lambda lags, n: {**real_beta(lags, n), "fires": False},
    )
    monkeypatch.setattr(
        rd,
        "_permutation_reading",
        lambda ctx, prim: {"fires": False, "n_series": len(prim)},
    )


def d1_d2_report(d: dict, res: dict) -> rd.Report:
    """Run sections D1 and D2 on a dump and results tree; return the report."""
    rep = rd.Report()
    ctx = rd.Context(
        "lorenz63",
        rd.Dump(d, "mem"),
        res["systems"]["lorenz63"],
        dict(CFG),
        rep,
        rd.TOOL_SEED,
        rd.DEFAULT_RESAMPLES,
        rd.DEFAULT_PERMUTATIONS,
    )
    rd.section_d1_d2(ctx)
    return rep


def test_r22_a_part_that_cannot_be_computed_is_recorded_and_named_in_the_d2_lines(
    monkeypatch,
) -> None:
    """The D2 lines record and name each part that cannot be computed.

    A failed H2a(ii) part (primary), H2c rule, Q-N target or H1d pair goes
    into ``rep.uncomputed``. The D2 flag of the system says "among the
    computed readings; not computed: ...". The run-level D2 line says "k
    computed of m expected" and names the part. The run-level D1 says
    "computed series".

    Reference: a probe (``psi_partial_corr`` made to raise on its
    first call, the zero part; a dump without ``core/state_mse/A1``; without a
    Q-N array; with a constant H1d oracle).
    """
    d, res, _ = build_world(rng_for("world"))
    quiet_d2(monkeypatch)
    real = rd.psi_partial_corr
    calls = {"n": 0}

    def flaky(*args, **kwargs):
        """Raise ``NotComputable`` on the first call, then call the real one."""
        calls["n"] += 1
        if calls["n"] == 1:
            raise rd.NotComputable("simulated")
        return real(*args, **kwargs)

    monkeypatch.setattr(rd, "psi_partial_corr", flaky)
    rep = d1_d2_report(d, res)
    assert ("lorenz63 H2a(ii) zero", True) in rep.uncomputed
    assert (
        "no reading fired among the computed readings; not computed: lorenz63 "
        "H2a(ii) zero" in "\n".join(rep.lines)
    )
    rd.run_level_lines(rep)
    text = "\n".join(rep.lines)
    assert " computed of " in text and " expected; " in text
    assert "primary series not computed: lorenz63 H2a(ii) zero" in text
    assert "computed series" in text
    monkeypatch.setattr(rd, "psi_partial_corr", real)
    gaps = ("core/state_mse/A1", "qn/oracle/log_horizon/pred3")
    rep = d1_d2_report({k: v for k, v in d.items() if k not in gaps}, res)
    names = [n for n, _ in rep.uncomputed]
    assert any(n.startswith("lorenz63 H2c") for n in names) and any(
        n.startswith("lorenz63 Q-N") for n in names
    )
    assert all(
        not primary for n, primary in rep.uncomputed if "H2c" in n or "Q-N" in n
    )
    changed = dict(d)
    changed["core/N"] = np.full(
        N, 1.0
    )  # a constant oracle: the H1d nhat pair has no Spearman
    assert ("lorenz63 H1d nhat", False) in d1_d2_report(changed, res).uncomputed


def test_r24_inverse_dim_reference_is_checked_at_gamma_n_and_a_shared_failure_withdraws_both_series(
    tmp_path, capsys
) -> None:
    """The tool checks ``inverse_dim_reference`` to the relative bound gamma_n.

    The bound is ``gamma_n = nu/(1 - nu)`` with ``nu = n 2^-53`` (3.3e-14 at
    n = 300, 5.6e-15 at 50). A relative change of 5e-13, which a bound of
    1e-12 cannot see, is a MISMATCH. Then the tool uses no H1a series: it
    removes both rho from D1, D2 and the permutation reading.

    Reference: check a7 of the plan (relative bound gamma_n). The world
    without changes is all MATCH.
    """
    d, res, _ = build_world(rng_for("world"))
    leaf = res["systems"]["lorenz63"]["H1a"]["inverse_dim_reference"]
    res["systems"]["lorenz63"]["H1a"]["inverse_dim_reference"] = leaf * (
        1 + 5e-13
    )
    json_path = tmp_path / "j.json"
    code = rd.main(
        [
            str(write_run(tmp_path, d, res)),
            "--resamples",
            "50",
            "--permutations",
            "20",
            "--json",
            str(json_path),
        ]
    )
    out = capsys.readouterr().out
    names = set(json.loads(json_path.read_text())["lorenz63"]["D1"])
    assert (
        code == 1
        and "check H1a inverse_dim_reference (gamma_n)" in out
        and ": MISMATCH" in out
    )
    assert not any(n.startswith("H1a") for n in names) and "H1c PLP" in names
    assert "a shared reproduction check failed; no H1a series is used" in out
    nu = res["systems"]["lorenz63"]["H1a"]["n_states"] * 2.0**-53
    assert nu / (1 - nu) < 5e-13


def test_r25_sbg_density_returns_the_density_within_the_predicted_bias() -> (
    None
):
    """``sbg_density`` gives the density within the predicted bias.

    The sample is a normal sample at exact quantiles.

    Reference: the closed forms. For the sample ``x_k = Phi^-1((k - 1/2)/n)``
    numpy's linear quantile at ``q`` is ``Phi^-1(q + (1/2 - q)/n)`` up to a
    convexity error O(1/n^2), so ``1/g_hat = [Phi^-1(1/2 + h - h/n) - Phi^-1(1/2
    - h + h/n)]/(2h)`` (compared to 1e-4 relative); and ``g_hat/phi(0) - 1``
    equals ``-(pi/3) h^2`` (the leading term of the difference quotient
    ``(Phi^-1)' + h^2 (Phi^-1)''' / 6`` with ``(Phi^-1)''' = 1/phi^3``) within
    ``h^4`` and ``3/n``. A bandwidth slip (h doubled) or a factor slip (a
    dropped 2 in 2h) moves it far outside.
    """
    n = 2000
    x = sps.norm.ppf((np.arange(1, n + 1) - 0.5) / n)
    h = rd.HALL_SHEATHER * n ** (-1.0 / 3.0)
    g_hat = rd.sbg_density(x)
    shifted = (
        sps.norm.ppf(0.5 + h - h / n) - sps.norm.ppf(0.5 - h + h / n)
    ) / (2 * h)
    assert 1.0 / g_hat == pytest.approx(shifted, rel=1e-4)
    g_true = sps.norm.pdf(0.0)
    bound = h**4 + 3.0 / n
    assert abs(g_hat / g_true - 1.0 + (math.pi / 3) * h**2) <= bound
    assert (
        abs(2 * g_hat / g_true - 1.0 + (math.pi / 3) * h**2) > 0.4
    )  # a dropped 2 in 2h: g doubles
    original = rd.HALL_SHEATHER
    try:
        rd.HALL_SHEATHER = (
            2 * original
        )  # a doubled bandwidth: bias four times larger
        slipped = rd.sbg_density(x) / g_true - 1.0
    finally:
        rd.HALL_SHEATHER = original
    assert abs(slipped + (math.pi / 3) * h**2) > bound


# Reproduction of the H1a fit on the same stack and on a different stack.
def h1a_scale(res: dict, g: str = "0.01") -> float:
    """Return ``s = max(|lo|, |hi|)`` of ``ci_inverse_dim`` of an H1a cell."""
    lo, hi = res["systems"]["lorenz63"]["H1a"]["by_noise"][g]["ci_inverse_dim"]
    return max(abs(lo), abs(hi))


def run_world(tmp_path: Path, res: dict, d: dict, capsys) -> tuple[int, str]:
    """Write a run and report it through ``main`` with small options.

    Returns
    -------
    tuple of (int, str)
        The exit code and the stdout text.
    """
    code = rd.main(
        [
            str(write_run(tmp_path, d, res)),
            "--resamples",
            "50",
            "--permutations",
            "20",
        ]
    )
    return code, capsys.readouterr().out


def test_j2_same_stack_is_bitwise_and_one_ulp_is_a_mismatch(
    tmp_path, capsys
) -> None:
    """On the same stack, the check is bitwise, and one ulp is a MISMATCH.

    Branch 1 of the stack rule: the test copies the provenance from the
    process of the tool. A leaf equal to the refit passes ("SAME stack"
    header, MATCH). A leaf one ulp off is a MISMATCH, exit 1.

    Reference: the stack record of this process; ``np.nextafter`` on the leaf.
    """
    d, res, _ = build_world(rng_for("world"))
    code, out = run_world(tmp_path, res, d, capsys)
    assert "SAME stack (fit-derived leaves are reproduced bitwise)" in out
    assert (
        "fitted_inverse_dim (production fit): dump" in out
        and "NOT COMPUTABLE" not in out
    )
    assert code == 2  # the V4 line of the 12-state world, nothing about the fit
    leaf = res["systems"]["lorenz63"]["H1a"]["by_noise"]["0.01"][
        "fitted_inverse_dim"
    ]
    res["systems"]["lorenz63"]["H1a"]["by_noise"]["0.01"][
        "fitted_inverse_dim"
    ] = float(np.nextafter(leaf, 1.0))
    code, out = run_world(tmp_path / "b", res, d, capsys)
    assert code == 1 and out.count(": MISMATCH") == 1


def test_j2_different_stack_within_the_bound_is_not_computable_and_beyond_is_a_mismatch(
    tmp_path, capsys
) -> None:
    """On a different stack, the bound decides "not computable" or MISMATCH.

    Branches 2 and 3 of the stack rule, with ``packages.scipy`` edited. A leaf
    off by 2e-5 s is "not computable: bitwise reproduction needs the run's
    stack" (exit 2, never 0, no MISMATCH). A leaf off by 8e-5 s is a MISMATCH
    (exit 1). The series stays, because the tight refit, itself within the
    bound, anchors it.

    Reference: the three-branch table of the plan with ``s = max(|lo|, |hi|)``
    of ``ci_inverse_dim``.
    """
    d, res, _ = build_world(rng_for("world"))
    res["provenance"]["packages"]["scipy"] = "0.0.0"
    scale = h1a_scale(res)
    cell = res["systems"]["lorenz63"]["H1a"]["by_noise"]["0.01"]
    exact = cell["fitted_inverse_dim"]
    cell["fitted_inverse_dim"] = exact + 2e-5 * scale
    code, out = run_world(tmp_path, res, d, capsys)
    assert "DIFFERENT stack" in out and "packages.scipy: run '0.0.0'" in out
    assert (
        "bitwise reproduction needs the run's stack" in out
        and ": MISMATCH" not in out
    )
    assert code == 2 and "H1a rho=0.01" in out
    cell["fitted_inverse_dim"] = exact + 8e-5 * scale
    code, out = run_world(tmp_path / "b", res, d, capsys)
    assert (
        code == 1 and out.count(": MISMATCH") == 1
    )  # the fitted leaf; the ratio leaf is within


def test_j2_a_missing_or_errored_field_counts_as_a_different_stack(
    tmp_path, capsys
) -> None:
    """A missing or failed stack field counts as a different stack.

    Branch 4 of the stack rule: with ``cpu.model`` absent, or ``blas.error``
    not null, a leaf one ulp off follows branch 2 (not computable, exit 2),
    not branch 1 (MISMATCH).

    Reference: acceptance case 4 of the plan.
    """
    for edit in (
        lambda p: p["cpu"].pop("model"),
        lambda p: p["blas"].update(error="probe failed"),
    ):
        d, res, _ = build_world(rng_for("world"))
        edit(res["provenance"])
        cell = res["systems"]["lorenz63"]["H1a"]["by_noise"]["0.01"]
        cell["fitted_inverse_dim"] = float(
            np.nextafter(cell["fitted_inverse_dim"], 1.0)
        )
        code, out = run_world(tmp_path / str(id(edit)), res, d, capsys)
        assert "DIFFERENT stack" in out and "unusable" in out
        assert code == 2 and ": MISMATCH" not in out
        assert "bitwise reproduction needs the run's stack" in out


def test_j2_the_bound_is_inclusive_and_the_next_float_is_beyond() -> None:
    """The bound is inclusive, and the next float above it is outside.

    Branch 5 of the stack rule: exactly ``4e-5 s`` is within, and the next
    float above it is outside. On the same stack, each difference is a
    mismatch and an equal value matches.

    Reference: the definition (``fit_rule``); ``np.nextafter``.
    """
    scale = 0.37
    bound = 4e-5 * scale
    assert rd.fit_rule(0.0, bound, False, scale) == "needs_stack"
    assert (
        rd.fit_rule(0.0, float(np.nextafter(bound, 1.0)), False, scale)
        == "mismatch"
    )
    assert rd.fit_rule(bound, 0.0, False, scale) == "needs_stack"
    assert (
        rd.fit_rule(0.25, 0.25, False, scale) == "needs_stack"
    )  # never a pass on another stack
    assert rd.fit_rule(0.25, 0.25, True, scale) == "match"
    assert (
        rd.fit_rule(0.25, float(np.nextafter(0.25, 1.0)), True, scale)
        == "mismatch"
    )
    assert rd.fit_rule(0.0, -0.0, True, scale) == "mismatch"  # bit patterns


def test_j2_compare_stack_field_by_field() -> None:
    """Compare the stack field by field.

    Each compared field of the provenance, edited alone, makes the stack
    different. A missing or null field, or an error that is not null, is
    "unusable" (also different). An environment variable recorded as null
    is a value (unset on both sides: same). A missing key is unusable.

    Reference: the field list of the plan (python, numpy, scipy, cpu model and
    isa, blas libraries, numpy simd, ``OPENBLAS_CORETYPE``,
    ``NPY_DISABLE_CPU_FEATURES``).
    """
    own = copy.deepcopy(STACK)
    assert rd.compare_stack(copy.deepcopy(STACK), own)["same"] is True
    edits = {
        "python": lambda p: p.update(python="3.0.0"),
        "packages.numpy": lambda p: p["packages"].update(numpy="0"),
        "packages.scipy": lambda p: p["packages"].update(scipy="0"),
        "cpu.model": lambda p: p["cpu"].update(model="other"),
        "cpu.isa": lambda p: p["cpu"].update(isa=["avx"]),
        "blas.libraries": lambda p: p["blas"]["libraries"][0].update(
            corename="Zen"
        ),
        "numpy_simd.found": lambda p: p["numpy_simd"].update(found=["X86_V2"]),
        "env.OPENBLAS_CORETYPE": lambda p: p["env"].update(
            OPENBLAS_CORETYPE="Sandybridge"
        ),
        "env.NPY_DISABLE_CPU_FEATURES": lambda p: p["env"].update(
            NPY_DISABLE_CPU_FEATURES="AVX2"
        ),
    }
    for field, edit in edits.items():
        prov = copy.deepcopy(STACK)
        edit(prov)
        result = rd.compare_stack(prov, own)
        status = {r[0]: r[3] for r in result["rows"]}
        assert result["same"] is False and status[field] == "different", field
    unusable = {
        "python": lambda p: p.pop("python"),
        "packages.scipy": lambda p: p["packages"].update(scipy=None),
        "cpu.isa": lambda p: p["cpu"].update(error="no /proc/cpuinfo"),
        "blas.libraries": lambda p: p["blas"]["libraries"][0].update(
            error="dlopen failed"
        ),
        "numpy_simd.found": lambda p: p["numpy_simd"].update(
            error="probe failed"
        ),
        "env.OPENBLAS_CORETYPE": lambda p: p["env"].pop("OPENBLAS_CORETYPE"),
    }
    for field, edit in unusable.items():
        prov = copy.deepcopy(STACK)
        edit(prov)
        result = rd.compare_stack(prov, own)
        status = {r[0]: r[3] for r in result["rows"]}
        assert result["same"] is False and status[field] == "unusable", field


# Ties in the H1d Spearman reproduction.
def test_tiebreak_interval_equals_brute_force_over_all_tie_orders() -> None:
    """The tie-break interval of Spearman equals a brute-force search.

    The extremes over the tie-breaks of ``x`` equal an enumeration of each
    order.

    Reference: ``itertools.permutations`` inside each tied group,
    ``scipy.stats.spearmanr`` per order (exact up to round-off, 1e-12). x has
    two tied groups (sizes 2 and 3), y has a tie.
    """
    import itertools

    x = np.array([1.0, 2.0, 2.0, 3.0, 4.0, 4.0, 4.0, 5.0])
    y = np.array([0.5, 3.0, 1.0, 2.0, 7.0, 2.0, 5.0, 6.0])
    groups = [
        np.flatnonzero(x == v) for v in np.unique(x) if (x == v).sum() > 1
    ]
    values = []
    for first in itertools.permutations(range(2)):
        for second in itertools.permutations(range(3)):
            ranks = sps.rankdata(x, method="ordinal").astype(float)
            base = {int(i): float(r) for i, r in zip(range(len(x)), ranks)}
            for grp, perm in ((groups[0], first), (groups[1], second)):
                slots = sorted(base[int(i)] for i in grp)
                for i, k in zip(grp, perm):
                    base[int(i)] = slots[k]
            values.append(
                sps.spearmanr([base[i] for i in range(len(x))], y).statistic
            )
    lo, hi = rd.spearman_tiebreak_interval(x, y)
    assert lo == pytest.approx(min(values), abs=1e-12) and hi == pytest.approx(
        max(values), abs=1e-12
    )
    assert (
        lo < sps.spearmanr(x, y).statistic < hi
    )  # the mid-rank value lies inside


def test_h1d_reproduction_decision_with_the_three_r1_numbers() -> None:
    """Check the H1d reproduction decision on the three numbers of the run.

    The numbers are from the first rehearsal run, as a documented hand case
    (the arrays are not copied). For each system, the leaf differs from the
    dump value by 3.5e-6, 1.1e-5 and 8.6e-5 (allowed 6e-13) and is inside the
    tie-break interval. Thus the verdict is "tie_bound", never "match".

    Reference: the numbers of the note ``2026-10-17-h1d-spearman-mismatch.md``
    (leaf, dump value, interval), and the same leaf moved outside the interval
    is a mismatch.
    """
    cases = (
        ("lorenz63", 0.625338477, 0.625341966, (0.625044355, 0.625637926)),
        ("rossler", 0.622981752, 0.622970843, (0.622571994, 0.623367837)),
        ("chua", 0.575093810, 0.575007472, (0.574374521, 0.575636063)),
    )
    for name, leaf, dump, interval in cases:
        assert (
            rd.h1d_reproduction(dump, leaf, interval, 6e-13) == "tie_bound"
        ), name
        assert (
            rd.h1d_reproduction(dump, interval[1] + 1e-6, interval, 6e-13)
            == "mismatch"
        ), name
        assert (
            rd.h1d_reproduction(dump, interval[0] - 1e-6, interval, 6e-13)
            == "mismatch"
        ), name
        assert rd.h1d_reproduction(dump, dump, interval, 6e-13) == "match"
        assert (
            rd.h1d_reproduction(dump, leaf, None, 6e-13) == "mismatch"
        )  # no ties: exact


def tie_world(collapse: bool):
    """Build a small dump whose N-hat profile column has a tie.

    The column ``log(x + 0.01)`` makes two raw values equal (1.0e-14 and
    1.0000001e-14: float64 cannot tell them apart after the transform). The
    results rows come from the RAW proxies, as in the package.
    """
    rng = rng_for("tie-world")
    n = 14
    raw = np.exp(rng.normal(-3, 1, n))
    raw[3], raw[9] = (1.0e-14, 1.0000001e-14) if collapse else (1.0e-14, 5.0e-2)
    truth = np.exp(rng.normal(-2, 0.5, n))
    truth[3], truth[9] = (
        (2.0, 1.0) if collapse else (2.0, 1.0)
    )  # the raw order disagrees with truth
    profile = np.empty((n, 2, 4))
    for col in range(3):
        profile[:, :, col] = rng.normal(size=(n, 2))
    profile[:, 0, 3] = np.log(raw + 1e-2)
    profile[:, 1, 3] = profile[:, 0, 3]
    if collapse:
        assert profile[3, 0, 3] == profile[9, 0, 3] and raw[3] != raw[9]
    oracles = {
        "eps_s": rng.random(n) + 0.1,
        "delta": rng.random(n) + 0.1,
        "Lambda_bar": rng.random(n) + 0.1,
        "N": truth,
    }
    d = {
        "core/profile": profile,
        **{f"core/{k}": v for k, v in oracles.items()},
    }
    rows = {}
    for name, col, oracle in rd.H1D_ROWS:
        proxy = raw if col == 3 else profile[:, 0, col]
        rows[name] = {
            "spearman": float(sps.spearmanr(proxy, oracles[oracle]).statistic),
            "n_excluded_nonfinite": 0,
        }
    return d, {"H1d": {"rows": rows}}, raw, truth


def run_h1d(d: dict, res: dict) -> rd.Report:
    """Run the H1d series builder on a dump and results. Return the report."""
    rep = rd.Report()
    ctx = rd.Context("s", rd.Dump(d, "mem"), res, {}, rep, 1, 2, 2)
    rd.series_h1d(ctx)
    return rep


def test_h1d_a_transform_that_creates_ties_is_not_computable_inside_the_interval_and_a_mismatch_outside() -> (
    None
):
    """Ties from a transform give "not computable" in the interval only.

    A constructed column makes two raw values equal. The production leaf
    (raw, distinct ranks) differs from the dump value and is inside the
    tie-break interval. So the result is "not computable exactly: the
    transform created ties" (exit 2, no MISMATCH). The same leaf moved
    outside the interval is a MISMATCH (exit 1). A column without ties is
    compared exactly. The other three rows, without ties here, MATCH.

    Reference: the raw arrays of the test, ``scipy.stats.spearmanr`` of the raw
    proxy against the oracle (as production), and the interval from
    ``spearman_tiebreak_interval``.
    """
    d, res, raw, truth = tie_world(collapse=True)
    leaf = res["H1d"]["rows"]["nhat"]["spearman"]
    dump_value = float(
        sps.spearmanr(d["core/profile"][:, 0, 3], truth).statistic
    )
    lo, hi = rd.spearman_tiebreak_interval(d["core/profile"][:, 0, 3], truth)
    assert dump_value != leaf and lo <= leaf <= hi and lo < hi
    rep = run_h1d(d, res)
    assert rep.exit_code() == 2 and not rep.defects
    assert any(
        "H1d nhat Spearman" in x
        and "not computable exactly: the transform created ties" in x
        and f"[{lo:.9f}, {hi:.9f}]" in x
        for x in rep.incomplete
    )
    assert (
        sum(": MATCH" in line for line in rep.lines) >= 7
    )  # three rows and the exclusion counts
    outside = {
        "H1d": {
            "rows": {
                **res["H1d"]["rows"],
                "nhat": {**res["H1d"]["rows"]["nhat"], "spearman": hi + 1e-3},
            }
        }
    }
    rep = run_h1d(d, outside)
    assert (
        rep.exit_code() == 1
        and len(rep.defects) == 1
        and "H1d nhat Spearman" in rep.defects[0]
    )
    assert not rep.incomplete
    d2, res2, _, _ = tie_world(
        collapse=False
    )  # no ties: the exact reproduction
    rep = run_h1d(d2, res2)
    assert rep.exit_code() == 0 and not rep.defects and not rep.incomplete
    res2["H1d"]["rows"]["nhat"]["spearman"] += 1e-6
    rep = run_h1d(d2, res2)
    assert rep.exit_code() == 1 and "H1d nhat Spearman" in rep.defects[0]


# The block-sensitive label and the governing D2 reading.
STEP = np.concatenate([np.ones(20), -np.ones(20)])
"""Step series of n = 40: +1 for 20 states, then -1 for 20.

Its V*(5) and V*(10) have closed forms, worked by hand below.
"""
STEP_V5, STEP_V10 = 164.0 / 36.0, 244.0 / 31.0
"""Hand count of the step series' block variances. The mean is 0.

* b = 5: 36 windows; 16 all-plus (mean 1), 16 all-minus (-1) and the four
  transitional ones with means +-0.6, +-0.2. The sum of squares is 32 + 2 (0.36
  + 0.04) = 32.8, so V* = 5 x 32.8/36.
* b = 10: 31 windows; 11 + 11 with mean +-1 and nine transitional ones with
  means 0.8, 0.6, 0.4, 0.2, 0, -0.2, ... The sum is 22 + 2.4 = 24.4, so V* = 10
  x 24.4/31.
"""
STEP_FACTOR = math.sqrt(STEP_V10 / STEP_V5)
"""Widening factor sqrt(V*(10)/V*(5)) = sqrt(8784/5084) = 1.31445..."""


def step_context(tree: dict) -> rd.Context:
    """Make a context with an empty dump, for the block-sensitivity tests."""
    return rd.Context(
        "lorenz63",
        rd.Dump({}, "mem"),
        tree,
        dict(CFG),
        rd.Report(),
        rd.TOOL_SEED,
        rd.DEFAULT_RESAMPLES,
        rd.DEFAULT_PERMUTATIONS,
    )


F = STEP_FACTOR
SENSITIVITY_CASES = [
    # (criterion, part, results tree as the package writes it, n_states,
    # recorded verdict, hand-worked widened interval, widened verdict)
    (
        "H3c",
        "",
        {"H3c": {"A5_over_A4_mse": 1.0, "ci": [0.9, 1.04], "verdict": "pass"}},
        100,
        "pass",
        (1.0 - 0.1 * F, 1.0 + 0.04 * F),
        "inconclusive",
    ),  # hi 1.05258 > 1.05 (upper < 1.05)
    (
        "H3c",
        "",
        {"H3c": {"A5_over_A4_mse": 1.0, "ci": [0.9, 1.035], "verdict": "pass"}},
        100,
        "pass",
        (1.0 - 0.1 * F, 1.0 + 0.035 * F),
        "pass",
    ),  # hi 1.04601 < 1.05
    (
        "H3c",
        "",
        {"H3c": {"A5_over_A4_mse": 1.2, "ci": [1.06, 1.4], "verdict": "fail"}},
        100,
        "fail",
        (1.2 - 0.14 * F, 1.2 + 0.2 * F),
        "inconclusive",
    ),  # lo 1.01598 < 1.05: fail -> inconclusive
    (
        "H3c",
        "",
        {
            "H3c": {
                "A5_over_A4_mse": 1.0,
                "ci": [0.9, 1.04],
                "verdict": "inconclusive",
            }
        },
        30,
        "inconclusive",
        (1.0 - 0.1 * F, 1.0 + 0.04 * F),
        "inconclusive",
    ),  # n_states < 50: never changes
    (
        "H2a(i)",
        "",
        {
            "H2a": {
                "median_range": 0.08,
                "range_ci": [0.06, 0.097],
                "part_i_verdict": "pass",
            }
        },
        100,
        "pass",
        (0.08 - 0.02 * F, 0.08 + 0.017 * F),
        "inconclusive",
    ),  # hi 0.10234 >= 0.1
    (
        "H2a(ii)",
        "zero",
        {
            "H2a": {
                "part_ii": {
                    "zero": {
                        "partial_corr": 0.0,
                        "ci": [-0.08, 0.08],
                        "verdict": "pass",
                    }
                }
            }
        },
        100,
        "pass",
        (-0.08 * F, 0.08 * F),
        "inconclusive",
    ),  # +-0.10516 leaves (-0.1, 0.1)
    (
        "H2a(ii)",
        "interior",
        {
            "H2a": {
                "part_ii": {
                    "interior": {
                        "partial_corr": 0.0,
                        "ci": [-0.1, 0.1],
                        "verdict": "inconclusive",
                    }
                }
            }
        },
        100,
        "inconclusive",
        (-0.1 * F, 0.1 * F),
        "inconclusive",
    ),  # the band is open: (-0.1, 0.1) is not inside
    (
        "H2b(i)",
        "",
        {
            "H2b": {
                "noise": {
                    "mean_state_spearman": 0.2,
                    "ci": [0.04, 0.3],
                    "verdict": "pass",
                }
            }
        },
        100,
        "pass",
        (0.2 - 0.16 * F, 0.2 + 0.1 * F),
        "inconclusive",
    ),  # lo -0.01031 <= 0
    (
        "H2b(ii)",
        "",
        {
            "H2b": {
                "library_change": {
                    "mean_change": 0.2,
                    "ci": [0.1, 0.3],
                    "verdict": "pass",
                }
            }
        },
        100,
        "pass",
        (0.2 - 0.1 * F, 0.2 + 0.1 * F),
        "pass",
    ),  # lo 0.06856 > 0
    (
        "H1a",
        "rho=0.02",
        {
            "H1a": {
                "by_noise": {
                    "0.02": {
                        "ratio": 1.0,
                        "ratio_ci": [0.8, 1.2],
                        "verdict": "pass",
                    }
                }
            }
        },
        100,
        "pass",
        (1.0 - 0.2 * F, 1.0 + 0.2 * F),
        "inconclusive",
    ),  # lo 0.73711 < 0.75
    (
        "H1a",
        "rho=0.01",
        {
            "H1a": {
                "by_noise": {
                    "0.01": {
                        "ratio": 1.0,
                        "ratio_ci": [0.75, 1.25],
                        "verdict": "pass",
                    }
                }
            }
        },
        100,
        "pass",
        (1.0 - 0.25 * F, 1.0 + 0.25 * F),
        "inconclusive",
    ),  # the band is closed: [0.75, 1.25] passes
]


def test_wu0003_8d_hand_worked_block_variances_of_the_step_series() -> None:
    """The tool gives the closed-form V*(5) and V*(10) of the step series.

    The widening factor is sqrt(8784/5084).

    Reference: the window counts in the docstring of ``STEP_V5`` (rational
    numbers, counted by hand). Tolerance: relative 1e-12, since 36 or 31 window
    means are summed and the round-off is about 1e-15.
    """
    assert rd.block_variance(STEP, 5) == pytest.approx(STEP_V5, rel=1e-12)
    assert rd.block_variance(STEP, 10) == pytest.approx(STEP_V10, rel=1e-12)
    assert STEP_FACTOR == pytest.approx(1.3144, abs=1e-4)


def test_wu0003_8d_widen_interval_is_the_hand_formula() -> None:
    """Each side of the interval is scaled about the point.

    Hand arithmetic: (1 - 2 x 0.3, 1 + 2 x 0.5) = (0.4, 2.0); a factor of 1 is
    the identity. Exact in float64 (two operations per bound), tolerance 1e-15.
    """
    lo, hi = rd.widen_interval(1.0, 0.7, 1.5, 2.0)
    assert (lo, hi) == (
        pytest.approx(0.4, abs=1e-15),
        pytest.approx(2.0, abs=1e-15),
    )
    assert rd.widen_interval(1.0, 0.7, 1.5, 1.0) == (
        pytest.approx(0.7, abs=1e-15),
        pytest.approx(1.5, abs=1e-15),
    )


@pytest.mark.parametrize(
    "criterion, part, tree, n_states, recorded, widened, wide_verdict",
    SENSITIVITY_CASES,
    ids=[
        f"{c[0]} {c[1]} {c[3]}-{c[6]}".replace("  ", " ")
        for c in SENSITIVITY_CASES
    ],
)
def test_wu0003_8d_block_sensitivity_matches_the_hand_worked_verdicts(
    criterion, part, tree, n_states, recorded, widened, wide_verdict
) -> None:
    """Check the widened bounds and verdicts of each criterion by hand.

    The verdict rules come from v3, section 2.

    Reference: the widening factor sqrt(V*(10)/V*(5)) = 1.31445 of the step
    series (closed form) and the verdict rules written out. H2a(i) passes if
    and only if hi < 0.1. H2a(ii) passes if and only if the interval is in
    the open band (-0.1, 0.1). H2b and H3c are one-sided (lo > 0, hi < 1.05).
    H1a passes inside the closed band [0.75, 1.25]. A verdict is fail if and
    only if the interval is fully outside. Fewer than 50 states is
    inconclusive. Each widened bound is at least 2e-4 from its edge, so the
    factor's round-off (1e-15) cannot change a verdict; bounds are compared at
    1e-12.
    """
    s = rd.Series("lorenz63", criterion, part, STEP, True, n_states)
    got = rd.block_sensitivity(step_context(tree), s)
    assert got["ratio10"] == pytest.approx(STEP_V10 / STEP_V5, rel=1e-12)
    assert got["factor"] == pytest.approx(STEP_FACTOR, rel=1e-12)
    assert got["verdict"] == recorded and got["widened_verdict"] == wide_verdict
    assert got["widened_interval"] == pytest.approx(list(widened), abs=1e-12)
    assert got["sensitive"] is (wide_verdict != recorded)


def test_wu0003_8d_a_ratio_below_one_does_not_shrink_the_interval() -> None:
    """A ratio below one does not make the interval smaller.

    The factor is sqrt(max(1, ratio)). The alternating series has V*(10) = 0
    (each even block sums to 0), so the factor is exactly 1, and the
    interval does not change.

    Reference: hand count. x = +1, -1, ... (n = 40): a block of 10 sums to 0 so
    V*(10) = 0; a block of 5 sums to +-1 so its means are +-0.2 (half each) and
    V*(5) = 5 x 0.04 = 0.2.
    """
    alt = np.tile([1.0, -1.0], 20)
    tree = {
        "H3c": {"A5_over_A4_mse": 1.0, "ci": [0.9, 1.04], "verdict": "pass"}
    }
    got = rd.block_sensitivity(
        step_context(tree), rd.Series("lorenz63", "H3c", "", alt, True, 100)
    )
    assert rd.block_variance(alt, 5) == pytest.approx(0.2, abs=1e-15)
    assert (
        got["ratio10"] == pytest.approx(0.0, abs=1e-12) and got["factor"] == 1.0
    )
    assert got["widened_interval"] == [0.9, 1.04] and got["sensitive"] is False


@pytest.mark.parametrize(
    "change, message",
    [
        (
            lambda t: t["H3c"].pop("verdict"),
            "results leaf H3c/verdict is absent",
        ),
        (
            lambda t: t["H3c"].update(verdict="fail"),
            "differs from the recorded one",
        ),
        (lambda t: t["H3c"].update(A5_over_A4_mse=float("nan")), "not usable"),
        (lambda t: t["H3c"].update(ci=[1.2, 0.9]), "not usable"),
        (lambda t: t["H3c"].update(ci=["x", 1.0]), "not a number"),
    ],
    ids=[
        "leaf absent",
        "recorded verdict differs",
        "point NaN",
        "lower above upper",
        "not a number",
    ],
)
def test_wu0003_8d_missing_or_unusable_inputs_are_not_computable_never_skipped(
    change, message
) -> None:
    """Each input problem raises ``NotComputable`` with its reason.

    The constant series (V*(5) = 0) and a criterion without a verdict rule
    also raise.

    Reference: the specification above (a reason for each class of missing
    input).
    """
    tree = {
        "H3c": {"A5_over_A4_mse": 1.0, "ci": [0.9, 1.04], "verdict": "pass"}
    }
    change(tree)
    with pytest.raises(rd.NotComputable, match=message):
        rd.block_sensitivity(
            step_context(tree),
            rd.Series("lorenz63", "H3c", "", STEP, True, 100),
        )
    with pytest.raises(rd.NotComputable, match="V\\*\\(5\\) is not positive"):
        rd.block_sensitivity(
            step_context(SENSITIVITY_CASES[0][2]),
            rd.Series("lorenz63", "H3c", "", np.ones(40), True, 100),
        )
    with pytest.raises(rd.NotComputable, match="no verdict rule"):
        rd.block_sensitivity(
            step_context({}),
            rd.Series("lorenz63", "H2c", "A4-A2", STEP, False, 100),
        )


def test_wu0003_8d_the_verdict_bands_are_the_production_ones() -> None:
    """The copies of the verdict bands in the tool equal those of the package.

    The package constants are in ``lpcstudy.analysis``.

    Reference: the module constants themselves (the production source of the
    bands); the closed or open edges are exercised by the hand-worked cases
    above.
    """
    from lpcstudy.h1 import H1A_BAND
    from lpcstudy.h2 import H2A_PARTIAL_BAND, H2A_RANGE_BAND
    from lpcstudy.h3 import H3C_BOUND

    assert rd.VERDICT_RULES["H2a(i)"][0] == tuple(H2A_RANGE_BAND)
    assert rd.VERDICT_RULES["H2a(ii)"][0] == tuple(H2A_PARTIAL_BAND)
    assert rd.VERDICT_RULES["H3c"][0] == (-math.inf, H3C_BOUND)
    assert rd.VERDICT_RULES["H1a"][0] == tuple(H1A_BAND)
    assert (
        rd.VERDICT_RULES["H2b(i)"][0]
        == rd.VERDICT_RULES["H2b(ii)"][0]
        == (0.0, math.inf)
    )


def stub_sensitivity(monkeypatch, sensitive: bool | None) -> None:
    """Replace the per-part computation with a fixed result.

    The result is sensitive, not sensitive, or not computable (None).
    """

    def stub(ctx, s):
        """Replace ``block_sensitivity``: return a fixed row or raise."""
        if sensitive is None:
            raise rd.NotComputable("simulated missing input")
        return {
            "point": 0.0,
            "interval": [-1.0, 1.0],
            "ratio10": 1.2,
            "factor": 1.1,
            "verdict": "pass",
            "widened_interval": [-1.1, 1.1],
            "widened_verdict": "inconclusive" if sensitive else "pass",
            "sensitive": sensitive,
            "reason": None,
        }

    monkeypatch.setattr(rd, "block_sensitivity", stub)


def test_wu0003_8d_the_label_is_counted_printed_and_has_no_effect_on_the_exit_code(
    monkeypatch,
) -> None:
    """The block-sensitive label is counted and printed, with no exit effect.

    The report prints a BLOCK-SENSITIVE part, a part that is not block
    sensitive and a part that is not computable. It counts each in the
    section summary, the run-level line and the JSON data. None of them adds
    to ``rep.incomplete`` or ``rep.defects``, so the exit code stays.

    Reference: the specification (informational label); the counts are the
    number of primary series of the world, read from ``series_log`` of a run
    without the stub.
    """
    d, res, _ = build_world(rng_for("world"))
    quiet_d2(monkeypatch)
    baseline = d1_d2_report(d, res)
    n_primary = sum(e["primary"] for e in baseline.series_log)
    assert n_primary >= 6
    for state, word in (
        (True, "BLOCK-SENSITIVE"),
        (False, "not block-sensitive"),
        (None, "block sensitivity not computable: simulated missing input"),
    ):
        stub_sensitivity(monkeypatch, state)
        rep = d1_d2_report(d, res)
        text = "\n".join(rep.lines)
        assert (
            rep.incomplete == baseline.incomplete
            and rep.defects == baseline.defects
        )
        assert rep.exit_code() == baseline.exit_code()
        assert text.count(word) >= n_primary
        data = rep.data["lorenz63"]["block_sensitivity"]
        assert data["exit_code_effect"] == "none"
        assert (
            len(data["sensitive_parts"]),
            data["n_computable"],
            data["n_not_computable"],
        ) == (
            (n_primary, n_primary, 0)
            if state
            else (0, n_primary, 0) if state is False else (0, 0, n_primary)
        )
        rd.run_level_lines(rep)
        run = rep.data["run_level"]["block_sensitive"]
        assert (
            len(run["parts"]),
            run["n_computable"],
            run["n_not_computable"],
        ) == (
            len(data["sensitive_parts"]),
            data["n_computable"],
            data["n_not_computable"],
        )
        assert rep.exit_code() == baseline.exit_code()


def test_wu0003_8d_a_primary_part_without_a_series_is_counted_not_computable_in_the_label(
    monkeypatch,
) -> None:
    """A primary part without a series is not computable in the label.

    Without ``core/state_mse/A5`` the tool cannot build H3c. The label rows
    list "H3c" as not computable, with the reason "no influence series",
    beside the computed rows. The only entry in ``rep.incomplete`` is the one
    that the missing series already made.

    Reference: the same world with and without the array, as in the D2
    owner-flag test.
    """
    d, res, _ = build_world(rng_for("world"))
    quiet_d2(monkeypatch)
    stub_sensitivity(monkeypatch, False)
    full = d1_d2_report(d, res)
    gap = d1_d2_report(
        {k: v for k, v in d.items() if k != "core/state_mse/A5"}, res
    )
    data = gap.data["lorenz63"]["block_sensitivity"]
    assert (
        data["not_computable_parts"] == ["H3c"]
        and data["n_not_computable"] == 1
    )
    assert (
        data["n_computable"]
        == full.data["lorenz63"]["block_sensitivity"]["n_computable"] - 1
    )
    assert "H3c" in data["rows"] and data["rows"]["H3c"]["sensitive"] is None
    assert all("block" not in x for x in gap.incomplete)


def test_wu0003_8d_of3_the_pooled_permutation_reading_governs_the_d2_headline(
    monkeypatch,
) -> None:
    """The pooled permutation reading governs the D2 headline.

    The headline "block length 5 is a design question" fires if and only if
    the pooled permutation reading fires. The "A5 rule" and beta5 print as
    information and decide nothing.

    Reference: the owner ruling. See DEC-0030 item 8 (block-length rulings) in
    docs/agent/records/decisions.md. Four states of the three readings and
    their expected wording: permutation fires with the others quiet;
    permutation quiet with A5 and beta5 firing on every primary series;
    permutation not computable (A5 firing); all quiet (the wording of the D2
    owner-flag test). ``--json``: ``D2_design_question`` follows the governing
    reading (True, False, None) and ``D2_any_reading_fired`` keeps the old
    meaning.
    """
    d, res, _ = build_world(rng_for("world"))

    def flag_of(rep: rd.Report) -> str:
        """Return the D2 owner-flag line of a report."""
        return [x for x in rep.lines if "D2 owner flag" in x][0]

    quiet_d2(monkeypatch)
    n = sum(e["primary"] for e in d1_d2_report(d, res).series_log)
    monkeypatch.setattr(
        rd,
        "_permutation_reading",
        lambda ctx, prim: {"fires": True, "n_series": len(prim)},
    )
    rep = d1_d2_report(d, res)
    assert (
        "block length 5 is a design question (the pooled permutation reading "
        "fired; it governs, "
        f"OF-3; the A5 rule and beta5 are information, not governing: A5 rule "
        f"fired on 0 of {n} "
        f"primary series, beta5 on 0 of {n})"
    ) in flag_of(rep)
    data = rep.data["lorenz63"]
    assert (
        data["D2_design_question"] is True
        and data["D2_any_reading_fired"] is True
    )
    assert data["D2_governing_reading"] == "pooled permutation (OF-3)"

    monkeypatch.setattr(
        rd,
        "_permutation_reading",
        lambda ctx, prim: {"fires": False, "n_series": len(prim)},
    )
    monkeypatch.setattr(
        rd,
        "variance_summary",
        lambda v, _f=rd.variance_summary: {**_f(v), "fires": True},
    )
    real_beta = rd.beta_reading
    monkeypatch.setattr(
        rd,
        "beta_reading",
        lambda lags, n: {**real_beta(lags, n), "fires": True},
    )
    rep = d1_d2_report(d, res)
    assert (
        f"lorenz63: no design question on the governing reading (the pooled "
        "permutation did not "
        f"fire); information, not governing: A5 rule fired on {n} of {n} "
        "primary series, beta5 on "
        f"{n} of {n}"
    ) in flag_of(rep)
    assert "is a design question" not in flag_of(rep)
    data = rep.data["lorenz63"]
    assert (
        data["D2_design_question"] is False
        and data["D2_any_reading_fired"] is True
    )

    def broken(ctx, prim):
        """Replace the permutation reading with one that is not computable."""
        raise rd.NotComputable("simulated")

    monkeypatch.setattr(rd, "_permutation_reading", broken)
    rep = d1_d2_report(d, res)
    assert (
        "not determined (the governing pooled permutation reading was not "
        "computed; information, "
        "not governing: A5 rule fired on"
    ) in flag_of(rep)
    assert "not computed: lorenz63 permutation null" in flag_of(rep)
    assert (
        rep.data["lorenz63"]["D2_design_question"] is None
        and rep.exit_code() == 2
    )

    quiet_d2(monkeypatch)
    assert flag_of(d1_d2_report(d, res)).endswith("lorenz63: no reading fired")


def test_wu0003_8d_the_run_level_governing_line_reads_the_permutation_per_system() -> (
    None
):
    """The run-level governing line and its data.

    Reference: hand cases of the specification of the line. (a) The values of
    the first rehearsal run in the analysis note (p = 0.86, 0.18, 0.41, none
    fired): "fired on 0 of 3", smallest p 0.1800, "design question: no". (b)
    one system fired, one not computed: "YES ... (lorenz63)", "1 of 1", the
    other named. (c) nothing computed: "not determined".
    """

    def line_of(perms: dict) -> tuple[str, dict]:
        """Return the governing line and its data for the permutation results.

        The results are for each system.
        """
        rep = rd.Report()
        rep.data["run_level"] = {}
        for system, perm in perms.items():
            rep.data[system] = {"D2_permutation": perm}
        rd.governing_line(rep)
        return rep.lines[-1], rep.data["run_level"]["d2_governing"]

    quiet = lambda p: {"fires": False, "p": p}  # noqa: E731
    text, data = line_of(
        {"lorenz63": quiet(0.86), "rossler": quiet(0.18), "chua": quiet(0.41)}
    )
    assert (
        "fired on 0 of 3 computed system(s), smallest one-sided p 0.1800"
        in text
    )
    assert text.endswith("block length 5 is a design question: no")
    assert (
        data["design_question"] is False
        and data["smallest_p"] == 0.18
        and data["fired_systems"] == []
    )
    text, data = line_of(
        {"lorenz63": {"fires": True, "p": 0.004}, "rossler": None}
    )
    assert (
        "fired on 1 of 1 computed system(s), smallest one-sided p 0.0040"
        in text
    )
    assert (
        "design question: YES, block length 5 is a design question (lorenz63)"
        in text
    )
    assert text.endswith("; not computed: rossler")
    assert data["design_question"] is True and data["not_computed_systems"] == [
        "rossler"
    ]
    text, data = line_of({"lorenz63": None})
    assert (
        "design question: not determined (no system had a pooled permutation "
        "reading)" in text
    )
    assert data["design_question"] is None and data["smallest_p"] is None


def test_wu0003_8d_the_run_level_block_sensitive_line_names_parts_and_gaps() -> (
    None
):
    """The run-level label line lists the labeled parts and the not-computable
    ones.

    Reference: hand cases (the first rehearsal run in the analysis note: one
    part labeled, "rossler
    H1a rho=0.02"; here with 24 entries, one of them not computable).
    """
    rep = rd.Report()
    rep.data["run_level"] = {}
    rows: dict = {"rossler": {}, "chua": {}}
    for i in range(24):
        system = "chua" if i == 23 else "rossler"
        name = "H1a rho=0.02" if i == 5 else f"p{i}"
        rows[system][name] = {
            "sensitive": None if i == 23 else (i == 5),
            "reason": "x",
        }
    for system, part_rows in rows.items():
        rep.data[system] = {"block_sensitivity": {"rows": part_rows}}
    rd.block_sensitive_line(rep)
    assert (
        "1 of 23 computable primary parts: rossler H1a rho=0.02; not "
        "computable: 1: chua p23" in rep.lines[-1]
    )
    assert "no effect on the exit code" in rep.lines[-1]
    assert rep.data["run_level"]["block_sensitive"] == {
        "parts": ["rossler H1a rho=0.02"],
        "n_computable": 23,
        "n_not_computable": 1,
        "not_computable_parts": ["chua p23"],
        "exit_code_effect": "none",
    }


# Edge cases of the block-sensitive label.
def test_wu0003_8d_r1_a_point_outside_its_interval_is_not_computable_not_a_label() -> (
    None
):
    """A point outside its interval is not computable, and gets no label.

    The H1a point is 0.70 with the recorded interval [0.749, 1.10]
    (inconclusive: 0.749 < 0.75). To scale the sides about the point by f =
    1.31445 gives [0.76441, 1.22578], which PASSES the closed band [0.75,
    1.25]. Thus the widening would "improve" the verdict. The part is not
    computable (counted, printed, no exit effect) and no BLOCK-SENSITIVE label
    is raised.

    Reference: hand arithmetic. lower' = 0.70 + f x 0.049 = 0.76441, upper' =
    0.70 + f x 0.40 = 1.22578; both strictly inside [0.75, 1.25] by more than
    0.014, far above round-off (1e-15).
    """
    tree = {
        "H1a": {
            "by_noise": {
                "0.01": {
                    "ratio": 0.70,
                    "ratio_ci": [0.749, 1.10],
                    "verdict": "inconclusive",
                }
            }
        }
    }
    lo, hi = rd.widen_interval(0.70, 0.749, 1.10, STEP_FACTOR)
    assert lo == pytest.approx(
        0.70 + STEP_FACTOR * 0.049, abs=1e-12
    ) and lo == pytest.approx(0.76441, abs=1e-5)
    assert hi == pytest.approx(1.22578, abs=1e-5)
    assert (
        rd.criterion_verdict(
            0.70, lo, hi, *rd.VERDICT_RULES["H1a"], n_states=100
        )[0]
        == "pass"
    )
    s = rd.Series("lorenz63", "H1a", "rho=0.01", STEP, True, 100)
    ctx = step_context(tree)
    with pytest.raises(rd.NotComputable, match="lies outside its interval"):
        rd.block_sensitivity(ctx, s)
    rd._block_sensitivity_lines(ctx, [s])
    rep = ctx.rep
    text = "\n".join(rep.lines)
    assert (
        "block sensitivity not computable: the point estimate 0.7 lies outside "
        "its interval" in text
    )
    assert (
        "BLOCK-SENSITIVE parts" not in text
        and "0 of 0 computable primary parts; not computable: 1" in text
    )
    assert not rep.incomplete and not rep.defects and rep.exit_code() == 0
    data = rep.data["lorenz63"]["block_sensitivity"]
    assert data["sensitive_parts"] == [] and data["not_computable_parts"] == [
        "H1a rho=0.01"
    ]


@pytest.mark.parametrize(
    "criterion, tree, widened",
    [
        (
            "H3c",
            {
                "H3c": {
                    "A5_over_A4_mse": 1.0,
                    "ci": [0.9, math.inf],
                    "verdict": "inconclusive",
                }
            },
            (1.0 - 0.1 * STEP_FACTOR, math.inf),
        ),
        (
            "H2b(i)",
            {
                "H2b": {
                    "noise": {
                        "mean_state_spearman": 0.2,
                        "ci": [-math.inf, 0.3],
                        "verdict": "inconclusive",
                    }
                }
            },
            (-math.inf, 0.2 + 0.1 * STEP_FACTOR),
        ),
    ],
    ids=["upper bound infinite", "lower bound infinite"],
)
def test_wu0003_8d_r1_an_infinite_bound_stays_infinite_and_inconclusive(
    criterion, tree, widened
) -> None:
    """An infinite bound stays infinite, and the verdict stays inconclusive.

    By the failure rule, failed resamples put an infinite bound in the
    interval. See DEC-0008 A3 (verdict guards) in
    docs/agent/records/decisions.md. The baseline is inconclusive. The infinite
    bound stays infinite after the widening, the finite bound moves by f, and
    the tool labels nothing.

    Reference: hand arithmetic (H3c [0.9, inf] -> [1 - 0.1 f, inf]; H2b(i)
    [-inf, 0.3] -> [-inf, 0.2 + 0.1 f]); no finite bound crosses an edge that
    matters, since the other side is infinite.
    """
    s = rd.Series("lorenz63", criterion, "", STEP, True, 100)
    got = rd.block_sensitivity(step_context(tree), s)
    assert (
        got["verdict"] == "inconclusive"
        and got["widened_verdict"] == "inconclusive"
    )
    assert got["sensitive"] is False
    assert got["widened_interval"] == pytest.approx(list(widened), abs=1e-12)


def test_wu0003_8d_r1_a_widened_verdict_that_is_not_baseline_or_inconclusive_is_not_computable(
    monkeypatch,
) -> None:
    """A widened verdict that is not the baseline or inconclusive is refused.

    The code checks the invariant "widened verdict is the baseline or
    inconclusive". A rule that gives a different verdict for the widened
    interval (simulated: pass at the baseline, fail after) is not
    computable, never a label.

    Reference: the specification (more variance cannot flip pass to fail); the
    simulation replaces ``criterion_verdict`` by a function that answers "pass"
    and then "fail".
    """
    answers = iter([("pass", None), ("fail", None)])
    monkeypatch.setattr(rd, "criterion_verdict", lambda *a, **k: next(answers))
    tree = {
        "H3c": {"A5_over_A4_mse": 1.0, "ci": [0.9, 1.04], "verdict": "pass"}
    }
    with pytest.raises(
        rd.NotComputable,
        match="neither the baseline \\(pass\\) nor inconclusive",
    ):
        rd.block_sensitivity(
            step_context(tree),
            rd.Series("lorenz63", "H3c", "", STEP, True, 100),
        )
