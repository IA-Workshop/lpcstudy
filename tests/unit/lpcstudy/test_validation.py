"""Tests of V7 (estimator efficiency), the validation gate and the P2(c) check.

Why these tests exist
---------------------
Before the study trusts its real results, it must pass a *validation gate*:
a short list of checks (V1, V2, V4, V5, V6 and V7) that show that the
estimators and numerical methods work. V7 asks if the state estimator is
*efficient*, that is, if it reaches the Cramer-Rao scaling. The Cramer-Rao
bound is the smallest error that an unbiased estimator can reach. For each
state, the estimation error ``delta`` should be close to ``rho * nu``: the
noise level ``rho`` (a fraction of sigma_x) times the oracle factor ``nu`` of
the state. The ratio ``delta / (rho * nu)`` is the *efficiency*
(dimensionless). V7 passes if and only if two conditions hold:

* the median efficiency is in the closed band [0.9, 1.1] at every noise
  level;
* the median log-log slope of ``delta`` against ``rho`` is in [0.9, 1.1],
  because the error should grow in proportion to the noise.

``estimator_efficiency.v7_efficiency`` computes this from arrays.
``v7_noise_scaling`` only takes the arrays from the result cells of the
study and calls it. ``gate_status`` combines V7 with the other checks into
the flag ``gate_pass``. The file also tests ``check_cp_horizon`` and the
check of Theorem P2(c), a bound on the noise sensitivity of the analog
retrieval (docs/study/proposal_and_methods_v3.md (v3)). Those tests give
their references where they appear.

How the V7 tests get their references
-------------------------------------
Every V7 input is built as an exact product,
``delta = c * rho * nu * (power law)``, so the right answer is known by hand
or comes from an expression independent of the code under test
(``np.polyfit``, ``np.median``, ``1.1 ** 0.2``).

Common value tolerance: ``abs 1e-12``. The ratios and the ordinary
least-squares (OLS) fit use at most 4 noise levels and values of size at
most 6. So they lose at most about 1e-14 to round-off. The measured
round-off is 2e-16 for 4 levels and 8e-15 for the two close levels. Every
decision margin below is at least 1e-4, far above that. The bootstrap
interval (a spread from resampling) is only reported. It enters no
assertion, except where every state is identical, which gives an interval
of zero width.
"""

from __future__ import annotations

import dataclasses
from types import SimpleNamespace

import numpy as np
import pytest
from scipy import integrate, special
from scipy.spatial import cKDTree

from lpc.forecast.analog import AnalogLibrary, retrieval_spread
from lpcstudy.config import SMOKE
from lpcstudy.validation.error_bound import (
    P2C_KAPPA,
    UNIT_ROUNDOFF,
    check_p2_bound,
    chi_tail_moment,
    p2_bound_population,
    p2_bound_summary,
    p2_bound_terms,
    pool_terms,
)
from lpcstudy.validation.estimator_efficiency import (
    v7_efficiency,
    v7_noise_scaling,
)
from lpcstudy.validation.gate import gate_status

CONFIG = dataclasses.replace(SMOKE, bootstrap_resamples=40)
LEVELS = np.array([0.005, 0.01, 0.02, 0.05])
NU11 = 2.0 ** (
    (np.arange(11) - 5) / 2.0
)  # distinct, geometric: median / mean = 0.582
TOL = 1e-12
SYSTEM = "lorenz63"  # the system label of the V7 bootstrap generators


def _exact(
    levels: np.ndarray, nu: np.ndarray, factor: float = 1.0
) -> np.ndarray:
    """Build exact test errors ``delta_i(rho) = factor * rho * nu_i``.

    The result has shape (n_states, n_levels). With ``factor = 1`` every
    state has efficiency exactly 1. Any other ``factor`` is the efficiency.
    """
    return factor * levels[None, :] * nu[:, None]


def test_v7_passes_at_unit_efficiency_and_fails_at_085() -> None:
    """V7 passes at efficiency 1 and fails at 0.85, with the slope still 1.

    Reference: the V7 acceptance rule of ROADMAP.md and exact products. With
    delta = c * rho * nu_i, every efficiency equals c, and ln(delta) has slope
    exactly 1 against ln(rho). A variant that divided by the mean of nu instead
    of each state's own nu would give median(nu) / mean(nu) = 0.5824 here (a
    hand value, also computed below). That is outside the band, so the test is
    not vacuous: only the per-state oracle nu gives 1.

    Tolerance: abs 1e-12. The module docstring gives the round-off, about
    1e-14. The decision margins are 0.05 and 0.15, far larger.
    """
    out = v7_efficiency(LEVELS, _exact(LEVELS, NU11), NU11, CONFIG, SYSTEM)
    assert out["pass"] is True and out["slope_pass"] is True
    assert out["n_states"] == 11 and out["n_nonfinite"] == 0
    assert out["median_slope"] == pytest.approx(1.0, abs=TOL)
    assert out["ci"] == pytest.approx(
        [1.0, 1.0], abs=TOL
    )  # identical slopes: zero width
    assert set(out["efficiency_median_by_noise"]) == {
        "0.005",
        "0.01",
        "0.02",
        "0.05",
    }
    for key, value in out["efficiency_median_by_noise"].items():
        assert value == pytest.approx(1.0, abs=TOL), key
        assert out["efficiency_pass_by_noise"][key] is True
        assert out["efficiency_ci_by_noise"][key] == pytest.approx(
            [1.0, 1.0], abs=TOL
        )

    mean_variant = np.median(NU11) / np.mean(NU11)
    assert (
        mean_variant == pytest.approx(0.5824, abs=1e-4)
        and not 0.9 <= mean_variant <= 1.1
    )

    low = v7_efficiency(
        LEVELS, _exact(LEVELS, NU11, 0.85), NU11, CONFIG, SYSTEM
    )
    assert (
        low["median_slope"] == pytest.approx(1.0, abs=TOL)
        and low["slope_pass"] is True
    )
    for value in low["efficiency_median_by_noise"].values():
        assert value == pytest.approx(0.85, abs=TOL)
    assert not any(low["efficiency_pass_by_noise"].values())
    assert low["pass"] is False


def test_v7_slope_band_is_part_of_pass() -> None:
    """A slope outside [0.9, 1.1] fails V7 even if every efficiency passes.

    The slope band is part of the pass rule, not decoration. See DEC-0008
    A2 (ROADMAP wording) in docs/agent/records/decisions.md.

    Reference: two close noise levels (0.01 and 0.011) and
    delta = nu_i * rho * (rho / 0.01)^b. Then
    ln(delta) = ln(nu) + ln(rho) + b * (ln(rho) - ln(0.01)) has slope exactly
    1 + b, and the efficiencies are 1 (at 0.01) and 1.1^b (at 0.011).
    For b = 0.2 the slope is 1.2 (outside the band) while the efficiency
    1.1^0.2 = 1.019245 is inside. For b = 0.05 the slope 1.05 is inside and
    the efficiency is 1.004777.

    Tolerance: abs 1e-12 against the independent expression ``1.1 ** b``
    (round-off level). Abs 1e-6 against the hand values, which are rounded
    to six digits.
    """
    levels = np.array([0.01, 0.011])
    for b, slope_ok in ((0.2, False), (0.05, True)):
        deltas = _exact(levels, NU11) * (levels[None, :] / 0.01) ** b
        out = v7_efficiency(levels, deltas, NU11, CONFIG, SYSTEM)
        assert out["median_slope"] == pytest.approx(1.0 + b, abs=TOL)
        assert out["slope_pass"] is slope_ok
        assert out["efficiency_median_by_noise"]["0.011"] == pytest.approx(
            1.1**b, abs=TOL
        )
        assert all(out["efficiency_pass_by_noise"].values())
        assert out["pass"] is slope_ok
    hand = {0.2: 1.019245, 0.05: 1.004777}
    for b, value in hand.items():
        assert 1.1**b == pytest.approx(value, abs=1e-6)


def test_v7_holds_at_every_noise_level() -> None:
    """One bad noise level fails V7, although the slope and pooled median pass.

    The rule says "at every rho", so a single failing level must be enough.

    Reference: delta = rho * nu_i except that it is multiplied by 1.15 at
    rho = 0.05. The efficiency at 0.05 is then 1.15 (fails). The other three
    levels have efficiency 1. The slope, by hand: let x = ln(rho) and
    d = x - mean(x). Then sum of d^2 = 2.903624 and d_4 = 1.207078, so the
    slope is 1 + ln(1.15) * d_4 / sum(d^2) =
    1 + 0.139762 * 1.207078 / 2.903624 = 1.0581011, inside the band.
    ``np.polyfit`` is the independent least-squares fit. The pooled median
    over all (state, rho) pairs is 1, because three quarters of the entries
    equal 1, so a pooled rule would wrongly pass.

    Tolerance: abs 1e-12 against ``np.polyfit`` (round-off level). Abs 1e-7
    against the hand slope, which is rounded to eight digits.
    """
    deltas = _exact(LEVELS, NU11)
    deltas[:, 3] *= 1.15
    out = v7_efficiency(LEVELS, deltas, NU11, CONFIG, SYSTEM)
    eff = out["efficiency_median_by_noise"]
    assert eff["0.05"] == pytest.approx(1.15, abs=TOL)
    for key in ("0.005", "0.01", "0.02"):
        assert eff[key] == pytest.approx(1.0, abs=TOL)
    assert out["efficiency_pass_by_noise"] == {
        "0.005": True,
        "0.01": True,
        "0.02": True,
        "0.05": False,
    }
    polyfit = np.polyfit(np.log(LEVELS), np.log(deltas[0]), 1)[0]
    assert out["median_slope"] == pytest.approx(polyfit, abs=TOL)
    assert out["median_slope"] == pytest.approx(1.0581011, abs=1e-7)
    assert out["slope_pass"] is True
    pooled = np.median(deltas / (LEVELS[None, :] * NU11[:, None]))
    assert pooled == pytest.approx(1.0, abs=TOL) and 0.9 <= pooled <= 1.1
    assert out["pass"] is False


def test_v7_uses_medians_over_states_not_means_or_ratios_of_medians() -> None:
    """Make sure that the efficiency is the median of the state ratios.

    It is not a mean, and not a ratio of medians.

    The slope is likewise the median of the per-state least-squares slopes.
    Three tempting but wrong summaries would give different answers, and the
    test is built so that they do.

    Reference, efficiency part: 5 states with efficiencies
    (0.80, 0.95, 1.0, 1.05, 2.0) and nu = (2, 4, 0.5, 1, 8) at both levels.
    The median of the ratios is 1.0 (passes). The mean of the ratios is 1.16
    (would fail). The ratio of medians would be median(delta) / median(nu):
    delta_i = (1.6, 3.8, 0.5, 1.05, 16) times rho, so median(delta) = 1.6 rho,
    and median(nu) = 2, giving 0.80 (would fail).

    Reference, slope part: levels (0.01, 0.02) and
    delta = nu * rho * (rho / 0.01)^b_i with b = (-0.5, 0, 0.05, 0.1, 3). The
    per-state slopes are 1 + b = (0.5, 1, 1.05, 1.1, 4). Their median 1.05
    passes, but their mean 1.53 would fail. The efficiencies at 0.02 are
    2^b = (0.7071, 1, 1.0353, 1.0718, 8), with median 2^0.05 = 1.0353.

    Tolerance: abs 1e-12 (round-off level). The decision margins are at
    least 0.05.
    """
    nu = np.array([2.0, 4.0, 0.5, 1.0, 8.0])
    eff = np.array([0.80, 0.95, 1.0, 1.05, 2.0])
    levels = np.array([0.01, 0.02])
    deltas = eff[:, None] * _exact(levels, nu)
    assert np.mean(eff) == pytest.approx(1.16, abs=TOL)
    assert np.median(deltas[:, 0] / levels[0]) / np.median(nu) == pytest.approx(
        0.80, abs=TOL
    )
    out = v7_efficiency(levels, deltas, nu, CONFIG, SYSTEM)
    assert out["efficiency_median_by_noise"]["0.01"] == pytest.approx(
        1.0, abs=TOL
    )
    assert out["efficiency_median_by_noise"]["0.02"] == pytest.approx(
        1.0, abs=TOL
    )
    assert out["pass"] is True

    exponents = np.array([-0.5, 0.0, 0.05, 0.1, 3.0])
    deltas = _exact(levels, nu) * (levels[None, :] / 0.01) ** exponents[:, None]
    out = v7_efficiency(levels, deltas, nu, CONFIG, SYSTEM)
    assert out["median_slope"] == pytest.approx(1.05, abs=TOL)
    assert np.mean(1.0 + exponents) == pytest.approx(1.53, abs=TOL)
    assert out["efficiency_median_by_noise"]["0.02"] == pytest.approx(
        2.0**0.05, abs=TOL
    )
    assert out["pass"] is True


def test_v7_band_is_closed_and_edges_are_sharp() -> None:
    """Make sure that 0.9001 and 1.0999 pass, and 0.8999 and 1.1001 fail.

    This is checked at every noise level, so the band edges are sharp on both
    sides.

    Reference: delta = c * rho * nu_i with c set to an edge (0.9 or 1.1)
    plus or minus 1e-4. The slope is then exactly 1. The margin 1e-4 is about
    twelve orders of magnitude above the round-off of the ratio (about
    1e-16), so the pass/fail decisions are exact and no tolerance is needed.
    """
    for factor, expected in (
        (1.0999, True),
        (0.9001, True),
        (1.1001, False),
        (0.8999, False),
    ):
        out = v7_efficiency(
            LEVELS, _exact(LEVELS, NU11, factor), NU11, CONFIG, SYSTEM
        )
        assert out["pass"] is expected, factor
        assert all(
            v is expected for v in out["efficiency_pass_by_noise"].values()
        ), factor
        assert out["slope_pass"] is True


def test_v7_band_edges_are_inside_exactly() -> None:
    """Make sure that an efficiency of exactly 1.1 or 0.9 passes (closed band).

    Reference: rule E0 of v3, and DEC-0008 A1 (boundary convention) in
    docs/agent/records/decisions.md. By that ruling, the band [0.9, 1.1]
    includes its end points. Noise levels are (0.25, 0.5) and nu = 1, and
    delta = c * rho with c the float64 number nearest to 1.1 (or 0.9).
    Multiplying by 0.25 or 0.5 is exact in binary arithmetic (a power of two
    only shifts the exponent), and so is dividing by rho * nu again. The
    ratio is therefore bit for bit the same number that the literal 1.1
    (or 0.9) means in the code's comparison, and the median of identical
    values is that number. A strict inequality in the code would fail this
    test.

    Tolerance: none, because the decisions are exact. The slope is 1 to
    about 1e-16, far from its edges.
    """
    levels = np.array([0.25, 0.5])
    nu = np.ones(5)
    for edge in (1.1, 0.9):
        deltas = edge * levels[None, :] * nu[:, None]
        assert np.all(
            deltas / (levels[None, :] * nu[:, None]) == edge
        )  # exact, by construction
        out = v7_efficiency(levels, deltas, nu, CONFIG, SYSTEM)
        assert list(out["efficiency_median_by_noise"].values()) == [
            edge,
            edge,
        ], edge
        assert all(out["efficiency_pass_by_noise"].values()), edge
        assert out["slope_pass"] is True and out["pass"] is True, edge


def test_v7_counts_non_finite_input_and_fails() -> None:
    """Make sure that bad input is counted and fails V7.

    Bad input is NaN, infinite or non-positive. The project rule is: never
    replace or drop bad values silently, but count them and report them. A NaN
    ("not a number") error, or a nu that is not finite and positive, must show
    up in ``n_nonfinite``.

    Reference: hand counts. One NaN delta in state 2 gives ``n_nonfinite`` 1.
    With nu_5 = -1 as well, the count is 2 (two distinct states). Each of
    nu = 0, nu = NaN and nu = +inf counts one state. A state with both a NaN
    delta and a bad nu counts once. A delta of 0 has no logarithm, so it is
    counted too. The bad state is not dropped: ``n_states`` stays 11, and the
    NaN spreads into the median, so the point statistics are NaN and fail the
    band.

    Tolerance: none, because the counts and flags are exact.
    """
    base = _exact(LEVELS, NU11)

    deltas = base.copy()
    deltas[2, 1] = np.nan
    out = v7_efficiency(LEVELS, deltas, NU11, CONFIG, SYSTEM)
    assert out["n_nonfinite"] == 1 and out["n_states"] == 11
    assert out["pass"] is False and out["slope_pass"] is False
    assert np.isnan(out["median_slope"])

    nu = NU11.copy()
    nu[5] = -1.0
    out = v7_efficiency(LEVELS, deltas, nu, CONFIG, SYSTEM)
    assert out["n_nonfinite"] == 2 and out["pass"] is False

    for bad in (0.0, np.nan, np.inf, -1.0):
        nu = NU11.copy()
        nu[4] = bad
        out = v7_efficiency(LEVELS, base, nu, CONFIG, SYSTEM)
        assert out["n_nonfinite"] == 1 and out["pass"] is False, bad
        assert not any(out["efficiency_pass_by_noise"].values()), bad

    both = base.copy()
    both[3, 0] = np.inf
    nu = NU11.copy()
    nu[3] = 0.0
    assert v7_efficiency(LEVELS, both, nu, CONFIG, SYSTEM)["n_nonfinite"] == 1

    zero = base.copy()
    zero[7, 2] = 0.0  # delta = 0 has no logarithm: counted too
    assert v7_efficiency(LEVELS, zero, NU11, CONFIG, SYSTEM)["n_nonfinite"] == 1


def test_v7_rejects_malformed_arrays() -> None:
    """Make sure that bad array shapes or noise levels are refused.

    The function checks its inputs where the data enter.

    Reference: the stated contract of ``v7_efficiency``. ``deltas`` has shape
    (n_states, n_levels), ``nu`` has shape (n_states,), and there are at
    least two distinct positive noise levels. Each broken case must raise
    ``ValueError``.

    Tolerance: none, because the outcome (raise or not) is exact.
    """
    good = _exact(LEVELS, NU11)
    with pytest.raises(ValueError):
        v7_efficiency(LEVELS, good[:, :3], NU11, CONFIG, SYSTEM)
    with pytest.raises(ValueError):
        v7_efficiency(LEVELS, good, NU11[:5], CONFIG, SYSTEM)
    with pytest.raises(ValueError):
        v7_efficiency(LEVELS[:1], good[:, :1], NU11, CONFIG, SYSTEM)
    with pytest.raises(ValueError):
        v7_efficiency(np.array([0.01, 0.01]), good[:, :2], NU11, CONFIG, SYSTEM)
    with pytest.raises(ValueError):
        v7_efficiency(
            np.array([-0.01, 0.02]), good[:, :2], NU11, CONFIG, SYSTEM
        )


def _stub_cell(est_seed: np.ndarray, nu: np.ndarray) -> SimpleNamespace:
    """Build a minimal stand-in for one result cell at one noise level.

    It has only the three attributes that ``v7_noise_scaling`` reads: the
    system label, the test-split moments (``est_seed``, the errors) and the
    oracle ``nu``.
    """
    moments = SimpleNamespace(est_seed=est_seed)
    return SimpleNamespace(
        system=SYSTEM,
        splits={"test": SimpleNamespace(moments=moments)},
        oracles={"test": SimpleNamespace(nu=nu)},
    )


def test_v7_wrapper_sorts_the_levels_and_only_extracts_arrays() -> None:
    """Make sure that ``v7_noise_scaling`` only sorts levels and gets arrays.

    On stub cells inserted in unsorted order, it must return exactly what
    ``v7_efficiency`` returns on the same arrays sorted by noise level.

    Reference: the plan, by which the wrapper only extracts the arrays. The
    deltas are exact products times a seeded (``default_rng(7)``) lognormal
    factor with standard deviation 0.02, so the output has distinct,
    non-trivial values.

    Tolerance: none. The comparison is a dictionary equality, because both
    paths perform the same float64 operations in the same order. This is a
    regression guard against refactoring mistakes, not a correctness test of
    the statistic (the tests above are).
    """
    rng = np.random.default_rng(7)
    deltas = _exact(LEVELS, NU11) * np.exp(0.02 * rng.standard_normal((11, 4)))
    order = [2, 0, 3, 1]  # unsorted insertion order
    cells = {float(LEVELS[i]): _stub_cell(deltas[:, i], NU11) for i in order}
    assert list(cells) != sorted(cells)
    out = v7_noise_scaling(cells, CONFIG)
    assert out == v7_efficiency(LEVELS, deltas, NU11, CONFIG, SYSTEM)
    assert out["n_states"] == 11


def _passing_validation() -> dict:
    """Return made-up validation results in which every check passes.

    The numbers are inside the limits of V1 to V6 (the checks other than
    V7), so a test can break exactly one of them.
    """
    return {
        "delay_jacobian_rel_err": 1e-6,
        "gain_rel_err": 1e-6,
        "crlb_ratio_median": 1.0,
        "km_max_abs_dev": 1e-3,
        "integrator_max_dev_sigma": 1e-5,
        "convergence": {"pass": True},
    }


def test_gate_status_requires_and_reports_v7() -> None:
    """Make sure that ``gate_status`` reports V1 to V7 and requires each.

    The checks are V1, V2, V4, V5, V6 and V7, and the gate is their AND.

    The validation gate passes only if every check passes, so V7 must be
    both reported and required.

    Reference: the plan. The V7 flag is ``v7["pass"]`` and
    ``gate_pass`` requires it (the precedent is V4, which uses
    ``convergence["pass"]``). Hand cases: when all checks pass there are
    exactly seven keys, all true. When V7 fails, the V7 flag and ``gate_pass``
    flip and nothing else. When one of V1 to V6 fails, its flag and
    ``gate_pass`` flip but not V7. Calling without the ``v7`` argument raises
    ``TypeError``, so V7 cannot be forgotten.

    Tolerance: none, because the booleans are exact.
    """
    good = gate_status(_passing_validation(), {"pass": True})
    assert set(good) == {"V1", "V2", "V4", "V5", "V6", "V7", "gate_pass"}
    assert all(v is True for v in good.values())

    bad = gate_status(_passing_validation(), {"pass": False})
    assert bad["V7"] is False and bad["gate_pass"] is False
    assert all(bad[k] is True for k in ("V1", "V2", "V4", "V5", "V6"))

    failing = dict(_passing_validation(), km_max_abs_dev=0.5)
    other = gate_status(failing, {"pass": True})
    assert (
        other["V5"] is False
        and other["V7"] is True
        and other["gate_pass"] is False
    )

    with pytest.raises(TypeError):
        gate_status(_passing_validation())  # type: ignore[call-arg]


def test_check_cp_horizon_returns_counts_under_one_key_and_keeps_the_value(
    monkeypatch,
) -> None:
    """Make sure that ``check_cp_horizon`` keeps its value and groups counts.

    The one key is ``handling``.

    Reference: the old function body, copied (``realized_horizon`` and then
    ``kaplan_meier`` on the CP error minus the verification noise), evaluated
    on hand-planned CP errors, plus the planned counts. ``forecast_draws`` is
    monkeypatched to return 4 states x 1 draw x 6 horizons with CP errors 0.5
    (beyond theta = 0.4 from horizon 1, so every duration is 1 and the
    Kaplan-Meier median is 1 step = 1/30 Lyapunov time), a planned ``handled``
    table and entry totals.

    Expected: the value equals the old expression bitwise. ``handling``
    carries the column sums of the table by name, the totals, and the sizes
    (4, 1, 6). The only extra key is ``handling`` (the caller pops it, so no
    validation leaf is added). All comparisons are exact.
    """
    from lpcstudy.evaluation import clipping
    from lpcstudy.evaluation import draws
    from lpcstudy.evaluation import scoring as evaluation
    from lpcstudy.evaluation import moments as forecast_moments
    from lpc.horizon.crossing import realized_horizon
    from lpc.horizon.survival import kaplan_meier
    from lpcstudy.validation import analog_horizon
    from lpcstudy.validation.analog_horizon import check_cp_horizon

    n_states, horizon_max = 4, 6
    # One column per DRAW_COUNTERS name.
    handled = np.arange(32, dtype=np.int64).reshape(4, 8)
    lm_planned = (
        np.arange(4.0).reshape(4, 1) + 0.5,
        np.arange(4).reshape(4, 1),
        np.ones((4, 1), dtype=np.int32),
    )
    entries = {
        "error_clips_cp": 2,
        "error_clips_plp": 3,
        "error_clips_nonfinite": 5,
    }

    def fake(
        setup,
        library,
        split,
        rows,
        unit_noise,
        horizons,
        reference_horizon=None,
    ):
        """Return planned forecast draws in place of the real ones."""
        assert reference_horizon == 3
        return draws.DrawBatch(
            cp_err=np.full((len(rows), 1, len(horizons)), 0.5),
            plp_err=np.zeros((len(rows), 1, 6)),
            analog_seed_sq=None,
            est_seed_sq=None,
            distance=None,
            inputs=None,
            est_states=None,
            est_nu=None,
            analog_vecs=None,
            handled=handled,
            clip_entries=dict(entries),
            lm_residual=lm_planned[0],
            lm_accepted=lm_planned[1],
            lm_late=lm_planned[2],
        )

    monkeypatch.setattr(forecast_moments, "forecast_draws", fake)
    monkeypatch.setattr(evaluation, "forecast_draws", fake)
    monkeypatch.setattr(analog_horizon, "forecast_draws", fake)
    setup = SimpleNamespace(
        noise=0.01,
        ctx=SimpleNamespace(embed_dim=7, spec=SimpleNamespace(dim=3)),
    )
    verify = np.zeros((n_states, 1, horizon_max))
    out = check_cp_horizon(
        setup,
        None,
        np.zeros((n_states, 1, 2)),
        verify,
        horizon_max,
        0.4,
        30,
        3,
    )
    horizons = np.arange(1, horizon_max + 1)
    dur, ev = realized_horizon(
        np.full((n_states, horizon_max), 0.5) - 0.01 * verify[:, 0],
        horizons,
        0.4,
    )
    old = kaplan_meier(dur, ev, horizon_max).median() / 30
    assert set(out) == {"cp_median_vpt_lyapunov", "handling"}
    assert (
        np.float64(out["cp_median_vpt_lyapunov"]).tobytes()
        == np.float64(old).tobytes()
    )
    info = out["handling"]
    assert info["handled"] == dict(
        zip(clipping.DRAW_COUNTERS, handled.sum(axis=0).tolist())
    )
    assert info["clip_entries"] == entries
    assert (info["n_states"], info["n_draws"], info["n_horizons"]) == (4, 1, 6)
    # The noise level and the Levenberg-Marquardt (LM) arrays of the batch
    # travel in the same dict, which the caller pops.
    assert info["noise"] == 0.01 and info["dof"] == 4  # D - m = 7 - 3
    assert all(got is planned for got, planned in zip(info["lm"], lm_planned))


# Verification of Theorem P2(c), v3. The design numbers are in
# docs/archive/records/work/WU-0005.5-p2c-bound.md.
DIM = 7
KAPPA = P2C_KAPPA


def _library(
    vectors: np.ndarray, offset: bool = False, cls: type | None = None
) -> AnalogLibrary:
    """Build an ``AnalogLibrary`` over ``vectors`` (time index = row).

    With ``offset`` or ``cls``, it builds a mutant class instead, which
    plants a defect.
    """
    cls = cls or (_OffsetLibrary if offset else AnalogLibrary)
    return cls(
        indices=np.arange(len(vectors)),
        noisy_series=np.zeros(1),
        tree=cKDTree(vectors),
    )


class _OffsetLibrary(AnalogLibrary):
    """Mutant library whose ``analog_vectors`` is off by one (a bug)."""

    def analog_vectors(self, lib_idx: np.ndarray) -> np.ndarray:
        """Return the vectors one row after the true analogs (planted bug)."""
        last = len(self.tree.data) - 1
        return self.tree.data[
            np.minimum(lib_idx - self.indices[0] + 1, last)
        ].mean(axis=1)


def _chi_integral(power: int, offset: float, lower: float) -> float:
    """Compute ``int_lower^inf (offset + x)^power f_D(x) dx`` with ``quad``.

    Here ``f_D`` is the chi density, written in log form for stability.
    """

    def integrand(x: float) -> float:
        """Return the integrand: (offset + x)^power times the chi density."""
        if x <= 0:
            return 0.0
        log_density = (
            (DIM - 1) * np.log(x)
            - x * x / 2
            - (DIM / 2 - 1) * np.log(2)
            - special.gammaln(DIM / 2)
        )
        return (offset + x) ** power * np.exp(log_density)

    cuts = sorted(
        {
            lower,
            max(lower, np.sqrt(DIM - 1)),
            max(lower, 12.0),
            max(lower, 40.0),
        }
    )
    total = sum(
        integrate.quad(integrand, a, b, epsabs=0, epsrel=1e-13, limit=200)[0]
        for a, b in zip(cuts[:-1], cuts[1:])
    )
    return (
        total
        + integrate.quad(
            integrand, cuts[-1], np.inf, epsabs=0, epsrel=1e-13, limit=200
        )[0]
    )


@pytest.mark.parametrize("rho", [1.0, 0.02])
def test_p2_population_bound_matches_quadrature(rho: float) -> None:
    """Make sure that the closed form of B_inf equals a chi-density quadrature.

    B_inf is the population bound of Theorem P2(c), v3.

    Reference: ``scipy.integrate.quad`` of ``(r1/rho + x)^2 f_D(x)`` on
    ``[Delta/(2 rho), inf)`` with D = 7 and ``epsrel = 1e-13`` (its own error
    estimate is at most 8e-14), so ``B_inf = 4 / D * integral``. The grid of
    (r1/rho, Delta/rho) is {0, 1, 10} x {0, 0.5, 2, 8, 16}. The value 16
    includes the far tail (Q about 1e-10).

    Tolerance: relative 1e-12, from the design. The gamma-function ratio and
    ``gammaincc`` have about 1e-15 relative error. The observed worst case
    is 2.5e-15.
    """
    for a in (0.0, 1.0, 10.0):
        for d in (0.0, 0.5, 2.0, 8.0, 16.0):
            got, _ = p2_bound_population(
                np.array([a * rho]), np.array([d * rho]), rho, DIM
            )
            want = 4.0 / DIM * _chi_integral(2, a, d / 2)
            assert got[0] == pytest.approx(want, rel=1e-12, abs=0), (a, d)


def test_p2_population_variance_matches_quadrature_and_simulation() -> None:
    """Make sure that the variance of one draw term agrees by two methods.

    The methods are quadrature and simulation.

    Reference 1: ``Var(b) = (4/D)^2 (I4 - I2^2)`` with
    ``I_p = int (a + x)^p f_D`` by ``quad``, on ``Delta/rho`` in {0, 0.5, 2}.
    Tolerance: relative 1e-10 (the difference loses about a factor
    ``I4 / Var <= 80`` of the 1e-13 quadrature accuracy).

    Reference 2: 20000 replicates of ``B_M`` at ``M = 50`` (rho = 0.1,
    r1 = 0.5, Delta/rho = 2, ``default_rng(50059)``), with
    ``B_M = 4 mean (r1 + ||eta||)^2 1{||eta|| >= Delta/2} / (rho^2 D)``. The
    mean of ``B_M`` is ``B_inf`` with standard error ``sqrt(Var(b) / (M R))``
    (tolerance 4 standard errors). The standard deviation of ``B_M`` is
    ``sqrt(Var(b) / M)`` with relative error about 1% (tolerance 5%).
    """
    for a in (0.0, 1.0, 10.0):
        for d in (0.0, 0.5, 2.0):
            _, var = p2_bound_population(np.array([a]), np.array([d]), 1.0, DIM)
            want = (4.0 / DIM) ** 2 * (
                _chi_integral(4, a, d / 2) - _chi_integral(2, a, d / 2) ** 2
            )
            assert var[0] == pytest.approx(want, rel=1e-10, abs=0), (a, d)

    rho, r1, delta, m, reps = 0.1, 0.5, 0.2, 50, 20_000
    b_inf, var = p2_bound_population(
        np.array([r1]), np.array([delta]), rho, DIM
    )
    eta = np.linalg.norm(
        np.random.default_rng(50059).standard_normal((reps, m, DIM)) * rho,
        axis=-1,
    )
    b_m = (
        4
        / (rho**2 * DIM)
        * np.mean((r1 + eta) ** 2 * (eta >= delta / 2), axis=1)
    )
    assert abs(b_m.mean() - b_inf[0]) <= 4 * np.sqrt(var[0] / (m * reps))
    assert b_m.std() / np.sqrt(var[0] / m) == pytest.approx(1.0, abs=0.05)


def test_chi_tail_moments_at_zero_threshold() -> None:
    """Make sure that with no threshold the tail moments are 1 and D.

    These are the chi moments.

    This is the case Delta = 0 (ties).

    Reference: ``E chi^0 = 1`` and ``E chi^2 = D``.

    Tolerance: 1e-14 (observed exactly 0).
    """
    assert chi_tail_moment(0, 0.0, DIM) == pytest.approx(1.0, abs=1e-14)
    assert chi_tail_moment(2, 0.0, DIM) == pytest.approx(float(DIM), abs=1e-14)


def _stable_library(rng: np.random.Generator, dyadic: bool) -> np.ndarray:
    """Build a library for which a small noise cannot change the retrieval.

    The query is x = 0 in R^7. The nearest vector is X_1 = 0.5 e_1, and 40
    other vectors lie at distance 1.5 or more (so Delta >= 1). With
    ``dyadic`` the coordinates are multiples of 2**-4.
    """
    nearest = np.zeros(DIM)
    nearest[0] = 0.5
    others: list[np.ndarray] = []
    while len(others) < 40:
        v = np.round(rng.uniform(-4, 4, DIM) * 16) / 16  # multiples of 2**-4
        if np.linalg.norm(v) >= 1.5:
            others.append(v)
    lib = np.vstack([nearest, *others])
    if dyadic:
        return lib
    generic = rng.standard_normal(lib.shape)
    # The same distances, with generic coordinates.
    generic *= np.linalg.norm(lib, axis=1, keepdims=True) / np.linalg.norm(
        generic, axis=1, keepdims=True
    )
    return generic


def test_p2_stable_case_is_exact_on_dyadic_library() -> None:
    """Make sure that A = B = N = 0 exactly when no draw can switch retrieval.

    This follows from Theorem P2(a), v3. Reference: P2(a), by construction. The
    query is x = 0, X_1 is at r1 = 0.5, and every other vector is at distance
    1.5 or more, so Delta >= 1. Here rho = 0.02, M = 200, and
    ``default_rng(50055)``. The premise ``max ||eta|| < Delta / 2`` is
    asserted. The coordinates are multiples of 2**-4, so the sum of 200 equal
    copies and its division by 200 are exact. So the centered values are
    exactly 0, and ``N == 0.0`` with no tolerance. Also ``A == B == 0.0``,
    because every ``Y_r`` is bitwise ``X_1``.
    """
    rho, m = 0.02, 200
    lib = _stable_library(np.random.default_rng(50054), dyadic=True)
    noise = np.random.default_rng(50055).standard_normal((1, m, DIM))
    t = p2_bound_terms(_library(lib), np.zeros((1, DIM)), noise, rho)
    # The premise.
    assert np.linalg.norm(rho * noise, axis=-1).max() < t["delta"][0] / 2
    assert t["n_switch"][0] == 0
    assert (t["a_m"][0], t["b_m"][0], t["b_sw"][0], t["n_m"][0]) == (
        0.0,
        0.0,
        0.0,
        0.0,
    )
    assert not t["violation"][0]
    assert t["n_p2a"][0] == t["n_triangle"][0] == t["n_consistency"][0] == 0


def test_p2_stable_case_generic_coordinates_centering_round_off() -> None:
    """Make sure that with generic coordinates A = B = 0 and N <= tau_N.

    Reference: P2(a), as in the dyadic test (the premise ``max eta < Delta/2 -
    max s`` is asserted), with the library rescaled to the same distances.
    Still ``A == B == 0.0`` (``Y_r`` is bitwise ``X_1``), but ``N`` is the
    round-off of the mean of 200 equal vectors, which is not 0.

    Tolerance: ``tau_N = M u max|Y| / rho`` for each state, the first-order
    bound on the centering error of the sequential mean. Here u is the unit
    round-off. The observed value is 1.5e-14 against 5e-13. The dyadic test
    keeps the exact zero.
    """
    rho, m = 0.02, 200
    lib = _stable_library(np.random.default_rng(50054), dyadic=False)
    noise = np.random.default_rng(50055).standard_normal((1, m, DIM))
    t = p2_bound_terms(_library(lib), np.zeros((1, DIM)), noise, rho)
    eta = np.linalg.norm(rho * noise, axis=-1)
    # The slack-safe premise.
    assert eta.max() < t["delta"][0] / 2 - KAPPA * (t["r2"][0] + eta.max())
    assert t["n_switch"][0] == 0
    assert (t["a_m"][0], t["b_m"][0]) == (0.0, 0.0)
    assert t["tau"][0] == pytest.approx(
        m * UNIT_ROUNDOFF * np.abs(lib[0]).max() / rho, rel=1e-12
    )
    assert t["n_m"][0] <= t["tau"][0]
    assert not t["violation"][0]


def _collinear_states(
    r1_over_rho: float,
    seed: int,
    rho: float = 0.1,
    m: int = 200,
    cls: type | None = None,
) -> list[tuple[float, dict[str, np.ndarray], np.ndarray]]:
    """Build 300 collinear test states and their P2(c) terms.

    Each state has X_1 = r1 e_1, X_2 = -(r1 + Delta) e_1 and 20 distractor
    vectors far away. Delta / rho takes the values {0.5, 1, 2, 4, 8, 16}, 50
    states each. The query is x = 0, so X_2 is retrieved exactly when
    ``q_1 < -Delta / 2`` (the worst case of P2(a)). The distractors lie at
    distance ``r1 + Delta + 20 rho``, more than twice ``max ||eta||`` away.

    Returns
    -------
    list
        One ``(Delta/rho, terms, unit noise)`` tuple per state.
    """
    rng = np.random.default_rng(seed)
    out = []
    for grid in (0.5, 1, 2, 4, 8, 16):
        for _ in range(50):
            r1, delta = r1_over_rho * rho, grid * rho
            first, second = np.zeros(DIM), np.zeros(DIM)
            first[0], second[0] = r1, -(r1 + delta)
            dirs = rng.standard_normal((20, DIM))
            dirs /= np.linalg.norm(dirs, axis=1, keepdims=True)
            lib = np.vstack([first, second, dirs * (r1 + delta + 20 * rho)])
            noise = rng.standard_normal((1, m, DIM))
            out.append(
                (
                    grid,
                    p2_bound_terms(
                        _library(lib, cls=cls), np.zeros((1, DIM)), noise, rho
                    ),
                    noise,
                )
            )
    return out


def test_p2_chain_holds_on_switching_states_against_closed_forms() -> None:
    """Make sure that the chain holds on 300 collinear states, with N and A.

    The *chain* is the inequality N^2 <= A <= B of Theorem P2(c). N and A
    also match their closed forms.

    Reference (independent of the code): with two retrievable vectors at
    distance ``L = 2 r1 + Delta``, let ``K`` be the number of draws with
    ``rho z_1 < -Delta/2`` (X_2 is closer exactly when ``q_1 < -Delta/2``,
    derived from the squared distances) and ``p = K/M``. Then
    ``N^2 = L^2 p (1 - p) / (rho^2 D)``, ``A = L^2 p / (rho^2 D)``, and
    ``||Ybar - X_1||^2 / (rho^2 D) = L^2 p^2 / (rho^2 D)`` (Huygens:
    ``N^2 = A - center``). The design is rho = 0.1, r1 = 5 rho,
    ``default_rng(50056)``.

    Tolerances, from the design: ``|N - N_ref| <= tau_N + kappa N_ref``,
    ``|A - A_ref| <= kappa A_ref``, and
    ``|N^2 - (A - center)| <= tau_N^2 + 2 kappa A``. The center term is also
    compared with ``L^2 p^2 / (rho^2 D)`` at relative 1e-9 (absolute 1e-24
    for p = 0, where it is the square of a centering round-off of at most
    1e-16). Why 1e-9: the centering error of the mean is at most
    M u max|Y| = 200 * 1.1e-16 * 1.1 = 2.4e-14 per coordinate, against
    ``p L >= 0.005`` for ``p >= 1/200`` (L >= 1.05), so the relative error of
    the squared center term is about 1e-11 and 1e-9 leaves a margin of about
    100 (observed errors are at most 0.004 of the other tolerances).

    Premises asserted: at least 100 switching states, 40 states with B > 0
    and A == 0, 40 with B == 0, and no distractor retrieved
    (``n_switch == K`` exactly). Violations: 0.
    """
    rho, m = 0.1, 200
    states = _collinear_states(5.0, 50056, rho, m)
    n_switching = n_b_only = n_zero = 0
    for grid, t, noise in states:
        delta = grid * rho
        length = 2 * 5.0 * rho + delta
        k = int(np.sum(rho * noise[0, :, 0] < -delta / 2))
        p = k / m
        # No distractor was retrieved, so the switch count is the closed one.
        assert t["n_switch"][0] == k
        assert not t["violation"][0]
        assert t["n_p2a"][0] == t["n_triangle"][0] == t["n_consistency"][0] == 0
        n_ref = np.sqrt(length**2 * p * (1 - p) / (rho**2 * DIM))
        a_ref = length**2 * p / (rho**2 * DIM)
        assert abs(t["n_m"][0] - n_ref) <= t["tau"][0] + KAPPA * n_ref
        assert abs(t["a_m"][0] - a_ref) <= KAPPA * a_ref
        assert (
            abs(t["n_m"][0] ** 2 - (t["a_m"][0] - t["center"][0]))
            <= t["tau"][0] ** 2 + 2 * KAPPA * t["a_m"][0]
        )
        # Relative 1e-9: about 100 times the round-off of the centered mean
        # (see the docstring).
        assert t["center"][0] == pytest.approx(
            length**2 * p**2 / (rho**2 * DIM), rel=1e-9, abs=1e-24
        )
        n_switching += k > 0
        n_b_only += (t["b_m"][0] > 0) and (t["a_m"][0] == 0.0)
        n_zero += t["b_m"][0] == 0.0
    assert n_switching >= 100 and n_b_only >= 40 and n_zero >= 40
    assert len(states) == 300


def test_p2_bound_is_tight_enough_to_catch_a_factor_two() -> None:
    """Make sure that the bound is tight enough to detect a factor of two.

    With r1 = 50 rho the bounds are almost reached. This is the *power* of
    the check: if the bound were loose by a large factor, a wrong constant
    could pass. Reference: the collinear design of the chain test with
    r1 = 50 rho (``default_rng(50057)``). The premises were fixed before the
    result. The largest per-draw ratio
    ``||Y_r - X_1|| / (2 (r1 + eta_r))`` is at least 0.9, so a triangle bound
    with constant 1 instead of 2 (a factor 4 in B) would fail (1.8 > 1). The
    largest state-level ``A_M / B_M`` is at least 0.3, which exceeds 1/4, so
    a bound ``B/4`` would fail. The chain holds (0 violations).
    """
    states = _collinear_states(50.0, 50057)
    assert not any(t["violation"][0] for _, t, _ in states)
    assert max(t["max_ratio"][0] for _, t, _ in states) >= 0.9
    assert (
        max(t["a_m"][0] / t["b_m"][0] for _, t, _ in states if t["b_m"][0] > 0)
        >= 0.3
    )


def test_p2_check_detects_an_indexing_defect() -> None:
    """Make sure that the chain detects an off-by-one in ``analog_vectors``.

    This is a mutation test: the test plants a bug to see if the check detects
    it. Reference: the design of the chain test (Delta/rho = 2) with a library
    whose ``analog_vectors`` returns the next vector. The retrieved vectors are
    then not the nearest ones. The consistency check (``||q - Y||`` against the
    tree distance) fails on every draw, and the state is a violation. The
    honest library on the same data has none.
    """
    rho, m = 0.1, 200
    rng = np.random.default_rng(50060)
    delta, r1 = 2 * rho, 5 * rho
    first, second = np.zeros(DIM), np.zeros(DIM)
    first[0], second[0] = r1, -(r1 + delta)
    dirs = rng.standard_normal((20, DIM))
    dirs /= np.linalg.norm(dirs, axis=1, keepdims=True)
    lib = np.vstack([first, second, dirs * (r1 + delta + 20 * rho)])
    noise = rng.standard_normal((1, m, DIM))
    good = p2_bound_terms(_library(lib), np.zeros((1, DIM)), noise, rho)
    bad = p2_bound_terms(
        _library(lib, offset=True), np.zeros((1, DIM)), noise, rho
    )
    assert not good["violation"][0]
    assert bad["violation"][0] and bad["n_consistency"][0] == m


class _SecondNearestLibrary(AnalogLibrary):
    """Mutant library: ``query`` returns the second nearest vector.

    It reports that vector's own true distance.
    """

    def query(
        self, vectors: np.ndarray, n_analogs: int
    ) -> tuple[np.ndarray, np.ndarray]:
        """Return the second nearest vector and its distance."""
        dist, pos = self.tree.query(vectors, k=2)
        return self.indices[pos[:, 1:2]], dist[:, 1:2]


def test_p2_chain_items_fire_on_planted_defects(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Mutation test: make sure that each chain item fires on a planted defect.

    The items are p2a, triangle, A_le_B, N_le_A and the headline check.

    Reference: closed forms of the collinear design (x = 0, X_1 = r1 e_1,
    X_2 = -(r1 + Delta) e_1, distractors far away). The unmutated run on each
    design must report 0 violations (so the test is not vacuous). The integer
    counts below are exact, with no tolerance.

    (a) The design of the chain test (``default_rng(50056)``, r1 = 5 rho), with
    a library whose ``query`` returns the second nearest vector with its true
    distance. ``consistency`` passes (0). On every draw with ``eta < Delta/2``
    the nearest is X_1, the retrieved vector is X_2 and ``||X_2 - X_1|| = 2 r1
    + Delta > 2 (r1 + eta)``, so ``n_p2a`` and ``n_triangle`` both equal the
    count of draws with ``rho ||z|| < Delta/2`` (such a draw has ``rho z_1 >
    -Delta/2``, so X_1 is the nearest). On the 50 states with Delta/rho = 16, B
    = 0 < A, so ``A_le_B`` fires in all 50.

    (b) The design of the power test (``default_rng(50057)``, r1 = 50 rho),
    with N multiplied by f = 2 and by f = 3 through patching
    ``retrieval_spread``. With p = K/M the switching fraction, ``N^2 = L^2 p
    (1-p) / (rho^2 D)`` and ``A = L^2 p / (rho^2 D)``, so ``f^2 N^2 > A``
    exactly when ``K > 0`` and ``f^2 (M - K) > M`` (integers): ``N_le_A`` fires
    in exactly those states (for f = 2, ``0 < K < 150``). The headline ``f^2
    N^2 > B`` fires in exactly the states where the closed form says so (B
    written out from ``rho ||z||``). On this design the largest ``N^2 / B`` is
    0.228 (the 0.46 of the power test is the largest ``A / B``), below 1/4, so
    f = 2 is seen by ``N_le_A`` only (the headline count is exactly 0), and f =
    3 (9 * 0.228 > 1) is seen by the headline too.
    """
    rho, m = 0.1, 200
    honest = _collinear_states(5.0, 50056, rho, m)
    assert not any(t["violation"][0] for _, t, _ in honest)
    mutant = _collinear_states(5.0, 50056, rho, m, cls=_SecondNearestLibrary)
    n_p2a = n_triangle = n_a_le_b = 0
    for grid, t, noise in mutant:
        delta = grid * rho
        expected = int(
            np.sum(rho * np.linalg.norm(noise[0], axis=-1) < delta / 2)
        )
        assert t["n_p2a"][0] == t["n_triangle"][0] == expected
        assert t["n_consistency"][0] == 0
        # The reported flag is the OR of the checks: dropping a term from it
        # is caught here.
        assert bool(t["violation"][0]) == (
            expected > 0
            or bool(t["fail_a_le_b"][0])
            or bool(t["fail_n_le_a"][0])
            or bool(t["fail_headline"][0])
        )
        if grid == 16:
            assert t["fail_a_le_b"][0] and t["violation"][0]
            n_a_le_b += 1
        n_p2a += expected
    assert n_a_le_b == 50 and n_p2a > 0

    honest5 = _collinear_states(50.0, 50057, rho, m)
    assert not any(t["violation"][0] for _, t, _ in honest5)
    from lpc.forecast import analog
    from lpcstudy.validation import error_bound

    original = analog.retrieval_spread
    heads = {}
    for factor in (2, 3):
        monkeypatch.setattr(
            error_bound,
            "retrieval_spread",
            lambda y, noise, f=factor: f * original(y, noise),
        )
        scaled = _collinear_states(50.0, 50057, rho, m)
        want_a = want_head = got_a = got_head = 0
        for grid, t, noise in scaled:
            delta, length = grid * rho, 2 * 50.0 * rho + grid * rho
            k = int(np.sum(rho * noise[0, :, 0] < -delta / 2))
            eta = rho * np.linalg.norm(noise[0], axis=-1)
            b_ref = (
                4
                / (rho**2 * DIM)
                * np.mean((50.0 * rho + eta) ** 2 * (eta >= delta / 2))
            )
            # (f N_ref)^2
            n_sq = (
                factor**2 * length**2 * (k / m) * (1 - k / m) / (rho**2 * DIM)
            )
            # f^2 N^2 > A  <=>  f^2 (1 - p) > 1
            fires_a = k > 0 and factor**2 * (m - k) > m
            assert bool(t["fail_n_le_a"][0]) == fires_a
            assert bool(t["fail_headline"][0]) == (n_sq > b_ref)
            # Only N is mutated, so the violation flag is true exactly when a
            # check fires.
            assert bool(t["violation"][0]) == (fires_a or bool(n_sq > b_ref))
            want_a += fires_a
            want_head += n_sq > b_ref
            got_a += bool(t["fail_n_le_a"][0])
            got_head += bool(t["fail_headline"][0])
        assert (got_a, got_head) == (want_a, want_head) and want_a > 0
        heads[factor] = want_head
    # The largest N^2/B on this design is 0.228 < 1/4. The value 0.46 is the
    # largest A/B. So only N_le_A detects a factor 2, and the headline also
    # detects a factor 3 (9 * 0.228 > 1).
    assert heads[2] == 0 and heads[3] > 0


def _random_case():
    """Return a random library, 25 clean queries and M = 20 draws at rho = 0.3.

    Switching of the retrieved vector is common in this case.
    """
    rng = np.random.default_rng(50058)
    lib = rng.standard_normal((60, DIM)) * 1.3
    clean = rng.standard_normal((25, DIM)) * 1.3
    return lib, clean, rng.standard_normal((25, 20, DIM)), 0.3


def test_p2_terms_match_brute_force() -> None:
    """Make sure that the terms equal an exhaustive-search computation.

    The exhaustive search is an independent algorithm.

    Reference: ``np.argmin`` over all pairwise distances for the retrieval,
    ``np.sort`` for r1 and r2, ``eta = rho ||z||`` (not ``q - x``), and the
    formulas of Theorem P2(c) written out. The premises are asserted so that
    the references are unambiguous: every draw's best and second-best
    distances differ by more than 1e-9, and no draw lies within 1e-9 of the
    threshold ``Delta/2``.

    Tolerance: indices exact. Real quantities relative 1e-12: they are sums
    of at most 20 positive terms of squared distances, with relative
    round-off about 6u = 7e-16.
    """
    lib, clean, z, rho = _random_case()
    n, m, _ = z.shape
    t = p2_bound_terms(_library(lib), clean, z, rho)

    d_clean = np.sort(
        np.linalg.norm(clean[:, None, :] - lib[None], axis=-1), axis=1
    )
    r1, r2 = d_clean[:, 0], d_clean[:, 1]
    nearest = np.argmin(
        np.linalg.norm(clean[:, None, :] - lib[None], axis=-1), axis=1
    )
    q = clean[:, None, :] + rho * z
    d_q = np.linalg.norm(q[:, :, None, :] - lib[None, None], axis=-1)
    gaps = np.diff(np.sort(d_q, axis=-1)[..., :2], axis=-1)
    assert gaps.min() > 1e-9
    chosen = np.argmin(d_q, axis=-1)
    y = lib[chosen]
    eta = rho * np.linalg.norm(z, axis=-1)
    assert np.abs(eta - (r2 - r1)[:, None] / 2).min() > 1e-9

    c = 1 / (rho**2 * DIM)
    sw = chosen != nearest[:, None]
    n_ref = (
        np.sqrt(
            np.mean(
                np.sum((y - y.mean(axis=1, keepdims=True)) ** 2, axis=-1),
                axis=-1,
            )
            / DIM
        )
        / rho
    )
    a_ref = c * np.mean(
        np.sum((y - lib[nearest][:, None, :]) ** 2, axis=-1), axis=-1
    )
    sq = (r1[:, None] + eta) ** 2
    b_ref = 4 * c * np.mean(sq * (eta >= (r2 - r1)[:, None] / 2), axis=-1)
    bsw_ref = 4 * c * np.mean(sq * sw, axis=-1)
    assert sw.sum() > 100  # switching is common here
    np.testing.assert_array_equal(t["n_switch"], sw.sum(axis=1))
    for key, ref in (
        ("r1", r1),
        ("r2", r2),
        ("n_m", n_ref),
        ("a_m", a_ref),
        ("b_m", b_ref),
        ("b_sw", bsw_ref),
        ("b_plus", b_ref),
    ):
        np.testing.assert_allclose(t[key], ref, rtol=1e-12, atol=0, err_msg=key)
    assert not t["violation"].any() and t["n_band"].sum() == 0

    out = p2_bound_summary(pool_terms([t]), rho, m, DIM)
    positive = b_ref > 0
    assert out["n_states"] == n and out["n_violations"] == 0
    assert out["n_switching_states"] == int(sw.any(axis=1).sum())
    assert out["n_zero_bound_states"] == int((~positive).sum())
    assert out["tightness"]["N_over_sqrt_B"]["median"] == pytest.approx(
        np.median(n_ref[positive] / np.sqrt(b_ref[positive])), rel=1e-12
    )
    assert out["tightness"]["N_over_sqrt_B"]["max"] == pytest.approx(
        np.max(n_ref[positive] / np.sqrt(b_ref[positive])), rel=1e-12
    )
    assert out["noise_second_moment"]["value"] == pytest.approx(
        np.mean(np.sum(z**2, axis=-1)) / DIM, rel=1e-12
    )
    assert out["noise_second_moment"]["se"] == pytest.approx(
        np.sqrt(2 / (n * m * DIM)), rel=1e-12
    )


def test_p2_check_reports_same_draws_and_refuses_bad_input() -> None:
    """Make sure that ``check_p2_bound`` uses the same draws as the cell.

    The check compares N bitwise with the ``noise_sens`` of the cell, and it
    checks its input. Reference: the bitwise-equal array is accepted, and
    the same array with one entry moved by one ulp is not (exact, no
    tolerance). A missing comparison is None (not compared), not True. Bad
    input raises: a non-positive noise, a one-vector library, and shapes
    that do not match.
    """
    lib, clean, z, rho = _random_case()
    library = _library(lib)
    n_m = p2_bound_terms(library, clean, z, rho)["n_m"]
    same = check_p2_bound(
        library, {"test": clean}, {"test": z}, rho, {"test": n_m.copy()}
    )
    assert same["same_draws_identical"] is True
    assert same["splits"] == {"test": 25}
    moved = n_m.copy()
    moved[3] = np.nextafter(moved[3], np.inf)
    differs = check_p2_bound(
        library, {"test": clean}, {"test": z}, rho, {"test": moved}
    )
    assert differs["same_draws_identical"] is False
    not_compared = check_p2_bound(library, {"test": clean}, {"test": z}, rho)
    assert not_compared["same_draws_identical"] is None
    with pytest.raises(ValueError, match="positive"):
        p2_bound_terms(library, clean, z, 0.0)
    with pytest.raises(ValueError, match="two vectors"):
        p2_bound_terms(_library(lib[:1]), clean, z, rho)
    with pytest.raises(ValueError, match="shapes"):
        p2_bound_terms(library, clean[:, :5], z, rho)
