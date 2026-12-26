"""Test the check with wrong equations of ``lpcstudy.causes``."""

from __future__ import annotations

from dataclasses import replace
from functools import partial

import numpy as np
import pytest
from scipy.stats import spearmanr

from lpc.causes.local_miss import estimate_miss
from lpc.randomness import make_rng
from lpc.signal.delay_vectors import delay_vectors
from lpcstudy.causes import equations
from lpcstudy.causes.equations import (
    EQUATION_REPAIRS,
    EquationTest,
    fit_window,
    measure_repairs,
    predict_from_past,
    predict_level,
    rehearse_forecasts,
    with_missing_term,
)
from lpcstudy.causes.judge_equations import EQUATIONS, judge_equations
from lpcstudy.causes.measure import (
    Bench,
    RepairSizes,
    fit_history,
    in_batches,
    score_draws,
)
from lpcstudy.causes.run import draw_signs
from lpcstudy.cells.study import Study
from lpcstudy.config import SMOKE
from lpcstudy.systems.starts import F1_STARTS

TEST = EquationTest(levels=(0.0, 0.05))


@pytest.fixture(scope="module")
def benches(tmp_path_factory) -> list[Bench]:
    """Return small Lorenz-63 benches with right and with wrong equations.

    The record has 3000 moments. Batches below 4096 stay under the size at
    which the CPU compiler of jaxlib 0.11.2 fails without its flag
    (``lpc.alignment.kernels.check_device``).
    """
    study = Study(SMOKE, tmp_path_factory.mktemp("equations"))
    context = study.context("lorenz63")
    found = []
    for level in TEST.levels:
        setup = study.setup(context, 0.01, misspec=level)
        estimator = replace(setup.estimator, starts=F1_STARTS)
        found.append(
            Bench(
                replace(setup, estimator=estimator),
                RepairSizes(library=3000),
                30,
                partial(make_rng, 36, "equations-test"),
            )
        )
    return found


def test_mean_miss_finds_the_miss_of_the_equations(benches) -> None:
    """The estimate from the noisy record follows the true miss.

    Reference: the wrong equations fitted to noise-free readings of the
    present, minus the true future. The estimate never sees either. An
    estimate without information has a correlation of 0, with a standard error
    of 1 / sqrt(80) = 0.11, so 0.55 is five standard errors.
    """
    bench = benches[1]
    clean = bench.readings(bench.times, 1)
    _, end = fit_window(bench, clean)
    truth = bench.ctx.eval_clean[bench.times + bench.horizon]
    want = in_batches(bench.lead[0], end) - truth
    found = predict_level(bench, TEST)["miss"]
    # The rank correlation is not sensitive to a few very large misses.
    assert spearmanr(want, found).statistic > 0.55


def test_right_equations_are_seldom_blamed(benches) -> None:
    """With the right equations most mean misses are within the noise.

    Reference: the normal distribution gives 0.3% beyond 3 standard errors.
    The first-order spread ignores fits in a wrong minimum, so the bound is
    the limit of claim E2, 10%.
    """
    found = predict_level(benches[0], TEST)
    assert np.mean(np.abs(found["miss"]) > 3 * found["miss_error"]) < 0.10


def test_each_window_gets_its_own_miss(benches) -> None:
    """The miss of a longer window comes from its own past forecasts.

    Reference: the wrong equations fitted to two noise-free windows of the
    present, minus the true future. The estimate never sees either. Without
    information the correlation is 0 with a standard error of
    1 / sqrt(80) = 0.11, and the bound is three of them. With the right
    equations the record gives no alarm, and the prediction is the noise part.
    """
    bench = benches[1]
    clean = bench.readings(bench.times, 2)
    end = in_batches(bench.window(2).advance, fit_history(bench, clean, 2))
    truth = bench.ctx.eval_clean[bench.times + bench.horizon]
    want = in_batches(bench.lead[0], end) - truth
    found = predict_level(bench, TEST)
    assert spearmanr(want, found["local_miss_window"]).statistic > 0.33
    calm = predict_level(benches[0], TEST)
    if calm["excess"][0] == 0.0:
        for repair in EQUATION_REPAIRS:
            np.testing.assert_array_equal(
                calm[f"guess_{repair}"], calm[f"noise_{repair}"]
            )


def test_past_and_present_use_the_same_fit(benches, monkeypatch) -> None:
    """The long window fits all its readings, now as in the past forecasts.

    Reference: the present readings are those of stored moments, so each
    present state must be the stored state of that moment, for both lengths.
    The tolerance is far above the rounding error of a fit and far below the
    noise of the readings (0.01).
    """
    bench, found = benches[1], []
    ctx, noise = bench.ctx, bench.setup.noise
    records = [rehearse_forecasts(bench, windows, 2) for windows in (1, 2)]
    indices = ctx.library_admissible(bench.sizes.library, bench.horizon)
    indices = indices[indices >= 2 * ctx.history][:80]
    series = ctx.library_clean + noise * ctx.library_unit_noise
    seen = delay_vectors(series, indices, ctx.delay, 2 * ctx.embed_dim - 1)
    now = fit_window(bench, seen[:, : ctx.embed_dim])[1]

    def keep(past, present, gap):
        """Store the present states that the estimate gets."""
        found.append(present)
        return estimate_miss(past, present, gap)

    monkeypatch.setattr(equations, "estimate_miss", keep)
    parts = {name: np.ones(80) for name in ("window", "sensor", "quiet")}
    predict_from_past(bench, records[0], now, seen, parts, np.ones(80))
    for present, record in zip(found, records, strict=True):
        np.testing.assert_allclose(present, record.states[:80], atol=1e-6)


def test_right_equations_are_the_repair(benches) -> None:
    """The error after the repair is that of the right equations (exact)."""
    arrays, counts = measure_repairs(benches, 3)
    base, repaired = arrays["error_base"], arrays["error_equations"]
    np.testing.assert_array_equal(repaired, base[:, [0, 0]])
    assert np.median(base[:, 1]) > np.median(repaired[:, 1])
    assert [c["fits"] for c in counts] == [240, 240]


def make_arrays(alarms: float = 0.0, wrong: float = 0.05) -> dict:
    """Return the errors of 1000 moments at two levels, and their names.

    With the right equations the first three repairs are equally often the
    best. With wrong equations the last one is the best half of the time. A
    share ``wrong`` of the names moves to the next repair, and a share
    ``alarms`` of the first level blames the equations.
    """
    rng = make_rng(34, "equations-test")
    best = rng.integers(0, EQUATIONS, (1000, 2))
    best[:, 1] = np.where(rng.random(1000) < 0.5, EQUATIONS, best[:, 1])
    name = np.where(rng.random((1000, 2)) < wrong, (best + 1) % 3, best)
    name[:, 0] = np.where(rng.random(1000) < alarms, EQUATIONS, name[:, 0])
    arrays = {}
    for k, repair in enumerate(EQUATION_REPAIRS):
        arrays[f"error_{repair}"] = np.where(best == k, 0.1, 0.3)
        arrays[f"guess_{repair}"] = np.where(name == k, 0.1, 0.3)
        arrays[f"nearest_{repair}"] = arrays[f"guess_{repair}"]
        arrays[f"tested_{repair}"] = arrays[f"guess_{repair}"]
        arrays[f"noise_{repair}"] = arrays[f"guess_{repair}"]
        arrays[f"plain_{repair}"] = np.full(
            best.shape, 0.1 if k == EQUATIONS else 0.3
        )
    # The two-step rule gets an alarm for the record with wrong equations.
    arrays["excess"] = np.tile([0.0, 2.0], (1000, 1))
    arrays["error_base"] = np.exp(rng.normal(size=(1000, 2)))
    return arrays


def judge(arrays: dict) -> dict:
    """Judge with 300 resamples."""
    return judge_equations(
        arrays,
        partial(make_rng, 35, "equations-test"),
        300,
        5,
        ["right", "wrong"],
    )


def test_right_names_pass() -> None:
    """Names that are right 95% of the time pass both claims.

    The accuracy has a standard error of 0.005, so it lies within 0.03. The
    baseline always blames the equations, which is right for a quarter of the
    pooled moments, with a standard error of 0.01.
    """
    cells = judge(make_arrays())
    claim = cells["wrong_equations"]
    assert claim["verdict"] == cells["false_alarm"]["verdict"] == "pass"
    assert cells["false_alarm"]["estimate"] == 0.0
    assert abs(claim["accuracy"]["estimate"] - 0.95) < 0.03
    assert abs(claim["accuracy_plain"] - 0.25) < 0.05
    assert claim["groups"]["right"]["detected"] is None
    assert claim["groups"]["wrong"]["right"]["equations"] > 400


def test_two_step_rule_is_the_opponent() -> None:
    """The gain over the rule is the one that the arrays were made with.

    With an alarm the rule always blames the equations, which is right half of
    the time. Without one it has the names of the method. So the method gains
    0 and 0.45, or 0.225 on average, with a standard error below 0.01. The
    wrong names of the rule cost a factor 3 in the error.
    """
    cells = judge(make_arrays())
    assert cells["two_step_names"]["verdict"] == "pass"
    assert abs(cells["two_step_names"]["estimate"] - 0.225) < 0.05
    want = -0.225 * np.log(3)
    assert abs(cells["two_step_error"]["estimate"] - want) < 0.05
    worst = cells["wrong_equations"]["groups"]["wrong"]["worst"]
    assert worst["answers"] == 250


def test_false_alarms_fail() -> None:
    """Blaming the right equations in 30% of the answers fails claim E2."""
    assert judge(make_arrays(alarms=0.3))["false_alarm"]["verdict"] == "fail"


def test_wrong_names_fail() -> None:
    """Names that are right half of the time fail claim E1."""
    cells = judge(make_arrays(wrong=0.5))
    assert cells["wrong_equations"]["verdict"] == "fail"


def test_missing_term_has_its_size_and_place(benches) -> None:
    """The term changes one rate of change by the stated amplitude.

    Reference: the difference of the two vector fields. The sine reaches its
    extremes on the attractor, so the largest change is the amplitude, 5% of
    the standard deviation of the rate, to 1% with this many states.
    """
    ctx = benches[0].ctx
    states = ctx.eval_states[:5000]
    wrong = with_missing_term(
        ctx.spec, states, 0.05, make_rng(39, "equations-test")
    )
    right = np.array([ctx.spec.field_fn(s, ctx.spec.params) for s in states])
    other = np.array([wrong.field_fn(s, ctx.spec.params) for s in states])
    change = np.abs(other - right).max(axis=0)
    (into,) = np.flatnonzero(change > 1e-9 * right.std(axis=0))
    assert change[into] == pytest.approx(0.05 * right[:, into].std(), rel=0.01)


def test_infinite_forecast_gets_the_error_of_the_mean(benches) -> None:
    """A forecast that is not finite counts as the mean of the signal, 0.

    Reference: the formula of the root-mean-square error for two draws.
    """
    bench = benches[0]
    truth = bench.ctx.eval_clean[bench.times + bench.horizon]
    draws = np.column_stack([truth + 0.3, np.full(len(truth), np.inf)])
    want = np.sqrt((0.3**2 + truth**2) / 2)
    got = score_draws(bench, draws.ravel())
    np.testing.assert_allclose(got, want, rtol=1e-12)


def test_cases_and_groups_agree() -> None:
    """Two levels, two sign sets and one term give seven cases."""
    test = EquationTest((0.0, 0.01, 0.05), draws=2, terms=1)
    assert test.groups() == [
        "right",
        "parameters 0.01",
        "parameters 0.01",
        "term 0.01",
        "parameters 0.05",
        "parameters 0.05",
        "term 0.05",
    ]
    assert len(set(test.cases())) == 7


@pytest.mark.parametrize("levels", [(0.01, 0.05), (0.0,), (0.0, -0.01)])
def test_bad_levels_are_refused(levels) -> None:
    """The right equations come first, and one level must be wrong."""
    with pytest.raises(ValueError):
        EquationTest(levels)


def test_huge_forecast_does_not_overflow(benches) -> None:
    """A finite forecast that is too large to square keeps its error.

    Reference: one draw of ``h`` among two gives ``h / sqrt(2)``, because the
    other terms are far below the rounding error of ``h``.
    """
    bench = benches[0]
    truth = bench.ctx.eval_clean[bench.times + bench.horizon]
    draws = np.column_stack([truth, np.full(len(truth), 1e200)])
    got = score_draws(bench, draws.ravel())
    np.testing.assert_allclose(got, 1e200 / np.sqrt(2), rtol=1e-12)


def test_never_worse_allows_a_small_loss_only() -> None:
    """The claim passes for equal names and fails for clearly worse ones.

    Reference: equal names give exact zeros, inside both limits. Names from
    the noise alone, in a record where the rule is always right, lose more
    than 1 point and 2%.
    """
    arrays = make_arrays(wrong=0.0)
    for repair in EQUATION_REPAIRS:
        best = repair == "equations"
        arrays[f"error_{repair}"][:, 1] = 0.1 if best else 0.3
        arrays[f"guess_{repair}"][:, 1] = 0.1 if best else 0.3
    same = judge(arrays)["never_worse"]
    assert same["verdict"] == "pass"
    assert same["names"]["estimate"] == same["error"]["estimate"] == 0.0
    for repair in EQUATION_REPAIRS:
        arrays[f"guess_{repair}"][:100, 1] = 0.1 if repair == "quiet" else 0.3
    worse = judge(arrays)["never_worse"]
    # One of the two groups loses a tenth of its names: 5 points.
    assert worse["names"]["estimate"] == pytest.approx(-0.05)
    assert worse["error"]["estimate"] == pytest.approx(0.05 * np.log(3))
    assert worse["verdict"] == "fail"


def test_case_without_a_forecast_gets_no_name() -> None:
    """A case without predictions changes no score of the answered moments.

    Reference: the same arrays without that case. Only the share of answered
    moments falls: the group has two cases, and one has no answer.
    """
    arrays = make_arrays()
    wider = {k: np.column_stack([v, v[:, 1]]) for k, v in arrays.items()}
    for key, values in wider.items():
        if key.startswith(("guess_", "nearest_", "tested_", "plain_")):
            values[:, 2] = np.nan
    wider["excess"][:, 2] = np.inf
    make = partial(make_rng, 35, "equations-test")
    groups = ["right", "wrong", "wrong"]
    got = judge_equations(wider, make, 300, 5, groups)
    want = judge(arrays)
    for claim in ("false_alarm", "two_step_names", "two_step_error"):
        assert got[claim] == want[claim]
    got, want = got["wrong_equations"], want["wrong_equations"]
    assert got["accuracy"] == want["accuracy"]
    assert got["answered"] == pytest.approx(want["answered"] - 0.25)


def test_sign_sets_never_repeat() -> None:
    """Two parameters have four sign sets, so four draws give all of them.

    A draw that repeats nothing stays the first one of its generator. A fifth
    draw is impossible.
    """
    first = np.array([1.0, -1.0])

    def rng(purpose: str) -> np.random.Generator:
        """Return the generator of one purpose."""
        return make_rng(40, "equations-test", purpose)

    sets = [first] + [draw_signs(first, k, rng) for k in (1, 2, 3)]
    assert len({tuple(signs) for signs in sets}) == 4
    free = rng("signs-1").choice([-1.0, 1.0], 2)
    if tuple(free) != tuple(first):
        np.testing.assert_array_equal(sets[1], free)
    with pytest.raises(ValueError, match="sign sets"):
        draw_signs(first, 4, rng)
