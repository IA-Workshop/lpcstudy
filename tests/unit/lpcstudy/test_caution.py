"""Test ``lpcstudy/causes/caution.py``: the corrected rule and its claims.

The references are choices and errors worked out by hand, and made-up changes
whose verdicts and standard errors follow from the definitions.
"""

from __future__ import annotations

import numpy as np
import pytest

from lpc.randomness import make_rng
from lpcstudy.causes.caution import (
    RuleChange,
    compare_rules,
    correct_predictions,
    judge_correction,
)
from lpcstudy.causes.equations import EQUATION_REPAIRS


def make_arrays(excess: list[float]) -> dict[str, np.ndarray]:
    """Return four moments that are the same in each case.

    The present rule predicts the errors 4, 4, 4, 1 (it names "equations").
    The noise alone gives 4, 1, 4, 8 at the first three moments ("sensor") and
    1, 1.1, 4, 8 at the last one ("cannot tell"). The mean log of the noise
    parts is smallest for "sensor", so this is the fixed answer. The measured
    errors are 5, 2, 5, 4.
    """
    shape = (4, len(excess))
    noise = np.tile([4.0, 1.0, 4.0, 8.0], (4, 1))
    noise[3] = [1.0, 1.1, 4.0, 8.0]
    arrays = {"excess": np.tile(excess, (4, 1))}
    for k, name in enumerate(EQUATION_REPAIRS):
        arrays[f"guess_{name}"] = np.full(shape, (4.0, 4.0, 4.0, 1.0)[k])
        arrays[f"error_{name}"] = np.full(shape, (5.0, 2.0, 5.0, 4.0)[k])
        arrays[f"noise_{name}"] = np.repeat(noise[:, k : k + 1], shape[1], 1)
    return arrays


def test_only_a_small_excess_changes_the_predictions() -> None:
    """The limit itself still counts as small, as in the two-step rule."""
    arrays = make_arrays([0.4, 0.41])
    before = {name: values.copy() for name, values in arrays.items()}
    found = correct_predictions(arrays)
    for name in EQUATION_REPAIRS:
        noise, guess = arrays[f"noise_{name}"], arrays[f"guess_{name}"]
        assert np.array_equal(found[f"guess_{name}"][:, 0], noise[:, 0])
        assert np.array_equal(found[f"guess_{name}"][:, 1], guess[:, 1])
    for name, values in before.items():
        assert np.array_equal(arrays[name], values)


def test_change_matches_a_hand_calculation() -> None:
    """The correction moves each moment from error 4 to error 2.

    Cases without excess, above the limit, or left out do not count. The
    present names are all wrong. The corrected ones are right at the three
    moments with an answer.
    """
    arrays = make_arrays([0.0, 0.2, 0.3, 1.0])
    keep = np.array([True, True, False, True])
    run = compare_rules(arrays, "chua", "DEV-0", keep)
    assert run.cases.tolist() == [1]
    assert run.excess.tolist() == [0.2]
    # Two logarithms and one difference: a few units of rounding.
    assert run.change == pytest.approx(np.full((4, 1), np.log(0.5)), abs=1e-14)
    assert run.accuracy.tolist() == [[0.0], [1.0]]


def make_run(means, spread=0.0, system="chua", seed="DEV-0") -> RuleChange:
    """Return 400 independent normal changes for each case."""
    noise = make_rng(7, system, seed).normal(0.0, 1.0, (400, len(means)))
    count = len(means)
    return RuleChange(
        system,
        seed,
        np.arange(count),
        np.full(count, 0.2),
        np.array(means) + spread * noise,
        np.zeros((2, count)),
    )


@pytest.mark.parametrize(
    ("first", "second", "helps", "harm", "result"),
    [
        ([-0.3, -0.2], [-0.1], "pass", "pass", "use the correction"),
        ([-0.3, -0.2], [0.1], "inconclusive", "fail", "keep the present rule"),
        ([0.1, 0.2], [0.1], "fail", "fail", "keep the present rule"),
        ([-0.3, -0.2], [], "pass", "inconclusive", "use the correction"),
        ([], [], "inconclusive", "inconclusive", "undecided"),
    ],
)
def test_verdicts_follow_from_the_definitions(
    first, second, helps, harm, result
) -> None:
    """Without noise, only the draw of the cases moves the mean.

    In the second row, all three draws are the case at +0.1 with probability
    1/27 = 3.7%, above the 2.5% of the interval, so it reaches above 0.
    """
    runs = [make_run(first), make_run(second, system="lorenz63")]
    found = judge_correction(runs, 2000, 5, make_rng(1, "caution"))
    assert found["helps"]["verdict"] == helps
    assert found["no_harm"]["lorenz63"]["verdict"] == harm
    assert found["result"] == result


def test_interval_covers_moments_and_cases() -> None:
    """The width follows the standard error of a two-stage draw.

    The case means are +-0.1 in equal numbers, so 40 drawn cases give a
    variance of 0.1^2 / 40. The moments add (about) 1 / (400 * 40) for the
    noise of the cases drawn, and a case drawn twice shares its noise, which
    adds the same amount again: a pair of draws is equal with probability
    1/40, and there are 40 * 39 pairs. The limits of a 95% interval from 2000
    resamples have a standard error of about 5% of their distance, so 15% is
    three standard errors.
    """
    run = make_run([-0.1, 0.1] * 20, spread=1.0)
    found = judge_correction([run], 2000, 1, make_rng(2, "caution"))
    low, high = found["helps"]["interval"]
    spread = np.var(run.change.mean(axis=0)) / 40
    spread += np.mean(run.change.var(axis=0)) / 400 / 40 * (1 + 39 / 40)
    assert high - low == pytest.approx(2 * 1.96 * np.sqrt(spread), rel=0.15)


def test_refuses_the_same_run_twice() -> None:
    """A repeated run would count its cases twice."""
    with pytest.raises(ValueError, match="distinct"):
        judge_correction([make_run([0.1])] * 2, 10, 5, make_rng(3, "caution"))
