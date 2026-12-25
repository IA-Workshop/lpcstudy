"""Test ``lpcstudy.causes.lengths``: the choice of the window length."""

from __future__ import annotations

from functools import partial

import numpy as np
import pytest

from lpc.randomness import make_rng
from lpcstudy.causes.lengths import LengthTest, judge_lengths


def make_arrays(gain: float) -> dict:
    """Return errors in which the best fixed length differs by level.

    With right equations the longest of three lengths is the best, and with
    wrong equations the shortest is. The past choice is right. At each moment
    the choice of the method changes the error by the factor ``1 - gain``.
    """
    rng = make_rng(41, "lengths-test")
    size = np.array([[4.0, 2.0, 1.0], [1.0, 2.0, 4.0], [1.0, 2.0, 4.0]])
    error = size * np.exp(0.2 * rng.normal(size=(600, 3, 3)))
    moment = np.array([[2, 1, 1]] * 600)
    error[:, 1:, 1] = (1 - gain) * error[:, 1:, 0]
    return {"error": error, "past": np.array([2, 0, 0]), "moment": moment}


def judge(arrays: dict) -> dict:
    """Judge with 300 resamples."""
    return judge_lengths(arrays, partial(make_rng, 42, "lengths-test"), 300, 5)


def test_right_choices_pass() -> None:
    """The log ratios are those that the errors were made from.

    Reference: against the longest length the past choice gains log 4 at two
    of three levels and nothing at the first, so the mean is -2/3 log 4. The
    noise of a mean over 600 moments is 0.2 sqrt(2) / sqrt(600) = 0.012 or
    less, so 0.06 is five standard errors. The gain of each moment is exact.
    """
    cells = judge(make_arrays(0.2))
    assert cells["moment_length"]["verdict"] == "pass"
    assert cells["moment_length"]["estimate"] == pytest.approx(np.log(0.8))
    claim = cells["past_length"]
    assert claim["verdict"] == "pass"
    want = -2 / 3 * np.log(4)
    assert abs(claim["against_longest"]["estimate"] - want) < 0.06
    assert claim["past"] == [2, 0, 0]


def test_worse_choices_fail() -> None:
    """A choice that raises every error fails."""
    assert judge(make_arrays(-0.2))["moment_length"]["verdict"] == "fail"
    arrays = make_arrays(0.2) | {"past": np.array([0, 2, 2])}
    assert judge(arrays)["past_length"]["verdict"] == "fail"


@pytest.mark.parametrize("windows", [(1,), (2, 1), (0, 1), (1, 1, 2)])
def test_bad_lengths_are_refused(windows) -> None:
    """The lengths must be at least two, positive and increasing."""
    with pytest.raises(ValueError):
        LengthTest(windows)
