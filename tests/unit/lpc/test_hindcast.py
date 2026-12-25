"""Test ``lpc.causes.hindcast``: the mean miss of the past forecasts."""

from __future__ import annotations

import numpy as np
import pytest

from lpc.causes.hindcast import (
    PastMisses,
    adapt_setting,
    best_on_past,
    mean_miss,
    systematic_square,
)
from lpc.randomness import make_rng


def test_mean_miss_is_the_weighted_mean_of_the_nearest() -> None:
    """The mean equals a direct sum over all distances.

    Reference: ``numpy.average`` over the neighbors from a full sort. A few
    products per value, so 1e-12 covers rounding.
    """
    rng = make_rng(31, "hindcast-test")
    states, present = rng.normal(size=(400, 3)), rng.normal(size=(8, 3))
    misses, variances = rng.normal(size=400), rng.uniform(0.5, 2.0, 400)
    mean, variance = mean_miss(PastMisses(states, misses, variances), present)
    for i in range(8):
        near = np.argsort(np.sum((states - present[i]) ** 2, axis=1))[:20]
        want, total = np.average(
            misses[near], weights=1.0 / variances[near], returned=True
        )
        assert mean[i] == pytest.approx(want, rel=1e-12, abs=1e-12)
        assert variance[i] == pytest.approx(1.0 / total, rel=1e-12)


def test_noise_alone_rarely_counts() -> None:
    """Without a systematic miss, 0.27% of the means count.

    Reference: the two-sided tail of the normal distribution at 3 standard
    errors, 0.0027. With 200 000 independent means its standard error is
    1.2e-4, so 6e-4 is five standard errors.
    """
    rng = make_rng(32, "hindcast-test")
    variance = rng.uniform(0.5, 2.0, 200_000)
    mean = np.sqrt(variance) * rng.standard_normal(200_000)
    square = systematic_square(mean, variance)
    assert abs(np.mean(square > 0) - 0.0027) < 6e-4
    assert np.all(square >= 0)


def test_square_of_a_clear_miss_is_unbiased() -> None:
    """The mean of the squares is the square of the true miss.

    The miss is 10 standard errors, so the threshold never acts. The squared
    mean has a standard deviation of about 20, so over 200 000 draws the mean
    has a standard error of 0.045, and 0.23 is five of them. Without the
    subtraction the result would be too large by 1.
    """
    rng = make_rng(33, "hindcast-test")
    mean = 10.0 + rng.standard_normal(200_000)
    square = systematic_square(mean, np.ones(200_000))
    assert abs(np.mean(square) - 100.0) < 0.23


def test_bad_inputs_are_refused() -> None:
    """One neighbor has no mean, and a low threshold gives negative squares."""
    past = PastMisses(np.zeros((5, 3)), np.zeros(5), np.ones(5))
    for count in (1, 6):
        with pytest.raises(ValueError, match="average"):
            mean_miss(past, np.zeros((1, 3)), count)
    with pytest.raises(ValueError, match="threshold"):
        systematic_square(np.ones(2), np.ones(2), 0.5)


def test_best_setting_ignores_a_few_huge_misses() -> None:
    """The median names the second setting, although its mean is worse."""
    misses = np.tile([-0.2, 0.1, 0.3], (100, 1))
    misses[:10, 1] = 50.0
    assert best_on_past(misses) == 1


def test_setting_changes_only_for_a_clear_gain() -> None:
    """The choices are those that a reader gives by hand (exact)."""
    predicted = np.array(
        [[1.0, 1.2, 3.0], [1.0, 1.3, 3.0], [2.0, 1.0, 0.5], [np.nan, 9.0, 1.0]]
    )
    assert adapt_setting(predicted, 1, 1.25).tolist() == [1, 0, 2, 1]
