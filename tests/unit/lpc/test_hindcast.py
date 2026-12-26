"""Test ``lpc.causes.hindcast``: the mean miss of the past forecasts."""

from __future__ import annotations

import numpy as np
import pytest

from lpc.causes.hindcast import (
    PastMisses,
    adapt_setting,
    best_on_past,
    excess_spread,
    expected_square,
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


def test_excess_spread_finds_the_added_variance() -> None:
    """The excess is the ratio of the two variances that made the misses.

    The noise has the variance 1 and the equations add 3. The median of 40 000
    absolute normal values has a relative standard error of 0.6%, so the ratio
    4 has one of about 0.05, and 0.25 is five of them. A few huge misses do not
    matter. Without an added miss the value is exactly 0.
    """
    rng = make_rng(37, "hindcast-test")
    misses, states = rng.normal(size=40_000), np.zeros((40_000, 1))
    past = PastMisses(states, misses, np.ones(40_000))
    assert excess_spread(past) == 0.0
    wrong = 2.0 * misses
    wrong[:20] = 1e6
    past = PastMisses(states, wrong, np.ones(40_000))
    assert abs(excess_spread(past) - 3.0) < 0.25


def test_expected_square_is_the_mean_given_the_data() -> None:
    """The estimate is unbiased for every size of the local mean.

    Reference: a simulation of the same model. The miss has the variance 0.5
    and the noise of a mean over 20 moments has the variance 1/20. In ten
    groups sorted by the observed mean, the average squared miss must equal
    the average estimate. Each group has 100 000 draws and a relative standard
    deviation below 1.5, so 0.5% is one standard error, and 2.5% is five.
    """
    rng = make_rng(38, "hindcast-test")
    miss = np.sqrt(0.5) * rng.normal(size=1_000_000)
    mean = miss + np.sqrt(1 / 20) * rng.normal(size=1_000_000)
    variance = np.full(1_000_000, 1 / 20)
    got = expected_square(mean, variance, 0.5, 20)
    order = np.argsort(np.abs(mean)).reshape(10, -1)
    want = np.mean(miss[order] ** 2, axis=1)
    np.testing.assert_allclose(got[order].mean(axis=1), want, rtol=0.025)
    assert np.all(expected_square(mean, variance, 0.0) == 0.0)


def test_failed_forecasts_are_left_out_and_count_as_misses() -> None:
    """A forecast that ran off to infinity changes no local mean.

    Reference: the same record without the failed moments. In the medians over
    the whole record each failure counts as the largest miss.
    """
    rng = make_rng(39, "hindcast-test")
    states, misses = rng.normal(size=(400, 2)), rng.normal(size=400)
    present = rng.normal(size=(7, 2))
    want = mean_miss(PastMisses(states, misses, np.ones(400)), present)
    bad_states = np.vstack([states, [[np.nan, 0.0], [0.0, 0.0]]])
    bad_misses = np.append(misses, [np.nan, np.inf])
    past = PastMisses(bad_states, bad_misses, np.ones(402))
    assert np.sum(~past.usable) == 2
    present = np.vstack([present, [[np.inf, 0.0]]])
    for got, right in zip(mean_miss(past, present), want, strict=True):
        np.testing.assert_array_equal(got[:7], right)
        assert np.isnan(got[7])
    columns = np.column_stack([np.ones(5), [0.1, 0.1, np.nan, np.nan, np.inf]])
    assert best_on_past(columns) == 0
    half = PastMisses(states[:4], np.array([0, 0, np.inf, np.nan]), np.ones(4))
    assert excess_spread(half) == np.inf
    # Then the local mean counts in full.
    np.testing.assert_allclose(
        expected_square(np.ones(1), np.ones(1), np.inf), 2.0, rtol=1e-15
    )


def test_record_without_a_forecast_gives_no_local_mean() -> None:
    """Equations without an attractor lose every stored forecast.

    Then there is no local mean, but the whole record still raises the alarm.
    """
    past = PastMisses(np.zeros((30, 2)), np.full(30, np.nan), np.ones(30))
    mean, variance = mean_miss(past, np.zeros((3, 2)))
    assert np.isnan(mean).all() and np.isnan(variance).all()
    assert excess_spread(past) == np.inf
