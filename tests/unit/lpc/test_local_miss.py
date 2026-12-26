"""Test the estimate of the miss that lets the record choose its smoother."""

from __future__ import annotations

import numpy as np

from lpc.causes.hindcast import PastMisses
from lpc.causes.local_miss import estimate_miss, fit_lines
from lpc.randomness import make_rng


def make_past(
    size: float, count: int = 4000, noise: float = 1.0
) -> tuple[PastMisses, np.ndarray, np.ndarray]:
    """Return past misses with a known mean, and 500 present states.

    The mean miss is ``size * sin(2 x) * y`` at the state ``(x, y)``.
    """
    rng = make_rng(41, "local-miss-test")
    states = rng.uniform(-1.5, 1.5, (count + 500, 2))
    truth = size * np.sin(2 * states[:, 0]) * states[:, 1]
    misses = noise * (truth[:count] + rng.standard_normal(count))
    past = PastMisses(states[:count], misses, np.full(count, noise**2))
    return past, states[count:], truth[count:]


def test_straight_lines_are_exact_on_a_plane() -> None:
    """Without a penalty, a plane has no error at its center (exact).

    The tolerance is 1e4 rounding errors, for the solution of 3 equations.
    """
    rng = make_rng(42, "local-miss-test")
    offsets = rng.normal(size=(50, 12, 2))
    values = 3.0 + offsets @ np.array([2.0, -5.0])
    got = fit_lines(offsets, values, ridge=0.0)
    np.testing.assert_allclose(got, 3.0, rtol=2e-12)


def test_estimate_and_its_variance_match_the_true_miss() -> None:
    """The stated variance is the error against the hidden true miss.

    Reference: the known mean. The stated variance comes from 2500 squared
    errors that hold the noise, whose variance 1 is subtracted, so its standard
    error is about sqrt(2 / 2500) = 0.03. The bound is four times that.
    The scale of the noise cancels.
    """
    past, present, truth = make_past(4.0, noise=0.01)
    found = estimate_miss(past, present, 5)
    error = np.mean((found.mean - truth) ** 2)
    assert abs(found.variance - error) < 0.12
    assert error < 0.05 * np.mean(truth**2)
    np.testing.assert_array_equal(found.square, found.mean**2 + found.variance)


def test_noise_alone_gives_almost_no_miss() -> None:
    """Without a true miss the record chooses a flat estimate near zero.

    Reference: the truth is 0. The mean of 10 neighbors would have a variance
    of 0.1. The record must do ten times better.
    """
    past, present, _ = make_past(0.0)
    found = estimate_miss(past, present, 5)
    assert np.mean(found.mean**2) < 0.01
    assert found.variance < 0.12


def test_shared_noise_is_not_a_miss() -> None:
    """Moments that share their noise do not predict each other.

    The noise is equal in blocks of 5 successive moments, at almost the same
    state. Reference: the true miss is 0. Without the gap, the block predicts
    its own noise, so the estimate keeps about half of it (5 of 10 neighbors).
    With the gap, the other moments show that there is nothing to keep.
    """
    rng = make_rng(43, "local-miss-test")
    states = np.repeat(rng.uniform(-1, 1, (800, 2)), 5, axis=0)
    states += 1e-6 * rng.standard_normal(states.shape)
    misses = np.repeat(rng.standard_normal(800), 5)
    past = PastMisses(states, misses, np.ones(4000))
    present = rng.uniform(-1, 1, (300, 2))
    assert np.mean(estimate_miss(past, present, 0).mean ** 2) > 0.1
    assert np.mean(estimate_miss(past, present, 5).mean ** 2) < 0.01


def test_bad_moments_change_nothing() -> None:
    """Lost forecasts have no place, and a lost present gets no estimate."""
    past, present, _ = make_past(4.0)
    want = estimate_miss(past, present, 5)
    longer = PastMisses(
        np.vstack([past.states, np.full((3, 2), np.nan)]),
        np.append(past.misses, [np.nan, np.inf, 0.0]),
        np.append(past.variances, [1.0, 1.0, 1.0]),
    )
    present = np.vstack([present, [np.nan, 0.0]])
    got = estimate_miss(longer, present, 5)
    assert np.isnan(got.mean[-1])
    assert (got.count, got.slope) == (want.count, want.slope)
    # The lost moments change the median that sets the cut by one rank.
    np.testing.assert_allclose(got.mean[:-1], want.mean, atol=0.05)


def test_short_record_gives_no_estimate() -> None:
    """A record without enough moments outside the gap allows no choice."""
    past, present, _ = make_past(1.0, count=60)
    found = estimate_miss(past, present, 30)
    assert found.count == 0
    assert np.isnan(found.square).all()
