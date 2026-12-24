"""Tests of ``lpcstudy/rq5/ngrc_rollout.py``, the NGRC rollout on JAX.

The references are independent of the JAX code: a linear recursion that is
advanced by hand, and the NumPy rollout ``ngrc.rollout``. The tolerance is
the rounding bound of one step, which ``step_bound`` derives.
"""

from __future__ import annotations

from dataclasses import replace

import numpy as np
import pytest

from lpc.randomness import make_rng
from lpcstudy.rq5.ngrc import NgrcConfig, NgrcModel, fit_ridge, rollout
from lpcstudy.rq5.ngrc_rollout import (
    ROWS,
    rollout_device,
    step_bound,
    step_ratio,
)

SEED = 20261224


def make_series(count: int) -> np.ndarray:
    """Return a noisy sum of two sines, with ``count`` samples."""
    time = np.arange(count)
    noise = make_rng(SEED, "ngrc-rollout-test").normal(size=count)
    return np.sin(0.15 * time) + 0.5 * np.sin(0.37 * time) + 0.02 * noise


def make_windows(series: np.ndarray, look: int, count: int) -> np.ndarray:
    """Return the first ``count`` windows of ``look`` samples."""
    return np.lib.stride_tricks.sliding_window_view(series, look)[:count]


@pytest.mark.parametrize("basis", ["monomial", "chebyshev"])
@pytest.mark.parametrize("odd_only", [False, True])
def test_steps_match_numpy(basis: str, odd_only: bool) -> None:
    """Each step differs from the NumPy step by less than the bound."""
    series = make_series(1500)
    config = NgrcConfig(4, 3, 5, basis, odd_only, alpha=1e-8)
    model = fit_ridge(config, series, center=0.0 if odd_only else None)[0]
    windows = make_windows(series, 12, 50)
    path = rollout_device(model, windows, 40)
    assert path.shape == (50, 40)
    ratio, left_out = step_ratio(model, windows, path)
    assert left_out == 0
    assert ratio <= 1.0


def test_ratio_detects_wrong_weight() -> None:
    """A relative error of 1e-6 in the largest weight exceeds the bound.

    Thus the bound is not so wide that it accepts a wrong model.
    """
    series = make_series(1500)
    model = fit_ridge(NgrcConfig(4, 3, 5, alpha=1e-8), series)[0]
    weights = model.weights.copy()
    weights[np.abs(weights).argmax()] *= 1.0 + 1e-6
    windows = make_windows(series, 12, 50)
    path = rollout_device(replace(model, weights=weights), windows, 40)
    assert step_ratio(model, windows, path)[0] > 10.0


def test_linear_recursion_by_hand() -> None:
    """A model with linear features follows its recursion.

    Reference: ``y[t+1] = 1.6 y[t] - 0.8 y[t-1]``, advanced in Python. The
    model predicts the increment, so its weights are 0.6 and -0.8. The
    recursion is damped (spectral radius 0.89), so errors do not accumulate:
    20 steps with fewer than 10 roundings each stay below 200 u = 2.2e-14 of
    values of at most about 2.
    """
    model = NgrcModel(
        NgrcConfig(2, 1, 1),
        center=np.zeros(1),
        halfwidth=np.ones(1),
        weights=np.array([[0.6], [-0.8]]),
        intercept=np.zeros(1),
        vector=False,
    )
    past, now = 0.0, 1.0
    expected = []
    for _ in range(20):
        past, now = now, 1.6 * now - 0.8 * past
        expected.append(now)
    path = rollout_device(model, np.array([[0.0, 1.0]]), 20)
    np.testing.assert_allclose(path[0], expected, rtol=0, atol=5e-14)


def test_vector_reference_mode() -> None:
    """A three-component model with a constant matches the NumPy step.

    One step with 28 features has fewer than 100 roundings of terms of
    order 1 (weights and inputs below 1 here), hence 1e-13.
    """
    rng = make_rng(SEED, "ngrc-rollout-vector")
    config = NgrcConfig(2, 1, 2, mode="reference")
    model = NgrcModel(
        config,
        center=np.zeros(3),
        halfwidth=np.ones(3),
        weights=rng.uniform(-0.1, 0.1, size=(28, 3)),
        intercept=np.zeros(3),
        vector=True,
    )
    windows = rng.uniform(-1, 1, size=(5, 2, 2, 3))
    path = rollout_device(model, windows, 1)
    assert path.shape == (5, 2, 1, 3)
    np.testing.assert_allclose(
        path, rollout(model, windows, 1), rtol=0, atol=1e-13
    )


def test_batches_join_in_order() -> None:
    """More rollouts than one batch holds give the rows of small calls.

    The window is constant along each row, and the model repeats the last
    value, so row ``i`` must equal its start value exactly.
    """
    model = NgrcModel(
        NgrcConfig(1, 1, 1),
        center=np.zeros(1),
        halfwidth=np.ones(1),
        weights=np.zeros((1, 1)),
        intercept=np.zeros(1),
        vector=False,
    )
    start = np.arange(ROWS + 7, dtype=float)[:, None]
    path = rollout_device(model, start, 2)
    np.testing.assert_array_equal(path, np.repeat(start, 2, axis=1))


def test_divergence_is_not_hidden() -> None:
    """A divergent rollout gives non-finite values, and they are counted."""
    model = NgrcModel(
        NgrcConfig(1, 1, 3),
        center=np.zeros(1),
        halfwidth=np.ones(1),
        weights=np.array([[0.0], [0.0], [1.0]]),
        intercept=np.zeros(1),
        vector=False,
    )
    windows = np.array([[3.0], [0.0]])
    path = rollout_device(model, windows, 12)
    assert not np.isfinite(path[0]).all()
    assert (path[1] == 0.0).all()
    assert step_ratio(model, windows, path)[1] > 0


def test_shape_errors() -> None:
    """Wrong shapes and a vector bound are refused."""
    series = make_series(200)
    model = fit_ridge(NgrcConfig(3, 2, 2), series)[0]
    with pytest.raises(ValueError, match="shorter than lookback"):
        rollout_device(model, series[None, :4], 3)
    pair = np.stack([series, series[::-1]], axis=1)
    vector = fit_ridge(NgrcConfig(2, 1, 2), pair)[0]
    with pytest.raises(ValueError, match="components"):
        rollout_device(vector, series[None, :5, None], 3)
    with pytest.raises(ValueError, match="scalar"):
        step_bound(vector, series[None, :5])
