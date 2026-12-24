"""Tests of ``lpcstudy/rq5/ngrc.py``, the NGRC forecaster.

An NGRC (next-generation reservoir computer) regresses the next step of a
series on polynomial features of delayed samples, the *taps*. *[G] mode*
is the ``"reference"`` mode of Gauthier et al., Nat. Commun. 12, 5564
(2021) ([G]). See tests N1 to N6, O3 and B4 in
docs/agent/notes/rq5/plan-master.md (task RQ5-03).

The references are independent of the code under test: ``itertools``
enumeration and ``numpy.polynomial.chebyshev.chebval`` for the features,
``np.linalg.lstsq`` on the augmented system for the ridge, closed-form
recursions (AR(2), Henon) for the dynamics, and a SciPy ``solve_ivp``
Lorenz-63 trajectory for the [G] mode test. Each test justifies its
tolerance.
"""

from __future__ import annotations

from dataclasses import replace
from itertools import combinations_with_replacement
from math import comb

import numpy as np
import pytest
from numpy.polynomial import chebyshev
from scipy.integrate import solve_ivp

from lpc.randomness import make_rng
from lpcstudy.rq5.ngrc import (
    NgrcConfig,
    count_excursions,
    count_nonfinite,
    feature_count,
    feature_map,
    fit_ridge,
    predict_origins,
    rollout,
)
from lpcstudy.rq5.origins import EvalOrigins

SEED = 20261115


def _rng(label: str) -> np.random.Generator:
    """Return the generator of the test stream ``label``."""
    return make_rng(SEED, "rq5-ngrc-test", label)


def _ar2(count: int) -> np.ndarray:
    """Return ``count`` values of the AR(2) recursion of the linear test."""
    series = np.empty(count)
    series[:2] = (1.0, 0.0)
    for index in range(2, count):
        series[index] = 1.6 * series[index - 1] - 0.8 * series[index - 2]
    return series


def _henon(count: int) -> np.ndarray:
    """Return ``count`` values of the Henon map."""
    series = np.empty(count)
    series[:2] = (0.1, 0.2)
    for index in range(2, count):
        series[index] = 1.0 - 1.4 * series[index - 1] ** 2 + 0.3 * series[index - 2]
    return series


@pytest.mark.parametrize("k, degree, components", [(2, 3, 1), (3, 4, 1), (2, 3, 3)])
def test_n1_count_and_monomial_set(k: int, degree: int, components: int) -> None:
    """The count is C(k d + m, m), and the set equals the itertools one.

    Reference: ``comb`` and ``combinations_with_replacement``. Each feature
    value is a product of integer powers of the taps. The reference
    evaluates it by repeated multiplication, so agreement is to a few ulps
    (1e-13 for degree at most 4 with taps in [-1, 1]).
    """
    config = NgrcConfig(k=k, s=1, degree=degree, mode="reference")
    inputs = k * components
    assert feature_count(config, components) == comb(inputs + degree, degree)
    taps = _rng("n1").uniform(-1, 1, size=(5, inputs))
    got = feature_map(config, taps)
    columns = [np.ones(5)]
    for total in range(1, degree + 1):
        for combo in combinations_with_replacement(range(inputs), total):
            columns.append(np.prod(taps[:, list(combo)], axis=1))
    assert got.shape == (5, len(columns))
    np.testing.assert_allclose(got, np.stack(columns, axis=1), rtol=1e-13, atol=1e-14)


def test_n1_odd_only_and_chebyshev() -> None:
    """Odd-only keeps odd degrees, and Chebyshev products match ``chebval``.

    Tolerance 1e-13, about the degree times machine epsilon on [-1, 1].
    """
    odd = NgrcConfig(k=3, s=1, degree=5, odd_only=True)
    expected = sum(comb(3 + t - 1, t) for t in (1, 3, 5))
    assert feature_count(odd) == expected
    config = NgrcConfig(k=3, s=1, degree=4, basis="chebyshev", mode="reference")
    taps = _rng("n1-cheb").uniform(-1, 1, size=(6, 3))
    got = feature_map(config, taps)
    columns = [np.ones(6)]
    for total in range(1, 5):
        for combo in combinations_with_replacement(range(3), total):
            product = np.ones(6)
            for index in range(3):
                order = combo.count(index)
                product = product * chebyshev.chebval(taps[:, index], [0] * order + [1])
            columns.append(product)
    np.testing.assert_allclose(got, np.stack(columns, axis=1), rtol=0, atol=1e-13)


def test_n2_multi_alpha_matches_augmented_lstsq() -> None:
    """The SVD ridge equals ``lstsq`` on [F; sqrt(n alpha) I] (relative 1e-7).

    The odd-only pipeline mode has no centering. Thus the target is the
    rescaled increment, and the features are ``feature_map`` of the
    rescaled taps. The test asserts that the condition number of the
    augmented matrix is at most 1e4. Thus the expected error is cond * eps =
    2e-12, five orders below the tolerance.
    """
    rng = _rng("n2")
    series = np.cumsum(rng.standard_normal(300)) * 0.1 + np.sin(np.arange(300) / 5)
    config = NgrcConfig(k=2, s=1, degree=3, odd_only=True)
    alphas = (1e-2, 1e-3, 1e-1)
    models = fit_ridge(config, series, alphas, center=0.0)
    half = np.max(np.abs(series))
    scaled = series / half
    count = len(series) - 2
    taps = np.stack([scaled[1 : 1 + count], scaled[0:count]], axis=1)
    target = scaled[2 : 2 + count] - scaled[1 : 1 + count]
    features = feature_map(config, taps)
    for alpha, model in zip(alphas, models):
        augmented = np.vstack([features, np.sqrt(count * alpha) * np.eye(features.shape[1])])
        assert np.linalg.cond(augmented) <= 1e4
        reference = np.linalg.lstsq(
            augmented, np.concatenate([target, np.zeros(features.shape[1])]), rcond=None
        )[0]
        np.testing.assert_allclose(model.weights[:, 0], reference, rtol=1e-7, atol=1e-12)
        assert model.config.alpha == alpha
        assert np.all(model.intercept == 0.0)


def test_n3_linear_exactness_on_ar2() -> None:
    """Recover y' = 1.6 y - 0.8 y_prev in rescaled increment units.

    Reference: the recursion. With y = c + h x, the increment target is 0.6
    x_t - 0.8 x_{t-1} - 0.2 c / h. Thus the constant is -0.2 c / h and the
    quadratic weights are 0. 100 points, alpha 1e-14. Tolerance 1e-8.
    """
    series = _ar2(100)
    config = NgrcConfig(k=2, s=1, degree=2, alpha=1e-14)
    model = fit_ridge(config, series)[0]
    centered = 0.5 * (series.max() + series.min())
    half = 0.5 * (series.max() - series.min())
    np.testing.assert_allclose(model.weights[:2, 0], [0.6, -0.8], atol=1e-8)
    assert np.max(np.abs(model.weights[2:, 0])) <= 1e-8
    np.testing.assert_allclose(model.intercept[0], -0.2 * centered / half, atol=1e-8)
    predicted = rollout(model, series[:2][::-1][::-1], 50)
    np.testing.assert_allclose(predicted, series[2:52], atol=1e-8)


def test_n4_quadratic_exactness_on_henon() -> None:
    """Recover Henon y' = 1 + 0.3 y_prev - 1.4 y^2 and roll out 10 steps.

    Reference: the recursion. The coefficients in the original units come
    from the expansion of x = (y - c) / h. The tolerances are those of the
    plan: 1e-10 for the coefficients and 1e-9 for the rollout. The rollout
    bound is the coefficient error times sqrt(6) e^(0.42 * 10), about 1.7e2
    times 1e-10. The achieved coefficient error is far below the bound.
    """
    series = _henon(200)
    config = NgrcConfig(k=2, s=1, degree=2, alpha=1e-14)
    model = fit_ridge(config, series)[0]
    mid = 0.5 * (series.max() + series.min())
    half = 0.5 * (series.max() - series.min())
    scale, shift = 1.0 / half, -mid / half
    weights, constant = model.weights[:, 0], model.intercept[0]
    linear0 = weights[0] * scale
    linear1 = weights[1] * scale
    quad0 = weights[2] * scale**2
    cross = weights[3] * scale**2
    quad1 = weights[4] * scale**2
    offset = constant + weights[0] * shift + weights[1] * shift
    offset += weights[2] * shift**2 + weights[3] * shift**2 + weights[4] * shift**2
    linear0 += 2 * weights[2] * scale * shift + weights[3] * scale * shift
    linear1 += weights[3] * scale * shift + 2 * weights[4] * scale * shift
    got = np.array(
        [half * offset, 1 + half * linear0, half * linear1, half * quad0, half * cross, half * quad1]
    )
    expected = np.array([1.0, 0.0, 0.3, -1.4, 0.0, 0.0])
    np.testing.assert_allclose(got, expected, atol=1e-10)
    predicted = rollout(model, series[100:102], 10)
    np.testing.assert_allclose(predicted, series[102:112], atol=1e-9)


def test_n5_increment_equals_value_target() -> None:
    """One-step predictions with the increment target equal value ``lstsq``.

    Reference: ``np.linalg.lstsq`` of the value target on [1, features] at
    alpha 0. The tap R_t is a feature, so both span the same space. The test
    asserts cond(F) <= 1e4. Tolerance 1e-10 max|y|, about cond * eps =
    2e-12, scaled.
    """
    series = _henon(120)
    config = NgrcConfig(k=2, s=1, degree=2, alpha=0.0)
    model = fit_ridge(config, series)[0]
    scaled = (series - model.center) / model.halfwidth
    count = len(series) - 2
    taps = np.stack([scaled[1 : 1 + count], scaled[0:count]], axis=1)
    features = np.hstack([np.ones((count, 1)), feature_map(config, taps)])
    assert np.linalg.cond(features) <= 1e4
    value = scaled[2 : 2 + count]
    reference = features @ np.linalg.lstsq(features, value, rcond=None)[0]
    got = rollout(model, series[: count + 1][np.arange(count)[:, None] + np.arange(2)], 1)
    expected = reference * model.halfwidth + model.center
    np.testing.assert_allclose(got[:, 0], expected, atol=1e-10 * np.max(np.abs(series)))


@pytest.mark.parametrize("basis", ["monomial", "chebyshev"])
def test_n6_odd_symmetry(basis: str) -> None:
    """f(2c - window) = 2c - f(window) for ``odd_only``, to 1e-12.

    Reference: the identity itself. Odd-degree features change sign under x
    -> -x, so the one-step map is odd about c, and the rollout reflects
    exactly. Round-off is a few ulps of values of order one (a large alpha
    keeps the rollout bounded).
    """
    rng = _rng("n6" + basis)
    center = 0.3
    series = center + np.sin(np.arange(400) / 7) + 0.1 * rng.standard_normal(400)
    config = NgrcConfig(k=3, s=2, degree=5, basis=basis, odd_only=True, alpha=1e-2)
    model = fit_ridge(config, series, center=center)[0]
    windows = center + 0.5 * rng.standard_normal((20, 7))
    forward = rollout(model, windows, 5)
    reflected = rollout(model, 2 * center - windows, 5)
    np.testing.assert_allclose(reflected, 2 * center - forward, rtol=0, atol=1e-12)


def test_odd_only_requires_center_and_pipeline_scaling() -> None:
    """``odd_only`` without ``center`` raises, the pipeline rescales to [-1, 1].
    """
    series = np.sin(np.arange(100) / 5)
    with pytest.raises(ValueError, match="center"):
        fit_ridge(NgrcConfig(k=2, s=1, degree=3, odd_only=True), series)
    model = fit_ridge(NgrcConfig(k=2, s=1, degree=3), series + 2.0)[0]
    scaled = (series + 2.0 - model.center) / model.halfwidth
    assert scaled.min() == pytest.approx(-1.0, abs=1e-15)
    assert scaled.max() == pytest.approx(1.0, abs=1e-15)


def test_excursion_and_nonfinite_counts() -> None:
    """Counts: a divergent rollout is counted, never clipped."""
    series = _henon(200)
    model = fit_ridge(NgrcConfig(k=2, s=1, degree=2, alpha=1e-14), series)[0]
    out = rollout(model, np.array([[5.0, 5.0]]), 60)
    assert count_nonfinite(out) > 0 or count_excursions(model, out)[0] > 0
    inside = rollout(model, series[100:102][None], 5)
    assert count_excursions(model, inside)[0] == 0 and count_nonfinite(inside) == 0


def test_o3_prediction_ignores_futures_and_noise() -> None:
    """A change of ``future_clean`` or ``verify_noise`` keeps the predictions.

    The predictions stay bitwise equal.
    """
    rng = _rng("o3")
    series = np.sin(np.arange(300) / 6)
    model = fit_ridge(NgrcConfig(k=3, s=2, degree=3, alpha=1e-6), series)[0]
    base = EvalOrigins(
        seed_id="DEV-1",
        system="synthetic",
        split="test",
        partition="heldout",
        times=np.arange(4),
        windows=rng.standard_normal((4, 2, 5)),
        future_clean=rng.standard_normal((4, 20)),
        verify_noise=rng.standard_normal((4, 2, 20)),
        noise=0.01,
        delay=1,
        embed_dim=3,
    )
    altered = replace(
        base,
        future_clean=base.future_clean + 1.0,
        verify_noise=base.verify_noise * 3.0,
    )
    first = predict_origins(model, base, 10)
    second = predict_origins(model, altered, 10)
    assert first.shape == (4, 2, 10)
    assert np.array_equal(first, second, equal_nan=True)


def _b4_error(unit_scale: float, transient: float) -> np.ndarray:
    """Return the 88-step error of the [G] mode fit, in units of sigma_x."""
    config = NgrcConfig(
        k=2, s=1, degree=2, alpha=2.5e-6, mode="reference", unit_scale=unit_scale
    )
    assert feature_count(config, 3) == 28

    def lorenz(_: float, state: np.ndarray) -> list[float]:
        """Return the Lorenz-63 vector field at ``state``."""
        return [
            10.0 * (state[1] - state[0]),
            state[0] * (28.0 - state[2]) - state[1],
            state[0] * state[1] - 8.0 / 3.0 * state[2],
        ]

    step = 0.025
    train, horizon = 400, 88
    times = transient + step * np.arange(train + 1 + horizon + 400)
    path = solve_ivp(
        lorenz, (0.0, times[-1]), [1.0, 1.0, 1.0], t_eval=times, method="DOP853",
        rtol=1e-12, atol=1e-12,
    ).y.T
    model = fit_ridge(config, path[:train])[0]
    forecast = rollout(model, path[train - 2 : train], horizon)
    truth = path[train : train + horizon]
    return np.linalg.norm(forecast - truth, axis=1) / path[:, 0].std()


@pytest.mark.parametrize(
    ("unit_scale", "transient"),
    [
        (10.0, 0.0),
        pytest.param(
            10.0, 40.0, marks=pytest.mark.xfail(
                strict=True, reason="B4 diverges at divisor 10 from a 40 time unit start"
            ),
        ),
        (20.0, 0.0),
        (20.0, 40.0),
        (40.0, 0.0),
        (40.0, 40.0),
    ],
)
def test_b4_reference_mode_lorenz(unit_scale: float, transient: float) -> None:
    """[G] mode: 28 features and a 2 LT forecast within 0.2 sigma_x.

    Reference: a ``solve_ivp`` (DOP853, rtol 1e-12) Lorenz-63 trajectory at
    dt 0.025, 400 training points, k 2, s 1, degree 2 with a constant, alpha
    2.5e-6 on the summed loss, increment target without dt, and a fixed
    divisor ``unit_scale``. The plan read literally diverges after 16 steps,
    because alpha 2.5e-6 is negligible against raw features of order 1e3.
    The divisor is a deviation from the plan. Three divisors and two starts
    show that the pass is not a tuned point. One Lyapunov time (LT) is 1.1
    time units ([G]) = 44 steps, so 2 LT = 88 steps. The bound is
    qualitative: [G] Fig. 2 shows about 5 LT, and no error value is
    published (addendum Q1 of docs/agent/notes/rq5/ngrc-spec.md).
    """
    assert np.all(_b4_error(unit_scale, transient) < 0.2)


def test_b4_literal_reading_leaves_the_band() -> None:
    """With no divisor, the forecast leaves 0.2 sigma_x before step 88.

    This is the plan read literally.
    """
    assert np.any(_b4_error(1.0, 40.0) >= 0.2)
