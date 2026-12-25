"""Test the conditions screen: the arithmetic modes, the fit and the scores.

The references are independent of the code under test: exact float64 sums,
``numpy.linalg.pinv``, the frozen flow map of ``systems.py``, a linear system
with a closed-form answer, and hand-computed scores.
"""

from __future__ import annotations

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from lpc.alignment import kernels
from lpc.alignment.arithmetic import ScreenSettings, make_stepper, two_sum
from lpc.alignment.kernels import factor_columns
from lpc.alignment.shares import explained_share, shapley_shares
from lpc.randomness import make_rng
from lpcstudy.systems.catalog import SYSTEMS
from lpc.systems.orbits import make_flow_step, simulate_trajectory
from lpcstudy.screens import rules
from lpcstudy.screens.condition_scores import score_horizon
from lpcstudy.screens.rules import alignment_rule
from lpcstudy.screens.tables import at_horizon

INTERVALS = {"lorenz63": 0.0368, "rossler": 0.467, "chua": 0.0774}
"""Observation intervals near those of the study (natural time units)."""


def attractor_states(system: str, count: int) -> np.ndarray:
    """Return ``count`` separate float64 states on the attractor."""
    spec = SYSTEMS[system]
    step = make_flow_step(spec, spec.params, INTERVALS[system])
    orbit = simulate_trajectory(
        step, jnp.asarray(spec.initial_state), 2000 + 15 * count
    )
    return orbit[2000::15]


def run_orbit(system: str, precision: str, states: np.ndarray, steps: int):
    """Return the leading part of each state after ``steps`` steps."""
    stepper = make_stepper(SYSTEMS[system], INTERVALS[system], precision)

    def one(state):
        """Move one state."""
        stored = jax.lax.fori_loop(
            0, steps, lambda _, s: stepper.step(s), stepper.lift(state)
        )
        return stepper.read(stored)

    return np.asarray(jax.jit(jax.vmap(one))(jnp.asarray(states)), np.float64)


def test_two_sum_is_exact_in_float32() -> None:
    """The rounded sum plus its error is the exact sum.

    The reference is the sum in float64. It is exact here, because the two
    numbers together span fewer than 53 bits.
    """
    rng = np.random.default_rng(1)
    a = rng.standard_normal(1000).astype(np.float32)
    b = (1e-4 * rng.standard_normal(1000)).astype(np.float32)
    total, error = map(np.asarray, jax.jit(two_sum)(a, b))
    np.testing.assert_array_equal(
        total.astype(np.float64) + error, a.astype(np.float64) + b
    )
    assert np.any(error != 0)


@pytest.mark.parametrize("columns", [3, 4])
def test_factor_columns_matches_pinv(columns: int) -> None:
    """The solution and the inverse factor agree with NumPy.

    The condition number of these random matrices is below 100, so the error
    is at most about 100 * 100 * 2.2e-16 = 2e-12.
    """
    rng = np.random.default_rng(2)
    matrix = rng.standard_normal((200, 7 + columns, columns))
    rhs = rng.standard_normal((200, 7 + columns))
    inverse, solution = map(
        np.asarray, jax.jit(jax.vmap(factor_columns))(matrix, rhs)
    )
    pinv = np.linalg.pinv(matrix)
    np.testing.assert_allclose(
        solution, np.einsum("nij,nj->ni", pinv, rhs), atol=2e-12
    )
    np.testing.assert_allclose(
        inverse @ inverse.transpose(0, 2, 1),
        pinv @ pinv.transpose(0, 2, 1),
        atol=2e-12,
    )


def test_factor_columns_survives_float32_conditioning() -> None:
    """An ill-conditioned float32 fit keeps digits that ``A^T A`` loses.

    The Lauchli matrix with ``e = 1e-4`` has condition number 1.7e4. Its
    square, 3e8, is above 1/eps = 1.7e7 of float32, so ``A^T A`` is singular
    there. The backward-stable method has a relative error of about
    1.7e4 * 6e-8 = 1e-3 times a small constant.
    """
    small = 1e-4
    matrix = np.vstack([np.ones(3), small * np.eye(3)]).astype(np.float32)
    exact = np.array([1.0, 2.0, 3.0])
    rhs = (matrix.astype(np.float64) @ exact).astype(np.float32)
    normal = matrix.T @ matrix
    assert np.linalg.matrix_rank(normal) < 3
    _, solution = factor_columns(jnp.asarray(matrix), jnp.asarray(rhs))
    np.testing.assert_allclose(np.asarray(solution), exact, rtol=2e-2)


@pytest.mark.parametrize("system", sorted(INTERVALS))
def test_double_mode_is_the_flow_map(system: str) -> None:
    """The double mode follows ``make_flow_step`` to round-off.

    Ten steps are a third of a Lyapunov time, so an error does not grow by
    more than about 100. The bound is 1e-12 of the state size.
    """
    states = attractor_states(system, 50)
    spec = SYSTEMS[system]
    step = make_flow_step(spec, spec.params, INTERVALS[system])
    expected = jax.jit(
        jax.vmap(lambda s: jax.lax.fori_loop(0, 10, lambda _, c: step(c), s))
    )(states)
    actual = run_orbit(system, "double", states, 10)
    np.testing.assert_allclose(
        actual, np.asarray(expected), atol=1e-12 * np.abs(states).max()
    )


@pytest.mark.parametrize("system", sorted(INTERVALS))
def test_paired_state_reduces_rounding_error(system: str) -> None:
    """The pair has at most half the float32 error after 2 Lyapunov times.

    The reference is the float64 orbit of the same scheme, so the truncation
    error cancels. An exploratory comparison before this test gave factors of
    2.9 (Chua) to 6 for the root-mean-square error; 2 is the bound here.
    """
    states = attractor_states(system, 400)
    exact = run_orbit(system, "double", states, 60)

    def error(precision: str) -> float:
        """Return the root-mean-square error of one mode."""
        gap = run_orbit(system, precision, states, 60) - exact
        return float(np.sqrt(np.mean(gap**2)))

    assert error("paired") < 0.5 * error("single")


def test_explained_share_is_r2_with_unit_slope() -> None:
    """A shifted prediction is perfect, and a wrong slope costs R^2."""
    target = np.array([0.0, 1.0, 2.0, 3.0])
    assert explained_share(target + 5.0, target) == pytest.approx(1.0)
    # Prediction 3 x: the residual -2 x has 4 times the variance.
    assert explained_share(3.0 * target, target) == pytest.approx(-3.0)


def test_shapley_shares_of_orthogonal_factors() -> None:
    """Orthogonal factors get their own variance parts, and the sum is R^2.

    ``target = 2 a + b`` with orthogonal unit-variance ``a`` and ``b`` has
    the shares 4/5 and 1/5.
    """
    a = np.array([1.0, 1.0, -1.0, -1.0])
    b = np.array([1.0, -1.0, 1.0, -1.0])
    shares = shapley_shares({"a": a, "b": b}, 2 * a + b)
    assert shares["a"] == pytest.approx(0.8)
    assert shares["b"] == pytest.approx(0.2)


@pytest.mark.parametrize(
    ("physics", "analog", "share", "useful"),
    [
        (0.9, 0.7, 0.05, True),
        (0.9, 0.7, 0.049, False),
        (0.5, 0.7, 0.2, False),
        (0.9, 0.3, 0.2, False),
    ],
)
def test_alignment_rule(physics, analog, share, useful) -> None:
    """The rule needs a gain for both forecasters and a 5% share."""
    cell = {
        "physics": {
            "without": 0.5,
            "with_alignment": physics,
            "shares": {"alignment": share},
        },
        "analog": {"without": 0.3, "with_alignment": analog},
    }
    assert alignment_rule(cell) is useful


def test_settings_refuse_bad_values() -> None:
    """An unknown precision, a zero size and unordered horizons fail."""
    with pytest.raises(ValueError, match="precision"):
        ScreenSettings(precision="half")
    with pytest.raises(ValueError, match="positive"):
        ScreenSettings(draws=0)
    with pytest.raises(ValueError, match="horizons"):
        ScreenSettings(horizons=(30, 8))


def test_check_device_reports_a_broken_factorization(monkeypatch) -> None:
    """A wrong solver stops the screen before it gives numbers."""

    def broken(matrix, rhs):
        """Return NaN, as the faulty CPU fusion does."""
        size = matrix.shape[1]
        return jnp.full((size, size), jnp.nan), jnp.full(size, jnp.nan)

    monkeypatch.setattr(kernels, "factor_columns", broken)
    kernels.check_device.cache_clear()
    with pytest.raises(RuntimeError, match="least-squares"):
        kernels.check_device()
    kernels.check_device.cache_clear()


@pytest.mark.parametrize(
    "rate, analog_rate, share, useful",
    [
        (0.3, 0.3, 0.05, True),
        (0.5, 0.3, 0.05, False),
        (0.3, 0.5, 0.05, False),
        (0.3, 0.3, 0.04, False),
    ],
)
def test_gain_rule(rate, analog_rate, share, useful) -> None:
    """The gain must beat the mean rate for both forecasters, by the bar."""
    cell = {
        "physics": {
            "without": 0.5,
            "with_rate": rate,
            "shares": {"gain": share},
        },
        "analog": {"without": 0.5, "with_rate": analog_rate},
    }
    assert rules.gain_rule(cell) is useful


@pytest.mark.parametrize(
    "curved, share, useful",
    [(0.9, 0.05, True), (0.8, 0.05, False), (0.9, 0.04, False)],
)
def test_curvature_rule(curved, share, useful) -> None:
    """The curvature must raise the R^2 and reach the share bar."""
    physics = {
        "with_alignment": 0.8,
        "with_curvature": curved,
        "shares": {"curvature": share},
    }
    assert rules.curvature_rule({"physics": physics}) is useful


def test_rate_equals_gain_for_exponential_growth() -> None:
    """With ``g_H = exp(L H)`` exactly, rate and gain predict the same.

    Reference: the definition of the growth rate. The two R^2 values then
    agree to the round-off of a slope fit, far below 1e-10.
    """
    rng = make_rng(20261224, "screen-rate-test")
    count, horizon = 200, 30
    growth = rng.uniform(0.01, 0.1, count)
    column = np.ones((count, 1))
    arrays = {
        "growth": growth,
        "gain": np.exp(growth * horizon)[:, None],
        "observability": rng.uniform(1, 3, count),
        "mismatch": rng.uniform(0.01, 0.1, count),
        "physics_directional_guess": column,
        "curvature": rng.uniform(0.1, 1, (count, 1)),
        "physics_error": rng.uniform(0.1, 1, (count, 1)),
        "analog_error": rng.uniform(0.1, 1, (count, 1)),
        "physics_directional": rng.uniform(0.1, 1, (count, 1)),
        "analog_directional": rng.uniform(0.1, 1, (count, 1)),
    }
    cell = score_horizon(at_horizon(arrays, 0), horizon, 0.01)
    for name in ("physics", "analog"):
        gap = cell[name]["with_rate"] - cell[name]["without"]
        assert abs(gap) < 1e-10
