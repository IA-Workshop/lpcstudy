"""Check the pendulum test on simulated launches with known constants."""

from __future__ import annotations

import jax.numpy as jnp
import numpy as np
import pytest

from lpcstudy.survey import pendulum, pendulum_fit, pendulum_forecast
from lpcstudy.survey import pendulum_rules

CONSTANTS = np.array(
    [9.788, 0.7352, 678.7, 68.38, 0.2, 0.06, 0.8, 0.4, -0.008, -0.012]
)
IDEAL = CONSTANTS * np.r_[np.ones(4), np.zeros(6)]
CAMERA = np.array([0.0024, 0.0024])


@pytest.fixture(scope="module")
def launches() -> list[pendulum.Launch]:
    """Simulate five launches with camera noise."""
    rng = np.random.default_rng(0)
    made = []
    for _ in range(5):
        start = np.r_[rng.uniform(2.4, 3.9, 2), rng.normal(0, 6, 2)]
        path = np.asarray(
            pendulum.orbit(jnp.array(start), jnp.array(CONSTANTS), 13000)
        )
        angles = path[:, :2] + CAMERA * rng.normal(size=(len(path), 2))
        made.append(pendulum.make_launch(angles, CAMERA))
    return made


def test_energy_is_constant_without_friction() -> None:
    """RK4 has order 4, so halving a step cuts the drift about 16 times.

    At this step the drift over 10 s is far below 1e-4.
    """
    still = IDEAL
    start = jnp.array([2.5, 3.0, 1.0, -2.0])
    path = np.asarray(pendulum.orbit(start, jnp.array(still), 4000))
    share = pendulum.energy_share(path, still)
    assert np.ptp(share) < 1e-4 * share[0]


def test_upright_arms_have_energy_one() -> None:
    """The energy is defined relative to both arms upright at rest."""
    upright = np.array([np.pi, np.pi, 0.0, 0.0])
    assert pendulum.energy_share(upright, IDEAL) == pytest.approx(1.0)


def test_small_swings_have_the_normal_mode_frequency() -> None:
    """Compare the field with the matrices of the linear pendulum."""
    still = IDEAL
    inertia = np.array([[still[0], 1.0], [1.0, still[1]]])
    stiffness = np.diag(still[2:4])
    angles = np.array([1e-6, -2e-6])
    expected = -np.linalg.solve(inertia, stiffness @ angles)
    turn = pendulum.field(jnp.r_[angles, 0.0, 0.0], jnp.array(still))[2:]
    np.testing.assert_allclose(turn, expected, rtol=1e-10)


def test_the_fit_finds_the_constants(launches) -> None:
    """The misfit is a median of reduced chi-square: 1 within 5%.

    Its standard error is 1.25 sqrt(2 / 62) / sqrt(240) = 0.015.
    """
    fit = pendulum_fit.fit_constants(launches, 1)
    np.testing.assert_allclose(fit.constants[:4], CONSTANTS[:4], rtol=2e-3)
    np.testing.assert_allclose(fit.constants[-2:], CONSTANTS[-2:], atol=3e-4)
    assert fit.misfit == pytest.approx(1.0, abs=0.05)
    assert fit.last_step < 1e-6


def test_calibration_removes_marker_offsets() -> None:
    """Shifted markers on rigid arms must give the true angles back.

    A shift across the upper arm turns it by a constant angle. The fit of
    the rest angle takes that up, so the test compares changes of angle.
    """
    rng = np.random.default_rng(1)
    turn = np.cumsum(rng.normal(0.02, 0.05, (4000, 2)), axis=0)
    along = np.stack([np.cos(turn), np.sin(turn)], axis=2)
    across = np.stack([-along[:, 0, 1], along[:, 0, 0]], axis=1)
    joint = np.array([1200, 1180]) + 589 * along[:, 0]
    tip = joint + 450 * along[:, 1] + np.array([1.2, 0.3])
    pivot = np.tile([1199.0, 1178.0], (4000, 1))
    marker = joint + 1.7 * along[:, 0] - 0.6 * across
    arms, noise = pendulum.calibrate_markers(np.stack([pivot, marker, tip], 1))
    found = np.unwrap(np.arctan2(arms[..., 1], arms[..., 0]), axis=0)
    change = found - turn
    # The remaining error is of second order: (2 px / 450 px)^2 = 2e-5.
    assert np.ptp(change, axis=0).max() < 1e-4
    assert noise.max() < 1e-4


def test_the_law_predicts_errors_of_exact_equations(launches) -> None:
    """Exact equations give a misfit of 1 and the predicted error.

    The misfit has 40 states with shared camera noise and 40 draws. Its
    standard error is below 0.04. The error ratio follows with 5% or so.
    """
    result = pendulum_forecast.forecast_launch(
        launches[0], launches[1:], CONSTANTS, seed=3
    )
    assert np.median(result.misfit) == pytest.approx(1.0, abs=0.12)
    ratio = np.median(result.physics_error / result.law)
    assert ratio == pytest.approx(1.0, abs=0.15)
    assert (result.law <= result.without_direction * (1 + 1e-9)).all()


@pytest.mark.parametrize(
    ("misfit", "ratio", "verdict"),
    [
        (1.05, 1.0, "pass"),
        (1.05, 1.3, "fail"),
        (1.05, 0.7, "fail"),
        (1.2, 1.3, "pass"),
        (1.2, 1.1, "fail"),
    ],
)
def test_warning_rule(misfit: float, ratio: float, verdict: str) -> None:
    """The five cases of rule P1."""
    assert pendulum_rules.warning_verdict(misfit, ratio) == verdict


def test_reserved_launch_is_not_read(tmp_path) -> None:
    """The refusal comes before the file is opened."""
    with pytest.raises(PermissionError):
        pendulum.read_launch(tmp_path, 0)
