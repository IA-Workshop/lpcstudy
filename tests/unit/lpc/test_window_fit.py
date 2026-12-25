"""Test ``lpc.diagnosis.window_fit``: the window fit and the misfit test.

The references are independent of the code under test: ``scipy.linalg.expm``
and ``numpy.linalg.lstsq`` for a linear system, where the fit is a linear
least-squares problem, and the chi-square distribution of its cost.
"""

from __future__ import annotations

from types import SimpleNamespace

import jax.numpy as jnp
import numpy as np
import pytest
from scipy.linalg import expm

from lpc.diagnosis.window_fit import (
    WindowFit,
    fit_windows,
    make_trace,
    misfit_ratio,
    model_orbit,
    parameter_values,
    take_windows,
    window_stages,
)
from lpc.systems.spec import SystemSpec
from lpcstudy.systems.catalog import SYSTEMS

NOISE = 0.01
LENGTH = 61


def linear_field(state: jnp.ndarray, params: dict[str, float]) -> jnp.ndarray:
    """Return the field of a damped oscillator that drives a slow mode."""
    x, y, z = state
    a, b, c, d = (params[name] for name in LINEAR.params)
    return jnp.stack([-a * x + b * y + c * z, -b * x - a * y, -d * z])


LINEAR = SystemSpec(
    name="linear",
    field_fn=linear_field,
    params={"damping": 0.05, "frequency": 1.0, "coupling": 2.0, "decay": 0.3},
    dim=3,
    observed_index=0,
    initial_state=(1.0, 0.0, 1.0),
    max_dt=0.01,
)


def linear_context() -> SimpleNamespace:
    """Return the parts of a context that the fit reads, in plain units."""
    eye = np.eye(3)
    return SimpleNamespace(
        spec=LINEAR,
        interval=0.1,
        obs_mean=0.2,
        obs_scale=1.5,
        state_mean=np.zeros(3),
        whiten=eye,
        unwhiten=eye,
    )


def linear_design(count: int) -> np.ndarray:
    """Return the exact map from the start state to the scaled readings."""
    p = LINEAR.params
    a, b, c, d = p.values()
    matrix = np.array([[-a, b, c], [-b, -a, 0.0], [0.0, 0.0, -d]])
    return np.stack([expm(0.1 * k * matrix)[0] for k in range(count)]) / 1.5


def test_trace_matches_the_matrix_exponential() -> None:
    """Readings and state sensitivities agree with the exact linear flow.

    RK4 at step 0.01 has an error of about 0.01^4 * t / 120 = 5e-10 at the
    largest time of 6, for a field of norm about 1. The bound is 1e-8.
    """
    ctx = linear_context()
    state = np.array([0.3, -0.7, 1.1])
    trace = make_trace(ctx, LENGTH)
    x, d_x = trace(
        jnp.asarray(state),
        jnp.eye(3),
        parameter_values(ctx, LINEAR.params),
        jnp.zeros((4, 3)),
    )
    design = linear_design(LENGTH)
    np.testing.assert_allclose(x, design @ state - 0.2 / 1.5, atol=1e-8)
    np.testing.assert_allclose(d_x, design, atol=1e-8)


def test_trace_parameter_sensitivity_matches_differences() -> None:
    """The change along each Lorenz-63 parameter matches central differences.

    The step is 1e-5 of the parameter. The difference has a truncation error
    of order 1e-10 times the third derivative and a round-off error of about
    1e-16 / 1e-5 = 1e-11 times the growth. Both are below 1e-5 relative over
    10 steps.
    """
    spec = SYSTEMS["lorenz63"]
    ctx = SimpleNamespace(spec=spec, interval=0.0368, obs_mean=0.0, obs_scale=8)
    trace = make_trace(ctx, 11)
    state = jnp.asarray([3.0, 5.0, 20.0])
    values = parameter_values(ctx, spec.params)
    still = jnp.zeros((3, 3))
    _, d_x = trace(state, still, values, jnp.diag(values))
    for i in range(3):
        shift = np.zeros(3)
        shift[i] = 1e-5 * float(values[i])
        up, _ = trace(state, still, values + shift, still)
        down, _ = trace(state, still, values - shift, still)
        np.testing.assert_allclose(
            d_x[:, i], (up - down) / 2e-5, rtol=1e-5, atol=1e-8
        )


def linear_fit(noise: float, count: int) -> tuple[np.ndarray, WindowFit]:
    """Fit noisy windows of the linear system; return them and the fit."""
    ctx = linear_context()
    rng = np.random.default_rng(3)
    states = rng.standard_normal((count, 3))
    clean = states @ linear_design(LENGTH).T - 0.2 / 1.5
    windows = clean + noise * rng.standard_normal(clean.shape)
    # Any states can start a linear fit. They need not be near the answer.
    orbit = rng.standard_normal((400, 3))
    fit = fit_windows(ctx, LINEAR.params, windows, orbit, starts=2)
    return windows, fit


def test_fit_equals_linear_least_squares() -> None:
    """The fit gives the state and cost of ``numpy.linalg.lstsq``.

    Levenberg-Marquardt stops at the round-off floor of the cost, about
    1e-16 relative. The cost is flat there to second order, so the state is
    known to about sqrt(1e-16) * noise / smallest singular value (above 0.5),
    which is 2e-10. The RK4 error of 1e-8 is larger. The bound is 1e-6, a
    ten-thousandth of the noise.
    """
    windows, fit = linear_fit(NOISE, 20)
    design = linear_design(LENGTH)
    exact, cost, _, singular = np.linalg.lstsq(
        design, (windows + 0.2 / 1.5).T, rcond=None
    )
    assert singular.min() > 0.5
    np.testing.assert_allclose(fit.states, exact.T, atol=1e-6)
    np.testing.assert_allclose(fit.cost, cost, rtol=1e-5)


def test_misfit_of_noise_is_one() -> None:
    """With exact equations, the misfit has mean 1 and the ratio is 1.

    The misfit of each window is chi-square with 58 degrees of freedom over
    58, with standard deviation sqrt(2 / 58) = 0.186. For 500 windows the
    standard error is 0.0083 for the mean and 1.25 times that for the median.
    The bounds are 4 standard errors.
    """
    _, fit = linear_fit(NOISE, 500)
    assert np.mean(fit.misfit(NOISE)) == pytest.approx(1.0, abs=0.033)
    assert misfit_ratio(fit, NOISE) == pytest.approx(1.0, abs=0.042)
    # Half the assumed noise makes the same residuals four times too large.
    assert misfit_ratio(fit, NOISE / 2) == pytest.approx(4.0, abs=0.17)


def test_window_stages_grow_to_the_full_length() -> None:
    """The sizes increase, and the last stage uses each sample."""
    assert window_stages(20) == ((20, 18),)
    sizes = [size for size, _ in window_stages(121)]
    assert sizes == [31, 46, 61, 76, 91, 106, 121]
    assert [count for _, count in window_stages(121)] == [12, 4, 4, 4, 4, 4, 8]


def test_take_windows_ends_at_the_given_time() -> None:
    """The last sample is the one at the end time; a short past fails."""
    np.testing.assert_array_equal(
        take_windows(np.arange(10), np.array([4, 9]), 3),
        [[2, 3, 4], [7, 8, 9]],
    )
    with pytest.raises(ValueError, match="full history"):
        take_windows(np.arange(10), np.array([1]), 3)


def test_model_orbit_refuses_equations_that_diverge() -> None:
    """Rossler with a = 2 leaves its bound at once, so no orbit is left."""
    spec = SYSTEMS["rossler"]
    ctx = SimpleNamespace(spec=spec, interval=0.467)
    with pytest.raises(ValueError, match="bounded orbit"):
        model_orbit(ctx, spec.params | {"a": 2.0})
