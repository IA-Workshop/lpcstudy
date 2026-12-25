"""Test the fission-heated loop, an exploratory system.

The references do not come from the code under test:

* the heat equation of the ring, evaluated on a grid of angles;
* the Lorenz-63 field, for a loop with no feedback and constant power;
* the steady flow, solved by hand;
* the full point kinetics, integrated by SciPy, for the prompt-jump step;
* the mean divergence of the field, for the sum of the Lyapunov exponents;
* a separate NumPy program, for the largest exponent.
"""

from __future__ import annotations

import dataclasses

import jax
import jax.numpy as jnp
import numpy as np
import pytest
from scipy.integrate import solve_ivp

from lpc.systems.lyapunov import lyapunov_spectrum
from lpc.systems.orbits import guard_orbit, make_flow_step, simulate_trajectory
from lpcstudy.systems.catalog import SYSTEMS
from lpcstudy.systems.equations import lorenz63_field
from lpcstudy.systems.fission_loop import (
    FISSION_LOOP,
    fission_loop_field,
    fission_power,
)

EPS = 2.0**-52
"""Machine epsilon of float64."""

PARAMS = FISSION_LOOP.params
STATES = (
    (5.0, 6.0, 1.0, 28.0, 1.0),
    (-12.5, -15.0, 16.5, 20.5, 0.625),
    (0.25, -3.5, -11.0, 29.5, 1.125),
    (8.0, 2.75, 7.25, 24.0, 0.875),
)
"""States inside the range of the attractor, typed by hand."""

LEAD_EXPONENT = 0.53
"""Approximate largest exponent (per heat-loss time), for step lengths."""


def field(state, params=PARAMS) -> np.ndarray:
    """Return the field under test as a NumPy array."""
    return np.asarray(fission_loop_field(jnp.asarray(state), params))


def ring_rates(state, n_angles: int = 16) -> np.ndarray:
    """Return the rates of the five variables from the heat equation.

    The fluid temperature at the angle ``p`` from the bottom is
    ``T = h + c cos p + y sin p``. It follows
    ``T_t = -x T_p + r P (1 + cos p) - T``. The rates of ``h``, ``c`` and
    ``y`` are averages of ``T_t`` over the ring.
    """
    x, y, c, h, d = state
    r = PARAMS["heating"]
    p = 2.0 * np.pi * np.arange(n_angles) / n_angles
    temperature = h + c * np.cos(p) + y * np.sin(p)
    slope = -c * np.sin(p) + y * np.cos(p)
    core = np.mean(temperature * (1.0 + np.cos(p)))
    power = d / (1.0 + PARAMS["feedback"] * (core - (r + 0.5)))
    rate = -x * slope + r * power * (1.0 + np.cos(p)) - temperature
    buoyancy = 2.0 * np.mean(temperature * np.sin(p))
    return np.array(
        [
            PARAMS["sigma"] * (buoyancy - x),
            2.0 * np.mean(rate * np.sin(p)),
            2.0 * np.mean(rate * np.cos(p)),
            np.mean(rate),
            PARAMS["decay"] * (power - d),
        ]
    )


@pytest.mark.parametrize("state", STATES)
def test_field_is_the_heat_equation_of_the_ring(state) -> None:
    """The field equals the averages of the heat equation over the ring.

    Tolerance: 16 equally spaced angles average products of two first
    harmonics exactly, so only rounding stays. The largest terms are about
    300, and each rate has fewer than 100 operations: 100 * 300 * eps.
    """
    difference = np.abs(field(state) - ring_rates(state))
    assert np.max(difference) <= 100 * 300 * EPS


@pytest.mark.parametrize("state", STATES)
def test_constant_power_gives_lorenz63_with_beta_one(state) -> None:
    """With no feedback and ``d = 1``, ``(x, y, r - c)`` follows Lorenz-63.

    Reference: ``lorenz63_field`` with ``beta = 1``. Tolerance: rounding of
    fewer than 10 operations on terms of at most 350.
    """
    x, y, c, h, _ = state
    r = PARAMS["heating"]
    rates = field((x, y, c, h, 1.0), PARAMS | {"feedback": 0.0})
    lorenz = lorenz63_field(
        jnp.asarray((x, y, r - c)),
        {"sigma": PARAMS["sigma"], "rho": r, "beta": 1.0},
    )
    want = np.asarray(lorenz) * np.array([1.0, 1.0, -1.0])
    assert np.max(np.abs(rates[:3] - want)) <= 10 * 350 * EPS
    assert rates[4] == 0.0


@pytest.mark.parametrize("direction", [1.0, -1.0])
def test_steady_flow_is_a_fixed_point_with_unit_power(direction) -> None:
    """Steady flow has ``x = y = +-sqrt(r - 1)``, ``c = 1`` and ``h = r``.

    Tolerance: rounding of the square root on terms of at most 28, for
    fewer than 10 operations.
    """
    r = PARAMS["heating"]
    speed = direction * np.sqrt(r - 1.0)
    state = (speed, speed, 1.0, r, 1.0)
    assert float(fission_power(jnp.asarray(state), PARAMS)) == 1.0
    assert np.max(np.abs(field(state))) <= 10 * 28 * EPS


def full_kinetics_state(state, prompt_time: float) -> np.ndarray:
    """Return the state after one time unit with the prompt neutrons kept.

    The power follows ``prompt_time P' = (rho - 1) P + d``, where ``rho`` is
    the reactivity in dollars.
    """
    r, a = PARAMS["heating"], PARAMS["feedback"]

    def rates(_, full):
        """Return the rates of the five variables and of the power."""
        x, y, c, h, d, power = full
        rho = -a * (h + c / 2.0 - r - 0.5)
        return [
            PARAMS["sigma"] * (y - x),
            x * c - y,
            r * power - c - x * y,
            r * power - h,
            PARAMS["decay"] * (power - d),
            ((rho - 1.0) * power + d) / prompt_time,
        ]

    start = [*state, float(fission_power(jnp.asarray(state), PARAMS))]
    run = solve_ivp(
        rates, (0.0, 1.0), start, method="Radau", rtol=1e-10, atol=1e-12
    )
    assert run.success
    return run.y[:5, -1]


def test_prompt_jump_error_is_first_order_in_the_prompt_time() -> None:
    """The full kinetics approach the field in proportion to the prompt time.

    Reference: singular perturbation theory gives a leading error linear in
    the prompt time, so half the time gives half the error. Tolerance: the
    next term is of relative size ``prompt_time`` times a fast rate of about
    10, thus 4 % at 0.004. The interval 2 +- 0.2 allows for it.
    """
    step = make_flow_step(FISSION_LOOP, PARAMS, 1.0)
    want = np.asarray(step(jnp.asarray(STATES[0])))
    errors = [
        np.linalg.norm(full_kinetics_state(STATES[0], t) - want)
        for t in (0.004, 0.002)
    ]
    assert errors[1] > 1e-7
    assert 1.8 <= errors[0] / errors[1] <= 2.2


def attractor_states(count: int) -> jnp.ndarray:
    """Return ``count`` states, 10 time units apart, after 200 units."""
    step = make_flow_step(FISSION_LOOP, PARAMS, 0.05)
    orbit = simulate_trajectory(
        step, jnp.asarray(FISSION_LOOP.initial_state), 4000 + 200 * count
    )
    guard_orbit(FISSION_LOOP, "test", orbit)
    return jnp.asarray(orbit[4000::200])


def final_states(starts: jnp.ndarray, horizon: float, dt: float) -> np.ndarray:
    """Return the states after ``horizon``, with RK4 steps of length ``dt``."""
    # The factor makes ceil(horizon / max_dt) equal to horizon / dt.
    spec = dataclasses.replace(FISSION_LOOP, max_dt=dt * (1.0 + 1e-9))
    step = make_flow_step(spec, PARAMS, horizon)
    return np.asarray(jax.jit(jax.vmap(step))(starts))


def test_rk4_has_observed_order_four() -> None:
    """Halved steps show order 4 on the attractor (Richardson).

    Tolerance: the interval [3.8, 4.2] of the other systems. The premise is
    that the finer difference is above rounding (1e-11).
    """
    starts = attractor_states(3)
    runs = [final_states(starts, 1.0, dt) for dt in (0.005, 0.0025, 0.00125)]
    coarse = np.max(np.abs(runs[0] - runs[1]), axis=1)
    fine = np.max(np.abs(runs[1] - runs[2]), axis=1)
    assert np.all(fine > 1e-11)
    order = np.log2(coarse / fine)
    assert np.all((order >= 3.8) & (order <= 4.2)), order


def test_step_length_meets_the_study_criterion() -> None:
    """Half the step moves ``x`` by less than 1e-3 of its spread.

    The horizon is one Lyapunov time. The criterion is V6 of the study
    (docs/study/proposal_and_methods_v3.md, section 6).
    """
    starts = attractor_states(20)
    # A whole number of steps nearest to one Lyapunov time.
    horizon = round(1.0 / LEAD_EXPONENT / 0.005) * 0.005
    difference = final_states(starts, horizon, 0.005) - final_states(
        starts, horizon, 0.0025
    )
    spread = float(np.std(np.asarray(attractor_states(400))[:, 0]))
    assert np.max(np.abs(difference[:, 0])) < 1e-3 * spread


def test_exponents_sum_to_the_mean_divergence() -> None:
    """The sum of the exponents is the time average of the divergence.

    Tolerance: the average over states 0.005 apart is a left sum over 200
    time units. Its error is at most half a step times the change of the
    divergence (about 5), over 200: 6e-5. The bound 1e-3 also covers RK4.
    """
    dt, n_steps = 0.005, 40_000
    exponents = lyapunov_spectrum(FISSION_LOOP, dt, n_steps, 0)
    orbit = simulate_trajectory(
        make_flow_step(FISSION_LOOP, PARAMS, dt),
        jnp.asarray(FISSION_LOOP.initial_state),
        n_steps,
    )
    r, a = PARAMS["heating"], PARAMS["feedback"]
    c, h, d = orbit[:, 2], orbit[:, 3], orbit[:, 4]
    jump = 1.0 + a * (h + c / 2.0 - r - 0.5)
    # Diagonal of the Jacobian, differentiated by hand.
    divergence = (
        -PARAMS["sigma"]
        - 3.0
        - 1.5 * r * a * d / jump**2
        + PARAMS["decay"] * (1.0 / jump - 1.0)
    )
    assert abs(np.sum(exponents) - np.mean(divergence)) < 1e-3


def test_the_loop_is_chaotic_with_one_growing_direction() -> None:
    """The largest exponent is 0.532, and no other one is positive.

    Reference: a separate NumPy program (RK4, complex-step tangent, 16 starts
    of 200 time units, 2026-12-25). Tolerance: its starts scatter by about
    0.013, thus 0.003 for their mean and 0.004 for a run of 2000 units.
    Six standard errors are 0.03. The second exponent belongs to the
    direction of the flow, so it is zero, and its bound is 0.01.
    """
    exponents = lyapunov_spectrum(FISSION_LOOP, 0.05, 40_000, 4000)
    assert abs(exponents[0] - 0.532) < 0.03
    assert abs(exponents[1]) < 0.01
    assert exponents[2] < -0.1


def test_no_study_run_can_select_the_loop() -> None:
    """The loop stays out of the catalog of the study."""
    assert FISSION_LOOP.name not in SYSTEMS
