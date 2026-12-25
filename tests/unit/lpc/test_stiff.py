"""Test the implicit integrator of stiff equations.

References: the exact solution of a linear system, the order 3 of the method
(Sandu et al. 1997), and RK4 with very small steps.
"""

from __future__ import annotations

import jax.numpy as jnp
import numpy as np
import pytest

from lpc.systems.catalog import SYSTEMS, SystemSpec
from lpc.systems.orbits import make_flow_step
from lpc.systems.stiff import _factor, _solve, make_stiff_step


def linear_spec(rate: float, max_dt: float) -> SystemSpec:
    """Return ``x' = -rate x``, ``y' = x - y`` with a step limit."""
    return SystemSpec(
        name="linear",
        field_fn=lambda s, p: jnp.stack([-p["rate"] * s[0], s[0] - s[1]]),
        params={"rate": rate},
        dim=2,
        observed_index=0,
        initial_state=(1.0, 1.0),
        max_dt=max_dt,
    )


def test_the_order_is_three() -> None:
    """Half the step divides the error by 8 on Lorenz-63.

    The reference is RK4 with steps of 1e-4, whose error is below 1e-10. The
    order may differ from 3 by 0.1, the size of the next term of the error at
    these steps.
    """
    spec = SYSTEMS["lorenz63"]
    start = jnp.asarray([1.0, 2.0, 20.0])

    def flow(builder, max_dt):
        """Return the state after 0.2 time units."""
        fine = SystemSpec(**{**vars(spec), "max_dt": max_dt})
        return np.asarray(builder(fine, spec.params, 0.2)(start))

    exact = flow(make_flow_step, 1e-4)
    errors = [
        np.abs(flow(make_stiff_step, 0.2 / n) - exact).max()
        for n in (40, 80, 160)
    ]
    orders = np.log2(np.divide(errors[:-1], errors[1:]))
    assert orders == pytest.approx([3.0, 3.0], abs=0.1)


def test_a_fast_decay_stays_stable() -> None:
    """The fast part vanishes at a step 1e5 times its decay time.

    RK4 is unstable above 2.8 decay times. The slow part is ``exp(-t)`` after
    the fast part is gone: ``y = exp(-t) (1 + 1 / rate)`` to first order. Its
    error per unit time is that of order 3 with step 0.1, below 1e-3.
    """
    rate = 1e6
    end = make_stiff_step(linear_spec(rate, 0.1), {"rate": rate}, 1.0)(
        jnp.ones(2)
    )
    assert abs(float(end[0])) < 1e-12
    assert float(end[1]) == pytest.approx(np.exp(-1.0), abs=1e-3)


def test_the_elimination_solves_a_system() -> None:
    """The factors solve a 4 by 4 system as NumPy does, to round-off.

    The matrix is diagonally dominant, so its condition number is small.
    """
    rng = np.random.default_rng(0)
    matrix = rng.normal(size=(4, 4)) + 10.0 * np.eye(4)
    right = rng.normal(size=4)
    found = _solve(_factor(jnp.asarray(matrix)), jnp.asarray(right))
    np.testing.assert_allclose(found, np.linalg.solve(matrix, right), 1e-13)
