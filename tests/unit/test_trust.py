"""Test ``lpcstudy.trust`` on a system with a closed-form answer.

The equations are ``x' = a x``, ``y' = -y``, ``z' = -2 z``, and the signal is
``x``. A relative error ``d`` of ``a`` changes ``x0 exp(a t)`` by the factor
``exp(a d t)``, and an error of the start is multiplied by ``exp(a t)``. All
divergence times follow by hand.
"""

from __future__ import annotations

from types import SimpleNamespace

import jax.numpy as jnp
import numpy as np
import pytest
from scipy import stats

from lpcstudy.systems import SystemSpec
from lpcstudy.trust import (
    Horizons,
    divergence_steps,
    make_paths,
    misfit_allowance,
    predict_horizons,
)
from lpcstudy.window_fit import WindowFit

RATE, INTERVAL, NOISE, TOLERANCE = 0.5, 0.1, 0.01, 0.2


def context() -> SimpleNamespace:
    """Return the parts of a context that the module reads."""
    spec = SystemSpec(
        name="decoupled",
        field_fn=lambda s, p: jnp.stack([p["a"] * s[0], -s[1], -2 * s[2]]),
        params={"a": RATE},
        dim=3,
        observed_index=0,
        initial_state=(1.0, 1.0, 1.0),
        max_dt=0.01,
    )
    return SimpleNamespace(
        spec=spec,
        interval=INTERVAL,
        obs_mean=0.0,
        obs_scale=1.0,
        unwhiten=np.eye(3),
    )


def test_paths_match_the_exact_solution() -> None:
    """Each state moves with its own rate.

    RK4 at step 0.01 has a relative error of about (a h)^5 / 120 for each
    step, below 1e-12 in total. The bound is 1e-10.
    """
    states = np.array([[1.0, 1.0, 1.0], [2.0, 0.0, 0.0]])
    rates = np.array([[0.5], [0.3]])
    x, last = make_paths(context(), 40)(states, rates)
    times = INTERVAL * np.arange(1, 41)
    np.testing.assert_allclose(
        x, states[:, :1] * np.exp(rates * times), rtol=1e-10
    )
    np.testing.assert_allclose(last[0, 1], np.exp(-4.0), rtol=1e-8)


def test_divergence_is_the_first_excess() -> None:
    """Horizons start at 1, a NaN is an excess, and no excess gives H."""
    gap = np.array(
        [[0.0, -0.3, 0.0], [0.1, 0.2, 0.1], [np.nan, 0, 0], [0, 0, np.inf]]
    )
    np.testing.assert_array_equal(divergence_steps(gap, 0.2), [2, 3, 1, 3])


def test_predicted_horizons_match_the_closed_form() -> None:
    """Equation and start horizons agree with the solved equations.

    *Equations.* From x = 1 at the window end, the gap is
    exp(a t) |exp(a d t) - 1|. The first step above 0.2 is found on the exact
    curve. *Start.* The window is fitted in x only through the first column of
    the design, with sum of squares s, so the start error is
    noise / sqrt(s) times a normal z. Its median horizon is that of
    |z| = 0.6745. With 4000 windows the median of |z| has a standard error of
    1.25 * 0.6 / sqrt(4000) = 0.012, which is 0.02 in ln|z|, or 0.4 steps. The
    bound is 2 steps.
    """
    ctx, length, steps = context(), 21, 200
    count = 4000
    past = INTERVAL * np.arange(length)
    first = np.exp(-RATE * past[-1])
    states = np.tile([first, 1.0, 1.0], (count, 1))
    # The columns of y and z only make the design regular.
    design = np.stack(
        [np.exp(RATE * past), np.cos(9 * past), np.sin(9 * past)], axis=1
    )
    column = design[:, 0] - design[:, 1:] @ (
        np.linalg.pinv(design[:, 1:]) @ design[:, 0]
    )
    draws = np.array([[0.01], [-0.03]])
    found = predict_horizons(
        ctx,
        ctx.spec.params,
        WindowFit(states, np.zeros(count), length),
        np.broadcast_to(design, (count, length, 3)),
        draws,
        NOISE,
        np.random.default_rng(5),
        steps,
        TOLERANCE,
    )
    times = INTERVAL * np.arange(1, steps + 1)
    gap = np.exp(RATE * times) * np.abs(np.exp(RATE * draws * times) - 1.0)
    np.testing.assert_array_equal(
        found.equation, np.argmax(gap > TOLERANCE, axis=1) + 1
    )
    error = NOISE * stats.norm.ppf(0.75) / np.linalg.norm(column)
    grown = error * np.exp(RATE * (past[-1] + times))
    assert found.start == pytest.approx(np.argmax(grown > TOLERANCE) + 1, abs=2)
    assert np.all(found.both <= found.equation + 2)


def test_allowance_is_the_cost_outside_the_state_fit() -> None:
    """Only the part that the state cannot absorb adds to the misfit.

    The parameter column is 3 times a state column plus 0.02 times a unit
    vector that is orthogonal to it. A relative error of 1 then adds a cost of
    0.02^2, which is 4 noise variances.
    """
    d_state = np.zeros((5, 10, 1))
    d_state[:, 0, 0] = 2.0
    d_params = 3.0 * d_state
    d_params[:, 1, 0] = 0.02
    found = misfit_allowance(d_state, d_params, np.ones((7, 1)), NOISE)
    assert found == pytest.approx(4.0 / stats.chi2.median(9), rel=1e-12)


def test_statement_from_the_draws() -> None:
    """The trust horizon is the 5% quantile; the share counts the draws."""
    horizons = Horizons(np.arange(0.0, 101.0), 25.0, np.zeros(101))
    assert horizons.trust == pytest.approx(5.0)
    assert horizons.equation_share == pytest.approx(25 / 101)
