"""Test ``lpcstudy.screens.error_budget``: the first-order parts and the rules.

The reference for the model part is a nonlinear fit by SciPy with a very small
error of the equations, so it does not use the tangent equations under test.
"""

from __future__ import annotations

from dataclasses import replace

import jax
import jax.numpy as jnp
import numpy as np
import pytest
from scipy.optimize import least_squares

from lpc.alignment.arithmetic import ScreenSettings
from lpc.randomness import make_rng
from lpc.systems.orbits import make_flow_step
from lpcstudy.config import SMOKE
from lpcstudy.data.build import build_context
from lpcstudy.screens import (
    budget_geometry,
    budget_scores,
    error_budget,
    rules,
    wrong_equations,
)


@pytest.fixture(scope="module")
def ctx(tmp_path_factory):
    """Return the small Lorenz-63 context."""
    return build_context("lorenz63", SMOKE, tmp_path_factory.mktemp("budget"))


def make_orbit(ctx, spec, steps):
    """Return a function that gives the normalized observations of an orbit."""
    step = make_flow_step(spec, spec.params, ctx.interval)

    def orbit(state):
        """Return the observations at steps ``0..steps``."""
        _, path = jax.lax.scan(
            lambda s, _: (step(s), step(s)), state, None, length=steps
        )
        path = jnp.concatenate([state[None], path])
        return (path[:, spec.observed_index] - ctx.obs_mean) / ctx.obs_scale

    return jax.jit(orbit)


def test_model_part_matches_nonlinear_fit(ctx) -> None:
    """The signed model part is the limit of a fit without noise.

    With a parameter error ``e = 1e-6``, the second-order part is of the
    relative size ``e`` times the growth over the window and the forecast
    (below 1e3), so 1e-2 is a wide bound. The fit stops at 1e-15, far below
    the drift of about 1e-6.
    """
    size, last = 1e-6, 15
    wrong = wrong_equations.shift_parameters(ctx.spec, {"rho": size})
    span = ctx.history
    readings = span - ctx.delay * np.arange(ctx.embed_dim)
    olds = ctx.eval_states[ctx.split_indices["test"][:4] - span]
    parts = budget_geometry.make_budget(ctx, [wrong], last)(jnp.asarray(olds))
    true_orbit = make_orbit(ctx, ctx.spec, span + last)
    wrong_orbit = make_orbit(ctx, wrong, span + last)
    slope = jax.jit(jax.jacfwd(wrong_orbit))
    for k, old in enumerate(olds):
        truth = np.asarray(true_orbit(old))
        fit = least_squares(
            lambda s: np.asarray(wrong_orbit(s))[readings] - truth[readings],
            old,
            jac=lambda s: np.asarray(slope(s))[readings],
            x_scale=np.abs(old) + 1.0,
            xtol=1e-15,
            ftol=1e-15,
            gtol=1e-15,
        )
        expected = np.asarray(wrong_orbit(fit.x))[span:] - truth[span:]
        got = np.asarray(parts["model"][k, 0])
        scale = np.abs(expected).max()
        np.testing.assert_allclose(got, expected, rtol=0, atol=1e-2 * scale)


def test_exact_equations_have_no_model_part(ctx) -> None:
    """The believed and the true step are the same code, so all is zero."""
    olds = ctx.eval_states[ctx.split_indices["test"][:3] - ctx.history]
    parts = budget_geometry.make_budget(ctx, [ctx.spec], 8)(jnp.asarray(olds))
    assert not np.asarray(parts["model"]).any()
    assert not np.asarray(parts["visible"]).any()
    assert (np.asarray(parts["start"]) > 0).all()


def test_believed_systems_have_the_stated_size(ctx) -> None:
    """Each parameter is 5 % wrong, and the false term has the stated size.

    The reference is the formula in NumPy. The term is the difference of two
    fields that are up to about 1e3 times larger, so the bound is 1e-7 of it.
    """
    cases = wrong_equations.believed_systems(ctx, np.array([1.0, -1.0, 1.0]))
    for name, value in ctx.spec.params.items():
        change = cases["parameters"].params[name] / value - 1.0
        assert abs(change) == pytest.approx(0.05, abs=1e-12)
    states = np.asarray(ctx.library_states)
    base = np.array(
        jax.vmap(lambda s: ctx.spec.field_fn(s, ctx.spec.params))(states)
    )
    term = cases["term"]
    extra = (
        np.array(jax.vmap(lambda s: term.field_fn(s, term.params))(states))
        - base
    )
    u = (states[:, 0] - ctx.obs_mean) / ctx.obs_scale
    size = 0.05 * np.sqrt(2 * np.mean(base[::50, 0] ** 2))
    expected = size * np.sin(3 * u)
    np.testing.assert_allclose(extra[:, 0], expected, atol=1e-10 * size * 1e3)
    assert not extra[:, 1:].any()


def test_mimic_share_of_known_vectors() -> None:
    """A vector in the span gives 1, an orthogonal one 0, a mix the square."""
    rng = make_rng(20261224, "mimic-test")
    basis, _ = np.linalg.qr(rng.normal(size=(50, 3)))
    inside, outside = basis[:, 0], basis[:, 2]
    pair = basis[:, :2]
    assert budget_scores.mimic_share(inside, pair) == pytest.approx(
        1.0, abs=1e-12
    )
    assert budget_scores.mimic_share(outside, pair) == pytest.approx(
        0.0, abs=1e-12
    )
    mix = 0.6 * inside + 0.8 * outside
    assert budget_scores.mimic_share(mix, pair) == pytest.approx(
        0.36, abs=1e-12
    )


def test_rules_by_hand() -> None:
    """The rules follow hand-made cells, and few clear states give None."""
    assert rules.size_rule({"start": 0.1, "model": 0.4, "both": 0.5})
    assert not rules.size_rule({"start": 0.1, "model": 0.4, "both": 0.49})
    assert not rules.size_rule({"start": 0.1, "model": 0.7, "both": 0.6})
    ones = np.ones(20)
    start = np.concatenate([4 * ones, ones, ones])
    model = np.concatenate([ones, 4 * ones, ones])
    guess = np.concatenate([ones, 2 * ones, ones])
    guess[20:25] = 0.5
    blame = budget_scores.read_blame((start, model), (1.5 * np.ones(60), guess))
    assert blame["start"] == {"clear": 20, "right": 1.0}
    assert blame["model"] == {"clear": 20, "right": 0.75}
    assert rules.blame_rule(blame) is False
    blame["model"]["right"] = 0.8
    assert rules.blame_rule(blame) is True
    few = {"start": {"clear": 9, "right": 0.0}}
    assert rules.blame_rule(few) is None


def test_budget_refuses_single_precision(ctx) -> None:
    """Float32 rounding could hide a small model error."""
    with pytest.raises(ValueError, match="double"):
        error_budget.screen_budget(
            ctx, 0, replace(ScreenSettings(), precision="single")
        )
