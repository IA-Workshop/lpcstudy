"""Test ``lpc.diagnosis.correction`` on Lorenz-63 with a known fault.

The reference is the truth that made the data: the nominal parameters. The
data come from a separate integrator (``scipy.integrate.solve_ivp``) and a
fixed test seed, never a study seed.
"""

from __future__ import annotations

from dataclasses import replace
from types import SimpleNamespace

import jax.numpy as jnp
import numpy as np
import pytest
from scipy.integrate import solve_ivp

from lpc.diagnosis.correction import (
    ADEQUATE,
    CANNOT_TELL,
    CORRECTED,
    correct_parameters,
    diagnose,
    library_segments,
)
from lpc.diagnosis.trust import assess
from lpc.diagnosis.window_fit import model_orbit, take_windows
from lpcstudy.systems.catalog import SYSTEMS

SEGMENT = 46  # samples of one library segment (1.5 Lyapunov times)

NOISE = 0.01
INTERVAL = 0.0368
SPEC = SYSTEMS["lorenz63"]
WRONG = {
    name: value * factor
    for (name, value), factor in zip(
        SPEC.params.items(), (1.05, 0.95, 1.05), strict=True
    )
}


@pytest.fixture(scope="module")
def data() -> SimpleNamespace:
    """Return a context, library segments and calibration windows."""
    sigma, rho, beta = SPEC.params.values()

    def field(_, s):
        """Return the Lorenz-63 field, written out again."""
        return [
            sigma * (s[1] - s[0]),
            s[0] * (rho - s[2]) - s[1],
            s[0] * s[1] - beta * s[2],
        ]

    count = 9000
    times = INTERVAL * np.arange(count + 500)
    path = solve_ivp(
        field, (0, times[-1]), [1, 1, 1], "DOP853", times, rtol=1e-9, atol=1e-9
    )
    states = path.y.T[500:]
    mean, cov = states.mean(axis=0), np.cov(states.T)
    values, vectors = np.linalg.eigh(cov)
    whiten = vectors @ np.diag(values**-0.5) @ vectors.T
    ctx = SimpleNamespace(
        spec=SPEC,
        interval=INTERVAL,
        obs_mean=mean[0],
        obs_scale=states[:, 0].std(),
        state_mean=mean,
        whiten=whiten,
        unwhiten=np.linalg.inv(whiten),
        whiten_states=lambda s: (s - mean) @ whiten.T,
    )
    rng = np.random.default_rng(11)
    signal = (states[:, 0] - ctx.obs_mean) / ctx.obs_scale
    noisy = signal + NOISE * rng.standard_normal(count)
    return SimpleNamespace(
        ctx=ctx,
        segments=library_segments(noisy, 0, 4000, length=SEGMENT),
        windows=take_windows(noisy, np.arange(4100, count, 60), 91),
    )


def test_exact_equations_are_adequate(data) -> None:
    """The nominal parameters pass, and no correction runs."""
    result = diagnose(data.ctx, SPEC.params, data.windows, data.segments, NOISE)
    assert result.verdict == ADEQUATE
    assert result.correction is None


def test_wrong_parameters_are_found(data) -> None:
    """The fit finds the true parameters within its own standard errors.

    The bound of 4.5 standard errors is exceeded by chance for 3 parameters
    with a probability of about 2e-5. The standard errors themselves must be
    small against the fault of 5%.
    """
    result = diagnose(data.ctx, WRONG, data.windows, data.segments, NOISE)
    assert result.verdict == CORRECTED
    fit = result.correction
    assert fit.converged
    for name, value in SPEC.params.items():
        error = fit.error[name]
        assert error < 0.005
        assert abs(fit.params[name] / WRONG[name] - value / WRONG[name]) < (
            4.5 * error
        )


def test_extra_term_is_not_blamed_on_a_parameter(data) -> None:
    """A false term in the equations gives the verdict "cannot tell"."""

    def field(state, params):
        """Return the Lorenz-63 field with a false sine term."""
        extra = 5.0 * jnp.sin(3.0 * state[0] / data.ctx.obs_scale)
        return SPEC.field_fn(state, params).at[0].add(extra)

    ctx = SimpleNamespace(**vars(data.ctx))
    ctx.spec = replace(SPEC, name="lorenz63-extra", field_fn=field)
    result = diagnose(ctx, SPEC.params, data.windows, data.segments, NOISE)
    assert result.verdict == CANNOT_TELL
    assert result.ratio_after > 1.05


def test_segments_and_zero_parameters(data) -> None:
    """Segments do not overlap, and a parameter of 0 is refused."""
    pieces = library_segments(
        np.arange(300), 10, 2 * SEGMENT + 5, length=SEGMENT
    )
    assert pieces.shape == (2, SEGMENT)
    assert pieces[1, 0] == 10 + SEGMENT
    orbit = model_orbit(data.ctx, SPEC.params)
    with pytest.raises(ValueError, match="parameter of 0"):
        correct_parameters(
            data.ctx, SPEC.params | {"beta": 0.0}, data.segments, NOISE, orbit
        )


@pytest.mark.parametrize("believed", [SPEC.params, WRONG])
def test_assess_gives_a_range(data, believed) -> None:
    """A passing verdict comes with horizons, for right and wrong beliefs.

    An error of the parameters grows from zero in the forecast, so no horizon
    is shorter than 1 step or longer than the limit. A tolerance 100 times
    smaller must shorten each horizon.
    """
    found = {}
    for tolerance in (0.2, 0.002):
        result = assess(
            data.ctx,
            believed,
            data.windows,
            data.segments,
            NOISE,
            np.random.default_rng(4),
            240,
            tolerance,
        )
        assert result.verdict == (
            ADEQUATE if believed is SPEC.params else CORRECTED
        )
        found[tolerance] = result.horizons
    assert 1 <= found[0.002].trust < found[0.2].trust <= 240
    assert 1 <= found[0.002].start < found[0.2].start < 240
