"""Test ``lpc.causes``: the names, the window fits and the rehearsed search."""

from __future__ import annotations

import jax.numpy as jnp
import numpy as np
import pytest
from scipy.spatial import cKDTree

from lpc.causes.naming import CANNOT_TELL, best_repair
from lpc.causes.rehearsal import (
    Neighborhood,
    find_neighborhood,
    rehearse_search,
)
from lpc.causes.windows import (
    make_lead,
    make_window_kernels,
    physics_error,
    window_readings,
)
from lpc.randomness import make_rng
from lpcstudy.cells.study import Study
from lpcstudy.config import SMOKE

HORIZON = 30


@pytest.fixture(scope="module")
def bench(tmp_path_factory):
    """Return a small Lorenz-63 context, its flow map and 20 states."""
    study = Study(SMOKE, tmp_path_factory.mktemp("causes"))
    ctx = study.context("lorenz63")
    step = study.setup(ctx, 0.01).model_step
    times = ctx.split_indices["test"][:20]
    return ctx, step, times


def test_names_follow_the_smallest_error() -> None:
    """The names are those that a reader gives by hand (exact)."""
    predicted = np.array(
        [
            [1.0, 2.0, 3.0],
            [3.0, 1.0, 1.2],  # the second best is within the margin
            [3.0, 1.0, 1.26],
            [np.nan, 1.0, 2.0],
            [0.0, 1.0, 2.0],
        ]
    )
    want = [0, CANNOT_TELL, 1, CANNOT_TELL, CANNOT_TELL]
    assert best_repair(predicted, 1.25).tolist() == want


@pytest.mark.parametrize(
    ("shape", "margin"), [((4, 1), 1.25), ((4,), 1.25), ((4, 2), 0.9)]
)
def test_bad_name_inputs_are_refused(shape, margin) -> None:
    """One repair gives no choice, and a margin below 1 has no meaning."""
    with pytest.raises(ValueError):
        best_repair(np.ones(shape), margin)


@pytest.mark.parametrize("windows", [1, 2])
def test_fit_finds_the_state_of_clean_readings(bench, windows) -> None:
    """Without noise the fit returns the true state of the orbit.

    Reference: the simulated orbit, which the fit never sees. The fit is a
    local method, so the guess must lie in the right basin. An offset of 0.01
    is too much: it sends 1 of the 20 orbits to the other lobe, where the cost
    has another minimum. The guess is off by 1e-4 in each whitened coordinate.
    Ten damped steps shrink that far below 1e-7, which is above the rounding of
    the readings (1e-16) times the condition number of the fit (below 1e6).
    """
    ctx, step, times = bench
    kernels = make_window_kernels(ctx, step, window_readings(ctx, windows))
    span = windows * ctx.history
    start = ctx.whiten_states(ctx.eval_states[times - span])
    lags = ctx.delay * np.arange(windows * (ctx.embed_dim - 1) + 1)
    seen = ctx.eval_clean[times[:, None] - lags]
    state, cost = kernels.fit(jnp.asarray(seen), jnp.asarray(start + 1e-4))
    np.testing.assert_allclose(np.asarray(state), start, atol=1e-7)
    assert np.max(np.asarray(cost)) < 1e-12
    now = ctx.whiten_states(ctx.eval_states[times])
    np.testing.assert_allclose(kernels.advance(state), now, atol=1e-5)


@pytest.mark.parametrize("second", [False, True])
def test_predicted_error_matches_noisy_fits(bench, second) -> None:
    """The first-order error equals the spread of forecasts from noisy fits.

    Reference: 2000 fits to readings with a noise of 1e-6, where the
    second-order part is negligible. The relative standard error of a
    root-mean-square value is 1 / sqrt(2 * 2000) = 1.6%, so 8% is five
    standard errors for the worst of 20 states.
    """
    ctx, step, times = bench
    column = ctx.eval_states[:, 1]
    sensor = (1, float(column.mean()), float(column.std()))
    plan = window_readings(ctx, 1, sensor if second else None)
    kernels = make_window_kernels(ctx, step, plan)
    lead, slope = make_lead(ctx, step, HORIZON)
    start = jnp.asarray(ctx.whiten_states(ctx.eval_states[times - plan.span]))
    now = kernels.advance(start)
    law = physics_error(
        np.asarray(slope(now)), np.asarray(kernels.error(start))
    )
    clean = np.asarray(kernels.readings(start))
    rng = make_rng(11, "causes-test", int(second))
    unit = rng.standard_normal((20, 2000, clean.shape[1]))
    noisy = (clean[:, None] + 1e-6 * unit).reshape(-1, clean.shape[1])
    # Batches of 2000 stay below the size at which the CPU compiler of jaxlib
    # 0.11.2 fails without its flag (``lpc.alignment.kernels.check_device``).
    ahead = np.stack(
        [
            lead(
                kernels.advance(
                    kernels.fit(
                        jnp.asarray(noisy[2000 * i : 2000 * (i + 1)]),
                        jnp.tile(start[i], (2000, 1)),
                    )[0]
                )
            )
            for i in range(20)
        ]
    )
    spread = np.sqrt(np.mean((ahead - np.asarray(lead(now))[:, None]) ** 2, 1))
    np.testing.assert_allclose(spread / 1e-6, law, rtol=0.08)


def test_random_direction_is_the_mean_over_rotations() -> None:
    """The control is the root-mean-square error over all directions.

    Reference: 20 000 random rotations of the error. The square of the cosine
    has a relative standard deviation below 1, so the root mean square is
    known to 0.4%, and 2% is five standard errors.
    """
    rng = make_rng(12, "causes-test")
    gradient = rng.standard_normal((1, 3))
    error = rng.standard_normal((1, 3, 3))
    turn, _ = np.linalg.qr(rng.standard_normal((20_000, 3, 3)))
    parts = np.einsum("i,kij,jl->kl", gradient[0], turn, error[0])
    want = np.sqrt(np.mean(np.sum(parts**2, axis=1)))
    got = physics_error(gradient, error, directed=False)[0]
    assert abs(got / want - 1.0) < 0.02


def test_quiet_search_copies_the_nearest_moment() -> None:
    """Without noise the error is that of the nearest stored moment.

    Reference: a direct search over all distances. One product per state, so
    1e-12 covers rounding.
    """
    rng = make_rng(13, "causes-test")
    vectors, states = rng.normal(size=(500, 4)), rng.normal(size=(500, 3))
    present, now = rng.normal(size=(6, 4)), rng.normal(size=(6, 3))
    slope = rng.normal(size=(6, 3))
    near = find_neighborhood((vectors, states), (present, now), slope, 20)
    got = rehearse_search(near, 0.0, make_rng(14, "causes-test"), draws=3)
    for i in range(6):
        k = np.argmin(np.sum((vectors - present[i]) ** 2, axis=1))
        want = abs((states[k] - now[i]) @ slope[i])
        assert got[i] == pytest.approx(want, rel=1e-12)


def test_longer_record_matches_a_real_longer_record() -> None:
    """The rehearsal predicts the error with ten times as many moments.

    The stored moments are uniform points in a square, so the dimension is
    exactly 2, and the reading is the position itself. Reference: the error of
    the nearest point in 400 new records that hold the old points and nine
    times as many new ones. Over 60 moments the mean square error has a
    relative standard error of about 1 / sqrt(60 * 100) = 1.3% from the
    draws; the shrunk copies are not independent of the old points, which
    adds a few percent. The bound of 15% is far below the factor of about
    sqrt(10) = 3.2 that separates the old and the new error.
    """
    rng = make_rng(15, "causes-test")
    old = rng.uniform(-1, 1, size=(4000, 2))
    present = rng.uniform(-0.5, 0.5, size=(60, 2))
    slope = np.tile([1.0, 0.0], (60, 1))
    near = find_neighborhood((old, old), (present, present), slope, 200)
    got = rehearse_search(
        near, 0.0, make_rng(16, "causes-test"), growth=10.0, draws=400
    )
    squares = np.zeros(60)
    for _ in range(400):
        points = np.concatenate([old, rng.uniform(-1, 1, size=(36_000, 2))])
        _, k = cKDTree(points).query(present)
        squares += (points[k, 0] - present[:, 0]) ** 2 / 400
    ratio = np.sqrt(np.mean(got**2) / np.mean(squares))
    assert abs(ratio - 1.0) < 0.15


def test_noise_moves_the_search() -> None:
    """Large noise makes the search choose among all neighbors equally.

    Reference: the root mean square of all errors, plus the noise of the
    copied reading. The vectors are zero, so each neighbor has the same
    chance. With 4000 draws the relative standard error is about 1%.
    """
    errors = make_rng(17, "causes-test").normal(size=(3, 30))
    near = Neighborhood(np.zeros((3, 30, 2)), errors)
    got = rehearse_search(near, 0.5, make_rng(18, "causes-test"), draws=4000)
    want = np.sqrt(np.mean(errors**2, axis=1) + 0.25)
    np.testing.assert_allclose(got, want, rtol=0.05)


def test_shorter_record_is_refused() -> None:
    """The rehearsal can only add moments."""
    near = Neighborhood(np.zeros((1, 2, 2)), np.ones((1, 2)))
    with pytest.raises(ValueError, match="growth"):
        rehearse_search(near, 0.1, make_rng(19, "causes-test"), growth=0.5)


def test_gradient_matches_a_difference(bench) -> None:
    """The sensitivity of the forecast equals a central difference.

    A step of 1e-5 leaves a truncation error of order 1e-10 times the third
    derivative and a rounding error of about 1e-11, relative to gradients of
    order 1 to 10; 1e-5 leaves a wide margin.
    """
    ctx, step, times = bench
    lead, slope = make_lead(ctx, step, HORIZON)
    now = ctx.whiten_states(ctx.eval_states[times])
    got = np.asarray(slope(jnp.asarray(now)))
    for axis in range(3):
        shift = 1e-5 * np.eye(3)[axis]
        want = (
            np.asarray(lead(jnp.asarray(now + shift)))
            - np.asarray(lead(jnp.asarray(now - shift)))
        ) / 2e-5
        np.testing.assert_allclose(got[:, axis], want, rtol=1e-5, atol=1e-5)
