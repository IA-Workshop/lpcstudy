"""Test ``lpcstudy/rq5/interventions.py``, the data of the failure diagnosis.

The module makes the data of test T5b (failure diagnosis) in
docs/agent/notes/rq5/plan-t5bde.md: window losses, failed origins, the CP
and PLP forecasts under an intervention, and response categories. The
history of the noisy inputs comes from ``rq5.origins``, which
``test_rq5_origins.py`` tests.

The test of the forecast halves is a regression guard: it compares the CP
and PLP halves with ``draws.forecast_draws`` on the same inputs. The
other references are independent: arrays computed by hand with dyadic
values (exact in binary floating point), an explicit loop over steps, a
brute-force nearest-neighbor search, the property that Levenberg-Marquardt
(LM) accepts only a decrease, and invariance when unused data are NaN.
Inputs come from literal ``np.random.default_rng(<int>)`` generators, not
study seeds.

Tolerances. Window loss, failed origins and categories: none, because the
values are dyadic and the arithmetic is exact. Forecast halves and leakage:
bitwise, the same operations in the same order. Library nesting:
brute-force distances agree to 1e-12, the round-off of a Euclidean norm of
order-one vectors (a few eps64 times the norm). The nesting inequality is
exact, because the k-d tree and the brute force search a superset. LM cost:
``c2 <= c0 (1 + 1e-12)``, as in the cost check V2 (unit round-off 1.1e-16
times fewer than 1e4 operations).
"""

from __future__ import annotations

from types import SimpleNamespace

import jax.numpy as jnp
import numpy as np
import pytest
from scipy.spatial import cKDTree

from lpc.forecast.analog import AnalogLibrary
from lpcstudy.evaluation.library import build_library
from lpcstudy.evaluation.clipping import clip_errors
from lpcstudy.evaluation.setup import ScoringSetup
from lpcstudy.evaluation.draws import forecast_draws
from lpcstudy.data.context import SystemContext
from lpc.signal.delay_vectors import delay_vectors
from lpc.state.estimator import StateEstimator
from lpc.state.fit_quality import LMDiagnostics
from lpcstudy.systems.catalog import SYSTEMS
from lpc.systems.orbits import make_flow_step, simulate_trajectory
from lpcstudy.config import SMOKE
from lpcstudy.rq5.interventions import (
    WINDOW,
    analog_seed_sq,
    condition_errors,
    cp_forecast,
    enhanced_estimator,
    estimate_seed_sq,
    failed_origins,
    multistart_estimate,
    neighbour_starts,
    perturbed_starts,
    plp_forecast,
    relative_gain,
    response_category,
    stable_labels,
    window_loss,
)


def test_t1_window_loss_hand_computed() -> None:
    """Make sure that the window loss is the mean squared blend over steps.

    The reference is computed by hand. Shape (2, 2, 4), window 2 then 4. The
    weights are 0, 1 and 0.5. The errors are dyadic, so each product and sum
    is exact.
    """
    cp = np.array([[[1.0, 2.0, 3.0, 4.0], [0.5, 0.5, 0.5, 0.5]]] * 2)
    plp = np.array([[[3.0, 2.0, 1.0, 0.0], [1.5, 1.5, 1.5, 1.5]]] * 2)
    weight = np.array([[0.5], [1.0]])[:, :, None] * np.ones((2, 2, 4))
    weight[1] = 0.0
    loss = window_loss(weight, cp, plp, window=4)
    assert loss[0, 0] == (4 + 4 + 4 + 4) / 4
    assert loss[0, 1] == 1.0
    assert loss[1, 0] == (9 + 4 + 1 + 0) / 4
    assert loss[1, 1] == 1.5**2
    short = window_loss(weight, cp, plp, window=2)
    assert short[0, 0] == 4.0 and short[1, 0] == (9 + 4) / 2


def test_t1_relative_gain_and_refusals() -> None:
    """Make sure that the gain is (L0 - L) / L0 and a bad baseline raises.

    The error gives the counts.
    """
    base = np.array([[4.0, 8.0]])
    assert np.array_equal(relative_gain(base, np.array([[3.0, 8.0]])), [[0.25, 0.0]])
    with pytest.raises(ValueError, match="1 baseline"):
        relative_gain(np.array([[0.0, 1.0]]), np.ones((1, 2)))
    with pytest.raises(ValueError, match="1 new"):
        relative_gain(base, np.array([[np.nan, 1.0]]))


def test_t2_failed_origins_matches_loop() -> None:
    """Make sure that an origin fails when |blend - noise| first exceeds theta.

    The first passage must be in the window. Reference: an explicit loop
    over origins and steps.
    """
    rng = np.random.default_rng(41)
    cp = rng.integers(-8, 9, (5, 3, 12)) / 16
    plp = rng.integers(-8, 9, (5, 3, 12)) / 16
    noise = rng.integers(-2, 3, (5, 3, 12)) / 16
    weight = rng.integers(0, 3, (5, 3, 12)) / 2
    theta = 0.25
    for window in (6, 12):
        expected = np.zeros((5, 3), dtype=bool)
        for i in range(5):
            for e in range(3):
                for h in range(window):
                    blend = weight[i, e, h] * cp[i, e, h] + (
                        1 - weight[i, e, h]
                    ) * plp[i, e, h]
                    if abs(blend - noise[i, e, h]) > theta:
                        expected[i, e] = True
                        break
        assert np.array_equal(
            failed_origins(weight, cp, plp, noise, theta, window), expected
        )


def _fake_world(n_states: int, n_draws: int):
    """Return a stub estimator, a library, noisy inputs and times."""
    rng = np.random.default_rng(777)
    horizons = np.arange(1, 7)
    n_time, n_lib = 300, 200
    ctx = SimpleNamespace(
        eval_clean=rng.standard_normal(n_time),
        eval_states=rng.standard_normal((n_time, 2)),
        library_states=rng.standard_normal((n_lib, 2)),
        delay=1,
        embed_dim=3,
        split_indices={"test": np.arange(100, 100 + n_states)},
        whiten_states=lambda x: x,
    )
    series = rng.standard_normal(n_lib)
    indices = np.arange(2, n_lib - 10)
    library = AnalogLibrary(
        indices=indices,
        noisy_series=series,
        tree=cKDTree(delay_vectors(series, indices, 1, 3)),
    )
    times = ctx.split_indices["test"]
    plp_shift = rng.standard_normal((n_states * n_draws, len(horizons)))
    truth = ctx.eval_clean[times[:, None] + horizons[None, :]]
    path = np.zeros((n_states * n_draws, int(horizons[-1])))
    path[:, horizons - 1] = np.repeat(truth, n_draws, axis=0) + plp_shift

    class Stub:
        """Hold a stub estimator with fixed estimates."""
        def estimate_counted(self, flat):
            """Return fixed estimates and empty LM diagnostics."""
            states = np.full((len(flat), 2), 0.1) + 0.01 * np.arange(len(flat))[:, None]
            zeros = np.zeros(len(flat), dtype=bool)
            lm = LMDiagnostics(
                residual=np.zeros(len(flat)),
                accepted=np.zeros(len(flat), dtype=np.int32),
                nonfinite_cost=zeros,
                nonfinite_jacobian=zeros,
                late_progress=np.zeros(len(flat), dtype=np.int32),
            )
            return states, np.ones(len(flat)), zeros, zeros, lm

    estimator = Stub()
    setup = ScoringSetup(ctx=ctx, noise=0.01, estimator=estimator, model_step=None)
    setup._paths[int(horizons[-1])] = lambda states: path
    unit = np.random.default_rng(778).standard_normal((n_states, n_draws, 3))
    noisy = delay_vectors(ctx.eval_clean, times, 1, 3)[:, None, :] + 0.01 * unit
    return setup, estimator, library, noisy, unit, times, horizons


def test_regression_t3_forecast_halves_equal_forecast_draws() -> None:
    """Make sure that errors, distances and seeds equal those of forecast_draws.

    This is a regression guard, not correctness evidence.
    """
    n_states, n_draws = 4, 3
    setup, est, library, noisy, unit, times, horizons = _fake_world(n_states, n_draws)
    batch = forecast_draws(
        setup, library, "test", np.arange(n_states), unit, horizons
    )
    assert np.array_equal(batch.inputs, noisy)
    cp_pred, distance, lib_idx = cp_forecast(library, noisy, horizons, 1)
    plp_pred, est_phys, lm, replaced = plp_forecast(setup, est, noisy, horizons)
    truth = setup.ctx.eval_clean[times[:, None] + horizons[None, :]]
    cp_err, plp_err, counts = condition_errors(cp_pred, plp_pred, truth)
    assert np.array_equal(cp_err, batch.cp_err)
    assert np.array_equal(plp_err, batch.plp_err)
    assert np.array_equal(distance, batch.distance)
    assert np.array_equal(lm.residual, batch.lm_residual.reshape(-1))
    assert replaced == 0 and counts["error_clips"] == sum(batch.clip_entries.values())
    assert np.array_equal(
        analog_seed_sq(setup.ctx, lib_idx, times, n_draws), batch.analog_seed_sq
    )
    assert np.array_equal(
        estimate_seed_sq(setup.ctx, est_phys, times, n_draws), batch.est_seed_sq
    )
    assert np.array_equal(
        clip_errors(cp_pred, plp_pred, truth[:, None, :])[0], cp_err
    )


@pytest.fixture(scope="module")
def library_context() -> SystemContext:
    """Return a synthetic context with a 1200-step library."""
    rng = np.random.default_rng(5)
    return SystemContext(
        spec=SimpleNamespace(name="synthetic"),
        lambda_max=1.0,
        interval=0.01,
        delay=3,
        embed_dim=4,
        acf_time=10,
        spacing=5,
        obs_mean=0.0,
        obs_scale=1.0,
        state_mean=np.zeros(1),
        whiten=np.eye(1),
        unwhiten=np.eye(1),
        state_cov=np.eye(1),
        library_states=np.zeros((1, 1)),
        library_clean=rng.standard_normal(1200),
        library_unit_noise=rng.standard_normal(1200),
        eval_states=np.zeros((1, 1)),
        eval_clean=rng.standard_normal(100),
        split_indices={},
        estimator_inputs=np.zeros((1, 1)),
        estimator_targets=np.zeros((1, 1)),
    )


def test_t4_nesting_prefix_and_distance(library_context: SystemContext) -> None:
    """Make sure that small-library indices are a prefix and distances nest.

    The indices of the small library are a prefix of those of the big one.
    Reference: the brute-force minimum Euclidean distance over the
    admissible delay vectors of each library.
    """
    ctx, horizons = library_context, np.arange(1, 7)
    small = build_library(ctx, 0.05, 200, 6)
    big = build_library(ctx, 0.05, 800, 6)
    assert np.array_equal(small.indices, big.indices[: len(small.indices)])
    query = np.random.default_rng(6).standard_normal((5, 2, 4))
    _, d_small, _ = cp_forecast(small, query, horizons, 1)
    _, d_big, _ = cp_forecast(big, query, horizons, 1)
    assert np.all(d_big <= d_small)
    for library, found in ((small, d_small), (big, d_big)):
        vectors = library.tree.data
        brute = np.linalg.norm(
            query.reshape(-1, 1, 4) - vectors[None], axis=-1
        ).min(axis=1)
        assert np.max(np.abs(brute - found.reshape(-1))) < 1e-12


def _lorenz_world():
    """Return a Lorenz flow, context, window-start states and observations."""
    embed, tau, interval = 7, 2, 1.0 / (30 * 0.9056)
    spec = SYSTEMS["lorenz63"]
    step = make_flow_step(spec, spec.params, interval)
    span = (embed - 1) * tau
    burn = simulate_trajectory(step, jnp.asarray(spec.initial_state), 3000)
    traj = simulate_trajectory(step, jnp.asarray(burn[-1]), 300 + span + 1)
    mean, scale = float(traj[:, 0].mean()), float(traj[:, 0].std())
    ctx = SimpleNamespace(
        unwhiten=np.eye(3),
        whiten=np.eye(3),
        state_mean=np.zeros(3),
        spec=SimpleNamespace(observed_index=0),
        obs_mean=mean,
        obs_scale=scale,
        delay=tau,
        embed_dim=embed,
        history=span,
    )
    starts = np.random.default_rng(9).choice(300, size=12, replace=False)
    obs = (traj[starts[:, None] + (embed - 1 - np.arange(embed)) * tau, 0] - mean) / scale
    rng = np.random.default_rng(10)
    return step, ctx, np.asarray(traj[starts]), obs + 0.01 * rng.standard_normal(obs.shape), rng


def test_t5_more_iterations_never_raise_cost_and_fn_not_shared() -> None:
    """Make sure that more LM iterations never raise the cost.

    This is the cost check V2. The test also checks that the estimator gets
    a new compiled function, not a shared one. Reference: LM accepts only
    decreases. Thus a 30-iteration run from the same start has a final cost
    at most that of 15 iterations, because the first 15 are the same.
    """
    step, ctx, truth, observed, rng = _lorenz_world()

    class Network:
        """Hold a stub network with one fixed start."""
        width = 0
        u0 = truth + 0.3 * rng.standard_normal(truth.shape)

        def predict(self, inputs):
            """Return the fixed start."""
            return jnp.asarray(self.u0)

    base = StateEstimator(ctx=ctx, network=Network(), model_step=step, refine_steps=15)
    *_, lm0 = base.estimate_counted(observed)
    assert base._fn is not None
    enhanced = enhanced_estimator(base, ("network",), 30)
    assert enhanced._fn is None and enhanced.refine_steps == 30
    *_, lm2 = enhanced.estimate_counted(observed)
    assert enhanced._fn is not base._fn
    assert np.all(lm2.residual <= lm0.residual * (1 + 1e-12))
    assert np.any(lm2.residual < lm0.residual)


def test_t6_no_leakage_from_unused_truth() -> None:
    """Make sure that forecasts stay the same when the truth data are NaN.

    The truth data are the true states and futures. Reference: invariance.
    The forecast halves take only the noisy inputs, the library and the
    estimator.
    """
    setup, est, library, noisy, _, times, horizons = _fake_world(4, 3)
    cp0, dist0, _ = cp_forecast(library, noisy, horizons, 1)
    plp0, *_ = plp_forecast(setup, est, noisy, horizons)
    ctx = setup.ctx
    ctx.eval_states[:] = np.nan
    ctx.eval_clean[times.min() + 1 :] = np.nan
    cp1, dist1, _ = cp_forecast(library, noisy, horizons, 1)
    plp1, *_ = plp_forecast(setup, est, noisy, horizons)
    assert np.array_equal(cp0, cp1) and np.array_equal(dist0, dist1)
    assert np.array_equal(plp0, plp1)


def test_t8_categories_and_stability_truth_table() -> None:
    """Make sure that categories, band edges and window flips are correct.

    The band edges are 0.04, 0.05 and 0.06. Reference: the table of the
    owner and the interval [0.04, 0.06), written out.
    """
    g = np.array([0.0, 0.05, 0.0, 0.2, 0.2])
    p = np.array([0.0, 0.0, 0.05, 0.2, 0.0])
    assert response_category(g, p).tolist() == ["D", "A", "B", "C", "A"]
    edges = np.array([0.039, 0.04, 0.05, 0.0599, 0.06, 0.07])
    zero = np.zeros_like(edges)
    same = {w: (edges, zero) for w in (24, WINDOW, 36)}
    _, status = stable_labels(same)
    assert status.tolist() == [
        "stable", "borderline", "borderline", "borderline", "stable", "stable",
    ]
    clear = np.array([0.2, 0.2, 0.0])
    flip = {
        24: (clear, np.zeros(3)),
        WINDOW: (clear, np.zeros(3)),
        36: (np.array([0.2, 0.0, 0.0]), np.zeros(3)),
    }
    label, status = stable_labels(flip)
    assert label.tolist() == ["A", "A", "D"]
    assert status.tolist() == ["stable", "unstable", "stable"]


def test_g_multistart_equals_bruteforce_over_single_starts() -> None:
    """Make sure that the multi-start LM keeps the start with the lowest cost.

    The PLP intervention is a multi-start LM fit. See amendment AM-41b
    (multi-start PLP intervention) in docs/agent/notes/rq5/plan-master.md.
    Reference: independent brute force. Each start (the network start and
    three others, one of them the truth) runs alone through the
    single-start ``StateEstimator``. The lowest final cost wins, and a tie
    goes to the first. Tolerance: 1e-9 relative. The batched and the single
    run do the same LM loop and differ only in reduction order: a few
    thousand float64 operations, about 1e-12 relative, with margin.
    """
    step, ctx, truth, observed, rng = _lorenz_world()
    n = observed.shape[0]
    net_start = truth + 0.3 * rng.standard_normal(truth.shape)
    extra = np.stack(
        [
            truth,
            truth + 0.1 * rng.standard_normal(truth.shape),
            truth + 0.6 * rng.standard_normal(truth.shape),
        ],
        axis=1,
    )
    all_starts = np.concatenate([net_start[:, None, :], extra], axis=1)

    class Network:
        """Hold a stub network with a given start."""
        width = 0

        def __init__(self, start):
            """Keep the start."""
            self.start = start

        def predict(self, inputs):
            """Return the start."""
            return jnp.asarray(self.start)

    solo = []
    for j in range(all_starts.shape[1]):
        est = StateEstimator(
            ctx=ctx, network=Network(all_starts[:, j]), model_step=step,
            refine_steps=20,
        )
        states, _, _, _, lm = est.estimate_counted(observed)
        solo.append((states, lm.residual))
    cost = np.stack([c for _, c in solo], axis=1)
    pick = np.argmin(cost, axis=1)
    base = StateEstimator(
        ctx=ctx, network=Network(net_start), model_step=step, refine_steps=5
    )
    got, residual, counts = multistart_estimate(base, observed, extra, 20)
    rows = np.arange(n)
    expected = np.stack([s for s, _ in solo], axis=1)[rows, pick]
    np.testing.assert_allclose(residual, cost[rows, pick], rtol=1e-9)
    np.testing.assert_allclose(got, expected, rtol=1e-9, atol=1e-9)
    assert counts["extra_selected"] == int((pick > 0).sum())
    assert counts["replaced"] == 0
    assert np.all(residual <= cost[:, 0] * (1 + 1e-12))
    with pytest.raises(ValueError, match="iterations"):
        multistart_estimate(base, observed, extra, 0)
    with pytest.raises(ValueError, match="extra"):
        multistart_estimate(base, observed, extra[:3], 5)


def test_g_start_builders() -> None:
    """Make sure that the neighbor and Gaussian starts match hand references.

    Neighbor reference: ``(states[i - history] - mean) @ whiten.T``, written
    out for two rows. Gaussian reference: the sample mean and standard
    deviation of 40 000 draws are within 5 standard errors of 0 and
    ``scale``. The sample mean has standard error scale/sqrt(N) = 0.005
    scale, and the sample standard deviation scale/sqrt(2N) = 0.0035 scale.
    """
    rng = np.random.default_rng(31)
    ctx = SimpleNamespace(
        history=4,
        library_states=rng.standard_normal((20, 3)),
        state_mean=np.array([0.1, -0.2, 0.3]),
        whiten=np.diag([2.0, 0.5, 1.0]),
    )
    idx = np.array([[4, 10], [19, 7]])
    got = neighbour_starts(ctx, idx)
    for r in range(2):
        for k in range(2):
            want = (ctx.library_states[idx[r, k] - 4] - ctx.state_mean) * np.array([2.0, 0.5, 1.0])
            np.testing.assert_allclose(got[r, k], want, rtol=0, atol=1e-15)
    with pytest.raises(ValueError, match="precedes"):
        neighbour_starts(ctx, np.array([[3, 5]]))
    scale = 0.2
    draws = perturbed_starts(np.zeros((40000, 1)), scale, 1, np.random.default_rng(32))
    assert abs(draws.mean()) < 5 * 0.005 * scale
    assert abs(draws.std() - scale) < 5 * 0.0035 * scale
    with pytest.raises(ValueError, match="scale"):
        perturbed_starts(np.zeros((2, 1)), 0.0, 1, np.random.default_rng(1))
