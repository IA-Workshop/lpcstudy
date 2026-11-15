"""Tests of ``lpcstudy/rq5/t5a.py``: Q, the stratified bootstrap and S1 to S5.

References: hand computation of ratios and sums, constant-loss cases whose
bootstrap distribution is a point mass, seed-coded values for the stratum
check, and a synthetic error path that crosses the tolerance at step 17 (a
Kaplan-Meier curve with no censoring and one event time). Tolerance: exact
equality unless stated; the t quantile is compared to 1e-8 relative (the
tabulated value has ten digits).
"""

from __future__ import annotations

import numpy as np
import pytest

from lpcstudy.rq5 import store, t5a
from lpcstudy.rq5.guard import RQ5Refusal
from lpcstudy.rq5.spec import CellSpec


def test_ratio_q_hand_computation() -> None:
    """S-1: Q is the ratio of pooled sums, not the mean of seed ratios."""
    loss_a = [np.array([1.0, 2.0]), np.array([6.0])]
    loss_b = [np.array([1.0, 1.0]), np.array([2.0])]
    assert t5a.ratio_q(loss_a, loss_b) == 9.0 / 4.0
    with pytest.raises(ValueError):
        t5a.ratio_q(loss_a, loss_b[:1])
    with pytest.raises(ValueError):
        t5a.ratio_q([np.zeros(2)], [np.zeros(2)])


def test_origin_losses_means_squares_over_draws() -> None:
    """The per-origin loss is the draw mean of squares; non-finite raises."""
    errors = np.array([[[1.0, 2.0], [3.0, 4.0]], [[0.0, 0.0], [2.0, 2.0]]])
    np.testing.assert_array_equal(
        t5a.origin_losses(errors), [[5.0, 10.0], [2.0, 2.0]]
    )
    with pytest.raises(ValueError):
        t5a.origin_losses(np.array([[1.0, np.nan]]))


def test_stratified_sums_never_leave_their_seed() -> None:
    """S-2: values coded by seed give exact sums, so no index crosses seeds."""
    sizes = (37, 50, 23)
    values = [np.full((n, 1), float(s + 1)) for s, n in enumerate(sizes)]
    rng = np.random.default_rng(0)
    sums = t5a.stratified_sums(values, 200, 5, rng)
    for s, n in enumerate(sizes):
        assert np.all(sums[:, s, 0] == n * (s + 1))


def test_q_bootstrap_point_mass_cases() -> None:
    """Constant losses give Q* = Q exactly; p follows (1 + #) / (B + 1)."""
    n_boot = 100
    flat_a = [np.full(40, 1.5)] * 3
    flat_b = [np.ones(40)] * 3
    record, q_star = t5a.q_bootstrap(flat_a, flat_b, 7, "lorenz63", "DEV-1", n_boot)
    assert np.all(q_star == 1.5) and record.u95 == 1.5
    assert record.p_value == 1.0
    assert "not below" in record.reading
    low, _ = t5a.q_bootstrap(
        [np.ones(40)] * 3, flat_b, 7, "lorenz63", "DEV-1", n_boot
    )
    assert low.p_value == 1.0 / (n_boot + 1)
    assert low.reading.startswith("U95 < 1.20")
    assert not low.not_replicated and not low.bound_p_disagree
    assert "provisional thresholds" in low.label and "DEV-1" in low.label


def test_q_bootstrap_is_reproducible_and_covers_the_estimate() -> None:
    """Same labels give the same stream; the bound sits above Q-hat."""
    rng = np.random.default_rng(1)
    loss_a = [rng.lognormal(0.0, 1.0, 100) for _ in range(5)]
    loss_b = [rng.lognormal(0.0, 1.0, 100) for _ in range(5)]
    first, star = t5a.q_bootstrap(loss_a, loss_b, 3, "chua", "DEV-1", 300)
    second, star_again = t5a.q_bootstrap(loss_a, loss_b, 3, "chua", "DEV-1", 300)
    np.testing.assert_array_equal(star, star_again)
    assert first == second
    assert first.q_hat == t5a.ratio_q(loss_a, loss_b)
    assert first.u95 > first.q_hat and first.u975 >= first.u95
    assert len(first.q_seed) == 5
    with pytest.raises(ValueError):
        t5a.q_bootstrap(loss_a, loss_b, 3, "chua", "DEV-1", 5)
    bad = [loss_a[0].copy()] + loss_a[1:]
    bad[0][0] = np.inf
    with pytest.raises(ValueError):
        t5a.q_bootstrap(bad, loss_b, 3, "chua", "DEV-1", 300)


def test_seed_bound_matches_hand_t_interval() -> None:
    """The 4-df t bound on log Q_s equals exp(mean + t * sd / sqrt(5))."""
    q_seed = [1.0, 1.1, 1.2, 1.3, 1.4]
    logs = np.log(q_seed)
    t_95_4df = 2.131846786
    expected = np.exp(logs.mean() + t_95_4df * logs.std(ddof=1) / np.sqrt(5))
    assert abs(t5a._seed_bound(q_seed, 0.95) - expected) < 1e-8 * expected


def test_intersection_p_and_theta_rules() -> None:
    """Intersection-union is the maximum; theta is 0.3 only at 5 % noise."""
    assert t5a.intersection_p({"a": 0.01, "b": 0.2, "c": 0.04}) == 0.2
    assert [t5a.theta_primary(r) for r in (0.005, 0.01, 0.02, 0.05)] == [
        0.2,
        0.2,
        0.2,
        0.3,
    ]


def test_vpt_summary_crossing_at_step_17() -> None:
    """A path crossing at step 17 has median 17 and RMST 17; censored is H_max."""
    n_origins, n_draws, h_max = 20, 2, 30
    crossing = np.zeros((n_origins, n_draws, h_max))
    crossing[..., 16:] = 0.5
    never = np.zeros((n_origins, n_draws, h_max))
    noise = np.zeros_like(crossing)
    out = t5a.vpt_summary([crossing], [never], [noise], 0.2, 1, "lorenz63", 50)
    for kind in ("realized", "clean"):
        row = out[kind]
        assert row["median_a"] == 17.0 and row["rmst_a"] == 17.0
        assert np.isnan(row["median_b"]) and row["rmst_b"] == float(h_max)
        assert row["rmst_diff"] == 17.0 - h_max
        assert row["rmst_diff_lower"] == row["rmst_diff_upper"] == row["rmst_diff"]


def test_vpt_realized_subtracts_verification_noise() -> None:
    """An error equal to the verification noise never exceeds theta (realized)."""
    errors = np.full((10, 1, 30), 0.5)
    out = t5a.vpt_summary([errors], [errors], [errors.copy()], 0.2, 1, "chua", 20)
    assert out["realized"]["rmst_a"] == 30.0
    assert out["clean"]["rmst_a"] == 1.0


def test_horizon_curves_match_hand_values() -> None:
    """NMSE(h) and Q(h) of constant errors; the bands collapse to the value."""
    a = np.full((30, 2, 4), 2.0)
    b = np.full((30, 2, 4), 1.0)
    out = t5a.horizon_curves({"a5": [a], "ngrc": [b]}, "a5", "ngrc", 1, "chua", 40)
    np.testing.assert_array_equal(out["nmse_a5"], np.full(4, 4.0))
    np.testing.assert_array_equal(out["q"], np.full(4, 4.0))
    np.testing.assert_array_equal(out["q_lower"], out["q_upper"])


def test_sweep_row_and_smallest_within() -> None:
    """Sweep NMSE at horizons equals a hand mean; the 20 % rule picks a size."""
    a = np.full((30, 2, 120), 2.0)
    b = np.full((30, 2, 120), 1.0)
    row = t5a.sweep_row([a], [b], 1, "DEV-1", "chua", "c", 40)
    assert row["nmse_a"]["60"] == 4.0 and row["nmse_b"]["120"] == 1.0
    assert row["q"]["q_hat"] == 4.0
    sizes = [1000, 3162, 10000, 31623, 100000]
    nmse = [2.0, 1.5, 1.19, 1.1, 1.0]
    assert t5a.smallest_within(sizes, nmse) == 10000
    assert t5a.smallest_within(sizes, [1, 1, 1, 1, np.nan]) is None


def test_cost_harness_counts_and_medians() -> None:
    """Each callable runs ``repeats`` times; per-origin time divides by n."""
    calls = {"train": 0, "predict": 0}

    def train() -> None:
        calls["train"] += 1

    def predict() -> None:
        calls["predict"] += 1

    out = t5a.cost_harness(
        {"a": train}, {"a": predict}, 200, {"a": {"noisy": 5}}, repeats=3
    )
    assert calls == {"train": 3, "predict": 3}
    assert len(out["train_timings"]["a"]) == 3
    median = float(np.median(out["predict_timings"]["a"]))
    assert out["predict_seconds_per_origin"]["a"] == median / 200
    assert out["data_needs"] == {"a": {"noisy": 5}}


def test_analyze_cells_pools_stored_cells(tmp_path) -> None:
    """The pooled analysis reads the stored cells of every seed."""
    cell = CellSpec("lorenz63", 0.01, 10_000)
    rng = np.random.default_rng(2)
    ids = ("SYN-1", "SYN-2")
    meta = {"commit": "x", "device": "cpu", "timings": {}, "digests": {}}
    for seed_id in ids:
        payload = {
            t5a.ERRORS_A_KEY: rng.normal(size=(t5a.PRIMARY_ORIGINS, 2, 30)),
            t5a.ERRORS_B_KEY: rng.normal(size=(t5a.PRIMARY_ORIGINS, 2, 30)),
        }
        store.write_cell(
            store.cell_directory(tmp_path, seed_id, "lorenz63", cell.label),
            payload,
            {"clean_dummy": np.zeros(1)},
            meta,
        )
    out = t5a.analyze_cells(tmp_path, ids, ["lorenz63"], 5, "SYN-1", cell, 100)
    assert out["lorenz63"]["q"]["q_hat"] == pytest.approx(1.0, abs=0.15)
    assert out["p_intersection_union"] == out["lorenz63"]["q"]["p_value"]


def test_run_refuses_consumed_seed_and_unknown_stage(tmp_path) -> None:
    """DEV-5 is refused by the guard; an unknown stage raises ValueError."""
    with pytest.raises(RQ5Refusal):
        t5a.SPEC.check("DEV-5", "analyze")
    with pytest.raises(ValueError):
        t5a.run(t5a.SPEC, "DEV-1", "heldout", tmp_path)
