"""Tests of ``lpcstudy/rq5/t5a.py``: Q, the bootstrap and the outcomes.

The module compares the deployable hybrid (method A) with a next-generation
reservoir computer (NGRC). The primary outcome is
``Q = NMSE(A) / NMSE(NGRC)``, the ratio of normalized mean squared errors,
pooled over the seeds. The supporting outcomes (S1 to S5 in the module) are
the NMSE against the horizon, the realized valid prediction time, the noise
and library sweeps, and the cost. See test T5a in
docs/agent/notes/rq5/plan-t5a.md, section 2.4.

References: hand computation of ratios and sums, constant-loss cases whose
bootstrap distribution is a point mass, seed-coded values for the stratum
check, and a synthetic error path that crosses the tolerance at step 17 (a
Kaplan-Meier curve with no censoring and one event time). Tolerance: exact
equality unless stated. The t quantile is compared to 1e-8 relative (the
tabulated value has ten digits).
"""

from __future__ import annotations

import numpy as np
import pytest

from lpcstudy.rq5 import store, t5a
from lpcstudy.rq5.guard import RQ5Refusal
from lpcstudy.rq5.spec import CellSpec


def test_ratio_q_hand_computation() -> None:
    """Q is the ratio of pooled sums, not the mean of seed ratios."""
    loss_a = [np.array([1.0, 2.0]), np.array([6.0])]
    loss_b = [np.array([1.0, 1.0]), np.array([2.0])]
    assert t5a.ratio_q(loss_a, loss_b) == 9.0 / 4.0
    with pytest.raises(ValueError):
        t5a.ratio_q(loss_a, loss_b[:1])
    with pytest.raises(ValueError):
        t5a.ratio_q([np.zeros(2)], [np.zeros(2)])


def test_origin_losses_means_squares_over_draws() -> None:
    """The loss of an origin is the draw mean of squares. Non-finite raises."""
    errors = np.array([[[1.0, 2.0], [3.0, 4.0]], [[0.0, 0.0], [2.0, 2.0]]])
    np.testing.assert_array_equal(
        t5a.origin_losses(errors), [[5.0, 10.0], [2.0, 2.0]]
    )
    with pytest.raises(ValueError):
        t5a.origin_losses(np.array([[1.0, np.nan]]))


def test_stratified_sums_never_leave_their_seed() -> None:
    """Values coded by seed give exact sums, so no index crosses seeds."""
    sizes = (37, 50, 23)
    values = [np.full((n, 1), float(s + 1)) for s, n in enumerate(sizes)]
    rng = np.random.default_rng(0)
    sums = t5a.stratified_sums(values, 200, 5, rng)
    for s, n in enumerate(sizes):
        assert np.all(sums[:, s, 0] == n * (s + 1))


def test_q_bootstrap_point_mass_cases() -> None:
    """Constant losses give Q* = Q exactly, and p follows (1 + #) / (B + 1)."""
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
    """Same labels give the same stream, and the bound sits above Q-hat."""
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
    """Intersection-union is the maximum, and theta is 0.3 only at 5 % noise."""
    assert t5a.intersection_p({"a": 0.01, "b": 0.2, "c": 0.04}) == 0.2
    assert [t5a.theta_primary(r) for r in (0.005, 0.01, 0.02, 0.05)] == [
        0.2,
        0.2,
        0.2,
        0.3,
    ]


def test_vpt_summary_crossing_at_step_17() -> None:
    """A path that crosses at step 17 has median and RMST 17.

    A censored path gives H_max. RMST is the restricted mean survival time.
    """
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
    """An error equal to the verification noise never exceeds theta.

    This is the realized valid prediction time.
    """
    errors = np.full((10, 1, 30), 0.5)
    out = t5a.vpt_summary([errors], [errors], [errors.copy()], 0.2, 1, "chua", 20)
    assert out["realized"]["rmst_a"] == 30.0
    assert out["clean"]["rmst_a"] == 1.0


def test_horizon_curves_match_hand_values() -> None:
    """NMSE(h) and Q(h) of constant errors match, and the bands collapse."""
    a = np.full((30, 2, 4), 2.0)
    b = np.full((30, 2, 4), 1.0)
    out = t5a.horizon_curves({"a5": [a], "ngrc": [b]}, "a5", "ngrc", 1, "chua", 40)
    np.testing.assert_array_equal(out["nmse_a5"], np.full(4, 4.0))
    np.testing.assert_array_equal(out["q"], np.full(4, 4.0))
    np.testing.assert_array_equal(out["q_lower"], out["q_upper"])


def test_sweep_row_and_smallest_within() -> None:
    """Sweep NMSE equals a hand mean, and the 20 % rule picks a size."""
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
    """Each callable runs ``repeats`` times. Time per origin divides by n."""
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
    assert out["seconds_per_origin"]["a"] == median / 200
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
        }
        directory = store.cell_directory(tmp_path, seed_id, "lorenz63", cell.label)
        store.write_cell(directory, payload, {"clean_dummy": np.zeros(1)}, meta)
        store.write_ngrc(
            directory, rng.normal(size=(t5a.PRIMARY_ORIGINS, 2, 30)), {}
        )
    out = t5a.analyze_cells(tmp_path, ids, ["lorenz63"], 5, "SYN-1", cell, 100)
    assert out["lorenz63"]["q"]["q_hat"] == pytest.approx(1.0, abs=0.15)
    assert out["p_intersection_union"] == out["lorenz63"]["q"]["p_value"]


def test_run_refuses_consumed_seed_and_unknown_stage(tmp_path) -> None:
    """The guard refuses DEV-5, and an unknown stage raises ValueError."""
    with pytest.raises(RQ5Refusal):
        t5a.SPEC.check("DEV-5", "analyze")
    with pytest.raises(ValueError):
        t5a.run(t5a.SPEC, "DEV-1", "heldout", tmp_path)


def _stub_sums(values: np.ndarray):
    """Return a ``stratified_sums`` stub whose ratios are exactly ``values``."""

    def stub(pairs, n_resamples, block, rng):
        out = np.ones((n_resamples, 1, 2))
        out[:, 0, 0] = values(block) if callable(values) else values
        return out

    return stub


_FIVE_SEEDS = ([np.ones(10)] * 5, [np.ones(10)] * 5)


def test_not_replicated_fires_when_seed_bound_exceeds_margin() -> None:
    """The flag fires when only the t bound of the seeds reaches the margin.

    The pooled U95 is below 1.20, but the 4-df t bound on log Q_s is at or
    above it.

    Reference: seeds with constant losses give Q* = pooled Q = 1.1 exactly, and
    the seed bound is computed by hand from the t quantile 2.131846786.
    Tolerance: none on the flag, 1e-8 relative on the bound.
    """
    ratios = np.array([1.0, 1.0, 1.0, 1.0, 1.5])
    loss_a = [np.full(40, r) for r in ratios]
    loss_b = [np.ones(40)] * 5
    record, _ = t5a.q_bootstrap(loss_a, loss_b, 7, "lorenz63", "DEV-1", 100)
    logs = np.log(ratios)
    by_hand = np.exp(logs.mean() + 2.131846786 * logs.std(ddof=1) / np.sqrt(5))
    assert record.upper_bound == pytest.approx(1.1)
    assert by_hand >= 1.20
    assert record.seed_bound == pytest.approx(by_hand, rel=1e-8)
    assert record.not_replicated
    assert "not replicated across seeds" in record.reading
    even, _ = t5a.q_bootstrap(
        [np.full(40, 1.1)] * 5, loss_b, 7, "lorenz63", "DEV-1", 100
    )
    assert not even.not_replicated


def test_at_margin_fires_within_two_mc_errors(monkeypatch) -> None:
    """The at-margin flag is set when |U - 1.20| < 2 * endpoint MC error.

    Reference: a stub Q* of 1.19 with a stubbed MC error of 0.05 (distance
    0.01 < 0.10) against 1.5 (distance 0.30 >= 0.10). Tolerance: none.
    """
    monkeypatch.setattr(t5a, "endpoint_mc_error", lambda *a, **k: (0.0, 0.05))
    loss_a, loss_b = _FIVE_SEEDS
    for value, expected in ((1.19, True), (1.5, False)):
        monkeypatch.setattr(t5a, "stratified_sums", _stub_sums(np.full(100, value)))
        record, _ = t5a.q_bootstrap(loss_a, loss_b, 1, "chua", "DEV-1", 100)
        assert record.at_margin is expected
        assert ("at the margin" in record.reading) is expected


def test_bound_p_disagree_uses_the_level(monkeypatch) -> None:
    """The U/p disagreement flag compares U_level with p < 1 - level.

    Reference: Q* is 1.0 in 95 resamples and 1.3 in 5, so p = 6/101 = 0.0594.
    At level 0.95 the bound (1.015) is below 1.20 while p >= 0.05: disagree.
    At level 0.90 both say "below": agree. A hard-coded 0.95 would flag both.
    """
    values = np.r_[np.ones(95), np.full(5, 1.3)]
    monkeypatch.setattr(t5a, "stratified_sums", _stub_sums(values))
    loss_a, loss_b = _FIVE_SEEDS
    flags = {}
    for level in (0.95, 0.90):
        record, _ = t5a.q_bootstrap(
            loss_a, loss_b, 1, "chua", "DEV-1", 100, level=level
        )
        flags[level] = record.bound_p_disagree
    assert record.p_value == pytest.approx(6.0 / 101.0)
    assert flags == {0.95: True, 0.90: False}


def test_block_sensitivity_flags_a_disagreeing_block(monkeypatch) -> None:
    """Blocks 20 and 40 are reported, and flagged when they differ.

    Reference: a stub whose Q* is 1.1 at block 5 and 1.3 otherwise, so the
    primary is below 1.20 and the other blocks are not. Tolerance: none.
    """
    monkeypatch.setattr(
        t5a, "stratified_sums", _stub_sums(lambda b: np.full(50, 1.1 if b == 5 else 1.3))
    )
    loss_a, loss_b = _FIVE_SEEDS
    primary, _ = t5a.q_bootstrap(loss_a, loss_b, 1, "chua", "DEV-1", 50, block=5)
    out = t5a.block_sensitivity(
        loss_a, loss_b, 1, "chua", "DEV-1", primary, n_resamples=50
    )
    assert set(out["blocks"]) == {"20", "40"}
    assert all(row["disagrees"] for row in out["blocks"].values())
    assert out["blocks"]["20"]["upper_bound"] == pytest.approx(1.3)
    monkeypatch.setattr(t5a, "stratified_sums", _stub_sums(np.full(50, 1.1)))
    same = t5a.block_sensitivity(
        loss_a, loss_b, 1, "chua", "DEV-1", primary, n_resamples=50
    )
    assert not any(row["disagrees"] for row in same["blocks"].values())


def test_stratified_sd_matches_delta_method() -> None:
    """The SD of Q* equals the delta-method value, for seeds of unequal totals.

    Reference: with block 1 (iid within a seed), Var(Q*) is approximately
    sum_s n_s var(a - Q b) / (sum B)^2. Tolerance 20 %: the bootstrap SD has
    relative Monte Carlo error 1 / sqrt(2 * 2000) = 1.6 % and the
    delta-method remainder is O(1/n).
    """
    rng = np.random.default_rng(11)
    scales = (1.0, 10.0, 100.0)
    loss_b = [s * rng.lognormal(0.0, 0.5, 200) for s in scales]
    loss_a = [b * rng.lognormal(0.1, 0.4, 200) for b in loss_b]
    _, q_star = t5a.q_bootstrap(
        loss_a, loss_b, 2, "lorenz63", "DEV-1", 2000, block=1
    )
    q_hat = sum(a.sum() for a in loss_a) / sum(b.sum() for b in loss_b)
    total = sum(b.sum() for b in loss_b)
    variance = sum(200 * np.var(a - q_hat * b) for a, b in zip(loss_a, loss_b))
    expected = np.sqrt(variance) / total
    assert q_star.std(ddof=1) == pytest.approx(expected, rel=0.2)
