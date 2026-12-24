"""Tests of ``lpcstudy.rq5.tuning``: grid rules, selection and guards.

The module tunes the next-generation reservoir computer (NGRC) of research
question 5 (RQ5). The rules are in section 2.3 of
docs/agent/notes/rq5/plan-t5a.md (the plan).
"""

from __future__ import annotations

from math import comb

import numpy as np
import pytest

from lpcstudy.rq5 import tuning
from lpcstudy.rq5.ngrc import NgrcConfig, feature_count


def _row(**kw) -> dict:
    base = {"k": 3, "s": 2, "m": 4, "basis": "monomial", "odd_only": False,
            "alpha": 1e-6, "features": 35, "full_loss": 0.5, "excluded": False}
    return {**base, **kw}


def test_grid_constraints_hold_for_every_structure() -> None:
    """Lookback and feature-count caps hold for all structures.

    Reference: the rules ``(k-1) s <= history`` and ``C(k+m, m) <= 3000``
    of the plan, recomputed with ``math.comb``. Exact integer arithmetic, no
    tolerance.
    """
    for system, history in (("lorenz63", 30), ("rossler", 18), ("rossler_hyper", 27)):
        grid = tuning.search_grid(system, history)
        assert grid
        for config in grid:
            assert (config.k - 1) * config.s <= history
            assert comb(config.k + config.degree, config.degree) <= tuning.MAX_FEATURES
        keys = [tuning.structure_key(c) for c in grid]
        assert len(keys) == len(set(keys))


def test_odd_only_offered_only_for_odd_systems_and_odd_degrees() -> None:
    """``odd_only`` appears for Lorenz-63 and Chua at odd ``m`` only.

    Reference: the plan text, by exact set membership.
    """
    assert not any(c.odd_only for c in tuning.search_grid("rossler", 18))
    assert not any(c.odd_only for c in tuning.search_grid("rossler_hyper", 27))
    odd = [c for c in tuning.search_grid("chua", 30) if c.odd_only]
    assert odd and all(c.degree % 2 == 1 for c in odd)


def test_select_ties_go_to_fewer_features_and_excluded_are_skipped() -> None:
    """Lowest loss wins, a tie goes to fewer features, excluded rows never win.

    Reference: the stage 1 rule of the plan. Exact comparisons.
    """
    rows = [
        _row(k=2, features=200, full_loss=0.3),
        _row(k=3, features=20, full_loss=0.3),
        _row(k=4, features=5, full_loss=0.1, excluded=True),
        _row(k=5, features=1, full_loss=float("nan")),
    ]
    assert tuning.select(rows)["k"] == 3
    with pytest.raises(ValueError):
        tuning.select([_row(excluded=True)])


def test_edge_axes_flags_grid_boundaries() -> None:
    """Edges on alpha, k and m are reported, and interior picks report none.

    Reference: the edge rule of the plan. Exact.
    """
    assert tuning.edge_axes(_row()) == []
    row = _row(k=7, m=2, alpha=1e-12)
    assert tuning.edge_axes(row) == ["alpha", "k", "m"]
    assert tuning.edge_axes(row, ks=(2, 3, 7, 8), ms=(1, 2, 3), alphas=(1e-13, 1e-12, 1.0)) == []


def test_loss_clips_and_counts_nonfinite() -> None:
    """The loss clips at 10 sigma_x, and counts non-finite values as the clip.

    Reference: hand arithmetic on three values: errors 1, 50 -> 10, nan -> 10,
    so the mean of squares is (1 + 100 + 100) / 3. Exact in float64 (1e-12).
    """
    loss, bad = tuning.clipped_loss(np.array([1.0, 50.0, np.nan]), np.zeros(3))
    assert bad == 1
    assert loss == pytest.approx(201.0 / 3.0, abs=1e-12)


def test_diverged_counts_nonfinite_and_large_rollouts() -> None:
    """A rollout diverges if a step is non-finite or exceeds 10 (hand paths)."""
    paths = np.zeros((4, 5))
    paths[1, 2] = np.nan
    paths[2, 4] = 10.5
    paths[3, 0] = -10.0
    np.testing.assert_array_equal(tuning.diverged(paths), [False, True, True, False])


def test_memory_guard_refuses_and_scales() -> None:
    """The memory guard needs 12 GB at 1e5 rows, and less in proportion below.

    The floor is 1 GB. Reference: AM-19 (NGRC memory guard) in
    docs/agent/notes/rq5/plan-master.md. Exact arithmetic.
    """
    assert tuning.memory_guard(100_000, 3000, available_gb=12.0) == 12.0
    with pytest.raises(MemoryError):
        tuning.memory_guard(100_000, 3000, available_gb=11.9)
    assert tuning.memory_guard(10_000, 100, available_gb=1.2) == 1.2
    assert tuning.memory_guard(100, 10, available_gb=1.0) == 1.0


def test_persistence_and_climatology_on_hand_data() -> None:
    """Persistence predicts the last noisy sample, climatology 0 (by hand)."""
    windows = np.array([[[0.0, 1.0], [0.0, 2.0]]])
    future = np.zeros((1, tuning.H_ROLL))
    future[0, tuning.H_LOSS - 1] = 3.0
    data = tuning.TuneData("s", "DEV-1", 7, 1, 0.01, 10, np.zeros(5), windows, future, 0, 0.0)
    out = tuning.check_persistence(data, np.array([0]))
    assert out["persistence"] == pytest.approx((4 + 1) / 2, abs=1e-12)
    assert out["climatology"] == pytest.approx(9.0, abs=1e-12)


def test_run_search_screens_promotes_and_selects_on_sine() -> None:
    """End to end on a noise-free sine: the selected NGRC forecasts it to 1e-6.

    Reference: y[t+1] = 2 cos(0.2) y[t] - y[t-1], exactly representable by a
    k = 2 linear NGRC. Tolerance: the h = 30 clipped squared error must be
    below 1e-6. With alpha 1e-10 the fit is exact to about 1e-12, and a 30-step
    rollout of a neutrally stable recursion keeps that error below 1e-9.
    """
    y = np.sin(0.2 * np.arange(500))
    rows = np.arange(300, 340)
    windows = np.stack([y[r - 5 : r + 1] for r in rows])[:, None, :]
    padded = np.concatenate([y, np.zeros(tuning.H_ROLL + 2)])
    future = np.stack([padded[r + 1 : r + 1 + tuning.H_ROLL] for r in rows])
    data = tuning.TuneData("syn", "DEV-1", 7, 5, 0.0, 300, y[:300], windows, future, 20, 0.0)
    grid = [NgrcConfig(2, 1, 2), NgrcConfig(3, 1, 3), NgrcConfig(2, 2, 2)]
    table = tuning.run_search(data, grid, promote=6, screen=20, workers=1,
                              alphas=(1e-10, 1e-2))
    assert len(table) == 6 and sum(r["promoted"] for r in table) == 6
    best = tuning.select(table)
    assert best["full_loss"] < 1e-6
    assert best["features"] == feature_count(NgrcConfig(best["k"], best["s"], best["m"]), 1)
