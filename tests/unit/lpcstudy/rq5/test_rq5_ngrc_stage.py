"""Test the NGRC stage of ``lpcstudy.rq5.ngrc_stage``.

The next-generation reservoir computing (NGRC) forecaster is the benchmark
of the hybrid comparison of research question 5 (RQ5). The tests cover the
frozen structure of each cell, the choice of the ridge penalty, and the
clipped errors. References: hand values and a brute-force loop. Tolerance:
none (exact comparisons).
"""

from __future__ import annotations

import numpy as np
import pytest

from lpcstudy.rq5 import ngrc_stage, store, tuning
from lpcstudy.rq5.ngrc import NgrcConfig, fit_ridge, rollout
from lpcstudy.rq5.spec import CellSpec


def test_structure_lookup_matches_the_draft_file() -> None:
    """Check that the cells map to the frozen NGRC structures.

    Reference: values read by hand from the tables of
    docs/agent/notes/rq5/rq5-10-ngrc-tuning.md (lorenz63 core k=7 s=5 m=5
    monomial, rossler n1000 k=7 s=3 m=6, chua rho0.05 k=6 s=5 m=7
    odd_only). Exact comparison.
    """
    core = ngrc_stage.load_structure("lorenz63", CellSpec("lorenz63", 0.01, 10_000))
    assert (core.k, core.s, core.degree, core.basis, core.odd_only) == (
        7, 5, 5, "monomial", False)
    ros = ngrc_stage.load_structure("rossler", CellSpec("rossler", 0.01, 1_000))
    assert (ros.k, ros.s, ros.degree) == (7, 3, 6)
    chua = ngrc_stage.load_structure("chua", CellSpec("chua", 0.05, 10_000))
    assert (chua.k, chua.s, chua.degree, chua.odd_only) == (6, 5, 7, True)
    with pytest.raises(ValueError):
        ngrc_stage.structure_name(CellSpec("chua", 0.02, 1_000))


def test_pick_alpha_rules() -> None:
    """Check that the lowest loss wins, and a tie goes to the smaller alpha.

    An excluded row never wins. Reference: the selection rule of the penalty,
    written out. Exact comparisons.
    """
    rows = [
        {"alpha": 1e-3, "loss": 0.2, "excluded": False},
        {"alpha": 1e-5, "loss": 0.2, "excluded": False},
        {"alpha": 1e-9, "loss": 0.01, "excluded": True},
        {"alpha": 1e-7, "loss": float("nan"), "excluded": False},
    ]
    assert ngrc_stage.pick_alpha(rows)["alpha"] == 1e-5
    with pytest.raises(ValueError):
        ngrc_stage.pick_alpha([rows[2]])


def test_clipped_errors_counts_every_clip() -> None:
    """Check that errors clip at 10, non-finite entries take +10, and all count.

    Reference: hand computation on four entries. Exact.
    """
    prediction = np.array([[[0.5, 30.0, np.nan, -40.0]]])
    truth = np.zeros((1, 1, 4))
    error, counts = ngrc_stage.clipped_errors(prediction, truth)
    assert error.tolist() == [[[0.5, 10.0, 10.0, -10.0]]]
    assert counts == {"clipped": 2, "nonfinite": 1}


def test_choose_penalty_equals_brute_force_loss() -> None:
    """Check that the chosen penalty minimizes an independent loss.

    The loss is computed without the module.

    Reference: a brute-force loop over the grid that fits with ``fit_ridge``
    and scores h = 30 with its own NumPy loss (clip 10). The series is a noisy
    sine with a clean future, so the loss is well separated between penalties
    (exact index comparison, no tolerance).
    """
    rng = np.random.default_rng(3)
    time = np.arange(2500)
    clean = np.sin(0.15 * time) + 0.5 * np.sin(0.37 * time)
    series = clean + 0.05 * rng.normal(size=time.size)
    starts = np.arange(100, 400, 3)
    windows = np.stack([clean[s - 30: s + 1] + 0.05 * rng.normal(size=31) for s in starts])
    future = np.stack([clean[s + 1: s + 121] for s in starts])
    data = tuning.TuneData(
        "syn", "DEV-0", 4, 30, 0.05, 2500, series, windows[:, None, :], future, 60, 0.0
    )
    config = NgrcConfig(3, 4, 3, "monomial", False, alpha=1e-6)
    chosen, rows, extension = ngrc_stage.choose_penalty(config, data)
    best, best_loss = None, np.inf
    for alpha in [row["alpha"] for row in rows]:
        model = fit_ridge(config, series, (alpha,))[0]
        pred = rollout(model, windows[:, None, :], 120)
        err = np.minimum(np.abs(pred[..., 29] - future[:, None, 29]), 10.0)
        loss = float(np.mean(err**2))
        diverged = float((~(np.abs(pred) <= 10.0).all(axis=-1)).mean()) > 0.01
        if not diverged and loss < best_loss:
            best, best_loss = alpha, loss
    assert chosen["alpha"] == best
    assert extension in ("", "low", "high")


def test_write_ngrc_once_and_finite(tmp_path) -> None:
    """Check that the store writes once and refuses non-finite errors."""
    store.write_ngrc(tmp_path, np.zeros((2, 2, 3)), {"a": 1})
    assert store.read_ngrc(tmp_path)["errors_ngrc"].shape == (2, 2, 3)
    with pytest.raises(FileExistsError):
        store.write_ngrc(tmp_path, np.zeros((2, 2, 3)), {})
    with pytest.raises(ValueError):
        store.write_ngrc(tmp_path / "b", np.full((1, 1, 1), np.nan), {})
