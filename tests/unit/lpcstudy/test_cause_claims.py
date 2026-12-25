"""Test ``lpcstudy.causes``: the fits of the diagnosis and the verdicts."""

from __future__ import annotations

from dataclasses import replace
from functools import partial

import numpy as np
import pytest

from lpc.randomness import make_rng
from lpcstudy.causes.judge import REPAIRS, judge_causes
from lpcstudy.causes.measure import (
    Bench,
    RepairSizes,
    clean_stored,
    fit_history,
)
from lpcstudy.causes.run import run_causes
from lpcstudy.cells.study import Study
from lpcstudy.config import SMOKE
from lpcstudy.systems.starts import F1_STARTS

NOISE = 0.01


@pytest.fixture(scope="module")
def bench(tmp_path_factory) -> Bench:
    """Return the small Lorenz-63 forecasters."""
    study = Study(SMOKE, tmp_path_factory.mktemp("causes"))
    setup = study.setup(study.context("lorenz63"), NOISE)
    setup = replace(setup, estimator=replace(setup.estimator, starts=F1_STARTS))
    return Bench(
        setup,
        RepairSizes(library=300),
        30,
        lambda purpose: make_rng(23, "causes-test", purpose),
    )


def test_fit_of_clean_readings_is_the_true_state(bench) -> None:
    """Four windows of noise-free readings give the state 4 windows ago.

    Reference: the simulated orbit. The guess network is trained with little
    effort, so a few fits can end in another minimum. The median ignores them.
    The bound 1e-6 is above the rounding of the readings (1e-16) times the
    condition number of the fit (below 1e6), and far below the error of the
    guess (about 0.1).
    """
    ctx, times = bench.ctx, bench.times
    oldest = fit_history(bench, bench.readings(times, 4), 4)
    truth = ctx.whiten_states(ctx.eval_states[times - 4 * ctx.history])
    assert np.median(np.linalg.norm(oldest - truth, axis=1)) < 1e-6


def test_later_readings_improve_the_stored_states(bench) -> None:
    """The cleaned states are closer to the truth than a one-window fit.

    Reference: the true states of the record. More readings of the same noise
    can only lower the least-squares error, and both windows together hold 25
    readings instead of 7.
    """
    ctx = bench.ctx
    indices = ctx.library_admissible(300, 30)
    vectors, states = clean_stored(bench, indices)
    moments = np.maximum(indices, 2 * ctx.history)
    truth = ctx.whiten_states(ctx.library_states[moments])
    series = ctx.library_clean + NOISE * ctx.library_unit_noise
    lags = ctx.delay * np.arange(ctx.embed_dim)
    first = bench.guess(series[moments[:, None] - lags])
    single = np.asarray(bench.window(1).advance(first))

    def miss(found: np.ndarray) -> float:
        """Return the median distance to the true states."""
        return float(np.median(np.linalg.norm(found - truth, axis=1)))

    assert miss(states) < 0.7 * miss(single)
    clean = ctx.library_clean[moments[:, None] - lags]
    assert np.median(np.abs(vectors - clean)) < NOISE


def make_arrays(count: int = 1000, wrong: float = 0.05) -> dict:
    """Return errors whose best repair is known, and names that are right.

    The share ``wrong`` of the moments gets the prediction of another moment.
    The random-direction control always predicts the first repair.
    """
    rng = make_rng(21, "causes-test")
    arrays = {}
    for side, repairs in REPAIRS.items():
        best = rng.integers(0, len(repairs), count)
        table = np.where(best[:, None] == np.arange(len(repairs)), 0.1, 0.3)
        swap = rng.random(count) < wrong
        guess = np.where(swap[:, None], np.roll(table, 1, axis=1), table)
        for k, name in enumerate(repairs):
            arrays[f"{side}_error_{name}"] = table[:, k]
            arrays[f"{side}_guess_{name}"] = guess[:, k]
            arrays[f"{side}_exact_{name}"] = table[:, k]
            arrays[f"{side}_random_{name}"] = np.full(
                count, 0.1 + 0.2 * (k > 0)
            )
    noise = np.exp(0.1 * rng.normal(size=count))
    arrays["data_error_other"] = 1.5 * arrays["data_error_more"] * noise
    return arrays


def judge(arrays: dict) -> dict:
    """Judge with 300 resamples."""
    return judge_causes(arrays, partial(make_rng, 22, "causes-test"), 300, 5)


def test_right_names_pass() -> None:
    """Names that are right 95% of the time pass every claim and control.

    The accuracy is 0.95 with a standard error of 0.007, so it lies within
    0.03, and the interval is far above 0.75.
    """
    cells = judge(make_arrays())
    assert {k: v["verdict"] for k, v in cells.items()} == dict.fromkeys(
        cells, "pass"
    )
    assert abs(cells["physics"]["accuracy"]["estimate"] - 0.95) < 0.03
    assert cells["physics"]["accuracy_exact"] == 1.0
    assert sum(cells["data"]["named"].values()) == 1000


def test_wrong_names_fail() -> None:
    """Names that are right half of the time fail the limit of 0.75."""
    cells = judge(make_arrays(wrong=0.5))
    assert cells["physics"]["verdict"] == "fail"
    assert cells["data"]["verdict"] == "fail"


def test_few_answers_fail() -> None:
    """The claim fails if the method almost never answers."""
    arrays = make_arrays(wrong=0.0)
    for name in REPAIRS["data"]:
        arrays[f"data_guess_{name}"][:800] = 0.2
    cell = judge(arrays)["data"]
    assert cell["answered"] == pytest.approx(0.2)
    assert cell["accuracy"]["verdict"] == "pass"
    assert cell["verdict"] == "fail"


def test_equal_records_do_not_pass_the_control() -> None:
    """A longer record that helps no more than another one does not pass."""
    arrays = make_arrays()
    arrays["data_error_other"] = arrays["data_error_more"] * 0.8
    assert judge(arrays)["other_record"]["verdict"] == "fail"


def test_names_file_is_never_overwritten(tmp_path) -> None:
    """The program stops before any work if the names exist."""
    path = tmp_path / "names.npz"
    path.touch()
    with pytest.raises(FileExistsError):
        run_causes(Study(SMOKE, tmp_path), "lorenz63", 30, path)
