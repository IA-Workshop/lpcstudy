"""Tests of ``lpcstudy/rq5/origins.py``, the forecast origins and windows.

See tests O1 (shared positions) and O2 (fill stream) in
docs/agent/notes/rq5/plan-master.md (task RQ5-01). Synthetic context: a
hand-made observable series, delay 3 and dimension 4, so the history is 9
steps. The references are independent of the code under test:
``delay_vectors`` plus the evaluation noise formula of
``draws.forecast_draws`` (shared positions), a NumPy generator built
directly from ``zlib.crc32`` (fill stream), a plain loop over origins (clean
window values), and ``AnalogLibrary.build`` (training series).

Tolerances. Shared positions and the library series: none, the same
floating-point operations in the same order (bitwise). Common random numbers
across noise levels: the recovered unit noise ``(window - clean) / rho`` has a
round-off of about ``eps64 * |clean| / rho`` <= 2.2e-16 * 3 / 0.005 = 1.3e-13.
Thus 1e-10 leaves three orders of margin, and no statistical error enters.
"""

from __future__ import annotations

import zlib
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

from lpc.forecast.analog import AnalogLibrary
from lpc.signal.context import SystemContext
from lpc.signal.delay_vectors import delay_vectors
from lpcstudy.cells.study import Study
from lpcstudy.config import SMOKE
from lpcstudy.rq5.origins import (
    FILL_LABEL,
    build_origins,
    training_series,
    window_length,
)
from lpcstudy.seeds import with_seed

SEED = 123456789
DELAY, DIM = 3, 4
HISTORY = (DIM - 1) * DELAY
NAME = "synthetic"


@pytest.fixture(scope="module")
def setup(tmp_path_factory: pytest.TempPathFactory):  # noqa: ANN201
    """Return a study and a synthetic context."""
    rng = np.random.default_rng(5)
    config = with_seed(SMOKE, "DEV-1", SEED)
    horizon = config.horizon_max
    ctx = SystemContext(
        spec=SimpleNamespace(name=NAME),
        lambda_max=1.0,
        interval=0.01,
        delay=DELAY,
        embed_dim=DIM,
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
        eval_clean=rng.standard_normal(1500),
        split_indices={
            "construction": 40 + 5 * np.arange(20),
            "calibration": 200 + 5 * np.arange(15),
            "test": 400 + 5 * np.arange(12),
        },
        estimator_inputs=np.zeros((1, 1)),
        estimator_targets=np.zeros((1, 1)),
    )
    study = Study(config, tmp_path_factory.mktemp("rq5"))
    assert horizon + 400 + 5 * 12 < len(ctx.eval_clean)
    return study, ctx


def test_o1_shared_positions_equal_evaluation_inputs(setup) -> None:  # noqa: ANN001
    """``windows[..., W-1-j*tau]`` equals input j of the evaluation draw.

    Reference: ``delay_vectors(eval_clean, times, tau, D) + rho * unit`` as in
    ``draws.forecast_draws``, with the unit noise from ``Study.unit_noise``.
    The verification noise and the clean future are checked in the same way.
    Bitwise.
    """
    study, ctx = setup
    rho = 0.01
    origins = build_origins(study, ctx, "test", rho, 3, seed_id="DEV-1")
    times = ctx.split_indices["test"]
    inputs = delay_vectors(ctx.eval_clean, times, DELAY, DIM)[:, None, :] + (
        rho * study.unit_noise(ctx, "test", "eval", 3, DIM)
    )
    width = origins.windows.shape[-1]
    assert width == HISTORY + 1
    for column in range(DIM):
        assert np.array_equal(
            origins.windows[..., width - 1 - column * DELAY], inputs[..., column]
        )
    assert np.array_equal(
        origins.verify_noise,
        rho * study.unit_noise(ctx, "test", "verify", 3, study.config.horizon_max),
    )
    horizon = study.config.horizon_max
    for row, time in enumerate(times):
        assert np.array_equal(
            origins.future_clean[row], ctx.eval_clean[time + 1 : time + 1 + horizon]
        )
    assert origins.partition == "heldout" and origins.seed_id == "DEV-1"


def test_o2_fill_stream_and_common_random_numbers(setup) -> None:  # noqa: ANN001
    """A longer window fills the other positions from the labeled stream.

    Reference: a generator built from ``zlib.crc32`` of the joined labels, a
    loop over origins for the clean values, and the shared positions. The
    unit noise recovered at two noise levels agrees (common random numbers).
    The tolerance is the round-off bound in the module docstring.
    """
    study, ctx = setup
    length = 2 * HISTORY + 1
    low = build_origins(study, ctx, "calibration", 0.005, 2, length=length)
    high = build_origins(study, ctx, "calibration", 0.05, 2, length=length)
    times = ctx.split_indices["calibration"]
    label = "|".join(str(k) for k in (NAME, DIM, "calibration", FILL_LABEL))
    fill = np.random.default_rng([SEED, zlib.crc32(label.encode())])
    unit = fill.standard_normal((len(times), 2, length))
    shared = study.unit_noise(ctx, "calibration", "eval", 2, DIM)
    for column in range(DIM):
        unit[:, :, length - 1 - column * DELAY] = shared[:, :, column]
    clean = np.stack(
        [ctx.eval_clean[t - length + 1 : t + 1] for t in times]
    )
    assert np.array_equal(high.windows, clean[:, None, :] + 0.05 * unit)
    recovered_low = (low.windows - clean[:, None, :]) / 0.005
    recovered_high = (high.windows - clean[:, None, :]) / 0.05
    assert np.max(np.abs(recovered_low - recovered_high)) < 1e-10
    assert np.max(np.abs(recovered_high - unit)) < 1e-10


def test_window_length_bounds_and_short_history(setup) -> None:  # noqa: ANN001
    """Lengths outside [H+1, 2H+1] raise, and an origin without history raises.

    Reference: the range in task RQ5-01 of the plan, applied by hand
    (H + 1 = 10, 2H + 1 = 19). Exact.
    """
    study, ctx = setup
    assert window_length(ctx) == 10
    for bad in (9, 20):
        with pytest.raises(ValueError, match="outside"):
            window_length(ctx, bad)
    with pytest.raises(ValueError, match="unknown split"):
        build_origins(study, ctx, "validation", 0.01, 1)
    early = SystemContext(**{**ctx.__dict__, "split_indices": {"test": np.array([5, 50])}})
    with pytest.raises(ValueError, match="history"):
        build_origins(study, early, "test", 0.01, 1)


def test_training_series_equals_the_library_noisy_series(setup) -> None:  # noqa: ANN001
    """The training series is the first N values of the analog library data.

    Reference: ``AnalogLibrary.build(...).noisy_series[: history + size +
    horizon_max]``. Bitwise: both compute ``clean + rho * unit_noise``.
    """
    study, ctx = setup
    horizon = study.config.horizon_max
    size = 300
    reference = AnalogLibrary.build(ctx, 0.02, size, horizon).noisy_series
    series = training_series(ctx, 0.02, size, horizon)
    assert len(series) == HISTORY + size + horizon
    assert np.array_equal(series, reference[: len(series)])
    with pytest.raises(ValueError, match="too short"):
        training_series(ctx, 0.02, 5000, horizon)
