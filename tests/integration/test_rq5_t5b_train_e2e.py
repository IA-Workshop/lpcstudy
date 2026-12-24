"""Run the T5b train and heldout stages end to end on synthetic stores.

T5b is the diagnosis test of docs/agent/notes/rq5/plan-t5bde.md, section
2.3. This module is in the integration tier, because it takes about 23 s.
The reference and tolerances are as in ``tests/unit/lpcstudy/rq5/test_rq5_t5b_train.py``.
The Bayes labels are the bit pairs of the construction, computed here,
independent of the code under test. The LPC macro-F1 is >= 0.95
(misclassification below 1 % plus a margin for boosting on 1600 states).
The empirical macro-F1 is <= 0.45 (chance 0.25, sd about 0.02, beyond 8 sd).
"""

from __future__ import annotations

import json

import numpy as np
import pytest

from lpc.randomness import make_rng
from lpcstudy.phase_j.learner import Learner, Setting
from lpcstudy.rq5 import diagnosis, guard, store, t5b_train
from lpcstudy.rq5.interventions import CATEGORIES

FAST = Learner(
    seed=3,
    grid=(Setting("a", 20, 0.2, 4, 5, 1.0), Setting("b", 20, 0.2, 6, 10, 1.0)),
)
N, E, H, TAPS = 400, 2, 40, (3, 2)
WIDTH = 2 * (TAPS[0] - 1) * TAPS[1] + 1
CELL = "rho0.01_n10000"


def _bits(n: int) -> tuple[np.ndarray, np.ndarray]:
    """Return the CP and PLP responsive bits.

    The categories A, B, C, D are (1,0), (0,1), (1,1), (0,0).
    """
    k = np.arange(n) % 4
    return np.isin(k, (0, 2)), np.isin(k, (1, 2))


def write_seed(root, seed, system, n=N, gain_cp=None, rng_label="a"):
    """Write a synthetic store of one seed and system under ``root``."""
    rng = make_rng(7, "t5b-test", seed, system, rng_label)
    a, b = _bits(n)
    a, b = np.repeat(a[:, None], E, 1), np.repeat(b[:, None], E, 1)
    one = np.ones((n, E, H))
    cp1 = np.where(a, 0.5, 1.0)[..., None] * one[..., :36]
    if gain_cp is not None:
        cp1 = cp1.copy()
        cp1[: len(gain_cp)] = gain_cp[:, None, None]
    plp2 = np.where(b, 0.5, 1.0)[..., None] * one[..., :36]
    profile = np.stack([a, b, np.zeros_like(a), np.zeros_like(a)], -1) + 0.05 * rng.standard_normal((n, E, 4))
    deployable = {
        "weight_a5": 0.5 * one,
        "cp_err": one,
        "plp_err": one,
        "verify_noise": np.zeros((n, E, H)),
        "cp_err1": cp1,
        "plp_err2_g2": plp2,
        "profile_test": profile,
        "history": rng.standard_normal((n, E, WIDTH)),
    }
    meta = {"commit": "x", "device": "cpu", "timings": {}, "digests": {}, "taps": list(TAPS)}
    store.write_cell(store.cell_directory(root, seed, system, CELL), deployable, {}, meta)


def test_train_and_heldout_recover_structure(tmp_path, monkeypatch) -> None:
    """Check the stages end to end.

    The counts are by distinct state, LPC is near Bayes, empirical is near
    chance, and the predictions are stored.
    """
    monkeypatch.setattr(guard, "freeze_exists", lambda: True)
    systems = diagnosis.SPEC.systems
    for seed in (*t5b_train.TRAIN_SEEDS, *diagnosis.HELD_OUT_SEEDS):
        for system in systems:
            write_seed(tmp_path, seed, system, n=N if system != "rossler" else 40)
    out = tmp_path / "t5b"
    summary = diagnosis.run(diagnosis.SPEC, "DEV-1", "train", out, learner=FAST)
    lorenz = summary["systems"]["lorenz63"]
    assert lorenz["distinct_states"] == dict.fromkeys(CATEGORIES, 400)
    assert lorenz["origins"] == dict.fromkeys(CATEGORIES, 800)
    assert lorenz["estimable"] is True
    assert lorenz["lpc_cv"]["n_configs"] == 2 and lorenz["emp_cv"]["n_configs"] == 6
    ross = summary["systems"]["rossler"]
    assert ross["estimable"] is False and ross["distinct_states"] == dict.fromkeys(CATEGORIES, 40)
    assert min(v[0] for v in lorenz["oof_f1"].values()) >= 0.95
    assert max(v[1] for v in lorenz["oof_f1"].values()) <= 0.45
    pred = store.read_predictions(store.cell_directory(tmp_path, "DEV-2", "lorenz63", CELL))
    assert np.array_equal(pred[diagnosis.LABEL_KEY][:, 0], np.arange(N) % 4)
    with pytest.raises(FileExistsError):
        diagnosis.run(diagnosis.SPEC, "DEV-1", "train", out, learner=FAST)
    result = diagnosis.run(diagnosis.SPEC, "DEV-1", "heldout", out, n_resamples=50)
    assert result["systems"]["rossler"] == {"estimable": False, "reason": "no trained model"}
    held = store.read_predictions(store.cell_directory(tmp_path, "DEV-10", "lorenz63", CELL))
    y = held[diagnosis.LABEL_KEY][:, 0]
    assert np.mean(held[diagnosis.PRED_LPC_KEY][:, 0] == y) >= 0.98
    assert result["systems"]["lorenz63"]["delta_hat"] > 0.5
    assert json.loads((out / "t5b_train.json").read_text())["min_states"] == 50
