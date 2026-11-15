"""Tests of ``lpcstudy/rq5/t5b_train.py`` on synthetic stores with known structure.

Reference: the construction. Each state's category is set by two bits (CP and
PLP responsive) that fix the intervention errors exactly, so the Bayes-optimal
label is the bit pair and is computed here without the code under test. The
LPC profile carries the bits plus N(0, 0.05) noise (a gap of 1, 10 sigma at the
decision threshold 0.5), so a learner reaches accuracy above 0.98; the history
is pure noise, so the empirical macro-F1 stays near chance 0.25.
Tolerances: LPC macro-F1 >= 0.95 (misclassification below 1 %, plus margin for
boosting on 1600 states); empirical macro-F1 <= 0.45 (chance 0.25, sd about
0.02 on 3200 rows, so 0.45 is beyond 8 sd). Counts and labels are exact.
"""

from __future__ import annotations

import json

import numpy as np
import pytest

from lpcstudy.contribution import Learner, Setting
from lpcstudy.data import make_rng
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
    """CP and PLP responsive bits; category A, B, C, D = (1,0), (0,1), (1,1), (0,0)."""
    k = np.arange(n) % 4
    return np.isin(k, (0, 2)), np.isin(k, (1, 2))


def write_seed(root, seed, system, n=N, gain_cp=None, rng_label="a"):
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
        "plp_err2_f2_30": plp2,
        "profile_test": profile,
        "history": rng.standard_normal((n, E, WIDTH)),
    }
    meta = {"commit": "x", "device": "cpu", "timings": {}, "digests": {}, "taps": list(TAPS)}
    store.write_cell(store.cell_directory(root, seed, system, CELL), deployable, {}, meta)


def test_residual_block_matches_hand_values() -> None:
    """Residual features of constant errors: w=0.5, e_C=1, e_P=3, noise 0.5."""
    one = np.ones((2, 1, 40))
    block = t5b_train.residual_block(0.5 * one, one, 3 * one, 0.5 * one, theta=0.2)
    blend = 2.0 - 0.5
    expected = [1.0, np.log(blend), np.log(0.5), np.log(2.5)]
    assert np.allclose(block[0, 0], expected, rtol=0, atol=1e-9)


def test_history_lengths() -> None:
    """The three length options select the taps, the base block and the window."""
    window = np.arange(WIDTH, dtype=float)[None, None, :]
    assert t5b_train.history_features(window, "full", TAPS).shape[-1] == WIDTH
    assert list(t5b_train.history_features(window, "taps", TAPS)[0, 0]) == [8.0, 6.0, 4.0]
    base = t5b_train.history_features(window, "base", TAPS)
    assert list(base[0, 0]) == [4.0, 5.0, 6.0, 7.0, 8.0]
    with pytest.raises(ValueError):
        t5b_train.history_features(window, "nope", TAPS)


def test_table_labels_equal_bayes_labels_and_excludes_unstable(tmp_path) -> None:
    """Stable labels equal the bit-pair category; a borderline gain is excluded and counted."""
    # gain 0.055 at all windows: (0.5 c + 0.5)^2 = 0.945 -> c = 0.9459...; inside the 0.01 band
    c = np.sqrt(1 - 0.055) * 2 - 1
    write_seed(tmp_path, "DEV-1", "lorenz63", gain_cp=np.full(8, c))
    table = t5b_train.build_table(store.cell_directory(tmp_path, "DEV-1", "lorenz63", CELL))
    a, b = _bits(N)
    bayes = np.where(a & ~b, 0, np.where(~a & b, 1, np.where(a & b, 2, 3)))
    keep = np.ones(N, bool)
    keep[:8] = False
    assert np.array_equal(table.codes[keep, 0], bayes[keep])
    assert np.all(table.codes[:8] == diagnosis.NOT_PRIMARY)
    assert table.status["borderline"] == 8 * E
    assert table.status["stable"] == (N - 8) * E


def test_train_and_heldout_recover_structure(tmp_path, monkeypatch) -> None:
    """End to end: counts per distinct state, LPC near Bayes, empirical near chance, predictions stored."""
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
