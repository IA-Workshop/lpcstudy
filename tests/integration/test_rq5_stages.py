"""Test the T5d and T5e stages end to end on synthetic stores.

T5d (explanation fidelity) and T5e (corrective decision utility) are tests
of docs/agent/notes/rq5/plan-t5bde.md. The synthetic stores have known
answers.

Reference: the construction. Each state has two bits (a: CP responsive, b:
PLP responsive. The type is state mod 4: a only, b only, both, none). With
A5 weight 0.5 and unit errors the baseline window loss is 1. An enhanced CP
multiplies the CP error by 0.5 on ``a`` states (loss 0.5625, gain 0.4375).
An enhanced PLP multiplies the PLP error by 0.25 on ``b`` states (loss
0.390625, gain 0.609375). The deployable profile is the bits plus N(0,
0.05) noise, so a learner separates the types (gap 1, 20 sigma). The
history is pure noise.

T5e known answers (400 states, 2 draws, budget 0.25 of 800 origins, K =
200): the oracle takes 200 PLP origins of types b and both (gain 0.609375
each). So its mean gain is 200 * 0.609375 / 800 = 0.15234375 and its
reduction equals it (baseline 1). The LPC policy must reach regret < 0.02
(a boosted learner on 3200 rows misranks well under 2 % of the 400
candidates). The empirical policy sees noise and enhances PLP at random
origins: expected gain 0.25 * 0.609375 * 0.5 = 0.0762 with sd about 0.0053
by the binomial count of b-type picks, so its reduction must stay below
0.11 (6 sd). Decisions use no outcome: held-out actions are identical when
the held-out outcome arrays change.

T5d known answers: the allocator is a stump on profile column 0, so the
Shapley values of columns 1 to 3 are 0 and column 0 carries all of f(x) -
mean f. The response of columns 1 to 3 is exactly 0, and that of column 0
is positive whenever a drawn neighbor sits across the split (probability 1
- 2**-20 per origin). The per-origin Spearman is then 1 and the deletion
rate 1, up to origins with every draw on the same side. The part-B links
B1, B2 and B5 of T5d (output keys "b1" to "b5") are strongly positive,
because the gains are two-valued functions of the bits.
"""

from __future__ import annotations

import json
import shutil

import numpy as np
import pytest

from lpc.randomness import make_rng
from lpcstudy.phase_j.learner import Learner, Setting
from lpcstudy.rq5 import diagnosis, explain, guard, policy, store, t5b_train
from lpcstudy.rq5.spec import RQ5Spec

FAST = Learner(
    seed=3,
    grid=(Setting("a", 20, 0.2, 4, 5, 1.0), Setting("b", 20, 0.2, 6, 10, 1.0)),
)
N, E, H, TAPS = 400, 2, 40, (3, 2)
WIDTH = 2 * (TAPS[0] - 1) * TAPS[1] + 1
CELL = "rho0.01_n10000"
COSTS = (0.1, 0.2)
SYSTEM = "lorenz63"
GAIN_CP, GAIN_PLP = 0.4375, 0.609375


def write_seed(root, seed, system=SYSTEM, shift=0.0):
    """Write one synthetic cell; ``shift`` perturbs the outcome arrays only."""
    rng = make_rng(7, "stages-test", seed, system)
    k = np.arange(N) % 4
    a = np.repeat(np.isin(k, (0, 2))[:, None], E, 1)
    b = np.repeat(np.isin(k, (1, 2))[:, None], E, 1)
    one = np.ones((N, E, H))
    cp1 = np.where(a, 0.5, 1.0)[..., None] * one[..., :36] + shift
    plp2 = np.where(b, 0.25, 1.0)[..., None] * one[..., :36] + shift
    profile = np.stack([a, b, np.zeros_like(a), np.zeros_like(a)], -1)
    profile = profile + 0.05 * rng.standard_normal((N, E, 4))
    background = np.concatenate([profile[:50, 0], profile[50:100, 1]])
    deployable = {
        "weight_a5": 0.5 * one, "cp_err": one, "plp_err": one,
        "verify_noise": np.zeros((N, E, H)), "cp_err1": cp1,
        "plp_err2_g2": plp2, "profile_test": profile,
        "history": rng.standard_normal((N, E, WIDTH)),
        "a5_feature": np.array([0, -2, -2]),
        "a5_threshold": np.array([0.5, -2.0, -2.0]),
        "a5_left": np.array([1, -1, -1]), "a5_right": np.array([2, -1, -1]),
        "a5_leaf_ids": np.array([1, 2]),
        "a5_weights": np.tile(np.array([[0.2], [0.8]]), (1, H)),
        "a5_background": background,
    }
    meta = {"commit": "x", "device": "cpu", "timings": {}, "digests": {},
            "taps": list(TAPS), "costs": {"cp": COSTS[0], "plp_g2": COSTS[1], "origins": N * E}}
    store.write_cell(store.cell_directory(root, seed, system, CELL), deployable, {}, meta)


@pytest.fixture(scope="module")
def trained(tmp_path_factory):
    """Write every seed's cell, then run both train stages once."""
    root = tmp_path_factory.mktemp("stages")
    seeds = (*t5b_train.TRAIN_SEEDS, *diagnosis.HELD_OUT_SEEDS)
    for seed in seeds:
        write_seed(root, seed)
    out = root
    mp = pytest.MonkeyPatch()
    mp.setattr(guard, "freeze_exists", lambda: True)
    t5e_spec = RQ5Spec("t5e", ("train", "heldout"), (SYSTEM,))
    t5d_spec = RQ5Spec("t5d", ("train", "heldout"), (SYSTEM,))
    e_train = policy.run(t5e_spec, "DEV-1", "train", out / "t5e", 60, FAST)
    d_train = explain.run(t5d_spec, "DEV-1", "train", out / "t5d", 60, FAST, 200)
    yield root, out, (t5e_spec, t5d_spec), e_train, d_train
    mp.undo()


def test_t5e_train_lpc_reaches_oracle(trained) -> None:
    """Make sure that out-of-fold LPC decisions have low regret.

    The empirical decisions stay near random.
    """
    _, out, _, summary, _ = trained
    row = summary["systems"][SYSTEM]["budgets"]["0.25"]
    oracle_gain = 200 * GAIN_PLP / 800
    assert row["oracle"]["reduction"] == pytest.approx(oracle_gain, abs=1e-12)
    assert row["lpc"]["regret"] < 0.02
    assert row["emp"]["reduction"] < 0.11
    assert (out / "t5e" / f"actions_{SYSTEM}_DEV-2.npz").exists()


def test_t5e_heldout_readings_and_references(trained) -> None:
    """Make sure that the held-out T5e readings and references are correct.

    LPC is better than empirical and useful against random, and the oracle is
    exact.
    """
    root, out, (t5e_spec, _), _, _ = trained
    result = policy.run(t5e_spec, "DEV-1", "heldout", out / "t5e", 60)
    summary = result["systems"][SYSTEM]
    assert summary["summary"]["reading"] == "LPC policy better"
    assert summary["summary"]["lpc_useful"] is True
    point = summary["budgets"]["0.25"]
    assert point["random_reduction"] == pytest.approx(
        0.25 * (0.5 * GAIN_CP + 0.5 * GAIN_PLP) / 2, abs=1e-12
    )
    assert point["lpc"]["negative_share"] == 0.0
    bound = summary["cost_weighted"]["0.25"]
    assert bound["lpc"]["gain"] <= bound["bound_gain"] + 1e-12
    assert result["average"]["reading"] == summary["summary"]["reading"]
    with pytest.raises(FileExistsError):
        policy.run(t5e_spec, "DEV-1", "heldout", out / "t5e", 60)


def test_t5e_decisions_ignore_outcomes(trained, tmp_path) -> None:
    """Held-out LPC and empirical actions do not change when the outcomes do."""
    _, out, (t5e_spec, _), _, _ = trained
    other = tmp_path / "other"
    for seed in diagnosis.HELD_OUT_SEEDS:
        write_seed(other, seed, shift=0.1)
    out2 = other / "t5e"
    out2.mkdir(parents=True)
    shutil.copy(out / "t5e" / policy.MODELS_FILE, out2)
    policy.run(t5e_spec, "DEV-1", "heldout", out2, 60, costs=COSTS)
    first = np.load(out / "t5e" / f"actions_{SYSTEM}_DEV-10.npz")
    second = np.load(out2 / f"actions_{SYSTEM}_DEV-10.npz")
    for key in ("policy_lpc", "policy_emp"):
        assert np.array_equal(first[key], second[key])


def test_t5d_train_known_structure(trained) -> None:
    """Make sure that T5d training finds the known structure.

    Fidelity is 1, deletion 1, the ranking is stable, the links B1, B2 and B5
    are consistent, and B4 is near 1.
    """
    summary = trained[4]["systems"][SYSTEM]
    part = summary["allocation"]
    assert part["fidelity"]["mean"] == pytest.approx(1.0, abs=1e-9)
    assert part["deletion"]["rate"] > 0.99
    assert part["faithful"] is True
    assert part["stability"]["min_pairwise"] == pytest.approx(1.0, abs=1e-12)
    assert part["stability"]["stable"] is True
    failures = summary["failures"]
    assert failures["estimable"] is True
    for key in ("b1", "b2", "b5_cp", "b5_plp"):
        assert failures[key]["reading"] == "consistent", key
    assert failures["b4"]["agreement"] > 0.99
    assert failures["b4"]["majority"] == 0.5


def test_t5d_heldout_and_missing_model(trained) -> None:
    """Make sure that held-out T5d reads the saved models.

    A system without a model is not estimable.
    """
    root, out, (_, t5d_spec), _, _ = trained
    spec = RQ5Spec("t5d", ("train", "heldout"), (SYSTEM, "chua"))
    for seed in (*t5b_train.TRAIN_SEEDS, *diagnosis.HELD_OUT_SEEDS):
        write_seed(root, seed, "chua")
    result = explain.run(spec, "DEV-1", "heldout", out / "t5d", 60, FAST, 200)
    assert result["systems"][SYSTEM]["failures"]["b1"]["reading"] == "consistent"
    assert result["systems"]["chua"]["failures"]["estimable"] is False
    assert json.loads((out / "t5d" / "t5d_analysis.json").read_text())["stage"] == "heldout"
    with pytest.raises(FileExistsError):
        explain.run(t5d_spec, "DEV-1", "train", out / "t5d", 60, FAST, 200)
