"""Test ``lpcstudy/rq5/t5b_train.py`` on synthetic stores with known structure.

The module trains the failure-diagnosis classifiers of test T5b in
docs/agent/notes/rq5/plan-t5bde.md.

Reference: the construction. Two bits (CP and PLP responsive) set the
category of each state and fix the intervention errors exactly. So the
Bayes-optimal label is the bit pair, and the test computes it without the
code under test. The LPC profile carries the bits plus N(0, 0.05) noise (a
gap of 1, 10 sigma at the decision threshold 0.5), so a learner reaches
accuracy above 0.98. The history is pure noise, so the empirical macro-F1
stays near chance 0.25.

Tolerances: LPC macro-F1 >= 0.95 (misclassification below 1 %, plus margin
for boosting on 1600 states). Empirical macro-F1 <= 0.45 (chance 0.25, sd
about 0.02 on 3200 rows, so 0.45 is beyond 8 sd). Counts and labels are
exact.
"""

from __future__ import annotations

import numpy as np
import pytest

from lpcstudy.data import make_rng
from lpcstudy.rq5 import diagnosis, store, t5b_train

N, E, H, TAPS = 400, 2, 40, (3, 2)
WIDTH = 2 * (TAPS[0] - 1) * TAPS[1] + 1
CELL = "rho0.01_n10000"


def _bits(n: int) -> tuple[np.ndarray, np.ndarray]:
    """Return the CP and PLP responsive bits.

    The categories A, B, C, D are the bit pairs (1,0), (0,1), (1,1), (0,0).
    """
    k = np.arange(n) % 4
    return np.isin(k, (0, 2)), np.isin(k, (1, 2))


def write_seed(root, seed, system, n=N, gain_cp=None, rng_label="a"):
    """Write a synthetic store of one seed and system."""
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


def test_residual_block_matches_hand_values() -> None:
    """Residual features of constant errors: w=0.5, e_C=1, e_P=3, noise 0.5."""
    one = np.ones((2, 1, 40))
    block = t5b_train.residual_block(0.5 * one, one, 3 * one, 0.5 * one, theta=0.2)
    blend = 2.0 - 0.5
    expected = [1.0, np.log(blend), np.log(0.5), np.log(2.5)]
    assert np.allclose(block[0, 0], expected, rtol=0, atol=1e-9)


def test_history_lengths() -> None:
    """Make sure that the length options select taps, base block and window."""
    window = np.arange(WIDTH, dtype=float)[None, None, :]
    assert t5b_train.history_features(window, "full", TAPS).shape[-1] == WIDTH
    assert list(t5b_train.history_features(window, "taps", TAPS)[0, 0]) == [8.0, 6.0, 4.0]
    base = t5b_train.history_features(window, "base", TAPS)
    assert list(base[0, 0]) == [4.0, 5.0, 6.0, 7.0, 8.0]
    with pytest.raises(ValueError):
        t5b_train.history_features(window, "nope", TAPS)


def test_table_labels_equal_bayes_labels_and_excludes_unstable(tmp_path) -> None:
    """Make sure that stable labels equal the bit-pair category.

    A borderline gain is excluded and counted.
    """
    # Gain 0.055 at all windows: (0.5 c + 0.5)^2 = 0.945 -> c = 0.9459...,
    # inside the 0.01 band.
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


SEEDS = ("DEV-1", "DEV-2", "DEV-3", "DEV-4")


def _tables(per_class: dict[str, int]) -> dict[str, t5b_train.OriginTable]:
    """Return four seeds of one-draw tables.

    Category ``c`` fills ``per_class[c]`` states per seed. The LPC profile
    carries the category (one-hot plus N(0, 0.05)), and the history is noise.
    """
    names = [c for c in t5b_train.CATEGORIES for _ in range(per_class[c])]
    n = len(names)
    tables = {}
    for seed in SEEDS:
        rng = make_rng(11, "am42-test", seed)
        codes = np.searchsorted(np.asarray(t5b_train.CATEGORIES), names)[:, None]
        profile = np.eye(4)[codes[:, 0]][:, None, :] + 0.05 * rng.standard_normal((n, 1, 4))
        tables[seed] = t5b_train.OriginTable(
            codes=codes, status={"total": n, "failed": n, "stable": n},
            profile=profile, history=rng.standard_normal((n, 1, WIDTH)),
            shared=rng.standard_normal((n, 1, 6)), taps=TAPS,
        )
    return tables


def _hand_macro(y: np.ndarray, p: np.ndarray, categories) -> float:
    """Return the mean over ``categories`` of 2 tp / (2 tp + fp + fn).

    The counts tp, fp and fn are made by explicit counting.
    """
    scores = []
    for c in categories:
        tp = sum(1 for a, b in zip(y, p) if a == c and b == c)
        fp = sum(1 for a, b in zip(y, p) if a != c and b == c)
        fn = sum(1 for a, b in zip(y, p) if a == c and b != c)
        scores.append(2 * tp / (2 * tp + fp + fn) if tp + fp + fn else 0.0)
    return sum(scores) / len(scores)


def test_select_categories_boundary() -> None:
    """Make sure that the class-count rule keeps 50 states and drops 49.

    A class with exactly MIN_STATES = 50 states stays, in order.
    """
    counts = {"A": 60, "B": 49, "C": 10, "D": 50}
    assert t5b_train.select_categories(counts) == ("A", "D")
    assert t5b_train.select_categories({"A": 50, "B": 50, "C": 50, "D": 50}) == tuple("ABCD")


@pytest.mark.parametrize(
    ("per_class", "expected"),
    [
        ({"A": 40, "B": 10, "C": 10, "D": 40}, ("A", "D")),
        ({"A": 30, "B": 30, "C": 30, "D": 30}, ("A", "B", "C", "D")),
    ],
)
def test_train_system_macro_f1_over_categories_meeting_count(per_class, expected) -> None:
    """Make sure that macro-F1 uses only the categories that meet the count.

    The categories are never merged.

    Reference: F1 computed by explicit counting over ``expected`` from the
    stored out-of-fold predictions. With B and C at 4 x 10 = 40 distinct
    states (below 50), the categories are A and D, and B and C are only
    counted. Equality to 1e-12 (both sides are ratios of the same integer
    counts).
    """
    tables = _tables(per_class)
    result = t5b_train.train_system(tables, t5b_train.Learner(seed=3, grid=t5b_train.GRID[:1]))
    assert result["categories"] == list(expected)
    assert result["estimable"]
    for c in "BC":
        assert result["origins"][c] == 4 * per_class[c]
        assert result["distinct_states"][c] == 4 * per_class[c]
    for seed, table in tables.items():
        y = np.asarray(t5b_train.CATEGORIES)[table.codes[:, 0]]
        y = y[np.isin(y, expected)]
        for p in result["oof"][seed]:
            assert set(p) <= set(expected)
            assert len(p) == len(y)
        hand = [_hand_macro(y, p, expected) for p in result["oof"][seed]]
        assert result["oof_f1"][seed] == pytest.approx(hand, abs=1e-12)


def test_predictions_drop_unused_categories_and_roundtrip(tmp_path) -> None:
    """Make sure that prediction arrays hold only the used categories.

    The labels keep B and C, and the categories load again.
    """
    tables = _tables({"A": 40, "B": 10, "C": 10, "D": 40})
    result = t5b_train.train_system(tables, t5b_train.Learner(seed=3, grid=t5b_train.GRID[:1]))
    cats = tuple(result["categories"])
    directory = tmp_path / "cell"
    t5b_train.write_cell_predictions(directory, tables["DEV-1"], result["fits"], result["oof"]["DEV-1"], cats)
    data = store.read_predictions(directory)
    label = data[diagnosis.LABEL_KEY]
    assert np.sum(label == 1) == 10 and np.sum(label == 2) == 10
    for key in (diagnosis.PRED_LPC_KEY, diagnosis.PRED_EMP_KEY):
        kept = data[key] != diagnosis.NOT_PRIMARY
        assert kept.sum() == 80
        assert set(np.unique(data[key][kept])) <= {0, 3}
    t5b_train.save_models(tmp_path, {"lorenz63": result["fits"]}, {"lorenz63": cats})
    assert t5b_train.load_categories(tmp_path) == {"lorenz63": ("A", "D")}


def test_too_few_categories_is_not_estimable() -> None:
    """Make sure that one category that meets the count rule is not estimable.

    The report has the counts.
    """
    result = t5b_train.train_system(
        _tables({"A": 40, "B": 5, "C": 5, "D": 10}), t5b_train.Learner(seed=3)
    )
    assert result["categories"] == ["A"] and not result["estimable"]
    assert result["distinct_states"]["D"] == 40
