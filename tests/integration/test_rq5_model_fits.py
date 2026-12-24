"""Run the three RQ5 model-fit tests that take more than 5 s each.

These tests fit gradient-boosting classifiers of test T5b (the failure
diagnosis of docs/agent/notes/rq5/plan-t5bde.md). They were in
``tests/unit/lpcstudy/rq5/test_rq5_diagnosis.py``, ``test_rq5_prefreeze.py`` and
``test_rq5_t5b_train.py``. They moved here without change because each one
takes 6 to 70 s, and the unit tier allows 5 s for one test. The references
and tolerances are in the docstring of each test.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest

from lpc.randomness import make_rng
from lpcstudy.phase_j.learner import Learner, Setting
from lpcstudy.rq5 import diagnosis, t5b_train

TAPS = (3, 2)

WIDTH = 2 * (TAPS[0] - 1) * TAPS[1] + 1


SEEDS = ("DEV-1", "DEV-2", "DEV-3", "DEV-4")


LABELS = diagnosis.CATEGORIES


FAST = Learner(
    seed=11,
    grid=(
        Setting("a", 10, 0.2, 4, 5, 1.0),
        Setting("b", 10, 0.2, 6, 10, 1.0),
        Setting("c", 10, 0.2, 3, 20, 1.0),
    ),
)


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


def _family(n: int = 600):
    """Return a family with an informative and a noise feature set."""
    rng = make_rng(2, "test", "family")
    y = np.asarray(LABELS)[rng.integers(0, 4, n)]
    seed_id = np.asarray([f"S{i % 4}" for i in range(n)])
    good = np.eye(4)[np.searchsorted(LABELS, y)] + 0.3 * rng.standard_normal((n, 4))
    noise = rng.standard_normal((n, 4))
    return y, seed_id, good, noise


def test_fairness_structure_and_selection() -> None:
    """Make sure that the matched fits share the data and select the good set.

    They use the same training index and folds, with 3 against 9
    configurations.

    Reference: the generator, whose ``good`` columns carry the class and whose
    ``noise`` columns do not, so the informative candidate must win.
    """
    y, seed_id, good, noise = _family()
    lpc = diagnosis.fit_matched({"lpc": good}, y, seed_id, FAST)
    emp = diagnosis.fit_matched(
        {"emp-1": noise, "emp-2": good, "emp-3": noise[:, ::-1].copy()},
        y,
        seed_id,
        FAST,
    )
    assert np.array_equal(lpc.train_index, emp.train_index)
    assert lpc.folds == emp.folds == ("S0", "S1", "S2", "S3")
    assert (lpc.n_configs, emp.n_configs) == (3, 9)
    assert len(emp.cv_scores) == 9
    assert emp.name == "emp-2"
    assert max(emp.cv_scores.values()) > 0.8
    with pytest.raises(ValueError):
        diagnosis.fit_matched({"x": good}, y, np.asarray(["S0"] * len(y)), FAST)


PREFREEZE_SEEDS = t5b_train.TRAIN_SEEDS


def _synthetic_tables(seed_offset: int) -> dict[str, t5b_train.OriginTable]:
    """Return synthetic origin tables for each seed."""
    width = 2 * (3 - 1) * 2 + 1
    tables = {}
    for position, seed in enumerate(PREFREEZE_SEEDS):
        rng = make_rng(seed_offset, "prefreeze", seed)
        codes = (np.arange(240) % 4)[:, None]
        profile = np.eye(4)[codes[:, 0]][:, None, :] + 0.05 * rng.standard_normal((240, 1, 4))
        tables[seed] = t5b_train.OriginTable(
            codes=codes, status={"total": 240, "failed": 240, "stable": 240},
            profile=profile, history=rng.standard_normal((240, 1, width)),
            shared=rng.standard_normal((240, 1, 6)), taps=(3, 2),
        )
    return tables


def test_refit_predictions_four_refits_predict_held_out_labels(monkeypatch) -> None:
    """Make sure that four leave-one-seed-out refits predict held-out labels.

    Each refit predicts the held-out origins, and the LPC side is near the
    truth.

    Reference: the construction. The profile is the one-hot category plus
    N(0, 0.05) (a gap of 1 against a decision threshold of 0.5), so any refit
    on three seeds reaches accuracy >= 0.98. The history is pure noise, so the
    empirical accuracy stays well below (chance 0.25, and the bound 0.6 is
    beyond 8 sd for 240 held-out origins). Counts are exact.
    """
    learner = diagnosis.Learner(seed=3, grid=t5b_train.GRID[:1])
    train = _synthetic_tables(11)
    result = t5b_train.train_system(train, learner)
    held = _synthetic_tables(12)["DEV-1"]
    monkeypatch.setattr(t5b_train, "tables_for", lambda *a, **k: train)
    out = t5b_train.refit_predictions(
        Path("."), "lorenz63", result["fits"], result["categories"], learner, [held]
    )
    truth = np.asarray(t5b_train.CATEGORIES)[held.codes[:, 0]]
    assert len(out) == 4
    for lpc, emp in out:
        assert len(lpc) == len(emp) == 240
        assert np.mean(lpc == truth) >= 0.98
        assert np.mean(emp == truth) <= 0.6
