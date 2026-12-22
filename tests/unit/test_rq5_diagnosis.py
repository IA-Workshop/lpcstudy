"""Test ``lpcstudy/rq5/diagnosis.py``: F1, matched fits, bootstrap, reading.

The module scores the failure diagnosis of test T5b (hypothesis H5b) in
docs/agent/notes/rq5/plan-t5bde.md. The F1 score is the harmonic mean of
precision and recall of a class.

References: ``sklearn.metrics.f1_score`` for the F1 values, an explicit
resample built from ``statistics.block_resample_indices`` and scored by
sklearn for the paired bootstrap, hand-computed constant arrays for the
reading, and a synthetic generator with one informative and one pure-noise
feature set for the selection. Tolerance: 1e-12 for F1 (both sides sum the
same integers in float64). Counts, indices and readings are exact.
"""

from __future__ import annotations

from types import SimpleNamespace

import numpy as np
import pytest
from sklearn.metrics import f1_score

from lpcstudy.contribution import Learner, Setting
from lpcstudy.data import make_rng
from lpcstudy.rq5 import diagnosis, guard, store, t5b_train
from lpcstudy.rq5.guard import RQ5Refusal
from lpcstudy.statistics import block_resample_indices

LABELS = diagnosis.CATEGORIES
FAST = Learner(
    seed=11,
    grid=(
        Setting("a", 10, 0.2, 4, 5, 1.0),
        Setting("b", 10, 0.2, 6, 10, 1.0),
        Setting("c", 10, 0.2, 3, 20, 1.0),
    ),
)


def _labels(rng: np.random.Generator, n: int) -> tuple[np.ndarray, np.ndarray]:
    """Return true labels and noisy predicted labels."""
    y = np.asarray(LABELS)[rng.integers(0, 4, n)]
    flip = rng.random(n) < 0.3
    y_hat = np.where(flip, np.asarray(LABELS)[rng.integers(0, 4, n)], y)
    return y, y_hat


def _sk_macro(y: np.ndarray, y_hat: np.ndarray) -> float:
    """Return the sklearn macro F1 over all labels."""
    return f1_score(
        y, y_hat, labels=list(LABELS), average="macro", zero_division=0
    )


def test_macro_f1_matches_sklearn() -> None:
    """Make sure that macro and per-class F1 equal sklearn, one class absent."""
    rng = make_rng(1, "test", "f1")
    y, y_hat = _labels(rng, 400)
    y_hat[y_hat == "D"] = "C"
    expected = f1_score(
        y, y_hat, labels=list(LABELS), average=None, zero_division=0
    )
    assert np.allclose(diagnosis.class_f1(y, y_hat), expected, rtol=0, atol=1e-12)
    assert abs(diagnosis.macro_f1(y, y_hat) - _sk_macro(y, y_hat)) < 1e-12
    assert diagnosis.class_f1(y, y_hat)[3] == 0.0
    assert diagnosis.unpredicted_classes(y_hat) == 1
    with pytest.raises(ValueError):
        diagnosis.macro_f1(y, np.array(["Z"] * len(y)))


def test_confusion_counts_hand() -> None:
    """Counts of a four-origin example, rows true and columns predicted."""
    counts = diagnosis.confusion_counts(
        np.array(["A", "A", "B", "D"]), np.array(["A", "B", "B", "D"])
    )
    assert counts.tolist() == [
        [1, 1, 0, 0],
        [0, 1, 0, 0],
        [0, 0, 0, 0],
        [0, 0, 0, 1],
    ]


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


def test_paired_bootstrap_matches_explicit_resample() -> None:
    """Make sure that the paired bootstrap equals sklearn on a written resample.

    The case has block 1 and one stratum.

    Reference: the same ``block_resample_indices`` stream made again from the
    same ``make_rng`` labels, expanded to origins by state multiplicity and
    scored by sklearn. Indices are those of the library. F1 tolerance 1e-12.
    """
    rng = make_rng(3, "test", "boot")
    n_states, draws = 40, 3
    state = np.repeat(np.arange(n_states), draws)
    y, lpc = _labels(rng, len(state))
    _, emp = _labels(rng, len(state))
    stratum = np.zeros(len(state), dtype=int)
    boot = diagnosis.paired_f1_bootstrap(
        y, lpc, emp, state, stratum, n_states, 5, "lorenz63", ("DEV-10",),
        n_resamples=25, block=1,
    )
    stream = block_resample_indices(
        n_states,
        25,
        1,
        make_rng(5, "rq5", "t5b", "f1-boot", "lorenz63", "DEV-10"),
    )
    for b, idx in enumerate(stream):
        rows = np.concatenate([np.flatnonzero(state == s) for s in idx])
        assert abs(boot.f1_lpc[b] - _sk_macro(y[rows], lpc[rows])) < 1e-12
        assert abs(boot.f1_emp[b] - _sk_macro(y[rows], emp[rows])) < 1e-12
    expected = _sk_macro(y, lpc) - _sk_macro(y, emp)
    assert abs(boot.delta_hat - expected) < 1e-12
    with pytest.raises(ValueError):
        diagnosis.paired_f1_bootstrap(
            y, lpc, emp, state, stratum, n_states - 1, 5, "x", ("DEV-10",)
        )


def test_empty_class_resamples_counted() -> None:
    """Make sure that resamples without a one-state class are counted.

    Reference: with 10 states and block 1, class D (one state) is absent with
    probability 0.9**10 = 0.3487 and each of A, B, C (three states) with
    0.7**10 = 0.0282. By inclusion-exclusion the exact probability is 0.4327
    (pair terms 6e-4). The SE at B = 400 is 0.0248, so 0.35 to 0.52 is 3.3 SE
    on each side.
    """
    state = np.arange(10)
    y = np.asarray(["A"] * 3 + ["B"] * 3 + ["C"] * 3 + ["D"])
    boot = diagnosis.paired_f1_bootstrap(
        y, y, y, state, np.zeros(10, dtype=int), 10, 5, "s", ("DEV-10",),
        n_resamples=400, block=1,
    )
    assert 0.35 < boot.empty_share < 0.52


def test_h5b_reading_constants() -> None:
    """Make sure that constant resamples give readings with constant bounds."""
    two = {"a": np.full(200, 0.10), "b": np.full(200, 0.06)}
    hat = {"a": 0.10, "b": 0.06}
    ok = diagnosis.h5b_reading(two, hat, "DEV-10")
    assert ok.reading == diagnosis.MEETS
    assert abs(ok.delta_hat - 0.08) < 1e-15 and ok.lower_95 > 0.0799
    assert ok.p_value == 1.0 / 201.0 and not ok.bound_p_disagree
    small = diagnosis.h5b_reading(
        {"a": np.full(200, 0.04), "b": np.full(200, 0.04)},
        {"a": 0.04, "b": 0.04},
        "DEV-10",
    )
    assert small.reading == diagnosis.NOT_MEETS
    zero = diagnosis.h5b_reading(
        {"a": np.zeros(200), "b": np.zeros(200)}, {"a": 0.0, "b": 0.0}, "DEV-10"
    )
    assert zero.p_value == 1.0 and zero.reading == diagnosis.NOT_MEETS
    one = diagnosis.h5b_reading({"a": two["a"]}, {"a": 0.1}, "DEV-10")
    assert one.reading.startswith(diagnosis.INCONCLUSIVE) and one.p_value == 1.0
    flagged = diagnosis.h5b_reading(
        two, hat, "DEV-10", empty_share={"a": 0.02}, refit_range=(-0.01, 0.1)
    )
    assert "empty-class" in flagged.reading
    assert "not replicated" in flagged.reading
    assert "DEVELOPMENT (DEV-10)" in ok.label
    with pytest.raises(ValueError):
        diagnosis.h5b_reading({"a": two["a"], "b": two["b"][:5]}, hat, "DEV-10")


def test_distinct_states_counts_pairs() -> None:
    """Make sure that the draws of one state count once.

    The same state in two seeds counts twice.
    """
    out = diagnosis.distinct_states(
        np.array(["A", "A", "A", "B"]),
        np.array([0, 0, 0, 1]),
        np.array([0, 0, 1, 0]),
    )
    assert out == {"A": 2, "B": 1, "C": 0, "D": 0}


def _write_seed(root, seed_id, system, codes, rng, used=(0, 1, 2, 3)) -> None:
    """Write the synthetic store of one seed and system."""
    keep = np.isin(codes, used)
    deployable = {
        diagnosis.LABEL_KEY: codes,
        diagnosis.PRED_LPC_KEY: np.where(
            keep, np.where(rng.random(codes.shape) < 0.9, codes, used[0]), diagnosis.NOT_PRIMARY
        ),
        diagnosis.PRED_EMP_KEY: np.where(
            keep, np.where(rng.random(codes.shape) < 0.5, codes, used[-1]), diagnosis.NOT_PRIMARY
        ),
    }
    store.write_predictions(
        store.cell_directory(root, seed_id, system, "rho0.01_n10000"), deployable
    )


def test_run_reads_store_and_refuses(tmp_path, monkeypatch) -> None:
    """Make sure that ``run`` reports both kinds of system and refuses DEV-5.

    It reports an estimable and a non-estimable system.

    Reference: the construction. Lorenz holds 100 states per class per seed
    and four trained categories. Chua holds the same labels but was trained on
    A and D only (the PLP intervention was not validated, so only categories
    A and D remain. See AM-42 (PLP intervention not validated) in
    docs/agent/notes/rq5/plan-master.md). So B and C are counted, and its
    macro-F1 is the mean of the A and D F1 values, computed here by explicit
    counting from the stored predictions (1e-12: ratios of the same integer
    counts). Rossler holds 3 primary origins (not estimable).
    """
    monkeypatch.setattr(guard, "freeze_exists", lambda repo=None: True)
    rng = make_rng(4, "test", "run")
    for seed_id in diagnosis.HELD_OUT_SEEDS:
        for system in diagnosis.SPEC.systems:
            codes = np.full((400, 2), diagnosis.NOT_PRIMARY)
            if system == "rossler":
                codes[:3, 0] = 1
            else:
                codes[:, 0] = np.arange(400) % 4
            _write_seed(
                tmp_path, seed_id, system, codes, rng,
                (0, 3) if system == "chua" else (0, 1, 2, 3),
            )
    (tmp_path / "t5b_categories.json").write_text(
        '{"lorenz63": ["A", "B", "C", "D"], "rossler": ["A", "B", "C", "D"], "chua": ["A", "D"]}'
    )
    t5b_train.save_models(
        tmp_path, {s: None for s in diagnosis.SPEC.systems},
        {"lorenz63": ("A", "B", "C", "D"), "rossler": ("A", "B", "C", "D"), "chua": ("A", "D")},
    )

    def truth_refits(root, system, fits, categories, learner, tables):
        """Return refits that predict the true label."""
        # Both families "refit" to the true label: four identical pairs.
        names = np.asarray(diagnosis.CATEGORIES)
        rows = [t.primary & np.isin(t.codes, np.searchsorted(names, list(categories))) for t in tables]
        truth = np.concatenate([names[t.codes[r]] for t, r in zip(tables, rows)])
        return [(truth, truth)] * 4

    def table_from_labels(directory, *args, **kwargs):
        """Return a table with the stored labels only."""
        codes = store.read_predictions(directory)[diagnosis.LABEL_KEY]
        return SimpleNamespace(codes=codes, primary=codes != diagnosis.NOT_PRIMARY)

    monkeypatch.setattr(t5b_train, "refit_predictions", truth_refits)
    monkeypatch.setattr(t5b_train, "build_table", table_from_labels)
    summary = diagnosis.run(
        diagnosis.SPEC, "DEV-1", "heldout", tmp_path, n_resamples=50
    )
    # Equal refit predictions give a zero dF1 in every refit (reference:
    # construction).
    assert summary["refit_delta_avg"] == [0.0] * 4
    assert summary["h5b"]["not_replicated"] is True
    assert set(summary["block_sensitivity"]) == {"20", "40"}
    assert summary["systems"]["rossler"]["estimable"] is False
    assert summary["systems"]["lorenz63"]["estimable"] is True
    assert summary["h5b"]["systems"] == ("lorenz63", "chua")
    chua = summary["systems"]["chua"]
    assert chua["categories"] == ["A", "D"]
    assert chua["distinct_states"] == {"A": 500, "B": 500, "C": 500, "D": 500}
    assert chua["origins_dropped"] == {"B": 500, "C": 500}
    scores = []
    for klass in (0, 3):
        tp = fp = fn = 0
        for seed_id in diagnosis.HELD_OUT_SEEDS:
            data = store.read_predictions(
                store.cell_directory(tmp_path, seed_id, "chua", "rho0.01_n10000")
            )
            y, p = data[diagnosis.LABEL_KEY], data[diagnosis.PRED_LPC_KEY]
            used = p != diagnosis.NOT_PRIMARY
            tp += int(np.sum(used & (y == klass) & (p == klass)))
            fp += int(np.sum(used & (y != klass) & (p == klass)))
            fn += int(np.sum(used & (y == klass) & (p != klass)))
        scores.append(2 * tp / (2 * tp + fp + fn))
    assert chua["f1_lpc"] == pytest.approx(sum(scores) / 2, abs=1e-12)
    assert (tmp_path / "t5b_analysis.json").exists()
    with pytest.raises(RQ5Refusal):
        diagnosis.run(diagnosis.SPEC, "DEV-5", "heldout", tmp_path)
    with pytest.raises(ValueError):
        diagnosis.run(diagnosis.SPEC, "DEV-1", "predict", tmp_path)


def _old_distinct_states(y, state_index, seed_index, labels=LABELS) -> dict[str, int]:
    """Run the body of ``distinct_states`` at tag ``rq5-freeze`` (reference)."""
    pairs = np.asarray(seed_index) * (int(np.max(state_index)) + 1) + np.asarray(state_index)
    return {
        name: int(len(np.unique(pairs[np.asarray(y) == name]))) for name in labels
    }


def test_distinct_states_unchanged_on_non_empty_input() -> None:
    """Make sure that the empty-input guard keeps every non-empty result.

    The result must equal that of the frozen body. See AM-44 (T5f fix, second
    code reference, one restart) in docs/agent/notes/rq5/plan-master.md.

    Reference: the frozen body copied verbatim (``_old_distinct_states``). The
    counts are integers, so the tolerance is exact equality. Inputs: 40 random
    draws with repeated states, plus one element and absent labels.
    """
    rng = np.random.default_rng(20261121)
    for _ in range(40):
        n = int(rng.integers(1, 60))
        y = np.asarray(LABELS)[rng.integers(0, 4, n)]
        states = rng.integers(0, 12, n)
        seeds = rng.integers(0, 4, n)
        assert diagnosis.distinct_states(y, states, seeds) == _old_distinct_states(y, states, seeds)
    one = (np.array(["A"]), np.array([0]), np.array([0]))
    assert diagnosis.distinct_states(*one) == _old_distinct_states(*one)
    assert diagnosis.distinct_states(*one, labels=("A", "Z")) == {"A": 1, "Z": 0}


def test_distinct_states_empty_input_is_zero_and_not_estimable() -> None:
    """Make sure that an empty pool counts zero and reads not estimable.

    Reference: the definition (a count over an empty set is 0). The frozen
    body raises ``ValueError`` on it, asserted here. The row reading goes
    through ``t5b_train.train_system`` on tables with no stable failed origin,
    whose ``estimable`` False is what ``variation._t5b_system`` maps to "not
    estimable (class count)". Exact equality (integers and booleans).
    """
    empty = (np.array([], dtype=str), np.array([], dtype=int), np.array([], dtype=int))
    with pytest.raises(ValueError):
        _old_distinct_states(*empty)
    assert diagnosis.distinct_states(*empty) == {name: 0 for name in LABELS}
    assert diagnosis.distinct_states(*empty, labels=("A", "D")) == {"A": 0, "D": 0}
    table = t5b_train.OriginTable(
        codes=np.full((5, 3), t5b_train.NOT_PRIMARY),
        status={"failed": 0, "stable": 0, "total": 15},
        profile=np.zeros((5, 3, 4)),
        history=np.zeros((5, 3, 12)),
        shared=np.zeros((5, 3, 6)),
        taps=(3, 2),
    )
    tables = {name: table for name in ("DEV-1", "DEV-2")}
    report = t5b_train.train_system(tables, FAST)
    assert report["estimable"] is False
    assert report["categories"] == []
    assert report["distinct_states"] == {name: 0 for name in LABELS}


def test_label_text_pooled_seeds() -> None:
    """Make sure that the T5b and T5a labels name every pooled seed.

    A label for one seed does not change.
    """
    from lpcstudy.rq5 import diagnosis, t5a

    seeds = ["DEV-10", "DEV-11", "DEV-12", "DEV-13", "DEV-14"]
    for module in (diagnosis, t5a):
        assert module.label_text(seeds) == module.label_text("DEV-10/DEV-11/DEV-12/DEV-13/DEV-14")
        assert module.label_text("DEV-1").startswith("DEVELOPMENT (DEV-1)")
        assert "DEV-14" in module.label_text(seeds)
