"""T5b secondary analyses on the training pool and the out-of-fold reading.

Development only. The primary out-of-fold reading re-reads the leave-one-seed-out
predictions of the training seeds with the paired F1 bootstrap of
``diagnosis``. The secondaries of plan-t5bde 2.3 step 6 are: (a) every failed
origin with its point label, (b) no residual block, (c) two binary tasks,
(d) the spread of the out-of-fold difference over the training seeds, and
(e) Rössler at theta 0.1. Every record carries the development label.
"""

from __future__ import annotations

from collections.abc import Callable, Mapping, Sequence
from dataclasses import replace
from pathlib import Path

import numpy as np

from lpcstudy.contribution import Learner
from lpcstudy.rq5 import store
from lpcstudy.rq5.diagnosis import (
    PairedF1,
    h5b_reading,
    label_text,
    paired_f1_bootstrap,
)
from lpcstudy.rq5.spec import CellSpec
from lpcstudy.rq5.t5b_train import (
    NOISE,
    SIZE,
    TRAIN_SEEDS,
    OriginTable,
    _stack,
    build_table,
    train_system,
)

RESPONSIVE, NOT_RESPONSIVE = "A", "D"
"""Names the two classes of a binary task reuse."""
BINARY = {"cp": ("A", "C"), "plp": ("B", "C")}
"""Binary task to the categories counted as responsive."""
N_STATES = 4000


def without_residual(table: OriginTable) -> OriginTable:
    """Return the table with the four residual columns dropped.

    The two condition columns stay (secondary b).
    """
    return replace(table, shared=table.shared[..., 4:])


def binary_table(table: OriginTable, task: str) -> OriginTable:
    """Return the table relabeled into responsive (``A``) and not (``D``).

    Parameters
    ----------
    table : OriginTable
        A four-category table.
    task : str
        A key of ``BINARY``.
    """
    positive = np.isin(table.codes, [ord_of(c) for c in BINARY[task]])
    codes = np.where(
        table.codes < 0, table.codes, np.where(positive, 0, 3)
    )
    return replace(table, codes=codes)


def ord_of(name: str) -> int:
    """Return the code of a category name."""
    return "ABCD".index(name)


def oof_reading(
    tables: Mapping[str, OriginTable],
    report: Mapping[str, object],
    system: str,
    rng_seed: int,
    n_resamples: int,
) -> PairedF1:
    """Return the paired bootstrap of the out-of-fold predictions of a system.

    Rows follow ``train_system``: the kept categories of each table in
    row-major order.
    """
    lpc, emp, y, seeds, states, order = _stack(tables)
    categories = tuple(report["categories"])  # type: ignore[arg-type]
    keep = np.isin(y, categories)
    y, seeds, states, order = y[keep], seeds[keep], states[keep], order[keep]
    pred_lpc = np.empty(len(y), dtype=object)
    pred_emp = np.empty(len(y), dtype=object)
    for name, (left, right) in report["oof"].items():  # type: ignore[attr-defined]
        mask = seeds == name
        pred_lpc[mask], pred_emp[mask] = left, right
    return paired_f1_bootstrap(
        y, pred_lpc.astype(str), pred_emp.astype(str), states, order,
        N_STATES, rng_seed, system, list(tables), n_resamples=n_resamples,
        labels=categories,
    )


def system_record(
    tables: Mapping[str, OriginTable],
    system: str,
    learner: Learner,
    n_resamples: int,
) -> tuple[dict[str, object], object]:
    """Train a system and read it out of fold; return the record and the bootstrap."""
    report = train_system(tables, learner)
    record = {
        k: report[k]
        for k in ("distinct_states", "origins", "categories", "estimable")
    }
    if not report["estimable"]:
        return record, None
    boot = oof_reading(tables, report, system, learner.seed, n_resamples)
    per_seed = {
        name: {"f1_lpc": pair[0], "f1_emp": pair[1], "delta": pair[0] - pair[1]}
        for name, pair in report["oof_f1"].items()  # type: ignore[attr-defined]
    }
    deltas = [v["delta"] for v in per_seed.values()]
    record |= {
        "lpc_cv": report["lpc_cv"],
        "emp_cv": report["emp_cv"],
        "f1_lpc": boot.f1_lpc_hat,
        "f1_emp": boot.f1_emp_hat,
        "delta_hat": boot.delta_hat,
        "empty_share": boot.empty_share,
        "per_seed": per_seed,
        "delta_range": [min(deltas), max(deltas)],
    }
    return record, boot


def average_reading(
    boots: Mapping[str, object], seed_id: str, ranges: Mapping[str, Sequence[float]]
) -> dict[str, object]:
    """Return the system-averaged reading over the estimable systems."""
    from dataclasses import asdict

    if not boots:
        return {"reading": "no estimable system"}
    low = min(r[0] for r in ranges.values())
    high = max(r[1] for r in ranges.values())
    reading = h5b_reading(
        {s: b.delta for s, b in boots.items()},
        {s: b.delta_hat for s, b in boots.items()},
        seed_id,
        empty_share={s: b.empty_share for s, b in boots.items()},
        refit_range=(low, high),
    )
    return asdict(reading)


def secondaries(
    root: Path,
    systems: Sequence[str],
    seed_id: str,
    learner: Learner,
    n_resamples: int = 2000,
    seeds: Sequence[str] = TRAIN_SEEDS,
) -> dict[str, object]:
    """Run the primary out-of-fold reading and the secondaries a to e."""
    out: dict[str, object] = {"label": label_text(seed_id) + "; DEVELOPMENT, provisional thresholds"}

    def tables(system: str, **kwargs) -> dict[str, OriginTable]:
        cell = CellSpec(system, NOISE, SIZE).label
        return {
            s: build_table(store.cell_directory(root, s, system, cell), **kwargs)
            for s in seeds
        }

    def block(make: Callable[[str], dict[str, OriginTable]]) -> dict[str, object]:
        records, boots, ranges = {}, {}, {}
        for system in systems:
            records[system], boot = system_record(make(system), system, learner, n_resamples)
            if boot is not None:
                boots[system] = boot
                ranges[system] = records[system]["delta_range"]
        return {"systems": records, "average": average_reading(boots, seed_id, ranges)}

    out["primary"] = block(lambda s: tables(s))
    out["a_all_failed_point_labels"] = block(lambda s: tables(s, stable_only=False))
    out["b_no_residual_block"] = block(
        lambda s: {k: without_residual(t) for k, t in tables(s).items()}
    )
    for task in BINARY:
        out[f"c_binary_{task}"] = block(
            lambda s, task=task: {
                k: binary_table(t, task) for k, t in tables(s).items()
            }
        )
    records, _ = system_record(tables("rossler", theta=0.1), "rossler", learner, n_resamples)
    out["e_rossler_theta_0.1"] = records
    return out
