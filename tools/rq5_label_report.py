"""Report the labels and class counts of the failure-diagnosis training pool.

The script reads only the stores under ``runs/dev/rq5``. It prints JSON. For
each core system it gives, for each seed and pooled over the seeds, the
distinct states and the origins of each response category. An *origin* is
a (test state, noise draw) pair. It also gives the failed and the excluded
origins, a flag if more than 40% of the failed origins are excluded, the
categories that have enough distinct states, and if the system is
estimable (at least two such categories).

Usage: ``PYTHONPATH=. python tools/rq5_label_report.py [SEED ...]``. The
default seeds are the training seeds of ``t5b_train``.
"""
import json, sys
from pathlib import Path
import numpy as np
from lpcstudy.rq5 import t5b_train as T
from lpcstudy.rq5.spec import CellSpec
from lpcstudy.rq5.diagnosis import distinct_states
from lpcstudy.rq5.interventions import CATEGORIES

# Directory of the stores.
root = Path("runs/dev/rq5")
seeds = sys.argv[1:] or list(T.TRAIN_SEEDS)
out = {}
for system in ("lorenz63", "rossler", "chua"):
    cell = CellSpec(system, T.NOISE, T.SIZE).label
    tables = T.tables_for(root, seeds, system, cell)
    per = {}
    for s, t in tables.items():
        per[s] = {"status": t.status}
        rows = t.primary
        st, _ = np.nonzero(rows)
        y = np.asarray(CATEGORIES)[t.codes[rows]]
        per[s]["distinct"] = distinct_states(y, st, np.zeros_like(st))
        per[s]["origins"] = {k: int(np.sum(y == k)) for k in CATEGORIES}
    # Pool the counted origins of all seeds.
    lpc, emp, y, sd, states, order = T._stack(tables)
    counts = distinct_states(y, states, order)
    fail = sum(t.status["failed"] for t in tables.values())
    # An excluded origin is a failed origin with a label that is not stable.
    excl = fail - sum(t.status["stable"] for t in tables.values())
    out[system] = dict(
        cell=cell, per_seed=per, pooled_distinct=counts,
        pooled_origins={k: int(np.sum(y == k)) for k in CATEGORIES},
        failed=fail, excluded=excl, excluded_share=excl / fail if fail else None,
        flag40=bool(fail and excl / fail > 0.4),
        categories=list(T.select_categories(counts)),
        estimable=len(T.select_categories(counts)) >= 2,
    )
print(json.dumps(out, indent=1))
