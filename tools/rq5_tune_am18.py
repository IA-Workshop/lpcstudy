#!/usr/bin/env python3
"""AM-18: report the unconstrained h = 30 optimum of each stage 1 search.

The unconstrained optimum is the lowest full-data loss over every pair that
was scored in full, including pairs excluded by the divergence rule. When it
differs from the selected pair, its calibration NMSE and divergence rate are
computed and the pair is listed as a sensitivity row.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
if str(REPO) not in sys.path:
    sys.path.insert(0, str(REPO))

from lpcstudy.rq5 import tuning  # noqa: E402

TAGS = ("lorenz63", "rossler", "chua", "hyper7", "hyper10")


def main() -> int:
    """Write ``am18.json`` next to the tuning outputs."""
    root = Path(sys.argv[1])
    out = {}
    for tag in TAGS:
        rows = [json.loads(line) for line in (root / tag / "stage1.jsonl").open()]
        full = [r for r in rows if r.get("full_loss") == r.get("full_loss") and "full_loss" in r]
        best = min(full, key=lambda r: (r["full_loss"], r["features"]))
        chosen = json.loads((root / tag / "stage1.json").read_text())["selected"]
        keys = ("k", "s", "m", "basis", "odd_only", "alpha")
        same = all(best[key] == chosen[key] for key in keys)
        record = {
            "unconstrained": {key: best[key] for key in
                              (*keys, "features", "full_loss", "diverged", "excluded")},
            "same_as_selected": same,
        }
        if not same:
            data = tuning.TuneData.load(root / tag / "data-core.npz")
            record["calibration"] = tuning.check_b1_b3(best, data)
        out[tag] = record
        print(tag, record)
    (root / "am18.json").write_text(json.dumps(out, indent=1, default=float))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
