"""Test a naming rule that blames the equations less readily.

Usage::

    python3 tools/cautious_names.py runs/dev/cautious --out cautious.json

The tool only reads finished runs of ``tools/name_causes.py --wrong``, on the
CPU. It compares the present rule with the corrected one in the cases whose
record has a small excess spread, and prints each of them. In all other cases
both rules give the same names (``lpcstudy/causes/caution.py`` has the claims).
It leaves out a case with the same wrong model as an earlier case of the run.
"""

from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path
from typing import TYPE_CHECKING

import numpy as np

if TYPE_CHECKING:
    from lpcstudy.causes.caution import RuleChange

ROOT = Path(__file__).resolve().parents[1]


def read_run(folder: Path, result: dict) -> RuleChange:
    """Compare the rules for one system and seed, and print its cases."""
    from summarize_causes import find_repeats

    from lpcstudy.causes.caution import compare_rules

    system, seed_id = result["system"], result["seed_id"]
    with np.load(folder / f"{system}_{seed_id}.npz") as stored:
        arrays = dict(stored)
    repeats = find_repeats(arrays["miss"])
    run = compare_rules(arrays, system, seed_id, ~repeats)
    excess = arrays["excess"][0][~repeats]
    print(
        f"{system} {seed_id}: {len(excess)} distinct cases, "
        f"{np.sum(excess == 0)} without excess, {len(run.cases)} small, "
        f"{len(excess) - np.sum(excess == 0) - len(run.cases)} large"
    )
    for k, case in enumerate(run.cases):
        old, new = run.accuracy[:, k]
        print(
            f"  {result['groups'][case]:16} excess {run.excess[k]:.2f}"
            f"  change of log error {run.change[:, k].mean():+.3f}"
            f"  right names {old:.2f} to {new:.2f}",
            flush=True,
        )
    return run


def show_cell(cell: dict) -> str:
    """Return the verdict of a claim, with the estimate and the interval."""
    if "interval" not in cell:
        return f"{cell['verdict']} ({cell['reason']})"
    low, high = cell["interval"]
    return (
        f"{cell['verdict']:12} {cell['estimate']:+.3f} "
        f"[{low:+.3f}, {high:+.3f}] ({cell['cases']} cases)"
    )


def main(argv: list[str] | None = None) -> int:
    """Read the runs, then print and store the verdicts."""
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("folders", nargs="+", type=Path)
    parser.add_argument("--out", type=Path, metavar="FILE")
    args = parser.parse_args(argv)
    os.environ["JAX_PLATFORMS"] = "cpu"
    sys.path.insert(0, str(ROOT))
    from lpc.randomness import make_rng
    from lpcstudy.causes.caution import judge_correction
    from lpcstudy.config import FULL

    runs = []
    for folder in args.folders:
        report = json.loads((folder / "causes.json").read_text())
        if not report["wrong"] or report["windows"]:
            parser.error(f"{folder} is not a run with wrong equations")
        runs += [read_run(folder, result) for result in report["results"]]
    # Resampling only. The runs keep their own streams.
    found = judge_correction(
        runs,
        FULL.bootstrap_resamples,
        FULL.bootstrap_block,
        make_rng(0, "cautious-names"),
    )
    print(f"helps              {show_cell(found['helps'])}")
    for system, cell in found["no_harm"].items():
        print(f"no harm, {system:9} {show_cell(cell)}")
    print(f"result: {found['result']}")
    if args.out:
        found["cases"] = [
            {
                "system": run.system,
                "seed_id": run.seed_id,
                "case": int(case),
                "excess": float(run.excess[k]),
                "change": float(run.change[:, k].mean()),
                "accuracy": [
                    None if np.isnan(v) else float(v)
                    for v in run.accuracy[:, k]
                ],
            }
            for run in runs
            for k, case in enumerate(run.cases)
        ]
        args.out.write_text(json.dumps(found, indent=1))
    return 0


if __name__ == "__main__":
    sys.exit(main())
