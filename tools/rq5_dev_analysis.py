#!/usr/bin/env python3
"""Development analyses on DEV-1 to DEV-4 (RQ5-15). CPU only.

DEVELOPMENT tool. Outputs go under ``runs/dev/rq5/analysis/`` and every record
carries the development label and "provisional thresholds". The analysis root
holds a symlink per seed to the store, so the stages that write beside the
cells find them. Stages: the train stages ``t5b``, ``t5d``, ``t5e`` and the secondaries ``t5b2`` and ``t5c``.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
if str(REPO) not in sys.path:
    sys.path.insert(0, str(REPO))

from lpcstudy.contribution import Learner  # noqa: E402
from lpcstudy.rq5 import diagnosis, explain, persistence, policy, shift, store, sweep, t5a, t5b_secondary  # noqa: E402
from lpcstudy.rq5.spec import RQ5Spec, manifest_to_dict  # noqa: E402
from lpcstudy.rq5.guard import EXIT_REFUSED, RQ5Refusal, refuse_arguments, resolve_seed  # noqa: E402

ANALYSIS = REPO / "runs/dev/rq5/analysis"
SEEDS = ("DEV-1", "DEV-2", "DEV-3", "DEV-4")
RUNNERS = {
    "t5b": (diagnosis.SPEC, diagnosis.run),
    "t5d": (explain.SPEC, explain.run),
    "t5e": (policy.SPEC, policy.run),
}


def t5f_check(seed_id: str, tests: list[str]) -> dict[str, object]:
    """Run the T5f persistence analysis on one design seed.

    Checks the manifest against the stored one and the store, then reads every
    applicable variation of ``tests`` against the base with
    ``persistence.analyze``. The seed is also in the training pool, so this is a
    pipeline check and not a held-out result.
    """
    manifest = sweep.build_manifest(seed_id)
    stored = json.loads((REPO / f"runs/dev/rq5/manifest-{seed_id}.json").read_text())
    missing = [
        f"{c.system}/{c.label}" for c in manifest.cells
        if not (store.cell_directory(ANALYSIS, seed_id, c.system, c.label) / "meta.json").exists()
    ]
    record = persistence.analyze(ANALYSIS, (seed_id,), tests)
    return {
        "label": f"DEVELOPMENT ({seed_id}): pipeline check, seed also in training, provisional thresholds",
        "manifest_cells": len(manifest.cells),
        "manifest_equals_stored": manifest_to_dict(manifest) == stored,
        "cells_missing_in_store": missing,
        **record,
    }


def main(argv: list[str]) -> int:
    """Run one train stage."""
    try:
        refuse_arguments(argv)
    except RQ5Refusal as err:
        print(f"refused: {err}", file=sys.stderr)
        return EXIT_REFUSED
    parser = argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
    parser.add_argument("test", choices=sorted(RUNNERS) + ["t5a", "t5b2", "t5c", "t5f"])
    parser.add_argument("--seed-id", default="DEV-1")
    parser.add_argument("--tests", default=",".join(sweep.TESTS))
    args = parser.parse_args(argv)
    if args.test == "t5b2":
        seed = resolve_seed(args.seed_id)
        record = t5b_secondary.secondaries(
            ANALYSIS, diagnosis.SPEC.systems, args.seed_id, Learner(seed=seed)
        )
        target = ANALYSIS / "t5b" / "t5b_secondary.json"
        target.write_text(json.dumps(record, indent=2, sort_keys=True, default=float))
        return 0
    if args.test == "t5a":
        seed = resolve_seed(args.seed_id)
        record = t5a.analyze_cells(
            ANALYSIS, SEEDS, t5a.SPEC.systems, seed, args.seed_id
        )
        target = ANALYSIS / "t5a" / "t5a_develop.json"
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_text(json.dumps(record, indent=2, sort_keys=True, default=float))
        print(json.dumps({"p": record["p_intersection_union"]}))
        return 0
    if args.test == "t5f":
        record = t5f_check(args.seed_id, args.tests.split(","))
        target = ANALYSIS / args.seed_id / "t5f_check.json"
        target.write_text(json.dumps(record, indent=2, sort_keys=True, default=float))
        print(json.dumps({"missing": record["cells_missing_in_store"], "rows_missing": len(record["missing"])}))
        return 0
    if args.test == "t5c":
        spec = RQ5Spec("t5c", ("analyze",), diagnosis.SPEC.systems)
        record = shift.run(spec, args.seed_id, "analyze", ANALYSIS)
        print(json.dumps({"systems": list(record["systems"])}))
        return 0
    spec, run = RUNNERS[args.test]
    out = ANALYSIS / args.test
    out.mkdir(parents=True, exist_ok=True)
    summary = run(spec, args.seed_id, "train", out)
    print(json.dumps({"test": args.test, "systems": list(summary["systems"])}))
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
