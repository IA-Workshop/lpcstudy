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
from lpcstudy.rq5 import diagnosis, explain, policy, shift, t5b_secondary  # noqa: E402
from lpcstudy.rq5.spec import RQ5Spec  # noqa: E402
from lpcstudy.rq5.guard import EXIT_REFUSED, RQ5Refusal, refuse_arguments, resolve_seed  # noqa: E402

ANALYSIS = REPO / "runs/dev/rq5/analysis"
SEEDS = ("DEV-1", "DEV-2", "DEV-3", "DEV-4")
RUNNERS = {
    "t5b": (diagnosis.SPEC, diagnosis.run),
    "t5d": (explain.SPEC, explain.run),
    "t5e": (policy.SPEC, policy.run),
}


def main(argv: list[str]) -> int:
    """Run one train stage."""
    try:
        refuse_arguments(argv)
    except RQ5Refusal as err:
        print(f"refused: {err}", file=sys.stderr)
        return EXIT_REFUSED
    parser = argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
    parser.add_argument("test", choices=sorted(RUNNERS) + ["t5b2", "t5c"])
    parser.add_argument("--seed-id", default="DEV-1")
    args = parser.parse_args(argv)
    if args.test == "t5b2":
        seed = resolve_seed(args.seed_id)
        record = t5b_secondary.secondaries(
            ANALYSIS, diagnosis.SPEC.systems, args.seed_id, Learner(seed=seed)
        )
        target = ANALYSIS / "t5b" / "t5b_secondary.json"
        target.write_text(json.dumps(record, indent=2, sort_keys=True, default=float))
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
