#!/usr/bin/env python3
"""Run the shared RQ5 driver for one development seed (AM-3).

DEVELOPMENT tool. One process and one ``Study`` per seed. It runs every cell of
the manifest and writes the store under ``<out>/<seed-id>/``.

Usage (GPU, under the lock, in the background)::

    flock -n /tmp/lpcstudy-gpu.lock env JAX_PLATFORMS=cuda \\
        XLA_PYTHON_CLIENT_PREALLOCATE=false \\
        python tools/rq5_driver.py --seed-id DEV-1 --manifest FILE

Exit codes: 0 done; 64 a refused seed or argument.
"""

from __future__ import annotations

import argparse
import json
import logging
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
if str(REPO) not in sys.path:
    sys.path.insert(0, str(REPO))

from lpcstudy.rq5 import driver  # noqa: E402
from lpcstudy.rq5.guard import EXIT_REFUSED, RQ5Refusal, refuse_arguments  # noqa: E402
from lpcstudy.rq5.spec import manifest_from_dict  # noqa: E402
from lpcstudy.seeds import SeedRefusal  # noqa: E402


def main(argv: list[str]) -> int:
    """Parse the arguments and run the manifest."""
    try:
        refuse_arguments(argv)
    except RQ5Refusal as err:
        print(f"refused: {err}", file=sys.stderr)
        return EXIT_REFUSED
    parser = argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
    parser.add_argument("--seed-id", required=True)
    parser.add_argument("--manifest", type=Path, required=True)
    parser.add_argument("--preset", default="phasej")
    parser.add_argument("--out", type=Path, default=REPO / "runs/dev/rq5")
    args = parser.parse_args(argv)
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s")
    try:
        manifest = manifest_from_dict(json.loads(args.manifest.read_text()))
        study = driver.build_study(
            args.seed_id, args.preset, args.out / "scratch" / args.seed_id
        )
    except (RQ5Refusal, SeedRefusal) as err:
        print(f"refused: {err}", file=sys.stderr)
        return EXIT_REFUSED
    records = driver.run_manifest(study, manifest, args.out)
    summary = {"cells": records, "peak_rss_mb": driver.peak_memory_mb()}
    target = args.out / args.seed_id / "driver.json"
    target.parent.mkdir(parents=True, exist_ok=True)
    target.write_text(json.dumps(summary, indent=2, sort_keys=True))
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
