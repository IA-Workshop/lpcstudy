#!/usr/bin/env python3
"""Fit the NGRC benchmark again on one seed and store its test errors.

The next-generation reservoir computer (NGRC) is the benchmark forecaster
of test T5a (see docs/agent/notes/rq5/plan-t5a.md). This tool runs
``lpcstudy.rq5.ngrc_stage.run_cell`` for each selected cell of each
system. A *cell* is a pair (noise level as a fraction of sigma_x, library
size). The tool prints one JSON object with the penalty, the counts and
the time of each cell.

This is a development tool. The CPU and GPU trajectories differ. Thus the
context shall be built on the device of the store, and the stage checks
the ``main_digest`` of the context against the store. The tool runs under
the GPU lock, but the NGRC fits are CPU work. Usage::

    flock -n /tmp/lpcstudy-gpu.lock env JAX_PLATFORMS=cuda \\
        XLA_PYTHON_CLIENT_PREALLOCATE=false nohup python tools/rq5_ngrc_stage.py \\
        --seed-id DEV-1 --systems lorenz63,rossler,chua > log 2>&1 &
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

from lpcstudy.rq5 import driver, ngrc_stage  # noqa: E402
from lpcstudy.rq5.constants import BASE_NOISE, BASE_SIZE  # noqa: E402
from lpcstudy.rq5.guard import EXIT_REFUSED, RQ5Refusal, refuse_arguments  # noqa: E402
from lpcstudy.rq5.spec import CellSpec  # noqa: E402
from lpcstudy.seeds import SeedRefusal  # noqa: E402

# Logger of the tool.
LOG = logging.getLogger("rq5_ngrc_stage")


def main(argv: list[str]) -> int:
    """Run the stage for one seed.

    Parameters
    ----------
    argv : list[str]
        Command-line arguments, without the program name.

    Returns
    -------
    int
        Exit code: 0 on success, ``EXIT_REFUSED`` (64) if the seed guard
        refuses the arguments or the seed.

    Raises
    ------
    ValueError
        If the context or the data differ from the store
        (``ngrc_stage.run_cell``).
    """
    try:
        refuse_arguments(argv)
    except RQ5Refusal as err:
        print(f"refused: {err}", file=sys.stderr)
        return EXIT_REFUSED
    parser = argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
    parser.add_argument("--seed-id", required=True)
    parser.add_argument("--systems", default="lorenz63,rossler,chua")
    parser.add_argument("--cells", choices=("core", "t5a"), default="core")
    parser.add_argument("--only", default="", help="comma list of cell labels")
    parser.add_argument("--preset", default="phasej")
    parser.add_argument("--out", type=Path, default=REPO / "runs/dev/rq5")
    args = parser.parse_args(argv)
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s")
    try:
        study = driver.build_study(
            args.seed_id, args.preset, args.out / "scratch" / args.seed_id
        )
    except (RQ5Refusal, SeedRefusal) as err:
        print(f"refused: {err}", file=sys.stderr)
        return EXIT_REFUSED
    records = {}
    for system in args.systems.split(","):
        cells = (
            ngrc_stage.t5a_cells(system)
            if args.cells == "t5a"
            else (CellSpec(system, BASE_NOISE, BASE_SIZE),)
        )
        wanted = set(filter(None, args.only.split(",")))
        for spec in cells:
            if wanted and spec.label not in wanted:
                continue
            record = ngrc_stage.run_cell(study, args.out, system, spec, args.seed_id)
            key = f"{system}/{spec.label}"
            records[key] = {
                k: record.get(k)
                for k in ("alpha", "alpha_extension", "seconds", "counts", "skipped")
            }
            LOG.info("%s %s %s", args.seed_id, key, records[key])
    print(json.dumps(records, default=float))
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
