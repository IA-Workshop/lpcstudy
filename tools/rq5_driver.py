#!/usr/bin/env python3
"""Run the shared RQ5 driver for one development seed.

RQ5 is the fifth research question of the study. One driver process for
each seed feeds all its tests T5a to T5f. See AM-3 (one shared driver) in
docs/agent/notes/rq5/plan-master.md. The process builds one ``Study`` for
the seed, runs every cell of the *manifest* (the list of cells to run), and
writes the store under ``<out>/<seed-id>/``. This is a development tool.

Usage (GPU, under the lock, in the background)::

    flock -n /tmp/lpcstudy-gpu.lock env JAX_PLATFORMS=cuda \\
        XLA_PYTHON_CLIENT_PREALLOCATE=false \\
        python tools/rq5_driver.py --seed-id DEV-1 --manifest FILE

A *held-out* seed is one of DEV-10 to DEV-14. For a held-out seed, the
tool does these steps:

* It takes the manifest from ``rq5-frozen.json``, and refuses
  ``--manifest``, ``--preset`` and ``--out``.
* It runs the freeze checks of ``tools/rq5_freeze_check.py`` first.
* It refuses to start if ``<out>/<seed>/`` exists and is not empty. After
  a crash, the outputs move to ``aborted/`` and the run starts again from
  the beginning. See AM-2 (joint freeze) in plan-master.md.
* It writes the markers ``RQ5_DRIVER_START`` and ``RQ5_DRIVER_EXIT`` to
  ``<out>/driver-<seed>.log``.
* It runs the cells of the variant D10 (embedding dimension D = 10) in a
  second study at preset ``rq5hd``.

Exit codes: 0 when done, 1 if a check fails or the output folder is not
empty, 64 if the tool refuses the seed or an argument.
"""

from __future__ import annotations

import argparse
import json
import logging
import sys
import time
from dataclasses import replace
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
if str(REPO) not in sys.path:
    sys.path.insert(0, str(REPO))

from lpcstudy.rq5 import driver  # noqa: E402
from lpcstudy.rq5.constants import HELD_OUT_SEEDS  # noqa: E402
from lpcstudy.rq5.guard import EXIT_REFUSED, RQ5Refusal, refuse_arguments, resolve_seed  # noqa: E402
from lpcstudy.rq5.spec import manifest_from_dict  # noqa: E402
from lpcstudy.seeds import SeedRefusal  # noqa: E402


# The held-out seeds.
HELD_OUT = HELD_OUT_SEEDS
# Default root folder of the stores.
DEFAULT_OUT = REPO / "runs/dev/rq5"


def run_heldout(seed_id: str, out: Path = DEFAULT_OUT, repo: Path = REPO) -> int:
    """Run the frozen manifest of one held-out seed once.

    Parameters
    ----------
    seed_id : str
        Held-out seed ID.
    out, repo : Path
        Root folder of the stores, and root folder of the repository.

    Returns
    -------
    int
        Exit code: 0 when done, 1 if a freeze check fails or the output
        folder of the seed is not empty. The log gets the code also when
        the run raises.
    """
    # Import here: the freeze check is a script in tools/, not a package.
    # The import works only after the path change on the next line.
    sys.path.insert(0, str(repo / "tools"))
    import rq5_freeze_check as checks

    failing = [r["id"] for r in checks.run_checks("run", repo, out) if not r["pass"]]
    if failing:
        print(f"stopped: freeze checks fail: {failing}", file=sys.stderr)
        return 1
    target = out / seed_id
    if target.exists() and any(target.iterdir()):
        print(f"stopped: {target} is not empty; a restart moves it to aborted/ first", file=sys.stderr)
        return 1
    frozen = json.loads((repo / checks.FROZEN_RELATIVE).read_text())
    manifest = manifest_from_dict(frozen["manifests"][seed_id])
    log = out / f"driver-{seed_id}.log"
    log.parent.mkdir(parents=True, exist_ok=True)
    with log.open("a") as handle:
        handle.write(f"\nRQ5_DRIVER_START {time.time()}\n")
    code = 1
    try:
        records = []
        for preset, variant in (("phasej", ""), ("rq5hd", "D10")):
            cells = tuple(c for c in manifest.cells if c.variant == variant)
            if not cells:
                continue
            study = driver.build_study(seed_id, preset, out / "scratch" / seed_id / preset)
            records += driver.run_manifest(study, replace(manifest, cells=cells), out)
        summary = {"cells": records, "peak_rss_mb": driver.peak_memory_mb()}
        target.mkdir(parents=True, exist_ok=True)
        (target / "driver.json").write_text(json.dumps(summary, indent=2, sort_keys=True))
        code = 0
    finally:
        with log.open("a") as handle:
            handle.write(f"\nRQ5_DRIVER_EXIT {code}\nexit {code}\n")
    return code


def main(argv: list[str]) -> int:
    """Parse the arguments and run the manifest.

    Parameters
    ----------
    argv : list[str]
        Command-line arguments, without the program name.

    Returns
    -------
    int
        Exit code, as in the module docstring.
    """
    try:
        refuse_arguments(argv)
    except RQ5Refusal as err:
        print(f"refused: {err}", file=sys.stderr)
        return EXIT_REFUSED
    parser = argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
    parser.add_argument("--seed-id", required=True)
    parser.add_argument("--manifest", type=Path)
    parser.add_argument("--preset")
    parser.add_argument("--out", type=Path)
    args = parser.parse_args(argv)
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s")
    if args.seed_id in HELD_OUT:
        if args.manifest or args.preset or args.out:
            print("refused: a held-out seed takes the frozen manifest, preset and root",
                  file=sys.stderr)
            return EXIT_REFUSED
        try:
            resolve_seed(args.seed_id)
        except (RQ5Refusal, SeedRefusal) as err:
            print(f"refused: {err}", file=sys.stderr)
            return EXIT_REFUSED
        return run_heldout(args.seed_id)
    if args.manifest is None:
        print("refused: --manifest is required", file=sys.stderr)
        return EXIT_REFUSED
    args.preset = args.preset or "phasej"
    args.out = args.out or DEFAULT_OUT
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
