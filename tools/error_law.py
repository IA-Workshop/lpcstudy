"""Test the error law of methods version 4.

Usage::

    python3 tools/error_law.py --device gpu --seeds DEV-0 --out runs/dev/law
    python3 tools/error_law.py --device gpu --repeat 2 --out runs/dev/repeat
    python3 tools/error_law.py --states 200 --draws 20 --pairs 5000 --out DIR

``lpcstudy/error_law/`` describes the law and the hypotheses G1 to G6. The
defaults are the size of the planned study. The tool uses the forecasters of
the study in float64, and writes ``law.json`` and the arrays for each state
(``<system>_<seed>.npz``).

A development run accepts development seeds only, and its numbers are never
study results. It refuses the systems that are kept for the sealed run.

Sealed runs (owner only)
------------------------
``tools/run_sealed_v4.sh`` starts them. ``--sealed CONF-n`` runs one sealed
seed on all eleven systems at the planned size, and accepts no other setting.
It needs a clean commit, and takes the seed and its salt from the environment,
as ``lpcstudy.seeds.confirmatory_seed`` describes. ``--combine DIR`` reads
the runs ``DIR/CONF-n`` and gives the verdict of each system over the seeds.
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import time
from dataclasses import replace
from itertools import product
from pathlib import Path

import numpy as np

from screen import (
    EXIT_BUSY,
    count_differences,
    development_seed,
    refuse_unscreened,
    repeat_tool,
    set_environment,
    take_lock,
)

ROOT = Path(__file__).resolve().parents[1]


DEVELOPMENT_SYSTEMS = ("lorenz63", "rossler", "chua")
# The first three systems decide the hypotheses. The others are reported one by
# one. The last two are ``catalog.UNSCREENED_SYSTEMS``. A test compares them.
SEALED_SYSTEMS = (
    *DEVELOPMENT_SYSTEMS,
    "rossler_hyper",
    "lorenz63_r166",
    "rossler_z",
    "hindmarsh_rose",
    "hyper_jha",
    "lorenz96_4",
    "lorenz84",
    "thomas",
)
SEALED_IDS = tuple(f"CONF-{n}" for n in range(10, 15))
PLANNED_SIZE = {"states": 1000, "draws": 200, "pairs": 100_000}


def parse_arguments(argv: list[str] | None = None) -> argparse.Namespace:
    """Read the command line."""
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--out", type=Path)
    parser.add_argument("--device", choices=("cpu", "gpu"), default="cpu")
    parser.add_argument("--systems", nargs="+")
    parser.add_argument("--seeds", nargs="+")
    for name in PLANNED_SIZE:
        parser.add_argument(f"--{name}", type=int)
    parser.add_argument("--repeat", type=int, metavar="N")
    parser.add_argument("--sealed", choices=SEALED_IDS, metavar="CONF-n")
    parser.add_argument("--combine", type=Path, metavar="DIR")
    args = parser.parse_args(argv)
    chosen = [
        name
        for name in ("systems", "seeds", *PLANNED_SIZE, "repeat")
        if getattr(args, name) is not None
    ]
    if args.combine is not None:
        if chosen or args.sealed or args.out:
            parser.error("--combine accepts no other option")
        return args
    if args.out is None:
        parser.error("--out is required")
    if args.sealed and chosen:
        parser.error(f"--sealed does not accept {chosen}: the plan sets them")
    if args.repeat is not None and args.repeat < 2:
        parser.error("--repeat needs at least 2 runs")
    if args.sealed:
        args.systems, args.seeds = list(SEALED_SYSTEMS), [args.sealed]
    args.systems = args.systems or list(DEVELOPMENT_SYSTEMS)
    args.seeds = args.seeds or ["DEV-0"]
    for name, size in PLANNED_SIZE.items():
        if getattr(args, name) is None:
            setattr(args, name, size)
    return args


def choose_seeds(args: argparse.Namespace) -> tuple[dict[str, int], str | None]:
    """Return the seed values and, for a sealed run, the checked commit.

    The checks of a sealed run are those of ``python -m lpcstudy``: a clean
    tree before the seed is read, the ledger commitment of the seed, and the
    same clean tree after that.

    Raises
    ------
    SeedRefusal
        If a check fails, or if the output folder of a sealed run exists.
    """
    from lpcstudy.provenance import git
    from lpcstudy.provenance import record
    from lpcstudy import seeds
    from lpcstudy.run.options import check_tree_unchanged, choose_clean_tree

    if not args.sealed:
        refuse_unscreened(args.systems)
        return {name: development_seed(name) for name in args.seeds}, None
    if args.out.exists():
        raise seeds.SeedRefusal(f"{args.out} exists; it is never overwritten")
    commit = choose_clean_tree(argparse.Namespace(confirmatory=True))
    seed = seeds.confirmatory_seed(os.environ, seeds.LEDGER_PATH, args.sealed)
    check_tree_unchanged(commit, *git.git_state(record.ROOT)[:2])
    return {args.sealed: seed}, commit


def run_seeds(args: argparse.Namespace) -> dict:
    """Run each seed and system, and write the results."""
    import jax

    from lpcstudy.config import FULL
    from lpcstudy.error_law.run import run_law
    from lpcstudy.cells.study import Study
    from lpcstudy.progress import follow, show_progress
    from lpcstudy.seeds import with_seed

    show_progress()
    seeds, commit = choose_seeds(args)
    window = FULL.steps_per_lyapunov
    base = replace(
        FULL,
        name="law",
        library_sizes=(FULL.core_library,),
        n_construction=2,
        n_calibration=2,
        n_test=args.states,
        n_oracle_draws=args.draws,
        estimator_pairs=args.pairs,
        horizon_max_lyapunov=2.0,
    )
    args.out.mkdir(parents=True, exist_ok=True)
    results = []
    runs = list(product(seeds, args.systems))
    for seed_id, system in follow(runs, "systems", list(map(" ".join, runs))):
        config = with_seed(base, seed_id, seeds[seed_id])
        study = Study(config, args.out / seed_id)
        start = time.perf_counter()
        # The orbit is built on the CPU, as in tools/screen.py.
        with jax.default_device(jax.devices("cpu")[0]):
            study.context(system)
        scores, arrays = run_law(study, system, (window, 2 * window))
        scores |= {
            "seed_id": seed_id,
            "seconds": time.perf_counter() - start,
        }
        np.savez(args.out / f"{system}_{seed_id}.npz", **arrays)
        results.append(scores)
        print_scores(scores)
    kind = "development run of a draft method, not a study result"
    if args.sealed:
        kind = "sealed run of methods version 4"
    report = {
        "kind": kind,
        "commit": commit,
        "device": str(jax.devices()[0].device_kind),
        "jax": jax.__version__,
        "states": args.states,
        "draws": args.draws,
        "pairs": args.pairs,
        "window": window,
        "results": results,
        "combined": combine_results(results, args.systems, window),
    }
    (args.out / "law.json").write_text(json.dumps(report, indent=1))
    return report


def combine_results(results: list[dict], systems: list[str], window: int):
    """Return the verdict of each system and hypothesis over the seeds."""
    from lpcstudy.error_law.judge import CRITERIA, combine_seeds

    return {
        system: {
            name: combine_seeds(
                r["horizons"][str(window)]["hypotheses"][name]["verdict"]
                for r in results
                if r["system"] == system
            )
            for name in CRITERIA
        }
        for system in systems
    }


def judge_hypotheses(combined: dict) -> dict[str, str]:
    """Return the joint verdict of each hypothesis on the first three systems.

    A hypothesis is supported if all three systems pass, and not supported if
    any of them fails.
    """
    verdicts = {}
    for name in combined[DEVELOPMENT_SYSTEMS[0]]:
        words = {combined[system][name] for system in DEVELOPMENT_SYSTEMS}
        if words == {"pass"}:
            verdicts[name] = "supported"
        elif "fail" in words:
            verdicts[name] = "not supported"
        else:
            verdicts[name] = "inconclusive"
    return verdicts


def combine_sealed(folder: Path) -> dict:
    """Combine the sealed runs in a folder and write ``combined.json``.

    A seed without a finished run is listed as missing. It counts as a seed
    that did not pass and did not fail. If the second run of a seed
    (``CONF-n-regen``) is there, the function counts the values that differ.

    Raises
    ------
    ValueError
        If a report is not from the sealed run of its folder, or if the runs
        differ in commit, device, version or size.
    """
    reports, repeats = {}, {}
    for seed_id in SEALED_IDS:
        path = folder / seed_id / "law.json"
        if not path.exists():
            continue
        report = json.loads(path.read_text())
        found = {(r["seed_id"], r["system"]) for r in report["results"]}
        if report["commit"] is None or found != {
            (seed_id, system) for system in SEALED_SYSTEMS
        }:
            raise ValueError(f"{path} is not the sealed run of {seed_id}")
        reports[seed_id] = report
        second = folder / f"{seed_id}-regen"
        if (second / "law.json").exists():
            total, differing, largest = count_differences(path.parent, second)
            repeats[seed_id] = {
                "values": total,
                "differing": differing,
                "largest_relative": largest,
            }
    if not reports:
        raise ValueError(f"{folder} holds no finished sealed run")
    shared = ("kind", "commit", "device", "jax", *PLANNED_SIZE, "window")
    settings = [{k: r[k] for k in shared} for r in reports.values()]
    if any(s != settings[0] for s in settings):
        raise ValueError("the sealed runs differ in commit, device or size")
    results = [r for report in reports.values() for r in report["results"]]
    by_system = combine_results(
        results, list(SEALED_SYSTEMS), settings[0]["window"]
    )
    combined = settings[0] | {
        "seeds": list(reports),
        "missing": [name for name in SEALED_IDS if name not in reports],
        "repeats": repeats,
        "combined": by_system,
        "hypotheses": judge_hypotheses(by_system),
    }
    (folder / "combined.json").write_text(json.dumps(combined, indent=1))
    for system, verdicts in combined["combined"].items():
        words = " ".join(f"{k}={v}" for k, v in verdicts.items())
        print(f"{system}: {words}")
    print(f"hypotheses: {combined['hypotheses']}")
    print(f"missing seeds: {combined['missing']}")
    for seed_id, count in repeats.items():
        print(
            f"{seed_id}: {count['differing']} of {count['values']} values "
            "differ between the two runs"
        )
    return combined


def print_scores(scores: dict) -> None:
    """Print the verdicts and the main shares of one system and seed."""
    print(
        f"{scores['system']} {scores['seed_id']}: {scores['seconds']:.0f} s, "
        f"counts {scores['counts']}"
    )
    for horizon, cell in scores["horizons"].items():
        words = " ".join(
            f"{k}={v['verdict']}" for k, v in cell["hypotheses"].items()
        )
        shares = "  ".join(
            f"{side} "
            + " -> ".join(
                f"{cell['statistics'][f'share_{side}_{k}']['estimate']:.2f}"
                for k in ("growth", "gain", "law")
            )
            for side in ("physics", "analog")
        )
        print(
            f"  H={horizon:>3} {words}\n        share {shares}  slope "
            f"{cell['statistics']['slope']['estimate']:.2f}  dropped "
            f"{cell['dropped']}  warned {cell['curvature']['flagged']}",
            flush=True,
        )


def main(argv: list[str] | None = None) -> int:
    """Run the tool and return its exit code."""
    args = parse_arguments(argv)
    set_environment(args.device, "deterministic")
    sys.path.insert(0, str(ROOT))
    from lpcstudy.seeds import SeedRefusal

    if args.combine is not None:
        combine_sealed(args.combine)
        return 0
    lock = None
    if args.device == "gpu" and "LPC_SCREEN_CHILD" not in os.environ:
        lock = take_lock()
        if lock is None:
            print("the GPU is busy: another run holds the lock")
            return EXIT_BUSY
    try:
        if args.repeat:
            options = ["--device", args.device, "--systems", *args.systems]
            options += ["--seeds", *args.seeds]
            for name in PLANNED_SIZE:
                options += [f"--{name}", str(getattr(args, name))]
            return repeat_tool(Path(__file__), options, args.out, args.repeat)
        run_seeds(args)
    except SeedRefusal as refusal:
        print(f"refused: {refusal}")
        return 2
    finally:
        if lock is not None:
            lock.close()
    return 0


if __name__ == "__main__":
    sys.exit(main())
