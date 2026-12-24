"""Test the error law of methods version 4 on development seeds.

Usage::

    python3 tools/error_law.py --device gpu --seeds DEV-0 --out runs/dev/law
    python3 tools/error_law.py --states 200 --draws 20 --pairs 5000 --out DIR

``lpcstudy/error_law.py`` describes the law and the hypotheses G1 to G6. The
defaults are the size of the planned study. The tool uses the forecasters of
the study in float64, and writes ``law.json`` and the arrays for each state
(``<system>_<seed>.npz``).

Version 4 is a draft. The tool accepts development seeds only, and its numbers
are never study results. It refuses the systems that are kept for the sealed
run.
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from dataclasses import replace
from pathlib import Path

import numpy as np

from screen import (
    EXIT_BUSY,
    development_seed,
    refuse_unscreened,
    set_environment,
    take_lock,
)

ROOT = Path(__file__).resolve().parents[1]


def parse_arguments(argv: list[str] | None = None) -> argparse.Namespace:
    """Read the command line."""
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--device", choices=("cpu", "gpu"), default="cpu")
    parser.add_argument(
        "--systems", nargs="+", default=["lorenz63", "rossler", "chua"]
    )
    parser.add_argument("--seeds", nargs="+", default=["DEV-0"])
    parser.add_argument("--states", type=int, default=1000)
    parser.add_argument("--draws", type=int, default=200)
    parser.add_argument("--pairs", type=int, default=100_000)
    return parser.parse_args(argv)


def run_seeds(args: argparse.Namespace) -> dict:
    """Run each seed and system, and write the results."""
    import jax

    from lpcstudy.config import FULL
    from lpcstudy.error_law import CRITERIA, combine_seeds, run_law
    from lpcstudy.pipeline import Study
    from lpcstudy.seeds import with_seed

    refuse_unscreened(args.systems)
    seeds = {name: development_seed(name) for name in args.seeds}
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
    for seed_id, seed in seeds.items():
        study = Study(with_seed(base, seed_id, seed), args.out / seed_id)
        for system in args.systems:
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
    combined = {
        system: {
            name: combine_seeds(
                r["horizons"][str(window)]["hypotheses"][name]["verdict"]
                for r in results
                if r["system"] == system
            )
            for name in CRITERIA
        }
        for system in args.systems
    }
    report = {
        "kind": "development run of a draft method, not a study result",
        "device": str(jax.devices()[0].device_kind),
        "jax": jax.__version__,
        "states": args.states,
        "draws": args.draws,
        "pairs": args.pairs,
        "results": results,
        "combined": combined,
    }
    (args.out / "law.json").write_text(json.dumps(report, indent=1))
    return report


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

    lock = None
    if args.device == "gpu":
        lock = take_lock()
        if lock is None:
            print("the GPU is busy: another run holds the lock")
            return EXIT_BUSY
    try:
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
