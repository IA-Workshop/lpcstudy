"""Name the cause of each forecast failure, and check it by a repair.

Usage::

    python3 tools/name_causes.py --device gpu --seeds DEV-0 --out runs/dev/why
    python3 tools/name_causes.py --device gpu --repeat 2 --out runs/dev/repeat
    python3 tools/name_causes.py --device gpu --wrong 0 0.01 0.05 --out DIR
    python3 tools/name_causes.py --states 200 --draws 16 --out DIR

``--noise`` is a fraction of the standard deviation of the signal, and
``--lead`` is the forecast length (30 steps are one Lyapunov time).
With ``--wrong`` the tool tests if the method finds wrong equations (stage 2).
The numbers are the relative errors of the parameters, and the first must be 0.
``--sign-sets`` draws the signs of the parameter errors several times, and
``--terms`` adds cases with a missing term. ``--quieter`` is the noise of the
quieter sensor, relative to the noise of the first (default 0.5).
With ``--windows 1 2 3 4`` as well, it tests how the method chooses the length
of the window of readings (stage 3). The lengths are in delay windows.
``lpcstudy/causes/`` describes the method, the claims and the controls. The
defaults are the size of the planned study. The tool works in float64. For each
system and seed it writes the predictions (``<system>_<seed>_names.npz``) before
it computes a forecast error, and then all arrays (``<system>_<seed>.npz``)
and the scores (``<system>_<seed>.json``). ``<system>_<seed>_states.npz`` has
the true state at each moment, for drawings. ``--resume`` continues a run that
stopped, with the same options: it keeps every finished system.
``causes.json`` holds the verdicts.

The tool accepts development seeds only, and its numbers are never study
results. It refuses the systems that are kept for the sealed run.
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
    development_seed,
    refuse_unscreened,
    repeat_tool,
    set_environment,
    take_lock,
)

ROOT = Path(__file__).resolve().parents[1]
SYSTEMS = ("lorenz63", "rossler", "chua")
SIZES = {"states": 1000, "draws": 200, "pairs": 100_000, "library": 10_000}
DESIGN = ("sign_sets", "terms", "quieter")


def parse_arguments(argv: list[str] | None = None) -> argparse.Namespace:
    """Read the command line."""
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--device", choices=("cpu", "gpu"), default="cpu")
    parser.add_argument("--systems", nargs="+", default=list(SYSTEMS))
    parser.add_argument("--seeds", nargs="+", default=["DEV-0"])
    for name, size in SIZES.items():
        parser.add_argument(f"--{name}", type=int, default=size)
    parser.add_argument("--noise", type=float, default=0.01)
    parser.add_argument("--lead", type=int, default=30, metavar="STEPS")
    parser.add_argument("--wrong", nargs="+", type=float, metavar="LEVEL")
    parser.add_argument("--sign-sets", type=int, default=1, metavar="N")
    parser.add_argument("--terms", type=int, default=0, metavar="N")
    parser.add_argument("--quieter", type=float, default=0.5, metavar="SHARE")
    parser.add_argument("--windows", nargs="+", type=int, metavar="LENGTH")
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--repeat", type=int, metavar="N")
    args = parser.parse_args(argv)
    if args.repeat is not None and args.repeat < 2:
        parser.error("--repeat needs at least 2 runs")
    if args.repeat and args.resume:
        parser.error("--resume cannot continue a --repeat")
    if args.windows and not args.wrong:
        parser.error("--windows needs --wrong")
    return args


def run_seeds(args: argparse.Namespace) -> dict:
    """Run each seed and system, and write the results."""
    import jax

    from lpcstudy.causes.equations import EquationTest
    from lpcstudy.causes.lengths import LengthTest
    from lpcstudy.causes.measure import RepairSizes
    from lpcstudy.causes.run import (
        run_causes,
        run_equations,
        run_lengths,
        score_equations,
    )
    from lpcstudy.cells.study import Study
    from lpcstudy.config import FULL
    from lpcstudy.progress import follow, show_progress
    from lpcstudy.seeds import with_seed

    show_progress()
    refuse_unscreened(args.systems)
    seeds = {name: development_seed(name) for name in args.seeds}
    sizes = RepairSizes(library=args.library, quieter=args.quieter)
    test = None
    if args.wrong:
        test = EquationTest(tuple(args.wrong), args.sign_sets, args.terms)
    lengths = LengthTest(tuple(args.windows)) if args.windows else None
    longest = sizes.library if test else sizes.record
    window = args.lead
    base = replace(
        FULL,
        name="causes",
        library_sizes=tuple(sorted({FULL.core_library, longest})),
        n_construction=2,
        n_calibration=2,
        n_test=args.states,
        n_oracle_draws=args.draws,
        estimator_pairs=args.pairs,
        core_noise=args.noise,
        noise_levels=(args.noise,),
        horizon_max_lyapunov=max(2.0, window / FULL.steps_per_lyapunov),
    )
    args.out.mkdir(parents=True, exist_ok=True)
    results = []
    runs = list(product(seeds, args.systems))
    for seed_id, system in follow(runs, "systems", list(map(" ".join, runs))):
        config = with_seed(base, seed_id, seeds[seed_id])
        study = Study(config, args.out / seed_id)
        start = time.perf_counter()
        stem = f"{system}_{seed_id}"
        done = args.out / f"{stem}.npz"
        stored = done.with_suffix(".json")
        if args.resume and stored.exists():
            print(f"{system} {seed_id}: kept", flush=True)
            results.append(json.loads(stored.read_text()))
            continue
        if args.resume and done.exists() and test and not lengths:
            # An earlier version stored the arrays, but not the scores.
            print(f"{system} {seed_id}: kept, scored from its arrays")
            with np.load(done) as arrays:
                scores = score_equations(study, system, dict(arrays), test)
            scores |= {"seed_id": seed_id, "seconds": 0.0}
            stored.write_text(json.dumps(scores, indent=1))
            results.append(scores)
            print_scores(scores)
            continue
        # The orbit is built on the CPU, as in tools/screen.py.
        with jax.default_device(jax.devices("cpu")[0]):
            context = study.context(system)
        moments = context.split_indices["test"]
        np.savez(
            args.out / f"{stem}_states.npz",
            time=moments,
            state=context.eval_states[moments],
        )
        names = args.out / f"{stem}_names.npz"
        if lengths:
            scores, arrays = run_lengths(
                study, system, window, names, test, lengths, sizes
            )
        elif test:
            scores, arrays = run_equations(
                study, system, window, names, test, sizes
            )
        else:
            scores, arrays = run_causes(study, system, window, names, sizes)
        np.savez(done, **arrays)
        scores |= {
            "seed_id": seed_id,
            "seconds": time.perf_counter() - start,
        }
        stored.write_text(json.dumps(scores, indent=1))
        results.append(scores)
        print_scores(scores)
    report = {
        "kind": "development run of a draft method, not a study result",
        "device": str(jax.devices()[0].device_kind),
        "jax": jax.__version__,
        **{name: getattr(args, name) for name in SIZES},
        "horizon": window,
        "noise": args.noise,
        "wrong": args.wrong,
        "windows": args.windows,
        **{name: getattr(args, name) for name in DESIGN},
        "results": results,
    }
    (args.out / "causes.json").write_text(json.dumps(report, indent=1))
    return report


def print_scores(scores: dict) -> None:
    """Print the verdicts of one system and seed."""
    print(
        f"{scores['system']} {scores['seed_id']}: {scores['seconds']:.0f} s, "
        f"counts {scores['counts']}"
    )
    if any(scores.get("unnamed", [])):
        print(f"  moments without a prediction by case: {scores['unnamed']}")
    for name, cell in scores["claims"].items():
        # A claim with several parts shows the main one. The names part of
        # ``never_worse`` has the interval of ``two_step_names``.
        parts = ("accuracy", "against_longest", "error")
        part = next((cell[key] for key in parts if key in cell), cell)
        low, high = part["interval"]
        print(
            f"  {name:18} {cell['verdict']:12} {part['estimate']:+.3f} "
            f"[{low:+.3f}, {high:+.3f}]"
            + (
                f" answered {cell['answered']:.2f}"
                if "answered" in cell
                else ""
            ),
            flush=True,
        )
    print_groups(scores["claims"].get("wrong_equations", {}).get("groups", {}))
    print_baselines(scores.get("baselines", {}))


def print_groups(groups: dict) -> None:
    """Print the accuracy of the names and of both opponents by group."""
    for kind, cell in groups.items():
        for label, part in (
            (kind, cell),
            ("  worst quarter", cell.get("worst")),
        ):
            if part and part.get("accuracy") is not None:
                print(
                    f"  {label:18} right {part['accuracy']:.2f}, one name "
                    f"{part['best_single']:.2f}, two-step "
                    f"{part['two_step']:.2f}",
                    flush=True,
                )


def print_baselines(table: dict) -> None:
    """Print the scores of the earlier methods, one line for each."""
    for question, methods in table.items():
        for name, values in methods.items():
            shown = " ".join(
                "none" if v is None else f"{v:.2f}" for v in values
            )
            print(f"  {question} {name:12} {shown}", flush=True)


def main(argv: list[str] | None = None) -> int:
    """Run the tool and return its exit code."""
    args = parse_arguments(argv)
    set_environment(args.device, "deterministic")
    sys.path.insert(0, str(ROOT))
    from lpcstudy.seeds import SeedRefusal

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
            for name in SIZES:
                options += [f"--{name}", str(getattr(args, name))]
            options += ["--noise", str(args.noise), "--lead", str(args.lead)]
            for name in DESIGN:
                options += [f"--{name.replace('_', '-')}"]
                options += [str(getattr(args, name))]
            if args.wrong:
                options += ["--wrong", *map(str, args.wrong)]
            if args.windows:
                options += ["--windows", *map(str, args.windows)]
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
