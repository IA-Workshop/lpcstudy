"""Fit and score the NGRC benchmark, with the rollouts on the GPU.

The next-generation reservoir computing (NGRC) forecaster is the benchmark of
the hybrid. For each system and seed, this tool chooses the ridge penalty on
the tuning origins, then forecasts the test origins. An *origin* is a pair
(test state, noise draw). The rules are those of ``lpcstudy/rq5/ngrc_stage.py``.
The arithmetic is float64. The tool uses development seeds only.

Usage::

    python3 tools/ngrc.py --device gpu --check --out runs/dev/ngrc

The tool writes ``ngrc.json`` and the clipped test errors of each system and
seed (``<system>_<seed>.npz``).

``--check`` compares the rollouts with those of the NumPy code ``ngrc.rollout``,
on evenly spaced tuning origins and for every penalty. The exit code is 0 only
if all of these are true:

* No single step differs by more than its rounding bound
  (``ngrc_rollout.step_ratio`` is at most 1).
* The relative difference of each selection loss is at most 1e-6. A loss
  difference that small has no effect on a reported number.
* Both codes exclude the same penalties and choose the same one.

``--repeat N`` runs the tool in N new processes and compares the test errors and
the losses bit for bit, as ``tools/screen.py`` does. It uses the same XLA flags
and the same GPU lock (exit code 75 if the GPU is busy).
"""

from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
import time
from dataclasses import replace
from pathlib import Path

from screen import (
    EXIT_BUSY,
    ROOT,
    count_differences,
    development_seed,
    set_environment,
    take_lock,
)

LOSS_TOLERANCE = 1e-6
"""Largest relative difference of a selection loss in ``--check``."""
CHILD_KEY = "LPC_NGRC_CHILD"
"""Environment variable that tells a child that its parent holds the lock."""


def parse_arguments(argv: list[str] | None = None) -> argparse.Namespace:
    """Read the command line."""
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--device", choices=("cpu", "gpu"), default="cpu")
    parser.add_argument(
        "--systems", nargs="+", default=["lorenz63", "rossler", "chua"]
    )
    parser.add_argument("--seeds", nargs="+", default=["DEV-0"])
    parser.add_argument(
        "--tuning", type=int, default=3000, help="number of tuning states"
    )
    parser.add_argument(
        "--states", type=int, default=1000, help="number of test states"
    )
    parser.add_argument("--check", action="store_true")
    parser.add_argument(
        "--check-origins", type=int, default=200, help="origins of --check"
    )
    parser.add_argument("--repeat", type=int, default=0, metavar="N")
    args = parser.parse_args(argv)
    if args.repeat == 1 or args.repeat < 0:
        parser.error("--repeat needs at least 2 runs")
    if args.tuning < 3 or args.states < 1 or args.check_origins < 1:
        parser.error("--tuning, --states or --check-origins is too small")
    return args


def check_rollout(config, data, count: int) -> dict:
    """Compare the device rollouts with ``ngrc.rollout`` for each penalty.

    Parameters
    ----------
    config : NgrcConfig
        Structure.
    data : tuning.TuneData
        Tuning data. The comparison uses ``count`` evenly spaced origins.
    count : int
        Number of origins.

    Returns
    -------
    dict
        The largest step ratio, the steps left out of it, the largest
        relative loss difference, the two choices, and ``passed``.
    """
    import numpy as np

    from lpcstudy.rq5 import ngrc_stage, tuning
    from lpcstudy.rq5.ngrc import fit_ridge, rollout
    from lpcstudy.rq5.ngrc_rollout import rollout_device, step_ratio

    states, draws, width = data.windows.shape
    picks = np.linspace(0, states * draws - 1, min(count, states * draws))
    row, draw = np.divmod(picks.round().astype(int), draws)
    small = replace(
        data, windows=data.windows[row, draw][:, None], future=data.future[row]
    )
    grid = tuning.ALPHA_GRID
    device = ngrc_stage._score(config, small, grid, rollout_device)
    host = ngrc_stage._score(config, small, grid, rollout)
    center = data.center if config.odd_only else None
    ratios, skipped = [], 0
    windows = small.windows[:, 0]
    for model in fit_ridge(config, data.series, grid, center=center):
        path = rollout_device(model, windows, tuning.H_ROLL)
        ratio, left_out = step_ratio(model, windows, path)
        ratios.append(ratio)
        skipped += left_out
    gaps = [abs(a["loss"] / b["loss"] - 1.0) for a, b in zip(device, host)]
    same = [a["excluded"] == b["excluded"] for a, b in zip(device, host)]
    choices = [ngrc_stage.pick_alpha(rows)["alpha"] for rows in (device, host)]
    return {
        "origins": len(row),
        "step_ratio": max(ratios),
        "steps_left_out": skipped,
        "steps": len(row) * tuning.H_ROLL * len(grid),
        "loss_gap": max(gaps),
        "same_exclusions": all(same),
        "choices": choices,
        "passed": bool(
            max(ratios) <= 1.0
            and max(gaps) <= LOSS_TOLERANCE
            and all(same)
            and choices[0] == choices[1]
        ),
    }


def run_benchmark(args: argparse.Namespace) -> bool:
    """Run each system and seed, and return True if every check passed."""
    import jax
    import numpy as np

    from lpcstudy.config import FULL
    from lpcstudy.cells.study import Study
    from lpcstudy.rq5 import ngrc_stage, tuning
    from lpcstudy.rq5.ngrc import fit_ridge
    from lpcstudy.rq5.ngrc_rollout import rollout_device
    from lpcstudy.rq5.origins import build_origins
    from lpcstudy.rq5.spec import CellSpec
    from lpcstudy.seeds import with_seed

    seeds = {name: development_seed(name) for name in args.seeds}
    noise, size = ngrc_stage.BASE_NOISE, ngrc_stage.BASE_SIZE
    base = replace(
        FULL,
        name="ngrc",
        library_sizes=(size,),
        n_construction=args.tuning - args.tuning // 3,
        n_calibration=args.tuning // 3,
        n_test=args.states,
        estimator_pairs=100,
    )
    args.out.mkdir(parents=True, exist_ok=True)
    results = []
    for seed_id, seed in seeds.items():
        study = Study(with_seed(base, seed_id, seed), args.out / "scratch")
        for system in args.systems:
            with jax.default_device(jax.devices("cpu")[0]):
                ctx = study.context(system)
                data = tuning.build_data(
                    study, system, ctx.embed_dim, noise, size, seed_id
                )
                origins = build_origins(
                    study,
                    ctx,
                    "test",
                    noise,
                    data.windows.shape[1],
                    seed_id=seed_id,
                )
            config = ngrc_stage.load_structure(
                system, CellSpec(system, noise, size)
            )
            start = time.perf_counter()
            chosen, rows, extension = ngrc_stage.choose_penalty(
                config, data, rollout_device
            )
            final = replace(config, alpha=float(chosen["alpha"]))
            center = data.center if final.odd_only else None
            model = fit_ridge(final, data.series, center=center)[0]
            steps = min(ngrc_stage.H_STORE, study.config.horizon_max)
            path = rollout_device(model, origins.windows, steps)
            errors, counts = ngrc_stage.clipped_errors(
                path, origins.future_clean[:, None, :steps]
            )
            result = {
                "system": system,
                "seed_id": seed_id,
                "alpha": final.alpha,
                "alpha_extension": extension,
                "loss": float(chosen["loss"]),
                "penalties": rows,
                "counts": counts,
                "test_steps": steps,
                "seconds": time.perf_counter() - start,
            }
            np.savez(
                args.out / f"{system}_{seed_id}.npz",
                errors=errors,
                losses=np.array([row["loss"] for row in rows]),
            )
            print(
                f"{system} {seed_id}: penalty {final.alpha:.0e}, loss "
                f"{result['loss']:.4f}, {counts['clipped']} clipped, "
                f"{counts['nonfinite']} not finite, "
                f"{result['seconds']:.1f} s",
                flush=True,
            )
            if args.check:
                result["check"] = check_rollout(
                    config, data, args.check_origins
                )
                print_check(result["check"])
            results.append(result)
    report = {
        "kind": "development run, not a study result",
        "device": str(jax.devices()[0].device_kind),
        "jax": jax.__version__,
        "xla_flags": os.environ["XLA_FLAGS"],
        "noise": noise,
        "library": size,
        "results": results,
    }
    (args.out / "ngrc.json").write_text(json.dumps(report, indent=1))
    return all(r["check"]["passed"] for r in results if "check" in r)


def print_check(check: dict) -> None:
    """Print the result of ``check_rollout`` on one line."""
    print(
        f"  {'PASS' if check['passed'] else 'FAIL'}: largest step difference "
        f"{check['step_ratio']:.2g} of its rounding bound "
        f"({check['steps_left_out']} of {check['steps']} steps left out), "
        f"largest relative loss difference {check['loss_gap']:.1e}, "
        f"penalties {check['choices'][0]:.0e} and {check['choices'][1]:.0e}",
        flush=True,
    )


def run_repeats(args: argparse.Namespace) -> int:
    """Run the tool in new processes and compare each with the first."""
    environment = dict(os.environ)
    environment.pop("JAX_COMPILATION_CACHE_DIR", None)
    environment[CHILD_KEY] = "1"
    folders = [args.out / f"run{k}" for k in range(1, args.repeat + 1)]
    for folder in folders:
        command = [sys.executable, str(Path(__file__).resolve())]
        command += ["--out", str(folder), "--device", args.device]
        command += ["--systems", *args.systems, "--seeds", *args.seeds]
        command += ["--tuning", str(args.tuning), "--states", str(args.states)]
        start = time.perf_counter()
        subprocess.run(
            command, env=environment, check=True, stdout=subprocess.DEVNULL
        )
        print(f"{folder.name}: {time.perf_counter() - start:.0f} s", flush=True)
    failed = 0
    for folder in folders[1:]:
        total, differing, largest = count_differences(folders[0], folder)
        failed += differing > 0
        print(
            f"run1 against {folder.name}: {differing} of {total} values "
            f"differ (largest relative difference {largest:.1e})"
        )
    print("REPEATABLE" if not failed else "NOT REPEATABLE")
    return int(failed > 0)


def main(argv: list[str] | None = None) -> int:
    """Run the benchmark, its check, or the repeatability check."""
    args = parse_arguments(argv)
    lock = None
    if args.device == "gpu" and CHILD_KEY not in os.environ:
        lock = take_lock()
        if lock is None:
            print("ngrc.py: the GPU is busy", file=sys.stderr)
            return EXIT_BUSY
    try:
        status = 0
        if args.check or not args.repeat:
            set_environment(args.device, "deterministic")
            sys.path.insert(0, str(ROOT))
            from lpcstudy.seeds import SeedRefusal

            try:
                status = int(not run_benchmark(args))
            except SeedRefusal as refusal:
                print(f"ngrc.py: {refusal}", file=sys.stderr)
                return 2
        if args.repeat:
            status = run_repeats(args) or status
        return status
    finally:
        if lock is not None:
            lock.close()


if __name__ == "__main__":
    sys.exit(main())
