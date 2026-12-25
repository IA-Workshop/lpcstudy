"""Run a fast screen of the local predictability conditions.

A screen is exploratory. It uses development seeds, it takes minutes, and its
numbers are never study results. ``lpcstudy/screens/conditions.py`` describes
what it measures and the arithmetic modes.

Usage::

    python3 tools/screen.py --device gpu --out runs/dev/screen
    python3 tools/screen.py --device gpu --repeat 5 --out runs/dev/repeat

The first form scores each system and seed, and writes ``screen.json`` and the
arrays for each state (``<system>_<seed>.npz``).

``--study budget`` runs the test of ``lpcstudy/screens/error_budget.py``
instead. It splits the error of the physics forecaster between its start state
and its equations, for exact and for wrong equations, in double precision.

The second form is the *repeatability check*. It runs the same screen, and the
training of one state-estimator network, in N new processes without a
compilation cache. Thus XLA compiles, and tunes, each run again. Then it
compares all values bit for bit. The exit code is 0 only if none differs.
``--xla default`` leaves the determinism flags out, to show their effect.

Flags. XLA tunes GPU kernels by timing them, so two compilations can choose
kernels that round differently. ``--xla_gpu_autotune_level=0`` stops that, and
``--xla_gpu_exclude_nondeterministic_ops=true`` refuses operations without a
fixed order (https://openxla.org/xla/determinism). jaxlib 0.11.2 accepts both;
an unknown flag stops XLA. On a CPU the tool sets ``kernels.CPU_FLAG``.

The reference orbits are always computed on the CPU in float64. An orbit is
sequential, so a GPU has no advantage there. On the GPU the tool takes the GPU
lock (``LPC_GPU_LOCK``, default ``/tmp/lpcstudy-gpu.lock``) and exits with code
75 if another run holds it.
"""

from __future__ import annotations

import argparse
import fcntl
import json
import os
import subprocess
import sys
import time
from dataclasses import replace
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
GPU_FLAGS = (
    "--xla_gpu_exclude_nondeterministic_ops=true",
    "--xla_gpu_autotune_level=0",
)
# The value of lpc.alignment.kernels.CPU_FLAG. The tool must set it before the
# first import of jax, so it cannot read it from there. A test compares them.
CPU_FLAG = "--xla_cpu_experimental_ynn_fusion_type="
EXIT_BUSY = 75


def parse_arguments(argv: list[str] | None = None) -> argparse.Namespace:
    """Read the command line."""
    parser = argparse.ArgumentParser(
        description=__doc__.split("\n\n")[0],
    )
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--device", choices=("cpu", "gpu"), default="cpu")
    parser.add_argument(
        "--systems", nargs="+", default=["lorenz63", "rossler", "chua"]
    )
    parser.add_argument("--seeds", nargs="+", default=["DEV-0"])
    parser.add_argument(
        "--study", choices=("conditions", "budget"), default="conditions"
    )
    parser.add_argument(
        "--wrong",
        type=float,
        default=0.05,
        help="relative size of the errors of the equations (budget)",
    )
    parser.add_argument("--precision", choices=("double", "single", "paired"))
    parser.add_argument("--noise", type=float, default=0.01)
    parser.add_argument("--states", type=int, default=600)
    parser.add_argument("--draws", type=int, default=16)
    parser.add_argument("--library", type=int, default=10_000)
    parser.add_argument(
        "--xla", choices=("deterministic", "default"), default="deterministic"
    )
    parser.add_argument("--repeat", type=int, default=0, metavar="N")
    parser.add_argument(
        "--network", action="store_true", help=argparse.SUPPRESS
    )
    args = parser.parse_args(argv)
    if args.repeat == 1 or args.repeat < 0:
        parser.error("--repeat needs at least 2 runs")
    if args.precision is None:
        args.precision = "double" if args.study == "budget" else "paired"
    if args.study == "budget" and args.precision != "double":
        parser.error("--study budget needs --precision double")
    if args.states < 10:
        parser.error("--states must be at least 10")
    return args


def set_environment(device: str, xla: str) -> None:
    """Set the JAX platform and the XLA flags, before the import of jax."""
    os.environ["JAX_PLATFORMS"] = "cuda,cpu" if device == "gpu" else "cpu"
    os.environ.setdefault("XLA_PYTHON_CLIENT_PREALLOCATE", "false")
    flags = [CPU_FLAG]
    if device == "gpu" and xla == "deterministic":
        flags += GPU_FLAGS
    present = os.environ.get("XLA_FLAGS", "").split()
    os.environ["XLA_FLAGS"] = " ".join(
        present + [f for f in flags if f not in present]
    )


def take_lock():
    """Take the GPU lock and return its open file, or None if it is held."""
    path = os.environ.get("LPC_GPU_LOCK", "/tmp/lpcstudy-gpu.lock")
    handle = open(path, "a")
    try:
        fcntl.flock(handle, fcntl.LOCK_EX | fcntl.LOCK_NB)
    except BlockingIOError:
        handle.close()
        return None
    return handle


def development_seed(seed_id: str) -> int:
    """Return the value of a development seed that a screen may use.

    Raises
    ------
    SeedRefusal
        If the ID is not a registered ``DEV-n``, or if it is a held-out seed
        of RQ5.
    """
    from lpcstudy.seeds import (
        HELD_OUT_IDS,
        SeedRefusal,
        load_registry,
        resolve_dev_seed,
    )

    if seed_id in HELD_OUT_IDS:
        raise SeedRefusal(f"{seed_id} is held out for RQ5")
    registry = load_registry(ROOT / "seeds" / "development_seeds.json")
    return resolve_dev_seed(seed_id, registry)


def refuse_unscreened(systems: list[str]) -> None:
    """Refuse the systems that are kept for the sealed run of version 4.

    Raises
    ------
    ValueError
        If a system is in ``catalog.UNSCREENED_SYSTEMS``.
    """
    from lpcstudy.systems.catalog import UNSCREENED_SYSTEMS

    kept = [name for name in systems if name in UNSCREENED_SYSTEMS]
    if kept:
        raise ValueError(f"{kept} must stay unseen until the sealed run")


def run_screen(args: argparse.Namespace) -> dict:
    """Screen each system and seed in this process and write the results."""
    import jax
    import numpy as np

    from lpcstudy.config import FULL
    from lpc.randomness import make_rng
    from lpcstudy.data.build import build_context
    from lpcstudy.screens.error_budget import screen_budget
    from lpc.state.network import train_mlp
    from lpc.alignment.arithmetic import ScreenSettings
    from lpcstudy.screens.conditions import screen_system
    from lpcstudy.progress import follow, show_progress
    from lpcstudy.seeds import with_seed

    show_progress()
    refuse_unscreened(args.systems)
    settings = ScreenSettings(
        noise=args.noise,
        library=args.library,
        draws=args.draws,
        precision=args.precision,
    )
    seeds = {name: development_seed(name) for name in args.seeds}
    base = replace(
        FULL,
        name="screen",
        library_sizes=(args.library,),
        n_construction=2,
        n_calibration=2,
        n_test=args.states,
        horizon_max_lyapunov=settings.horizons[-1] / FULL.steps_per_lyapunov,
        estimator_pairs=FULL.estimator_pairs if args.network else 100,
    )
    args.out.mkdir(parents=True, exist_ok=True)
    results = []
    for seed_id, seed in seeds.items():
        config = with_seed(base, seed_id, seed)
        for system in follow(
            args.systems, f"systems of {seed_id}", args.systems
        ):
            with jax.default_device(jax.devices("cpu")[0]):
                ctx = build_context(system, config, args.out)
            start = time.perf_counter()
            if args.study == "budget":
                scores, arrays = screen_budget(
                    ctx, seed, settings, share=args.wrong
                )
            else:
                scores, arrays = screen_system(ctx, seed, settings)
            if args.network:
                width = max(FULL.estimator_widths)
                net = train_mlp(
                    ctx.estimator_inputs,
                    ctx.estimator_targets,
                    width,
                    FULL.estimator_epochs,
                    make_rng(seed, system, "screen-network", width),
                    input_noise=args.noise,
                )
                leaves = jax.tree.leaves(net.params)
                arrays["network"] = np.concatenate(
                    [np.asarray(leaf).ravel() for leaf in leaves]
                )
            scores |= {
                "seed_id": seed_id,
                "seconds": time.perf_counter() - start,
            }
            np.savez(args.out / f"{system}_{seed_id}.npz", **arrays)
            results.append(scores)
            if args.study == "budget":
                print_budget(scores)
            else:
                print_scores(scores)
    report = {
        "kind": "exploratory screen, not a study result",
        "device": str(jax.devices()[0].device_kind),
        "jax": jax.__version__,
        "xla_flags": os.environ["XLA_FLAGS"],
        "noise": args.noise,
        "library": args.library,
        "draws": args.draws,
        "results": results,
    }
    (args.out / "screen.json").write_text(json.dumps(report, indent=1))
    return report


def print_scores(scores: dict) -> None:
    """Print one line for each horizon of one system and seed."""
    print(
        f"{scores['system']} {scores['seed_id']} {scores['precision']}: "
        f"{scores['states']} states, {scores['seconds']:.1f} s, "
        f"{scores['fits_without_step']} of {scores['fits']} fits without a step"
    )
    for horizon, cell in scores["horizons"].items():
        physics, analog = cell["physics"], cell["analog"]
        print(
            f"  H={horizon:>3}  R^2 physics {physics['without']:.3f} -> "
            f"{physics['with_alignment']:.3f}, analog {analog['without']:.3f}"
            f" -> {analog['with_alignment']:.3f}, alignment share "
            f"{physics['shares']['alignment']:.3f}, dropped {cell['dropped']}, "
            f"useful: alignment {cell['alignment_useful']}, "
            f"gain {cell['gain_useful']}, "
            f"curvature {cell['curvature_useful']}",
            flush=True,
        )


def print_budget(scores: dict) -> None:
    """Print one line for each horizon and wrong case."""
    print(
        f"{scores['system']} {scores['seed_id']}: {scores['states']} states, "
        f"{scores['seconds']:.1f} s, fits without a step "
        f"{scores['fits_without_step']} of {scores['fits']} each"
    )
    for horizon, cell in scores["horizons"].items():
        for case in ("parameters", "term"):
            part = cell[case]
            shares, blame = part["shares"], part["blame"]
            print(
                f"  H={horizon:>3} {case:>10}  R^2 start {shares['start']:.3f}"
                f", model {shares['model']:.3f}, both {shares['both']:.3f}; "
                f"blame right: start {blame['start']['right']:.2f} of "
                f"{blame['start']['clear']}, model "
                f"{blame['model']['right']:.2f} of {blame['model']['clear']}; "
                f"visible {part['visible_median']:.2f}; dropped "
                f"{part['dropped']}; passed: size {part['size_passed']}, "
                f"blame {part['blame_passed']}"
            )
        print(
            f"  H={horizon:>3} {'exact':>10}  R^2 start "
            f"{cell['exact']['shares']['start']:.3f}; mimic share of the term "
            f"{cell['term']['mimic_share']:.2f}",
            flush=True,
        )


def count_differences(first: Path, other: Path) -> tuple[int, int, float]:
    """Compare the arrays of two runs bit for bit.

    Returns
    -------
    tuple[int, int, float]
        The number of values, the number that differ, and the largest
        relative difference.

    Raises
    ------
    ValueError
        If the runs do not hold the same arrays.
    """
    import numpy as np

    total = differing = 0
    largest = 0.0
    names = sorted(p.name for p in first.glob("*.npz"))
    if not names or names != sorted(p.name for p in other.glob("*.npz")):
        raise ValueError(f"{first} and {other} do not hold the same files")
    for name in names:
        with np.load(first / name) as a, np.load(other / name) as b:
            if set(a) != set(b):
                raise ValueError(f"{name}: the runs hold different arrays")
            for key in a:
                x, y = a[key], b[key]
                if x.shape != y.shape or x.dtype != y.dtype:
                    raise ValueError(f"{name}/{key}: different shape or type")
                bits = f"u{x.dtype.itemsize}"
                unequal = x.view(bits) != y.view(bits)
                total += x.size
                differing += int(unequal.sum())
                if unequal.any():
                    scale = np.maximum(np.abs(x), np.abs(y))[unequal]
                    gap = np.abs(x - y)[unequal] / np.where(scale, scale, 1.0)
                    largest = max(largest, float(np.max(gap)))
    return total, differing, largest


def run_repeats(args: argparse.Namespace) -> int:
    """Run the screen in new processes and compare each with the first."""
    options = ["--network", "--device", args.device]
    options += ["--systems", *args.systems, "--seeds", *args.seeds]
    for name in (
        "study",
        "wrong",
        "precision",
        "noise",
        "states",
        "draws",
        "library",
        "xla",
    ):
        options += [f"--{name}", str(getattr(args, name))]
    return repeat_tool(Path(__file__), options, args.out, args.repeat)


def repeat_tool(tool: Path, options: list[str], out: Path, repeat: int) -> int:
    """Run a tool in new processes and compare each run with the first.

    Parameters
    ----------
    tool : Path
        The tool. It writes its arrays to the folder that ``--out`` names.
    options : list[str]
        The other options of the tool.
    out : Path
        The folder for the runs ``run1`` to ``run<repeat>``.
    repeat : int
        The number of runs.

    Returns
    -------
    int
        0 if each value is the same bit for bit, or else 1.
    """
    environment = dict(os.environ)
    environment.pop("JAX_COMPILATION_CACHE_DIR", None)
    # The parent holds the GPU lock for all its children.
    environment["LPC_SCREEN_CHILD"] = "1"
    folders = [out / f"run{k}" for k in range(1, repeat + 1)]
    for folder in folders:
        command = [sys.executable, str(tool.resolve()), *options]
        command += ["--out", str(folder)]
        start = time.perf_counter()
        # The progress of the child goes to the error stream.
        print(f"{folder.name} of {repeat} starts", flush=True)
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
    """Run a screen or the repeatability check."""
    args = parse_arguments(argv)
    lock = None
    if args.device == "gpu" and "LPC_SCREEN_CHILD" not in os.environ:
        lock = take_lock()
        if lock is None:
            print("screen.py: the GPU is busy", file=sys.stderr)
            return EXIT_BUSY
    try:
        if args.repeat:
            return run_repeats(args)
        set_environment(args.device, args.xla)
        sys.path.insert(0, str(ROOT))
        from lpcstudy.seeds import SeedRefusal

        try:
            run_screen(args)
        except SeedRefusal as refusal:
            print(f"screen.py: {refusal}", file=sys.stderr)
            return 2
        return 0
    finally:
        if lock is not None:
            lock.close()


if __name__ == "__main__":
    sys.exit(main())
