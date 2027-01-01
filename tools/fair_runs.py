"""Run everything that the science fair and the website need, in order.

Usage::

    python3 tools/fair_runs.py --list
    python3 tools/fair_runs.py --smoke
    python3 tools/fair_runs.py

The rules are in ``docs/agent/notes/2027-01-01-fair-runs-rules.md``. To
continue after a stop, give the same command again: the tool keeps each stage
that is finished. It shows the output of each stage and also stores it under
``logs/``. A stage that fails stops only the stages that need it.
``--smoke`` does a very small version of the stages on the CPU, with the used
seed DEV-0. Of the pendulum it only downloads the films, because those stages
have one size. ``--stages`` selects stages by name.

Each tool takes the GPU lock itself. If another run holds the lock, this tool
stops with exit code 75. If ``jobpool`` is on the path, each stage takes its
CPU slots from it.
"""

from __future__ import annotations

import argparse
import json
import os
import shutil
import subprocess
import sys
import time
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path

from screen import EXIT_BUSY, take_lock

ROOT = Path(__file__).resolve().parents[1]
SEEDS = ("DEV-23", "DEV-24", "DEV-25", "DEV-26", "DEV-27")
SMOKE_SEED = "DEV-0"
SMOKE_SIZES = "--states 60 --draws 4 --pairs 2000 --library 1000".split()
SMOKE_LAW = "--states 60 --draws 4 --pairs 2000".split()
POLL_SECONDS = 20.0


@dataclass(frozen=True)
class Stage:
    """Describe one step of the set."""

    name: str
    title: str
    command: tuple[str, ...]
    """Arguments after the interpreter, or after ``bash`` for a preset."""

    result: Path
    """File that exists when the stage is finished."""

    minutes: int
    """Expected time on the owner's PC."""

    needs: tuple[str, ...] = ()
    """Names of the stages that must be finished first."""

    preset: bool = False
    """True for a run of ``tools/run_preset.sh``, which works in the
    background and takes its own CPU slots."""


def plan_stages(out: Path, smoke: bool, device: str) -> list[Stage]:
    """Return all stages in order.

    The check of the corrected rule comes first, because its result decides
    how the later names are scored. The smoke version uses ``DEV-0`` only, so
    it touches no unused seed.
    """
    seeds = (SMOKE_SEED,) if smoke else SEEDS
    sizes = tuple(SMOKE_SIZES) if smoke else ()
    cautious = out / "cautious" if smoke else ROOT / "runs/dev/cautious"
    terms = "1" if smoke else "12"
    common = ("--device", device, *sizes)

    def naming(folder: Path, *options: str) -> tuple[str, ...]:
        """Return the command of one run of the cause names."""
        tool = ("tools/name_causes.py", "--out", str(folder), "--resume")
        return (*tool, *common, *options)

    wrong = ("--wrong", "0", "0.01", "0.05")
    wrong += ("--sign-sets", "1" if smoke else "3")
    wrong += ("--terms", "1" if smoke else "3")
    first = (SMOKE_SEED,) if smoke else ("DEV-21", "DEV-22")
    stages = [
        Stage(
            "cautious",
            "check of the corrected naming rule",
            naming(
                cautious,
                *("--wrong", "0", "0.01", "--sign-sets", "1" if smoke else "3"),
                *("--terms", terms, "--seeds", *first),
            ),
            cautious / "causes.json",
            95,
        ),
        Stage(
            "rule",
            "choice of the naming rule",
            (
                "tools/cautious_names.py",
                str(cautious),
                *("--out", str(cautious / "cautious.json")),
            ),
            cautious / "cautious.json",
            1,
            ("cautious",),
        ),
    ]
    for lead, label, title in (
        (30, "", "1 Lyapunov time"),
        (75, "-long", "2.5 Lyapunov times"),
    ):
        names, other = out / f"names{label}", out / f"names-wrong{label}"
        ahead = ("--lead", str(lead), "--seeds", *seeds)
        stages += [
            Stage(
                names.name,
                f"cause names with right equations, {title}",
                naming(names, *ahead),
                names / "causes.json",
                25,
            ),
            Stage(
                other.name,
                f"cause names with wrong equations, {title}",
                naming(other, *wrong, *ahead),
                other / "causes.json",
                185,
            ),
        ]
    law = ("tools/error_law.py", "--out", str(out / "law"), "--device", device)
    law += ("--seeds", *seeds, "--systems", "lorenz63", "rossler", "chua")
    long = stages[4:]
    stages = stages[:4] + [
        Stage(
            "law",
            "law for the size of the errors",
            (*law, *(SMOKE_LAW if smoke else ())),
            out / "law/law.json",
            20,
        ),
        *plan_pendulum(out / "pendulum")[: 1 if smoke else None],
        *(plan_study(out / "study", seed, smoke) for seed in seeds),
        *long,
    ]
    return stages


def plan_pendulum(out: Path) -> list[Stage]:
    """Return the stages of the real pendulum. Only open launches are used."""
    data = str(out / "data")
    return [
        Stage(
            "pendulum-data",
            "download of the films",
            ("tools/fetch_pendulum.py", data),
            out / "data/20.csv",
            1,
        ),
        Stage(
            "pendulum-practice",
            "forecasts of the 14 open launches",
            (
                "tools/pendulum_test.py",
                *("--data", data, "--out", str(out / "practice")),
            ),
            out / "practice/pendulum.json",
            5,
            ("pendulum-data",),
        ),
        Stage(
            "pendulum-causes",
            "cause names of the 14 open launches",
            (
                "tools/pendulum_causes.py",
                *("--data", data, "--practice", str(out / "practice")),
                *("--out", str(out / "causes"), "--resume"),
            ),
            out / "causes/causes.json",
            12,
            ("pendulum-practice",),
        ),
    ]


def plan_study(out: Path, seed: str, smoke: bool) -> Stage:
    """Return the original study, with its four conditions, on one seed."""
    preset = "smoke" if smoke else "full"
    return Stage(
        f"study-{seed}",
        f"original study with the four conditions, {seed}",
        ("tools/run_preset.sh", preset, seed, str(out / seed)),
        out / seed / preset / "run.meta.json",
        46,
        preset=True,
    )


def is_finished(stage: Stage) -> bool:
    """Return True if the stage has its result.

    A preset writes its record at the start, so its exit code must be 0.
    """
    if not stage.result.exists():
        return False
    if stage.preset:
        return json.loads(stage.result.read_text())["exit_code"] == 0
    return True


def set_aside(stage: Stage) -> None:
    """Rename what a stopped run left behind and would block a new one.

    ``name_causes.py`` never overwrites its predictions, and ``run_preset.sh``
    never overwrites its record. Nothing is deleted.
    """
    folder = stage.result.parent
    if stage.preset:
        if stage.result.exists():
            move_away(folder.parent)
    elif stage.command[0].endswith("name_causes.py"):
        for path in folder.glob("*_names.npz"):
            stem = path.name.removesuffix("_names.npz")
            if not (folder / f"{stem}.npz").exists():
                move_away(path)


def move_away(path: Path) -> None:
    """Rename a file or a folder to the first free ``.stopped-<k>``."""
    k = 1
    while (new := path.with_name(f"{path.name}.stopped-{k}")).exists():
        k += 1
    path.rename(new)
    print(f"  kept as {new.name}: the output of a run that stopped")


def choose_prefix(stage: Stage) -> list[str]:
    """Return the job pool command, if this computer has one."""
    wanted = os.environ.get("LPC_JOBPOOL", "1") != "0"
    if stage.preset or not wanted or os.environ.get("JOBPOOL_HELD"):
        return []
    if shutil.which("jobpool") is None:
        return []
    return [
        "jobpool",
        "run",
        "--cpus",
        os.environ.get("LPC_THREADS", "4"),
        "--",
    ]


def run_command(stage: Stage, log: Path) -> int:
    """Run one stage, show and store its output, and return the exit code."""
    start = [sys.executable, "-u"]
    environment = dict(os.environ)
    if stage.preset:
        start = ["bash"]
        environment.setdefault("LPC_PYTHON", sys.executable)
    elif "--device" not in stage.command:
        # These stages take no GPU lock, so they must not see the GPU.
        environment["JAX_PLATFORMS"] = "cpu"
    command = [*choose_prefix(stage), *start, *stage.command]
    with log.open("a") as stored:
        stored.write(f"$ {' '.join(command)}\n")
        with subprocess.Popen(
            command,
            cwd=ROOT,
            env=environment,
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
            text=True,
        ) as process:
            for line in process.stdout:
                print(f"  {line}", end="", flush=True)
                stored.write(line)
                stored.flush()
    return process.returncode


def wait_for_preset(stage: Stage) -> int:
    """Show the log of a run in the background until it ends.

    Returns
    -------
    int
        The exit code of the run, or 1 if it ended without one.
    """
    console, shown = stage.result.with_name("console.log"), 0
    while True:
        record = json.loads(stage.result.read_text())
        if console.exists():
            text = console.read_text(errors="replace")
            print(text[shown:], end="", flush=True)
            shown = len(text)
        if record["exit_code"] is not None:
            return int(record["exit_code"])
        if not is_alive(record["pid"]):
            # The run can end between the two reads.
            record = json.loads(stage.result.read_text())
            return 1 if record["exit_code"] is None else record["exit_code"]
        time.sleep(POLL_SECONDS)


def is_alive(pid: int) -> bool:
    """Return True if a process with this number runs."""
    try:
        os.kill(pid, 0)
    except ProcessLookupError:
        return False
    except PermissionError:
        return True
    return True


def needs_gpu(stage: Stage) -> bool:
    """Return True if the stage takes the GPU lock."""
    return "gpu" in stage.command or "full" in stage.command


def is_gpu_busy() -> bool:
    """Return True if another run holds the GPU lock at this moment.

    The check comes before ``set_aside``, which must not touch the files of a
    run that still works.
    """
    lock = take_lock()
    if lock is None:
        return True
    lock.close()
    return False


def run_stage(stage: Stage, log: Path) -> int:
    """Start or continue one stage and return its exit code."""
    if stage.preset and stage.result.exists():
        record = json.loads(stage.result.read_text())
        if record["exit_code"] is None and is_alive(record["pid"]):
            print("  this run still works in the background")
            return wait_for_preset(stage)
    if needs_gpu(stage) and is_gpu_busy():
        return EXIT_BUSY
    set_aside(stage)
    code = run_command(stage, log)
    if code == 0 and stage.preset:
        code = wait_for_preset(stage)
    if code == 0 and not is_finished(stage):
        print(f"  no result in {stage.result}")
        return 1
    return code


def read_commit() -> tuple[str, bool]:
    """Return the commit of the code, and True if a tracked file changed."""

    def git(*options: str) -> str:
        """Return the output of a git command."""
        return subprocess.run(
            ["git", *options],
            cwd=ROOT,
            capture_output=True,
            text=True,
            check=True,
        ).stdout.strip()

    changed = git("status", "--porcelain", "--untracked-files=no")
    return git("rev-parse", "HEAD"), bool(changed)


def run_all(
    stages: list[Stage], out: Path, commit: str, run: Callable = run_stage
) -> int:
    """Run the stages that are not finished, and record each one.

    Returns
    -------
    int
        0 if all stages are finished, 75 if the GPU is busy, otherwise 1.
    """
    (out / "logs").mkdir(parents=True, exist_ok=True)
    record = out / "stages.jsonl"
    done = {stage.name for stage in stages if is_finished(stage)}
    failed = []
    for k, stage in enumerate(stages, 1):
        left = sum(s.minutes for s in stages[k - 1 :] if s.name not in done)
        head = f"[{k}/{len(stages)}] {stage.name}: {stage.title}"
        if stage.name in done:
            print(f"{head}: finished before", flush=True)
            continue
        missing = [
            name
            for name in stage.needs
            if name not in done and any(s.name == name for s in stages)
        ]
        if missing:
            print(f"{head}: left out, it needs {', '.join(missing)}")
            failed.append(stage.name)
            continue
        print(
            f"{head}: about {stage.minutes} min, "
            f"{left / 60:.1f} h for all that is left",
            flush=True,
        )
        start = time.time()
        code = run(stage, out / "logs" / f"{stage.name}.log")
        entry = {
            "stage": stage.name,
            "commit": commit,
            "start": start,
            "seconds": time.time() - start,
            "exit_code": code,
            "command": stage.command,
        }
        with record.open("a") as stored:
            stored.write(json.dumps(entry) + "\n")
        if code == EXIT_BUSY:
            print("another run holds the GPU: give the same command later")
            return EXIT_BUSY
        if code:
            print(f"  failed with exit code {code}", flush=True)
            failed.append(stage.name)
        else:
            done.add(stage.name)
    if failed:
        print(f"not finished: {', '.join(failed)}")
        return 1
    print("all stages are finished")
    return 0


def main(argv: list[str] | None = None) -> int:
    """Run the tool and return its exit code."""
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--list", action="store_true")
    parser.add_argument("--smoke", action="store_true")
    parser.add_argument("--stages", nargs="+", metavar="NAME")
    args = parser.parse_args(argv)
    out = ROOT / "runs" / ("fair-smoke" if args.smoke else "fair")
    device = "cpu" if args.smoke else "gpu"
    stages = plan_stages(out, args.smoke, device)
    if args.stages:
        unknown = set(args.stages) - {stage.name for stage in stages}
        if unknown:
            parser.error(f"unknown stages: {sorted(unknown)}")
        stages = [stage for stage in stages if stage.name in args.stages]
    if args.list:
        for stage in stages:
            state = "finished" if is_finished(stage) else "to do"
            print(
                f"{stage.name:18} {stage.minutes:4} min  {state:8}  "
                f"{stage.title}"
            )
        return 0
    commit, changed = read_commit()
    if changed and not args.smoke:
        print(
            "refused: a tracked file has changes. Commit or restore it, so "
            "that the results belong to one commit"
        )
        return 2
    code = run_all(stages, out, commit)
    if code == EXIT_BUSY:
        return code
    summary = [sys.executable, "tools/fair_results.py", str(out)]
    summary += ["--rule", str(stages_rule(out, args.smoke))]
    environment = dict(os.environ, JAX_PLATFORMS="cpu")
    shown = subprocess.run(summary, cwd=ROOT, env=environment, check=False)
    return code or shown.returncode


def stages_rule(out: Path, smoke: bool) -> Path:
    """Return the file with the choice of the naming rule."""
    return plan_stages(out, smoke, "cpu")[1].result


if __name__ == "__main__":
    sys.exit(main())
