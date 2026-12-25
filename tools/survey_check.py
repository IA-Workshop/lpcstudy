"""Check the numerics of the ``dysts`` systems that are new to the study.

Usage::

    python3 tools/survey_check.py --out runs/dev/survey --jobs 4
    python3 tools/survey_check.py --out runs/dev/survey --systems SprottB

The tool writes ``<system>.json`` for each system and keeps the files that
exist. At the end it writes ``survey.json`` and prints a count. It computes no
condition and no forecast error. The rules are N1 to N5 in
``docs/agent/notes/2026-12-25-dysts-preparation.md``.
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import time
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from functools import partial
from multiprocessing import get_context
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def main() -> int:
    """Run the tool and return its exit code."""
    args = parse_arguments()
    set_environment()
    from lpcstudy.survey.collection import exclusion, load_labels, new_systems

    labels = load_labels()
    systems = args.systems or new_systems(labels)
    for name in systems:
        reason = exclusion(name, labels[name])
        if reason:
            print(f"refused: {name} ({reason})")
            return 2
    args.out.mkdir(parents=True, exist_ok=True)
    context = get_context("spawn")
    with ProcessPoolExecutor(args.jobs, context) as pool:
        for line in pool.map(partial(check_one, args.out), systems):
            print(line, flush=True)
    write_summary(args.out, {n: exclusion(n, labels[n]) for n in labels})
    return 0


def parse_arguments() -> argparse.Namespace:
    """Read the command line."""
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--systems", nargs="+")
    parser.add_argument("--jobs", type=int, default=1)
    return parser.parse_args()


def set_environment() -> None:
    """Use the CPU in float64, with one thread for each process."""
    sys.path.insert(0, str(ROOT))
    os.environ["JAX_PLATFORMS"] = "cpu"
    os.environ["JAX_ENABLE_X64"] = "1"
    os.environ["XLA_FLAGS"] = "--xla_cpu_multi_thread_eigen=false"


def check_one(out: Path, name: str) -> str:
    """Check one system, write its file and return one line of text.

    A system whose orbit is not finite gets the failure "N2 orbit".
    """
    path = out / f"{name}.json"
    if path.exists():
        return f"{name}: kept"
    from lpcstudy.survey.collection import load_labels
    from lpcstudy.survey.equations import load_flows, make_spec
    from lpcstudy.survey.numerics import check_system, failures

    label = load_labels()[name]
    start = time.perf_counter()
    guess = label["lyapunov_spectrum_estimated"][0]
    try:
        _, values = check_system(make_spec(load_flows(), name, label), guess)
        report = values | {"failures": failures(values)}
    except FloatingPointError as error:
        report = {"failures": ["N2 orbit"], "message": str(error)}
    report["seconds"] = round(time.perf_counter() - start, 1)
    path.write_text(json.dumps(report, indent=1, default=lambda v: v.tolist()))
    return f"{name}: {report['failures'] or 'usable'}"


def write_summary(out: Path, excluded: dict[str, str | None]) -> None:
    """Write ``survey.json`` with every system, and print the counts."""
    checked = {
        name: json.loads((out / f"{name}.json").read_text())
        for name, reason in excluded.items()
        if reason is None and (out / f"{name}.json").exists()
    }
    left_out = {name: reason for name, reason in excluded.items() if reason}
    summary = {"left_out": left_out, "checked": checked}
    (out / "survey.json").write_text(json.dumps(summary, indent=1))
    usable = sum(not values["failures"] for values in checked.values())
    broken = Counter(f for v in checked.values() for f in v["failures"])
    print(f"{usable} of {len(checked)} checked systems are usable")
    print(f"broken rules: {dict(broken)}")
    print(f"left out: {dict(Counter(left_out.values()))}")


if __name__ == "__main__":
    sys.exit(main())
