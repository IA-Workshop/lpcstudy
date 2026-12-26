"""Test if the record tells when naming a cause per moment is worth it.

Usage::

    python3 tools/naming_worth.py runs/dev/stage3
    python3 tools/naming_worth.py runs/dev/new-rule --out worth.json
    python3 tools/naming_worth.py runs/dev/practice --fit

The tool only reads finished runs of ``tools/name_causes.py --wrong``. It works
on the CPU and prints each case as it goes. For each case it compares the gain
of the names over one fixed answer, as the record foretells it, with the
measured gain (``lpcstudy/causes/worth.py`` has the claims). It leaves out a
case with the same wrong model as an earlier case of the run, and counts it.

The forecast of the gain depends on the naming rule. The tool sees
in the files which rule made the names. ``--stage3-rule`` tests the rule of
stage 3 on a later run, which stores its predictions too. ``--fit`` fits the
forecast to the runs and judges nothing.
"""

from __future__ import annotations

import argparse
import json
import os
import sys
from dataclasses import asdict
from pathlib import Path
from typing import TYPE_CHECKING

import numpy as np

if TYPE_CHECKING:
    from lpcstudy.causes.worth import CaseGains, GainForecast, RunGains

ROOT = Path(__file__).resolve().parents[1]


def pick_label(arrays: dict[str, np.ndarray], stage3: bool) -> tuple[str, str]:
    """Return the naming rule and the label of its predictions.

    A run of stage 3 stored its rule as ``guess``. Later runs store the new
    rule there, and the rule of stage 3 as ``nearest``.
    """
    if "nearest_window" not in arrays:
        return "stage3", "guess"
    return ("stage3", "nearest") if stage3 else ("new", "guess")


def read_run(
    folder: Path, result: dict, stage3: bool
) -> tuple[RunGains, str, int]:
    """Return the gains of one system and seed, the rule, and the repeats."""
    from summarize_causes import find_repeats

    from lpc.randomness import make_rng
    from lpcstudy.causes.worth import (
        RunGains,
        compute_gains,
        resample_gains,
        tabulate_cases,
    )
    from lpcstudy.config import FULL

    stem = f"{result['system']}_{result['seed_id']}"
    with np.load(folder / f"{stem}.npz") as stored:
        arrays = dict(stored)
    rule, label = pick_label(arrays, stage3)
    keep = ~find_repeats(arrays["miss"])
    arrays = {name: values[:, keep] for name, values in arrays.items()}
    table = tabulate_cases(arrays, label)
    # Resampling only. The runs keep their own streams.
    rng = make_rng(0, "naming-worth", stem)
    draws = resample_gains(
        table, FULL.bootstrap_resamples, FULL.bootstrap_block, rng
    )
    run = RunGains(
        system=result["system"],
        seed_id=result["seed_id"],
        groups=tuple(np.array(result["groups"])[keep].tolist()),
        moments=len(table.names),
        excess=arrays["excess"][0],
        point=compute_gains(table),
        draws=draws,
    )
    return run, rule, int(np.sum(~keep))


def print_run(run: RunGains, lines: GainForecast | None, repeats: int) -> None:
    """Print one line for each case. All gains are in log error."""
    print(f"{run.system} {run.seed_id}: {repeats} repeats left out")
    gains: CaseGains = run.point
    foretold = lines.foretell(run.noise_share) if lines else None
    for k, group in enumerate(run.groups):
        print(
            f"  {group:16} noise share {run.noise_share[k]:.2f}"
            + ("" if foretold is None else f"  foretold {foretold[k]:+.3f}")
            + f"  predicted {gains.predicted[k]:+.3f}"
            f"  measured {gains.measured[k]:+.3f}"
            f"  over best fixed {gains.over_best[k]:+.3f}"
            f"  perfect names {gains.possible[k]:+.3f}"
            + ("" if run.alarm[k] else "  record fits"),
            flush=True,
        )


def show_cell(cell: dict) -> str:
    """Return the verdict of a claim, with the estimate and the interval."""
    if "interval" not in cell:
        return f"{cell['verdict']} ({cell['reason']})"
    low, high = cell["interval"]
    return (
        f"{cell['verdict']:12} {cell['estimate']:+.5f} "
        f"[{low:+.5f}, {high:+.5f}]"
    )


def print_verdicts(found: dict) -> None:
    """Print the claims of each run and system."""
    print(f"average measured gain {found['average']:+.3f}")
    print(f"cases without a prediction: {found['left_out']}")
    for part in ("runs", "systems"):
        for key, claims in found[part].items():
            for name, cell in claims.items():
                cases = f" ({cell['cases']} cases)" if "cases" in cell else ""
                print(f"{key:18} {name:12} {show_cell(cell)}{cases}")


def main(argv: list[str] | None = None) -> int:
    """Read the runs, then print and store the verdicts."""
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("folders", nargs="+", type=Path)
    parser.add_argument("--stage3-rule", action="store_true")
    parser.add_argument("--fit", action="store_true")
    parser.add_argument("--out", type=Path, metavar="FILE")
    args = parser.parse_args(argv)
    os.environ["JAX_PLATFORMS"] = "cpu"
    sys.path.insert(0, str(ROOT))
    from lpcstudy.causes.worth import FORECASTS, fit_forecast, judge_worth

    runs, rules = [], set()
    for folder in args.folders:
        report = json.loads((folder / "causes.json").read_text())
        if not report["wrong"] or report["windows"]:
            parser.error(f"{folder} is not a run with wrong equations")
        for result in report["results"]:
            run, rule, repeats = read_run(folder, result, args.stage3_rule)
            runs.append(run)
            rules.add(rule)
            print_run(run, None if args.fit else FORECASTS[rule], repeats)
    if len(rules) > 1:
        parser.error("the folders hold names of different rules")
    rule = rules.pop()
    if args.fit:
        found = {"rule": rule, "fit": asdict(fit_forecast(runs))}
        print(found)
    else:
        found = {"rule": rule, "forecast": asdict(FORECASTS[rule])}
        found |= judge_worth(runs, FORECASTS[rule])
        print(f"naming rule: {rule}")
        print_verdicts(found)
    if args.out:
        args.out.write_text(json.dumps(found, indent=1))
    return 0


if __name__ == "__main__":
    sys.exit(main())
