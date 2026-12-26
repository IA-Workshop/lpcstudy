"""Summarize a finished run of ``tools/name_causes.py``. Read only.

Usage::

    python3 tools/summarize_causes.py runs/dev/stage3 runs/dev/windows

For a run with wrong equations (``--wrong``) it prints:

* the comparison with the two-step rule, as scored and without repeats. A
  repeat is a case with the same wrong model as an earlier case of the run.
* for each case, the excess spread of the record (``excess_spread``), how often
  the right equations are the best repair, and the accuracy of both methods at
  the moments with an answer.
* the comparison for other limits of the two-step rule. These limits are not
  those of the fixed rules, so this part gives no verdict.

For a run with windows (``--windows``) it prints the comparison of the length
chosen from the past with the longest and with the shortest one.
"""

from __future__ import annotations

import argparse
import json
import os
import sys
from functools import partial
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
LIMITS = (0.4, 1.0, 2.0, 4.0)
CLAIMS = ("two_step_names", "two_step_error")


def find_repeats(misses: np.ndarray) -> np.ndarray:
    """Return True for each column that is equal to an earlier one."""
    return np.array(
        [
            any(
                np.array_equal(misses[:, k], misses[:, j], equal_nan=True)
                for j in range(k)
            )
            for k in range(misses.shape[1])
        ]
    )


def show_cell(cell: dict) -> str:
    """Return the verdict, the estimate and the interval of a claim."""
    low, high = cell["interval"]
    return (
        f"{cell['verdict']:12} {cell['estimate']:+.4f} "
        f"[{low:+.4f}, {high:+.4f}]"
    )


def summarize_equations(folder: Path, result: dict) -> None:
    """Print the summary of one system and seed with wrong equations."""
    from lpc.randomness import make_rng
    from lpcstudy.causes.judge_equations import (
        EQUATIONS,
        columns,
        judge_equations,
        name_cases,
        two_step_names,
    )
    from lpcstudy.config import FULL

    stem = f"{result['system']}_{result['seed_id']}"
    with np.load(folder / f"{stem}.npz") as stored:
        arrays = dict(stored)
    groups = np.array(result["groups"])
    keep = ~find_repeats(arrays["miss"])
    distinct = {name: values[:, keep] for name, values in arrays.items()}
    # Resampling only. The stored verdicts keep their own stream.
    rng = partial(make_rng, 0, "summarize-causes", stem)

    def judge(alarm: float) -> dict:
        """Judge the distinct cases with one limit of the two-step rule."""
        return judge_equations(
            distinct,
            rng,
            FULL.bootstrap_resamples,
            FULL.bootstrap_block,
            groups[keep].tolist(),
            alarm=alarm,
        )

    cells = {alarm: judge(alarm) for alarm in LIMITS}
    print(f"{stem}: {np.sum(~keep)} repeats of {len(keep)} cases")
    for claim in CLAIMS:
        print(
            f"  {claim:15} as scored       {show_cell(result['claims'][claim])}"
        )
        print(
            f"  {claim:15} without repeats {show_cell(cells[LIMITS[0]][claim])}"
        )
    names = name_cases(arrays, "guess")
    right = np.argmin(columns(arrays, "error"), axis=2)
    rule = two_step_names(arrays)
    for k, group in enumerate(groups):
        told = names[:, k] >= 0
        line = (
            f"  case {k + 1:2} {group:16} excess {arrays['excess'][0, k]:8.2f}"
        )
        line += f"  equations best {np.mean(right[:, k] == EQUATIONS):.2f}"
        if told.any():
            ours, other = (
                np.mean(n[told, k] == right[told, k]) for n in (names, rule)
            )
            line += f"  names {ours:.2f}  two-step {other:.2f}"
        print(line + ("" if keep[k] else "  repeat"))
    for alarm, cell in cells.items():
        gain, error = (cell[claim]["estimate"] for claim in CLAIMS)
        print(
            f"  limit {alarm:3.1f}: names {gain:+.3f}, log error {error:+.3f}"
        )


def summarize_windows(folder: Path, result: dict) -> None:
    """Print the summary of one system and seed of the window check."""
    stem = f"{result['system']}_{result['seed_id']}"
    claim = result["claims"]["past_length"]
    with np.load(folder / f"{stem}.npz") as stored:
        error = stored["error"]
    print(
        f"{stem}: chosen from the past {claim['past']}, best {claim['hindsight']}"
    )
    for name in ("against_longest", "against_shortest"):
        print(f"  {name:16} {show_cell(claim[name])}")
    print(f"  moments with an error above 100: {(error > 100).sum(0).tolist()}")


def main(argv: list[str] | None = None) -> int:
    """Print the summary of each folder."""
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("folders", nargs="+", type=Path)
    args = parser.parse_args(argv)
    os.environ["JAX_PLATFORMS"] = "cpu"
    sys.path.insert(0, str(ROOT))
    for folder in args.folders:
        report = json.loads((folder / "causes.json").read_text())
        for result in report["results"]:
            if report["windows"]:
                summarize_windows(folder, result)
            elif report["wrong"]:
                summarize_equations(folder, result)
            else:
                print(f"{folder}: a run without wrong equations has no summary")
                break
    return 0


if __name__ == "__main__":
    sys.exit(main())
