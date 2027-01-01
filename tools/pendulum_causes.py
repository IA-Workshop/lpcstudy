"""Name why each pendulum forecast fails, and check the names by repairs.

Usage::

    python3 tools/pendulum_causes.py --data FOLDER --practice DIR --out OUT

``FOLDER`` holds ``<launch>.csv``, and ``DIR`` is the output of a practice run
of ``tools/pendulum_test.py``, which has the constants of each launch. The tool
uses the 14 open launches only. It writes the arrays of each launch and
``causes.json``. ``--resume`` keeps the launches that are done.
The rules are in ``docs/agent/notes/2026-12-25-pendulum-causes.md``.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import jax

jax.config.update("jax_enable_x64", True)

import numpy as np

from lpcstudy.progress import follow, show_progress
from lpcstudy.survey import pendulum_names as names
from lpcstudy.survey.pendulum import read_launch
from lpcstudy.survey.pendulum_repairs import (
    NOISES,
    measure_launch,
    repair_amplifiers,
    split_law,
)
from lpcstudy.survey.pendulum_split import LAUNCHES, reserved_launches

SEED = 20261225


def main() -> int:
    """Run the tool and return its exit code."""
    args = parse_arguments()
    show_progress()
    reserved = reserved_launches()
    numbers = [n for n in range(LAUNCHES) if n not in reserved]
    practice = json.loads((args.practice / "pendulum.json").read_text())
    constants = {
        row["launch"]: np.array(row["constants"])
        for row in practice["launches"]
    }
    library = {n: read_launch(args.data, n) for n in numbers}
    args.out.mkdir(parents=True, exist_ok=True)
    runs = []
    for n in follow(numbers, "launches", [f"launch {n}" for n in numbers]):
        path = args.out / f"launch_{n}.npz"
        if not (args.resume and path.exists()):
            others = [x for m, x in library.items() if m != n]
            arrays = measure_launch(library[n], others, constants[n], SEED + n)
            unfinished = path.with_suffix(".part.npz")
            np.savez(unfinished, constants=constants[n], **arrays)
            unfinished.replace(path)
        with np.load(path) as stored:
            runs.append(dict(stored))
    scores, causes = judge_runs(runs, numbers)
    np.savez(args.out / "names.npz", launch=numbers, **causes)
    (args.out / "causes.json").write_text(json.dumps(scores, indent=1))
    print_scores(scores)
    return 0


def parse_arguments() -> argparse.Namespace:
    """Read the command line."""
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--data", type=Path, required=True)
    parser.add_argument("--practice", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--resume", action="store_true")
    return parser.parse_args()


def judge_runs(
    runs: list[dict[str, np.ndarray]], numbers: list[int]
) -> tuple[dict, dict[str, np.ndarray]]:
    """Name the causes of all moments and score them at each noise level.

    The second result has the names and the errors after each repair.
    """

    def gather(name: str) -> np.ndarray:
        """Return one array of all launches."""
        return np.stack([run[name] for run in runs])

    def size(name: str) -> np.ndarray:
        """Return the root-mean-square over the draws."""
        return np.sqrt((gather(name) ** 2).mean(axis=-1))

    scores, causes = {}, {}
    for noise in NOISES:
        key = f"film{noise}"
        share = {
            motion: names.equation_share(
                *(
                    gather(f"{motion}{noise}_{part}")
                    for part in ("error", "law", "push")
                )
            )
            for motion in ("film", "twin", "bare")
        }
        fixed = names.name_share(share["film"])
        careful = names.name_odds(names.equation_odds(share["film"]))
        sources = np.stack(
            [gather("clean_error"), size(f"twin{noise}_error")], axis=-1
        )
        near = 1 - 2 * gather(f"{key}_readings") / gather(f"{key}_distance")
        copy = names.name_share(near)
        copies = np.stack([gather("clean_copy"), size(f"{key}_near")], axis=-1)
        factors = np.stack([split_law(run, noise) for run in runs])
        usual = np.stack(
            [names.usual_log(factors[..., k])[:, 0] for k in range(3)], axis=-1
        )
        amplifier = names.name_amplifier(factors, gather(f"{key}_law"))
        errors = np.stack(
            [
                repair_amplifiers(run, run["constants"], noise, row, SEED + n)
                for run, row, n in zip(runs, usual, numbers, strict=True)
            ]
        )
        scores[str(noise)] = {
            "source": names.score_names(fixed, sources, names.SOURCES),
            "source_careful": names.score_names(
                careful, sources, names.SOURCES
            ),
            "copy_source": names.score_names(copy, copies, names.COPY_SOURCES),
            "amplifier": names.score_names(
                amplifier, errors[..., 1:], names.AMPLIFIERS
            ),
            "equations_blamed": {
                motion: float((names.name_share(share[motion]) == 1).mean())
                for motion in ("twin", "bare")
            },
        }
        causes |= {
            f"{noise}_{label}": values
            for label, values in {
                "source": fixed,
                "source_careful": careful,
                "odds": names.equation_odds(share["film"]),
                "copy_source": copy,
                "amplifier": amplifier,
                "error": size(f"{key}_error"),
                "copy_error": size(f"{key}_copy"),
                "source_repaired": sources,
                "copy_repaired": copies,
                "amplifier_repaired": errors,
            }.items()
        }
    return scores, causes


def print_scores(scores: dict) -> None:
    """Print the share of right names, one line for each question."""
    for noise, parts in scores.items():
        for label, cell in parts.items():
            if label == "equations_blamed":
                print(
                    f"{noise} rad {label:15} right equations "
                    f"{cell['twin']:.3f}, friction left out {cell['bare']:.3f}"
                )
            elif cell["right"] is None:
                print(f"{noise} rad {label:15} no names")
            else:
                low, high = cell["interval"]
                print(
                    f"{noise} rad {label:15} right {cell['right']:.3f} "
                    f"[{low:.3f}, {high:.3f}], one name "
                    f"{cell['best_single']:.3f}, {cell['named']}"
                )


if __name__ == "__main__":
    sys.exit(main())
