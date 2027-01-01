"""Run the pendulum test on the open launches, or on the reserved ones.

Usage::

    python3 tools/pendulum_test.py --data FOLDER --out runs/dev/pendulum
    python3 tools/pendulum_test.py --data FOLDER --out OUT --reserved

``FOLDER`` holds ``<launch>.csv``. Without ``--reserved`` the tool practices:
it forecasts each open launch from constants fitted to the others. With it, the
tool opens the reserved launches. That run happens one time, and only after
the owner's approval. ``--noise`` replaces the approved 0.01 rad of noise that
is added to each reading. The rules are in
``docs/agent/notes/2026-12-24-pendulum-test-rules.md``.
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

from lpcstudy.survey.pendulum import Launch, read_launch
from lpcstudy.survey.pendulum_fit import fit_constants
from lpcstudy.survey.pendulum_forecast import ADDED_NOISE, forecast_launch
from lpcstudy.survey.pendulum_rules import judge
from lpcstudy.survey.pendulum_split import LAUNCHES, reserved_launches

SEED = 20261225


def main() -> int:
    """Run the tool and return its exit code."""
    args = parse_arguments()
    reserved = sorted(reserved_launches())
    numbers = [n for n in range(LAUNCHES) if n not in reserved]
    library = {n: read_launch(args.data, n) for n in numbers}
    if args.reserved:
        tested = {n: read_launch(args.data, n, reserved=True) for n in reserved}
    else:
        tested = library
    records, results = [], []
    for number, launch in tested.items():
        others = [x for n, x in library.items() if n != number]
        record, result = test_one(
            launch, others, seed=SEED + number, added_noise=args.noise
        )
        records.append({"launch": number} | record)
        results.append(result)
        print(json.dumps(records[-1]), flush=True)
    summary = judge(results, SEED)
    args.out.mkdir(parents=True, exist_ok=True)
    text = json.dumps(
        {"added_noise": args.noise, "launches": records, "all": summary},
        indent=1,
    )
    (args.out / "pendulum.json").write_text(text)
    names = type(results[0]).__dataclass_fields__
    arrays = {k: np.stack([getattr(x, k) for x in results]) for k in names}
    np.savez(args.out / "states.npz", launch=list(tested), **arrays)
    print(json.dumps(summary, indent=1))
    return 0


def parse_arguments() -> argparse.Namespace:
    """Read the command line."""
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--data", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--reserved", action="store_true")
    parser.add_argument("--noise", type=float, default=ADDED_NOISE)
    return parser.parse_args()


def test_one(launch: Launch, library: list[Launch], **options):
    """Fit the library, forecast one launch, and summarize it.

    The options are those of ``forecast_launch``.
    """
    fit = fit_constants(library, SEED)
    result = forecast_launch(launch, library, fit.constants, **options)
    record = {
        "constants": fit.constants.tolist(),
        "library_misfit": fit.misfit,
        "windows_left_out": fit.left_out,
        "last_step": fit.last_step,
        "misfit": float(np.median(result.misfit)),
        "physics_error": float(np.median(result.physics_error)),
        "analog_error": float(np.median(result.analog_error)),
        "error_over_prediction": float(
            np.median(result.physics_error / result.law)
        ),
        "speed_error": np.median(np.abs(result.speed_error), 0).tolist(),
        "unfinished_fits": result.unfinished_fits,
        "last_frame": int(result.first_frames[-1]),
        "frames": len(launch.angles),
    }
    return record, result


if __name__ == "__main__":
    sys.exit(main())
