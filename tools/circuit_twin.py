"""Test the diagnosis on a simulated copy of the real circuit.

Usage::

    python3 tools/circuit_twin.py --case exact --seed DEV-0 --out runs/dev/twin

The truth is known here, so each case has a right verdict (``CASES``). Only
the voltage ``u1`` is observed. The truth is integrated with four times more
steps than the believed equations. The numbers are never study results.
``docs/agent/notes/2026-12-25-dysts-preparation.md`` defines the test.
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import time
from dataclasses import asdict, replace
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]

CASES = {
    "exact": "adequate",
    "parameters": "parameters corrected",
    "missing effect": "cannot tell",
}
"""The cases of the believed equations, with the right verdict of each."""

INTERVAL, MAX_DT = 1.22 / 30, 1.22 / 30 / 128
"""Observation step (1/30 of a Lyapunov time) and step limit (us)."""

NOISE, FAULT, WINDOW = 0.01, 0.05, 121

BASE_RESISTANCE = 0.015
"""Slope of base voltage against base current at 7.00 V, board 1 (kilohm)."""


def main() -> int:
    """Run one case and write its file."""
    args = parse_arguments()
    set_environment()
    start = time.perf_counter()
    report = run_case(args) | {"seconds": round(time.perf_counter() - start)}
    args.out.mkdir(parents=True, exist_ok=True)
    name = f"{args.case.replace(' ', '-')}_{args.seed}.json"
    (args.out / name).write_text(json.dumps(report, indent=1))
    print(json.dumps(report))
    return 0


def parse_arguments() -> argparse.Namespace:
    """Read the command line."""
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--case", choices=list(CASES), required=True)
    parser.add_argument("--seed", default="DEV-0")
    parser.add_argument("--windows", type=int, default=40)
    parser.add_argument("--library", type=int, default=4_600)
    parser.add_argument("--out", type=Path, required=True)
    return parser.parse_args()


def set_environment() -> None:
    """Use the CPU in float64."""
    sys.path.insert(0, str(ROOT))
    sys.path.insert(0, str(ROOT / "tools"))
    os.environ["JAX_PLATFORMS"] = "cpu"
    os.environ["JAX_ENABLE_X64"] = "1"


def run_case(args: argparse.Namespace) -> dict:
    """Simulate the truth, diagnose the believed equations and report."""
    import numpy as np
    from screen import development_seed

    from lpc.diagnosis.correction import diagnose, library_segments
    from lpc.diagnosis.window_fit import take_windows
    from lpc.randomness import make_rng
    from lpc.systems.stiff import make_stiff_step
    from lpcstudy.survey.circuit import BOARD, circuit_spec, window_context

    seed = development_seed(args.seed)
    orbit = true_orbit(args, make_rng(seed, "circuit", "start"))
    ctx = window_context(circuit_spec(BOARD, MAX_DT), INTERVAL, orbit)
    clean = (orbit[:, 0] - ctx.obs_mean) / ctx.obs_scale
    noise = make_rng(seed, "circuit", "noise").standard_normal(len(clean))
    signal = clean + NOISE * noise
    ends = args.library + WINDOW * np.arange(1, args.windows + 1)
    found = diagnose(
        ctx,
        believed_parameters(args.case, make_rng(seed, "circuit", "misspec")),
        take_windows(signal, ends, WINDOW),
        library_segments(signal, 0, args.library),
        NOISE,
        make_step=make_stiff_step,
    )
    correction = found.correction and asdict(found.correction)
    return {
        "case": args.case,
        "seed": args.seed,
        "windows": args.windows,
        "library": args.library,
        "right": CASES[args.case],
        "verdict": found.verdict,
        "ratio_before": found.ratio_before,
        "ratio_after": found.ratio_after,
        "correction": correction,
    }


def believed_parameters(case: str, rng) -> dict[str, float]:
    """Return the parameters that the diagnosis starts from."""
    from lpcstudy.survey.circuit import BOARD

    size = FAULT if case == "parameters" else 0.0
    signs = rng.choice([-1.0, 1.0], size=len(BOARD))
    return {
        key: value * (1.0 + size * sign)
        for (key, value), sign in zip(BOARD.items(), signs, strict=True)
    }


def true_orbit(args: argparse.Namespace, rng):
    """Return the states of the true circuit, without the first 3000 steps."""
    import jax.numpy as jnp

    from lpc.systems.orbits import simulate_trajectory
    from lpc.systems.stiff import make_stiff_step
    from lpcstudy.survey.circuit import (
        BOARD,
        circuit_spec,
        resistive_base_field,
    )

    truth = circuit_spec(BOARD, MAX_DT / 4)
    if args.case == "missing effect":
        truth = replace(
            truth,
            field_fn=resistive_base_field,
            params=BOARD | {"rb": BASE_RESISTANCE},
        )
    step = make_stiff_step(truth, truth.params, INTERVAL)
    start = jnp.asarray(truth.initial_state) * (1 + 0.1 * rng.uniform(size=4))
    count = 3000 + args.library + WINDOW * (args.windows + 2)
    return simulate_trajectory(step, start, count)[3000:]


if __name__ == "__main__":
    sys.exit(main())
