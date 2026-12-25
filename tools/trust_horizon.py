"""Test the trust horizon of the long-window method on development seeds.

Version 2 of the long-window method states how far ahead the equations can be
trusted (``lpc/diagnosis/trust.py``). This tool compares its statements, which
use no truth, with the divergence that the truth shows. It is exploratory, and
its numbers are never study results.
``docs/agent/notes/2026-12-24-trust-horizon.md`` defines the cells, the
measured quantities and the pass criteria E1 to E5.

Usage::

    python3 tools/trust_horizon.py --out runs/dev/trust --systems chua
    python3 tools/trust_horizon.py --out runs/dev/trust --report

The first form writes ``<system>_<seed>.json``. Several of these processes can
share one folder, with different systems or seeds. The second form reads the
folder, tests the criteria, and writes ``trust_horizon.json`` and
``trust_horizon.md``. It exits with code 1 if a criterion fails or a cell is
missing.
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
sys.path.insert(0, str(ROOT))
from tools.long_window import (  # noqa: E402
    CPU_FLAG,
    NOISE,
    SEGMENT,
    SYSTEMS,
    WINDOW,
    believed_equations,
)

SEEDS = ("DEV-6", "DEV-7", "DEV-8")
"""Version 2 ran on DEV-3 to DEV-5 at commit f9368dd, version 2.1 on these."""

LIBRARIES = (10_000, 1_000)
STATES = 400
CASES = {"parameters": SYSTEMS, "extra term": ("chua",)}
"""The systems of each case of the believed equations."""

LONGEST = 12.0
"""Largest horizon (Lyapunov times)."""


def parse_arguments(argv: list[str] | None = None) -> argparse.Namespace:
    """Read the command line."""
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument(
        "--systems", nargs="+", choices=SYSTEMS, default=list(SYSTEMS)
    )
    parser.add_argument("--seeds", nargs="+", default=list(SEEDS))
    parser.add_argument("--states", type=int, default=STATES)
    parser.add_argument("--report", action="store_true")
    return parser.parse_args(argv)


def run_seed(system: str, seed_id: str, states: int, out: Path) -> list[dict]:
    """Run all cells of one system and seed."""
    import numpy as np

    from lpcstudy.config import FULL
    from lpc.diagnosis.correction import library_segments
    from lpc.randomness import make_rng
    from lpcstudy.data.build import build_context
    from lpcstudy.seeds import with_seed
    from lpc.diagnosis.trust import assess, divergence_steps, make_paths
    from lpc.diagnosis.window_fit import (
        fit_windows,
        model_orbit,
        parameter_values,
        take_windows,
    )
    from tools.screen import development_seed

    seed = development_seed(seed_id)
    base = replace(
        FULL,
        name="trust-horizon",
        library_sizes=(max(LIBRARIES),),
        n_construction=2,
        n_calibration=states,
        n_test=states,
        horizon_max_lyapunov=LONGEST,
        estimator_pairs=100,
    )
    config = with_seed(base, seed_id, seed)
    ctx = build_context(system, config, out / "work" / f"{system}_{seed_id}")
    last, unit_time = config.horizon_max, config.steps_per_lyapunov
    tolerance = config.primary_threshold

    unit = make_rng(seed, system, "trust-horizon-noise").standard_normal(
        len(ctx.eval_clean)
    )
    unit[: len(ctx.library_unit_noise)] = ctx.library_unit_noise
    noisy = ctx.eval_clean + NOISE * unit
    calibration = ctx.split_indices["calibration"]
    test = ctx.split_indices["test"]
    if calibration.min() - WINDOW < len(ctx.library_clean):
        raise ValueError("a window overlaps the library")
    seen = take_windows(noisy, calibration, WINDOW)
    unseen = take_windows(noisy, test, WINDOW)
    truth = ctx.eval_clean[test[:, None] + np.arange(1, last + 1)]

    def measured(states_at: np.ndarray, params: dict, skip: int) -> float:
        """Return the median valid time from states ``skip`` steps back."""
        values = np.asarray(parameter_values(ctx, params))
        many = np.broadcast_to(values, (len(states_at), len(values)))
        x = np.asarray(make_paths(ctx, skip + last)(states_at, many)[0])
        steps = divergence_steps(x[:, skip:] - truth, tolerance)
        return float(np.median(steps) / unit_time)

    def fitted(params: dict) -> float:
        """Return the measured valid time from the fitted test windows."""
        fit = fit_windows(ctx, params, unseen, model_orbit(ctx, params))
        return measured(fit.states, params, WINDOW - 1)

    start_measured = fitted(ctx.spec.params)
    cells = []
    for case, members in CASES.items():
        if system not in members:
            continue
        believed, params, _ = believed_equations(ctx, case, seed)
        for size in LIBRARIES:
            clock = time.perf_counter()
            segments = library_segments(
                noisy, ctx.history, size, length=SEGMENT
            )
            rng = make_rng(seed, system, "trust-horizon", case, size)
            found = assess(
                believed, params, seen, segments, NOISE, rng, last, tolerance
            )
            cell = {
                "system": system,
                "seed_id": seed_id,
                "case": case,
                "library": size,
                "states": states,
                "verdict": found.verdict,
                "misfit_before": found.diagnosis.ratio_before,
                "misfit_after": found.diagnosis.ratio_after,
                "allowance": found.allowance,
                "correction": asdict(found.correction),
            }
            if found.horizons is not None:
                ranges = found.horizons
                cell["predicted"] = {
                    "trust": ranges.trust / unit_time,
                    "equation": float(np.median(ranges.equation)) / unit_time,
                    "start": ranges.start / unit_time,
                    "both": [
                        float(q) / unit_time
                        for q in np.quantile(ranges.both, [0.01, 0.5, 0.99])
                    ],
                    "equation_share": ranges.equation_share,
                }
            if case == "parameters":
                fixed = found.correction.params
                cell["parameter_error"] = {
                    k: fixed[k] / v - 1.0 for k, v in ctx.spec.params.items()
                }
                cell["measured"] = {
                    "equation": measured(ctx.eval_states[test], fixed, 0),
                    "start": start_measured,
                    "both": fitted(fixed),
                }
            cell["seconds"] = time.perf_counter() - clock
            cells.append(cell)
            print(
                f"{system} {seed_id} {case} {size}: {cell['verdict']}, misfit "
                f"{cell['misfit_after']} (allowance {cell['allowance']:.3f}); "
                f"predicted {cell.get('predicted')}; measured "
                f"{cell.get('measured')}; {cell['seconds']:.0f} s",
                flush=True,
            )
    return cells


def check_criteria(cells: list[dict]) -> dict[str, dict]:
    """Test E1 to E5 on a full set of cells.

    Returns
    -------
    dict[str, dict]
        For each criterion, ``passed`` and a ``detail`` text.
    """
    wrong = [c for c in cells if c["case"] == "parameters"]
    stated = [c for c in wrong if c["verdict"] == "parameters corrected"]
    held = [
        c
        for c in stated
        if c["measured"]["equation"] >= c["predicted"]["trust"]
    ]
    gaps = [
        c["measured"]["equation"] - c["predicted"]["equation"] for c in stated
    ]
    mean = sum(gaps) / len(gaps) if gaps else float("nan")
    large = [c for c in wrong if c["library"] == max(LIBRARIES)]
    close = [
        c
        for c in large
        if "predicted" in c
        and abs(c["measured"]["start"] - c["predicted"]["start"]) <= 0.5
    ]
    inside = [
        c
        for c in stated
        if c["predicted"]["both"][0] - 0.3
        <= c["measured"]["both"]
        <= c["predicted"]["both"][2] + 0.3
    ]
    refused = [
        c
        for c in cells
        if c["case"] == "extra term" and c["verdict"] == "cannot tell"
    ]
    return {
        "E1": {
            "passed": len(held) >= 15,
            "detail": f"bound held in {len(held)} of {len(wrong)}",
        },
        "E2": {
            "passed": abs(mean) <= 0.8,
            "detail": f"mean difference {mean:+.2f} LT over {len(gaps)}",
        },
        "E3": {
            "passed": len(close) == 9,
            "detail": f"start horizon close in {len(close)} of {len(large)}",
        },
        "E4": {
            "passed": len(inside) >= 16,
            "detail": f"valid time inside in {len(inside)} of {len(wrong)}",
        },
        "E5": {
            "passed": len(stated) == 18 and len(refused) == 6,
            "detail": f"{len(stated)} of {len(wrong)} corrected, "
            f"{len(refused)} of {len(cells) - len(wrong)} refused",
        },
    }


def write_report(out: Path) -> int:
    """Join the cells of a folder, test the criteria and write the tables."""
    paths = {f"{s}_{d}": out / f"{s}_{d}.json" for s in SYSTEMS for d in SEEDS}
    missing = [name for name, path in paths.items() if not path.exists()]
    cells = [
        cell
        for path in paths.values()
        if path.exists()
        for cell in json.loads(path.read_text())
    ]
    lines = [
        "Development seeds, exploratory. Not study results.",
        "",
        "| System | Seed | Case | Library | Verdict | Misfit | Allowance "
        "| Search converged | Trust horizon | Equations: predicted "
        "| measured | Start: predicted | measured | Both: predicted 1% to 99% "
        "| measured | Share |",
        "|---" * 16 + "|",
    ]
    for c in cells:
        p, m = c.get("predicted"), c.get("measured")
        row = [c["system"], c["seed_id"], c["case"], str(c["library"])]
        row += [c["verdict"], f"{c['misfit_after']:.3f}"]
        row += [f"{c['allowance']:.3f}", str(c["correction"]["converged"])]
        row += [f"{p['trust']:.2f}" if p else ""]
        for name in ("equation", "start"):
            row += [f"{p[name]:.2f}" if p else ""]
            row += [f"{m[name]:.2f}" if m else ""]
        row += [f"{p['both'][0]:.2f} to {p['both'][2]:.2f}" if p else ""]
        row += [f"{m['both']:.2f}" if m else ""]
        row += [f"{p['equation_share']:.2f}" if p else ""]
        lines.append("| " + " | ".join(row) + " |")
    lines += ["", "Horizons in Lyapunov times.", ""]
    criteria = check_criteria(cells)
    for name, result in criteria.items():
        result["passed"] = bool(result["passed"] and not missing)
        state = "pass" if result["passed"] else "FAIL"
        lines.append(f"- {name}: {state}, {result['detail']}")
    if missing:
        lines.append(f"- missing: {', '.join(missing)}")
    text = "\n".join(lines) + "\n"
    (out / "trust_horizon.md").write_text(text)
    report = {
        "kind": "development comparison, not a study result",
        "missing": missing,
        "criteria": criteria,
        "cells": cells,
    }
    (out / "trust_horizon.json").write_text(json.dumps(report, indent=1))
    print(text)
    return int(not all(r["passed"] for r in criteria.values()))


def main(argv: list[str] | None = None) -> int:
    """Run the cells or write the report."""
    args = parse_arguments(argv)
    if args.report:
        return write_report(args.out)
    os.environ.setdefault("JAX_PLATFORMS", "cpu")
    flags = os.environ.get("XLA_FLAGS", "").split()
    if CPU_FLAG not in flags:
        os.environ["XLA_FLAGS"] = " ".join([*flags, CPU_FLAG])
    import lpc  # noqa: F401  (switches JAX to float64)
    from lpcstudy.seeds import SeedRefusal
    from tools.screen import development_seed

    try:
        for seed_id in args.seeds:
            development_seed(seed_id)
    except SeedRefusal as refusal:
        print(f"trust_horizon.py: {refusal}", file=sys.stderr)
        return 2
    args.out.mkdir(parents=True, exist_ok=True)
    for system in args.systems:
        for seed_id in args.seeds:
            cells = run_seed(system, seed_id, args.states, args.out)
            path = args.out / f"{system}_{seed_id}.json"
            path.write_text(json.dumps(cells, indent=1))
    return 0


if __name__ == "__main__":
    sys.exit(main())
