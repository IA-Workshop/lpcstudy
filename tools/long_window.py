"""Compare the long-window method with the study method on development seeds.

The comparison is exploratory and its numbers are never study results.
``docs/agent/notes/2026-12-24-long-window-method.md`` defines both methods,
the three cases of the believed equations and the pass criteria C1 to C3.

Usage::

    python3 tools/long_window.py --out runs/dev/long-window --systems chua
    python3 tools/long_window.py --out runs/dev/long-window --report

The first form writes ``<system>_<seed>.json`` for each system and seed.
Several of these processes can share one folder, one system each. The second
form reads the files of the folder, tests the criteria, and writes
``long_window.json`` and ``long_window.md``. It exits with code 1 if a
criterion fails or a cell is missing.

The arms change one thing at a time:

* ``study_physics``: the study's physics forecaster (7 delay samples).
* ``study_blend``: the study's constant blend of it with the nearest analog,
  one weight for each horizon, fitted on the calibration states.
* ``long_fit``: the believed equations, fitted to every sample of the window.
* ``long_corrected``: the same with the corrected parameters. It exists only
  if the misfit test refused the believed equations.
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
# The value of lpc.alignment.kernels.CPU_FLAG, set before the import of jax.
CPU_FLAG = "--xla_cpu_experimental_ynn_fusion_type="

SYSTEMS = ("lorenz63", "rossler", "chua")
SEEDS = ("DEV-0", "DEV-1", "DEV-2")
CASES = {
    "exact": "adequate",
    "parameters": "parameters corrected",
    "extra term": "cannot tell",
}
"""The cases of the believed equations, with the right verdict of each."""

NOISE, LIBRARY, WINDOW = 0.01, 10_000, 121
SEGMENT = 46  # samples of one library segment: 1.5 Lyapunov times
FAULT = 0.05
"""Relative size of the parameter errors and of the false term."""

GAIN_BAR, LOSS_BAR, PARAMETER_BAR = 0.5, 0.5, 0.005
"""Limits of the criteria: Lyapunov times, Lyapunov times, relative error."""


def parse_arguments(argv: list[str] | None = None) -> argparse.Namespace:
    """Read the command line."""
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument(
        "--systems", nargs="+", choices=SYSTEMS, default=list(SYSTEMS)
    )
    parser.add_argument("--seeds", nargs="+", default=list(SEEDS))
    parser.add_argument("--states", type=int, default=400)
    parser.add_argument("--report", action="store_true")
    return parser.parse_args(argv)


def believed_equations(ctx, case: str, seed: int):
    """Return the context and parameters that hold the believed equations.

    The parameter errors are those of ``Study.setup`` with ``misspec=0.05``.
    """
    import jax.numpy as jnp
    import numpy as np

    from lpc.randomness import make_rng
    from lpc.systems.orbits import make_flow_step

    spec = ctx.spec
    params = dict(spec.params)
    if case == "parameters":
        signs = make_rng(seed, spec.name, "misspec").choice(
            [-1.0, 1.0], size=len(params)
        )
        params = {
            k: v * (1.0 + FAULT * s)
            for (k, v), s in zip(params.items(), signs, strict=True)
        }
    if case == "extra term":
        index = spec.observed_index
        true_field = spec.field_fn
        rates = np.stack(
            [
                np.asarray(true_field(s, params))
                for s in ctx.library_states[::50]
            ]
        )
        # sin has a root mean square of about 1 / sqrt(2).
        size = FAULT * np.sqrt(2.0 * np.mean(rates[:, index] ** 2))

        def field(state, values):
            """Return the true field plus a false sine term."""
            u = (state[index] - ctx.obs_mean) / ctx.obs_scale
            return (
                true_field(state, values).at[index].add(size * jnp.sin(3.0 * u))
            )

        ctx = replace(ctx, spec=replace(spec, field_fn=field))
    return ctx, params, make_flow_step(ctx.spec, params, ctx.interval)


def run_cell(system: str, seed_id: str, states: int, out: Path) -> dict:
    """Run all cases and arms of one system and seed."""
    import jax.numpy as jnp
    import numpy as np
    from scipy.spatial import cKDTree

    from lpcstudy.config import FULL
    from lpc.diagnosis.correction import diagnose, library_segments
    from lpc.randomness import make_rng
    from lpc.forecast.paths import make_observation_paths
    from lpc.signal.delay_vectors import delay_vectors
    from lpc.horizon.crossing import realized_horizon
    from lpcstudy.cells.study import Study
    from lpcstudy.seeds import with_seed
    from lpc.horizon.survival import kaplan_meier
    from lpc.diagnosis.window_fit import fit_windows, model_orbit, take_windows
    from tools.screen import development_seed

    seed = development_seed(seed_id)
    base = replace(
        FULL,
        name="long-window",
        library_sizes=(LIBRARY,),
        n_construction=2,
        n_calibration=states,
        n_test=states,
    )
    config = with_seed(base, seed_id, seed)
    study = Study(config, out / "work" / f"{system}_{seed_id}")
    ctx = study.context(system)
    last, lead = config.horizon_max, config.reference_horizon - 1
    steps = np.arange(1, last + 1)

    # One noisy signal. The library part has the library noise of the study.
    unit = make_rng(seed, system, "long-window-noise").standard_normal(
        len(ctx.eval_clean)
    )
    unit[: len(ctx.library_unit_noise)] = ctx.library_unit_noise
    noisy = ctx.eval_clean + NOISE * unit
    times = np.concatenate(
        [ctx.split_indices["calibration"], ctx.split_indices["test"]]
    )
    if times.min() - WINDOW < len(ctx.library_clean):
        raise ValueError("a window overlaps the library")
    windows = take_windows(noisy, times, WINDOW)
    queries = delay_vectors(noisy, times, ctx.delay, ctx.embed_dim)
    future = times[:, None] + steps
    truth, readings = ctx.eval_clean[future], noisy[future]

    library = ctx.library_admissible(LIBRARY, last)
    keys = delay_vectors(noisy, library, ctx.delay, ctx.embed_dim)
    _, nearest = cKDTree(keys).query(queries)
    analog = noisy[library[nearest][:, None] + steps]
    segments = library_segments(noisy, ctx.history, LIBRARY, length=SEGMENT)
    estimator = study.setup(ctx, NOISE).estimator

    def errors(forecast: np.ndarray) -> np.ndarray:
        """Return the clipped errors against the noise-free truth."""
        gap = np.nan_to_num(forecast - truth, nan=base.error_clip)
        return np.clip(gap, -base.error_clip, base.error_clip)

    def score(error: np.ndarray, forecast: np.ndarray) -> dict:
        """Score the test states of one arm."""
        test = error[states:]
        noise = (readings - truth)[states:]
        duration, event = realized_horizon(
            test - noise, steps, config.primary_threshold
        )
        curve = kaplan_meier(duration, event, last)
        return {
            "valid_time": float(curve.median() / config.steps_per_lyapunov),
            "mse_1lt": float(np.mean(test[:, lead] ** 2)),
            "median_se_1lt": float(np.median(test[:, lead] ** 2)),
            "clipped": int(np.sum(~(np.abs(forecast - truth) < base.error_clip))),
        }

    def forecast_from(step, start: np.ndarray, skip: int) -> np.ndarray:
        """Return the forecasts, ``skip`` steps after the given states."""
        paths = make_observation_paths(
            step,
            ctx.spec.observed_index,
            ctx.obs_mean,
            ctx.obs_scale,
            skip + last,
        )
        return np.asarray(paths(jnp.asarray(start)))[:, skip:]

    def long_arm(case_ctx, params: dict) -> dict:
        """Fit the test windows over their full length and score them."""
        from lpc.systems.orbits import make_flow_step

        orbit = model_orbit(case_ctx, params)
        fit = fit_windows(case_ctx, params, windows, orbit)
        step = make_flow_step(case_ctx.spec, params, ctx.interval)
        forecast = forecast_from(step, fit.states, WINDOW - 1)
        return score(errors(forecast), forecast) | {
            "failed_fits": int(np.sum(~np.isfinite(fit.cost)))
        }

    cell = {
        "system": system,
        "seed_id": seed_id,
        "states": states,
        "analog": score(errors(analog), analog),
        "cases": {},
    }
    for case in CASES:
        clock = time.perf_counter()
        case_ctx, params, step = believed_equations(ctx, case, seed)
        # The network only starts the study fit, as in the study's own runs
        # with wrong parameters. The fit itself uses the believed equations.
        believed = replace(estimator, ctx=case_ctx, model_step=step, _fn=None)
        state, _, replaced, _, _ = believed.estimate_counted(queries)
        physics = forecast_from(step, state, 0)
        e_p, e_c = errors(physics), errors(analog)
        gap = (e_c - e_p)[:states]
        weight = np.clip(
            -np.sum(gap * e_p[:states], axis=0) / np.sum(gap**2, axis=0), 0, 1
        )
        blend = e_p + weight * (e_c - e_p)
        arms = {
            "study_physics": score(e_p, physics)
            | {"failed_fits": int(np.sum(replaced))},
            "study_blend": score(blend, truth + blend)
            | {"analog_weight_1lt": float(weight[lead])},
        }
        found = diagnose(case_ctx, params, windows[:states], segments, NOISE)
        arms["long_fit"] = long_arm(case_ctx, params)
        record = {
            "verdict": found.verdict,
            "misfit_before": found.ratio_before,
            "misfit_after": found.ratio_after,
            "arms": arms,
        }
        if found.correction is not None:
            fixed = found.correction.params
            record["correction"] = asdict(found.correction)
            record["parameter_error"] = {
                k: fixed[k] / v - 1.0 for k, v in ctx.spec.params.items()
            }
            try:
                arms["long_corrected"] = long_arm(case_ctx, fixed)
            except ValueError as problem:
                record["long_corrected_failure"] = str(problem)
        record["seconds"] = time.perf_counter() - clock
        cell["cases"][case] = record
        times_text = ", ".join(
            f"{k} {v['valid_time']:.2f}" for k, v in arms.items()
        )
        print(
            f"{system} {seed_id} {case}: {found.verdict}, misfit "
            f"{found.ratio_before:.3f} -> {found.ratio_after}; valid time "
            f"(LT) {times_text}; {record['seconds']:.0f} s",
            flush=True,
        )
    return cell


def check_criteria(cells: list[dict]) -> dict[str, list[str]]:
    """Return the failures of each criterion; an empty list is a pass."""
    failures: dict[str, list[str]] = {"C1": [], "C2": [], "C3": []}
    for cell in cells:
        name = f"{cell['system']} {cell['seed_id']}"
        cases = cell["cases"]
        for case, right in CASES.items():
            verdict = cases[case]["verdict"]
            if verdict != right:
                failures["C2"].append(f"{name}, {case}: {verdict}")
        exact, wrong = cases["exact"]["arms"], cases["parameters"]["arms"]
        gain = _valid(exact, "long_fit") - _valid(exact, "study_physics")
        if not gain >= GAIN_BAR:
            failures["C1"].append(f"{name}: gain {gain:.2f} LT")
        if "long_corrected" not in wrong:
            failures["C3"].append(f"{name}: no corrected forecast")
            continue
        error = max(map(abs, cases["parameters"]["parameter_error"].values()))
        if not error <= PARAMETER_BAR:
            failures["C3"].append(f"{name}: parameter error {error:.2%}")
        gain = _valid(wrong, "long_corrected") - _valid(wrong, "study_blend")
        if not gain >= GAIN_BAR:
            failures["C3"].append(f"{name}: gain {gain:.2f} LT over the blend")
        loss = _valid(exact, "long_fit") - _valid(wrong, "long_corrected")
        if not loss <= LOSS_BAR:
            failures["C3"].append(f"{name}: loss {loss:.2f} LT")
    return failures


def _valid(arms: dict, name: str) -> float:
    """Return the median valid time of one arm (Lyapunov times)."""
    return arms[name]["valid_time"]


def write_report(out: Path) -> int:
    """Join the cells of a folder, test the criteria and write the tables."""
    paths = {f"{s}_{d}": out / f"{s}_{d}.json" for s in SYSTEMS for d in SEEDS}
    missing = [name for name, path in paths.items() if not path.exists()]
    cells = [json.loads(p.read_text()) for p in paths.values() if p.exists()]
    failures = check_criteria(cells)
    lines = ["Development seeds, exploratory. Not study results.", ""]
    arms = ("study_physics", "study_blend", "long_fit", "long_corrected")
    lines += [
        "| System | Seed | Believed equations | Verdict | Misfit before "
        "| Misfit after | " + " | ".join(arms) + " |",
        "|---" * (6 + len(arms)) + "|",
    ]
    for cell in cells:
        for case, record in cell["cases"].items():
            after = record["misfit_after"]
            row = [cell["system"], cell["seed_id"], case, record["verdict"]]
            row += [f"{record['misfit_before']:.3f}"]
            row += ["" if after is None else f"{after:.3f}"]
            row += [
                (
                    f"{_valid(record['arms'], a):.2f}"
                    if a in record["arms"]
                    else ""
                )
                for a in arms
            ]
            lines.append("| " + " | ".join(row) + " |")
    lines += ["", "Median valid time in Lyapunov times.", ""]
    for name, failed in failures.items():
        state = "pass" if not failed and not missing else "FAIL"
        lines.append(f"- {name}: {state}" + "".join(f"; {f}" for f in failed))
    if missing:
        lines.append(f"- missing cells: {', '.join(missing)}")
    text = "\n".join(lines) + "\n"
    (out / "long_window.md").write_text(text)
    report = {
        "kind": "development comparison, not a study result",
        "missing": missing,
        "failures": failures,
        "cells": cells,
    }
    (out / "long_window.json").write_text(json.dumps(report, indent=1))
    print(text)
    return int(bool(missing) or any(failures.values()))


def main(argv: list[str] | None = None) -> int:
    """Run the comparison or write its report."""
    args = parse_arguments(argv)
    sys.path.insert(0, str(ROOT))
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
        print(f"long_window.py: {refusal}", file=sys.stderr)
        return 2
    args.out.mkdir(parents=True, exist_ok=True)
    for system in args.systems:
        for seed_id in args.seeds:
            cell = run_cell(system, seed_id, args.states, args.out)
            path = args.out / f"{system}_{seed_id}.json"
            path.write_text(json.dumps(cell, indent=1))
    return 0


if __name__ == "__main__":
    sys.exit(main())
