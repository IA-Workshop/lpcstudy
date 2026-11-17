#!/usr/bin/env python3
"""RQ5-11 intervention validation V1 to V7 on DEV-1 (AM-23 to AM-25).

DEVELOPMENT tool, development seed DEV-1 only. ``cpu`` reruns the PLP
interventions of the failed origins and the costs on the CPU; ``analyze`` reads
the driver store and the CPU file, evaluates the checks and the fixed selection
rule, and prints one JSON document.

Usage::

    python tools/rq5_validate.py cpu --root runs/dev/rq5
    python tools/rq5_validate.py analyze --root runs/dev/rq5
"""

from __future__ import annotations

import argparse
import dataclasses
import json
import sys
import time
from pathlib import Path

import numpy as np

REPO = Path(__file__).resolve().parents[1]
if str(REPO) not in sys.path:
    sys.path.insert(0, str(REPO))

from lpcstudy.data import SystemContext, make_rng  # noqa: E402
from lpcstudy.ensemble import AnalogLibrary  # noqa: E402
from lpcstudy.rq5 import driver, store  # noqa: E402
from lpcstudy.rq5.guard import resolve_seed  # noqa: E402
from lpcstudy.rq5.interventions import (  # noqa: E402
    GAIN_THRESHOLD,
    WINDOW,
    cp_forecast,
    enhanced_estimator,
    failed_origins,
    plp_forecast,
    relative_gain,
    window_loss,
)
from lpcstudy.rq5.origins import build_origins  # noqa: E402
from lpcstudy.rq5.spec import CellSpec  # noqa: E402
from lpcstudy.systems import F2_STARTS  # noqa: E402

SEED_ID = "DEV-1"
SYSTEMS = ("lorenz63", "rossler", "chua")
THETA = {"lorenz63": 0.2, "rossler": 0.1, "chua": 0.2}
NOISE, SIZE = 0.01, 10_000
STEPS = 36
ITERATIONS = (15, 30, 60)
REPEAT = 500
COST_BATCH, COST_BATCHES = 2000, 5
BLOCK, RESAMPLES = 5, 2000
V7_WIDEN = 0.002


def _cell(root: Path, system: str) -> Path:
    spec = CellSpec(system, NOISE, SIZE)
    return store.cell_directory(root, SEED_ID, system, spec.label)


def _failed(data: dict[str, np.ndarray], system: str) -> np.ndarray:
    return failed_origins(
        data["weight_a5"][..., :STEPS],
        data["cp_err"][..., :STEPS],
        data["plp_err"][..., :STEPS],
        data["verify_noise"][..., :STEPS],
        THETA[system],
    )


def _inputs(history: np.ndarray, ctx: SystemContext) -> np.ndarray:
    last = history.shape[-1] - 1
    return history[..., last - np.arange(ctx.embed_dim) * ctx.delay]


def _gain(
    weight: np.ndarray, cp0: np.ndarray, plp0: np.ndarray, plp_new: np.ndarray,
    window: int = WINDOW,
) -> np.ndarray:
    base = window_loss(weight, cp0, plp0, window)
    return relative_gain(base, window_loss(weight, cp0, plp_new, window))


def run_dump(root: Path) -> None:
    """Pickle the GPU contexts and trained networks the driver used."""
    import pickle

    import jax

    if jax.default_backend() == "cpu":
        raise SystemExit("dump mode needs the GPU backend")
    resolve_seed(SEED_ID)
    study = driver.build_study(SEED_ID, "phasej", root / "scratch" / SEED_ID)
    out = root / SEED_ID / "validation"
    out.mkdir(parents=True, exist_ok=True)
    for system in SYSTEMS:
        ctx = study.context(system)
        setup = study.setup(ctx, NOISE)
        network = setup.estimator.network
        network = dataclasses.replace(
            network, params=jax.tree_util.tree_map(np.asarray, network.params)
        )
        digests = store.read_meta(_cell(root, system))["digests"]
        if digests["main_digest"] != ctx.meta["main_digest"]:
            raise ValueError(f"{system}: GPU rebuild differs from the store")
        with open(out / f"state_{system}.pkl", "wb") as handle:
            pickle.dump({"ctx": ctx, "network": network}, handle)


def run_cpu(root: Path) -> None:
    """Rerun the failed-origin interventions and the costs on the CPU."""
    import pickle

    import jax

    if jax.default_backend() != "cpu":
        raise SystemExit("cpu mode needs JAX_PLATFORMS=cpu")
    resolve_seed(SEED_ID)
    study = driver.build_study(SEED_ID, "phasej", root / "scratch-cpu" / SEED_ID)
    out = root / SEED_ID / "validation"
    out.mkdir(parents=True, exist_ok=True)
    steps = np.arange(1, STEPS + 1)
    for system in SYSTEMS:
        data = store.read_deployable(_cell(root, system))
        with open(out / f"state_{system}.pkl", "rb") as handle:
            state = pickle.load(handle)
        ctx = state["ctx"]
        study._contexts[(system, ctx.embed_dim)] = ctx
        study._networks[(system, ctx.embed_dim, ctx.delay, NOISE)] = state["network"]
        setup = study.setup(ctx, NOISE)
        origins = build_origins(
            study, ctx, "test", NOISE, data["history"].shape[1],
            length=2 * ctx.history + 1, seed_id=SEED_ID,
        )
        if not np.array_equal(origins.windows, data["history"]):
            raise ValueError(f"{system}: rebuilt histories differ from the store")
        truth = origins.future_clean[:, :STEPS]
        inputs = _inputs(data["history"], ctx)
        failed = _failed(data, system)
        states, draws = np.nonzero(failed)

        def forecast(estimator, rows, cols):
            noisy = inputs[rows, cols][:, None, :]
            pred, est, lm, _ = plp_forecast(setup, estimator, noisy, steps)
            err, _ = driver._arm_errors(pred, truth[rows], "plp")
            return err[:, 0], lm.residual.reshape(-1)

        result: dict[str, object] = {
            "system": system, "theta": THETA[system], "failed": int(failed.sum()),
            "backend": jax.default_backend(),
            "weights_digest_gpu": store.read_meta(_cell(root, system))["digests"],
        }
        timings = {}
        start = time.time()
        err0, lm0 = forecast(setup.estimator, states, draws)
        timings["base"] = time.time() - start
        arrays = {"states": states, "draws": draws, "err0": err0, "lm0": lm0}
        for iters in ITERATIONS:
            estimator = enhanced_estimator(setup.estimator, F2_STARTS, iters)
            start = time.time()
            err, lm = forecast(estimator, states, draws)
            timings[f"f2_{iters}"] = time.time() - start
            arrays[f"err_{iters}"], arrays[f"lm_{iters}"] = err, lm
        estimator = enhanced_estimator(setup.estimator, F2_STARTS, 30)
        again, lm_again = forecast(estimator, states[:REPEAT], draws[:REPEAT])
        result["v6_bitwise_same_device"] = bool(
            np.array_equal(again, arrays["err_30"][:REPEAT])
            and np.array_equal(lm_again, arrays["lm_30"][:REPEAT])
        )
        result["v6_repeat_origins"] = int(min(REPEAT, states.size))
        result["seconds_failed_origins"] = timings
        np.savez_compressed(out / f"cpu_{system}.npz", **arrays)
        flat_states, flat_draws = np.divmod(
            np.arange(data["history"].shape[0] * data["history"].shape[1]),
            data["history"].shape[1],
        )
        rng = make_rng(study.config.seed, system, "rq5-11-cost")
        costs = {}
        for name, iters in (("plp_base", None), ("plp_f2_30", 30), ("plp_f2_60", 60)):
            estimator = (
                setup.estimator
                if iters is None
                else enhanced_estimator(setup.estimator, F2_STARTS, iters)
            )
            forecast(estimator, flat_states[:50], flat_draws[:50])
            per = []
            for _ in range(COST_BATCHES):
                pick = rng.choice(flat_states.size, COST_BATCH, replace=False)
                start = time.time()
                forecast(estimator, flat_states[pick], flat_draws[pick])
                per.append((time.time() - start) / COST_BATCH)
            costs[name] = float(np.median(per))
        cp_costs = {}
        for size in (SIZE, 100_000):
            start = time.time()
            library = AnalogLibrary.build(ctx, NOISE, size, study.config.horizon_max)
            build = time.time() - start
            noisy = inputs.reshape(-1, inputs.shape[-1])
            cp_forecast(library, noisy[:50, None, :], steps, setup.n_analogs)
            per = []
            for _ in range(COST_BATCHES):
                pick = rng.choice(noisy.shape[0], COST_BATCH, replace=False)
                start = time.time()
                cp_forecast(
                    library, noisy[pick][:, None, :], steps, setup.n_analogs
                )
                per.append((time.time() - start) / COST_BATCH)
            cp_costs[str(size)] = {
                "query_s_per_origin": float(np.median(per)),
                "build_s": build,
                "amortized_s_per_origin": float(np.median(per))
                + build / noisy.shape[0],
            }
        result["cost_s_per_origin"] = costs
        result["cp_cost"] = cp_costs
        result["threads"] = "LPC_THREADS=4"
        (out / f"cpu_{system}.json").write_text(json.dumps(result, indent=2))
        print(system, "done", flush=True)


def _block_ci(
    stat_rows: np.ndarray, valid: np.ndarray, seed: int, system: str
) -> dict[str, float]:
    """Moving-block bootstrap (states in time order) of the mean over valid rows."""
    n = stat_rows.shape[0]
    rng = make_rng(seed, system, "rq5-11-v5")
    sums = np.where(valid, stat_rows, 0.0).sum(axis=1)
    counts = valid.sum(axis=1)
    starts_max = max(n - BLOCK, 0)
    reps = -(-n // BLOCK)
    values = np.empty(RESAMPLES)
    for b in range(RESAMPLES):
        starts = rng.integers(0, starts_max + 1, reps)
        idx = (starts[:, None] + np.arange(BLOCK)).ravel()[:n]
        idx = np.minimum(idx, n - 1)
        values[b] = sums[idx].sum() / max(counts[idx].sum(), 1)
    return {
        "mean": float(sums.sum() / max(counts.sum(), 1)),
        "upper_97_5": float(np.quantile(values, 0.975)),
        "upper_95_one_sided": float(np.quantile(values, 0.95)),
        "lower_2_5": float(np.quantile(values, 0.025)),
    }


def _share(mask: np.ndarray) -> float:
    return float(mask.mean()) if mask.size else float("nan")


def analyze(root: Path) -> dict[str, object]:
    """Evaluate V1 to V7 and the selection rule from the stored arrays."""
    seed = resolve_seed(SEED_ID)
    report: dict[str, object] = {"seed": SEED_ID, "systems": {}}
    q99_all: list[float] = []
    for system in SYSTEMS:
        directory = _cell(root, system)
        data = store.read_deployable(directory)
        oracle = store.read_oracle(directory)
        weight = data["weight_a5"][..., :STEPS]
        cp0, plp0 = data["cp_err"][..., :STEPS], data["plp_err"][..., :STEPS]
        failed = _failed(data, system)
        n_failed = int(failed.sum())
        row: dict[str, object] = {"theta": THETA[system], "failed": n_failed,
                                  "origins": int(failed.size)}
        cp1 = data["cp_err1"]
        g_cp = relative_gain(
            window_loss(weight, cp0, plp0), window_loss(weight, cp1, plp0)
        )
        row["V3_violations"] = int(np.count_nonzero(data["distance1"] > data["distance0"]))
        cp_gain = g_cp[failed]
        row["cp"] = {
            "V4_share_g_ge_0.05": _share(cp_gain >= GAIN_THRESHOLD),
            "V4_share_abs_g_ge_0.05": _share(np.abs(cp_gain) >= GAIN_THRESHOLD),
        }
        log_cp = np.log(oracle["oracle_analog_seed_sq_1"] / oracle["oracle_analog_seed_sq_0"])
        row["cp"]["V5_median_change"] = float(
            np.median((oracle["oracle_analog_seed_sq_1"] - oracle["oracle_analog_seed_sq_0"])[failed])
        )
        row["cp"]["V5_log_ratio"] = _block_ci(log_cp, failed & np.isfinite(log_cp), seed, system + "-cp")
        row["cp"]["V4_pass"] = bool(
            row["cp"]["V4_share_g_ge_0.05"] >= 0.10
            and row["cp"]["V4_share_abs_g_ge_0.05"] >= 0.15
        )
        row["cp"]["V5_pass"] = bool(
            row["cp"]["V5_median_change"] <= 0
            and row["cp"]["V5_log_ratio"]["upper_97_5"] < 0
        )
        for variant in ("f2_30", "f2_60"):
            plp2 = data[f"plp_err2_{variant}"]
            gain = _gain(weight, cp0, plp0, plp2)
            lm0, lm2 = data["lm_residual0"], data[f"lm_residual2_{variant}"]
            finite = np.isfinite(lm0) & np.isfinite(lm2)
            violation = finite & (lm2 > lm0 * (1 + 1e-12))
            sel = gain[failed]
            sq0 = oracle["oracle_est_seed_sq_0"]
            sq2 = oracle[f"oracle_est_seed_sq_{variant}"]
            log_plp = np.log(sq2 / sq0)
            entry = {
                "V2_violations": int(violation.sum()),
                "V2_violations_failed": int((violation & failed).sum()),
                "V2_nonfinite": int((~finite).sum()),
                "V4_share_g_ge_0.05": _share(sel >= GAIN_THRESHOLD),
                "V4_share_abs_g_ge_0.05": _share(np.abs(sel) >= GAIN_THRESHOLD),
                "V5_median_change": float(np.median((sq2 - sq0)[failed])),
                "V5_log_ratio": _block_ci(log_plp, failed & np.isfinite(log_plp), seed, f"{system}-{variant}"),
                "violation_origins": [
                    [int(a), int(b)] for a, b in zip(*np.nonzero(violation))
                ][:200],
            }
            entry["V4_pass"] = bool(
                entry["V4_share_g_ge_0.05"] >= 0.10
                and entry["V4_share_abs_g_ge_0.05"] >= 0.15
            )
            entry["V5_pass"] = bool(
                entry["V5_median_change"] <= 0
                and entry["V5_log_ratio"]["upper_97_5"] < 0
            )
            row[variant] = entry
        g30 = _gain(weight, cp0, plp0, data["plp_err2_f2_30"])[failed]
        g60 = _gain(weight, cp0, plp0, data["plp_err2_f2_60"])[failed]
        diff = np.abs(g60 - g30)
        row["V7_gpu_30_vs_60"] = {
            "q99_abs_dg": float(np.quantile(diff, 0.99)) if diff.size else None,
            "share_response_flip": _share((g30 >= GAIN_THRESHOLD) != (g60 >= GAIN_THRESHOLD)),
        }
        cpu_path = root / SEED_ID / "validation" / f"cpu_{system}.npz"
        if cpu_path.exists():
            cpu = np.load(cpu_path)
            meta = json.loads(cpu_path.with_suffix(".json").read_text())
            states, draws = cpu["states"], cpu["draws"]
            cpu_g = {}
            w = weight[states, draws][:, None, :]
            cpu_cp0 = cp0[states, draws][:, None, :]
            base = window_loss(w, cpu_cp0, cpu["err0"][:, None, :])
            for i in ITERATIONS:
                loss = window_loss(w, cpu_cp0, cpu[f"err_{i}"][:, None, :])
                cpu_g[i] = relative_gain(base, loss)[:, 0]
            gpu_g30 = _gain(weight, cp0, plp0, data["plp_err2_f2_30"])[states, draws]
            gpu_g60 = _gain(weight, cp0, plp0, data["plp_err2_f2_60"])[states, draws]
            d30 = np.abs(cpu_g[30] - gpu_g30)
            d60 = np.abs(cpu_g[60] - gpu_g60)
            q99_cpu_gpu = float(np.quantile(np.concatenate([d30, d60]), 0.99))
            d7 = np.abs(cpu_g[60] - cpu_g[30])
            flips = (cpu_g[60] >= GAIN_THRESHOLD) != (cpu_g[30] >= GAIN_THRESHOLD)
            flips15 = (cpu_g[15] >= GAIN_THRESHOLD) != (cpu_g[30] >= GAIN_THRESHOLD)
            row["V6"] = {
                "bitwise_same_device_cpu": meta["v6_bitwise_same_device"],
                "repeat_origins": meta["v6_repeat_origins"],
                "q99_abs_dg_cpu_vs_gpu": q99_cpu_gpu,
                "max_abs_dg_cpu_vs_gpu": float(np.max(np.concatenate([d30, d60]))),
                "weights_digest_note": "CPU reruns the GPU-trained psi from the dumped state",
            }
            row["V7"] = {
                "q99_abs_g60_minus_g30": float(np.quantile(d7, 0.99)),
                "q99_abs_g30_minus_g15": float(np.quantile(np.abs(cpu_g[30] - cpu_g[15]), 0.99)),
                "share_response_change_60_vs_30": _share(flips),
                "share_response_change_15_vs_30": _share(flips15),
                "device": "cpu",
            }
            q99_all += [q99_cpu_gpu, row["V7"]["q99_abs_g60_minus_g30"]]
            lm0c = cpu["lm0"]
            lm30 = cpu["lm_30"]
            lm60 = cpu["lm_60"]
            row["V2_cpu_recheck"] = {
                "cpu_violations_f2_30_failed": int(np.count_nonzero(lm30 > lm0c * (1 + 1e-12))),
                "cpu_violations_f2_60_failed": int(np.count_nonzero(lm60 > lm0c * (1 + 1e-12))),
            }
            row["cpu_costs"] = {k: meta[k] for k in ("cost_s_per_origin", "cp_cost")}
        report["systems"][system] = row
    report["q99_candidates"] = q99_all
    return report


def main(argv: list[str]) -> int:
    """Run one mode."""
    parser = argparse.ArgumentParser(allow_abbrev=False, description=__doc__)
    parser.add_argument("mode", choices=("dump", "cpu", "analyze"))
    parser.add_argument("--root", type=Path, default=REPO / "runs/dev/rq5")
    args = parser.parse_args(argv)
    if args.mode == "dump":
        run_dump(args.root)
    elif args.mode == "cpu":
        run_cpu(args.root)
    else:
        print(json.dumps(analyze(args.root), indent=1, sort_keys=True))
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
