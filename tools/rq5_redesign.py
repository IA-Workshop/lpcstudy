#!/usr/bin/env python3
"""Diagnose, evaluate and time the redesigned PLP interventions of test T5b.

Test T5b of RQ5 sorts the *failed origins* by their response to two
interventions. An *origin* is a pair (test state, noise draw). It *fails*
if the blend error first exceeds the tolerance theta within the window.
The first PLP intervention (more Levenberg-Marquardt (LM) iterations) did
not pass check V4. This tool tests three multi-start candidates in its
place: G1 (perturbed starts), G2 (starts from the analog library
neighbors) and G3 (both). See AM-41b (PLP intervention redesign) in
docs/agent/notes/rq5/plan-master.md for the candidates and the selection
rule. The checks are those of ``tools/rq5_validate.py``:

* V2: the final LM cost of the candidate is not more than the baseline cost.
* V4: the shares of failed origins with gain ``g >= 0.05`` and with
  ``|g| >= 0.05`` are at least 0.10 and 0.15.
* V5: the median change of the squared state error is at most 0, and the
  upper 97.5 % bound of the mean log ratio is below 0.

This is a development tool for the seeds DEV-1 (selection) and DEV-3 (one
V4 check). It has two modes:

* ``eval``: rebuild the context of the seed on the current backend, run
  G1 to G3 on the failed origins of the stored cell, and write one JSON
  document. The backend shall be the one that wrote the store, and the tool
  checks the main digest.
* ``cost``: time the baseline and the candidates on the CPU, from the
  DEV-1 dump of ``tools/rq5_validate.py``.

Usage::

    python tools/rq5_redesign.py eval --seed-id DEV-1 --root RUNS --out FILE
    python tools/rq5_redesign.py cost --root RUNS --out FILE
"""

from __future__ import annotations

import argparse
import json
import pickle
import sys
import time
from pathlib import Path

import numpy as np

REPO = Path(__file__).resolve().parents[1]
if str(REPO) not in sys.path:
    sys.path.insert(0, str(REPO))
sys.path.insert(0, str(REPO / "tools"))

import rq5_validate as val  # noqa: E402
from lpcstudy.data import SystemContext, make_rng  # noqa: E402
from lpcstudy.ensemble import AnalogLibrary  # noqa: E402
from lpcstudy.rq5 import driver, store  # noqa: E402
from lpcstudy.rq5.guard import resolve_seed  # noqa: E402
from lpcstudy.rq5.interventions import (  # noqa: E402
    GAIN_THRESHOLD,
    MULTISTART,
    candidate_starts,
    estimate_seed_sq,
    multistart_estimate,
    multistart_forecast,
    relative_gain,
    window_loss,
)
from lpcstudy.rq5.origins import build_origins  # noqa: E402
from lpcstudy.rq5.spec import CellSpec  # noqa: E402

# The seeds that the tool accepts.
ALLOWED = ("DEV-1", "DEV-3")
# Systems, failure tolerance theta of each system, noise level (fraction of
# sigma_x), library size and window length (steps), as in rq5_validate.
SYSTEMS, THETA, NOISE, SIZE, STEPS = (
    val.SYSTEMS, val.THETA, val.NOISE, val.SIZE, val.STEPS
)
# A failed origin with an LM cost above this multiple of the noise floor
# counts as a poor fit (dimensionless).
FLOOR_FACTOR = 2.0
# Number of origins in each timing run.
COST_ORIGINS = 1000
# Number of timing runs. The cost is the median.
COST_REPEATS = 3


def _cell(root: Path, seed_id: str, system: str) -> Path:
    """Return the store folder of the validation cell of one system."""
    spec = CellSpec(system, NOISE, SIZE)
    return store.cell_directory(root, seed_id, system, spec.label)


def _share(mask: np.ndarray) -> float:
    """Return the fraction of True entries, or NaN for an empty mask."""
    return float(mask.mean()) if mask.size else float("nan")


def _noise_floor(ctx: SystemContext, noise: float) -> float:
    """Return the expected window cost of a correct fit, ``(D - m) rho^2``.

    ``D`` is the embedding dimension, ``m`` the number of estimator targets
    and ``rho`` the noise level (fraction of sigma_x).
    """
    return (ctx.embed_dim - ctx.estimator_targets.shape[1]) * noise**2


def _scores(
    weight: np.ndarray, cp0: np.ndarray, plp0: np.ndarray, new_err: np.ndarray,
    rows: tuple[np.ndarray, np.ndarray], base_sq: np.ndarray, new_sq: np.ndarray,
    lm0: np.ndarray, lm_new: np.ndarray, failed: np.ndarray, seed: int, tag: str,
) -> dict[str, object]:
    """Return the checks V2, V4 and V5 of one candidate on the failed origins.

    ``rows`` holds the state and draw indices of the failed origins. The
    baseline arrays ``cp0``, ``plp0``, ``base_sq`` and ``lm0`` come from the
    store, and ``new_err``, ``new_sq`` and ``lm_new`` from the candidate.
    ``seed`` and ``tag`` select the random stream of the block bootstrap.

    Returns
    -------
    dict[str, object]
        The values of the checks, the gain quantiles, a pass flag of each
        check, and ``pass`` if V2, V4 and V5 all pass.
    """
    states, draws = rows
    w = weight[states, draws][:, None, :]
    c0 = cp0[states, draws][:, None, :]
    base = window_loss(w, c0, plp0[states, draws][:, None, :])
    new = window_loss(w, c0, new_err[:, None, :])
    gain = relative_gain(base, new)[:, 0]
    finite = np.isfinite(lm0) & np.isfinite(lm_new)
    violation = finite & (lm_new > lm0 * (1 + 1e-12))
    log_full = np.zeros(failed.shape)
    log_full[states, draws] = np.log(new_sq / base_sq)
    block = val._block_ci(log_full, failed & np.isfinite(log_full), seed, tag)
    out = {
        "V2_violations": int(violation.sum()),
        "V2_nonfinite": int((~finite).sum()),
        "V4_share_g_ge_0.05": _share(gain >= GAIN_THRESHOLD),
        "V4_share_abs_g_ge_0.05": _share(np.abs(gain) >= GAIN_THRESHOLD),
        "V5_median_change": float(np.median(new_sq - base_sq)),
        "V5_log_ratio": block,
        "gain_quantiles_5_50_95": [
            float(q) for q in np.quantile(gain, [0.05, 0.5, 0.95])
        ],
    }
    out["V4_pass"] = bool(
        out["V4_share_g_ge_0.05"] >= 0.10
        and out["V4_share_abs_g_ge_0.05"] >= 0.15
    )
    out["V5_pass"] = bool(
        out["V5_median_change"] <= 0 and block["upper_97_5"] < 0
    )
    out["V2_pass"] = out["V2_violations"] == 0
    out["pass"] = out["V2_pass"] and out["V4_pass"] and out["V5_pass"]
    return out


def run_eval(root: Path, seed_id: str, out: Path) -> None:
    """Diagnose and evaluate G1 to G3 on the failed origins of one seed.

    The diagnosis compares the LM cost and the squared state error of the
    failed origins with the noise floor and with the other origins. It also
    fits from the true start state (an oracle diagnostic only).

    Raises
    ------
    SystemExit
        If the seed is not in ``ALLOWED``.
    ValueError
        If the rebuilt context or histories differ from the store.
    """
    # Import here: only the two modes need jax.
    import jax

    if seed_id not in ALLOWED:
        raise SystemExit(f"{seed_id} is not used by RQ5-11b")
    seed = resolve_seed(seed_id)
    study = driver.build_study(seed_id, "phasej", REPO / "runs/dev/rq5/scratch-11b" / seed_id)
    steps = np.arange(1, STEPS + 1)
    report: dict[str, object] = {
        "seed": seed_id, "backend": jax.default_backend(), "systems": {},
    }
    for system in SYSTEMS:
        directory = _cell(root, seed_id, system)
        data = store.read_deployable(directory)
        oracle = store.read_oracle(directory)
        meta = store.read_meta(directory)
        ctx = study.context(system)
        if meta["digests"]["main_digest"] != ctx.meta["main_digest"]:
            raise ValueError(f"{system}: rebuilt context differs from the store")
        setup = study.setup(ctx, NOISE)
        estimator = setup.estimator
        library = AnalogLibrary.build(ctx, NOISE, SIZE, study.config.horizon_max)
        origins = build_origins(
            study, ctx, "test", NOISE, data["history"].shape[1],
            length=2 * ctx.history + 1, seed_id=seed_id,
        )
        if not np.array_equal(origins.windows, data["history"]):
            raise ValueError(f"{system}: rebuilt histories differ from the store")
        truth = origins.future_clean[:, :STEPS]
        inputs = val._inputs(data["history"], ctx)
        failed = val._failed(data, system)
        states, draws = np.nonzero(failed)
        rows = (states, draws)
        flat = inputs[states, draws]
        weight = data["weight_a5"][..., :STEPS]
        cp0, plp0 = data["cp_err"][..., :STEPS], data["plp_err"][..., :STEPS]
        lm0 = data["lm_residual0"][states, draws]
        base_sq = oracle["oracle_est_seed_sq_0"][states, draws]
        times = origins.times[states]
        entry: dict[str, object] = {
            "theta": THETA[system], "failed": int(failed.sum()),
            "origins": int(failed.size),
        }
        floor = _noise_floor(ctx, NOISE)
        truth_start = (
            ctx.eval_states[times - ctx.history] - ctx.state_mean
        ) @ ctx.whiten.T
        _, truth_cost, _ = multistart_estimate(
            estimator, flat, truth_start[:, None, :], 15
        )
        not_failed = ~failed
        entry["diagnosis"] = {
            "noise_floor_cost": floor,
            "base_cost_median_failed": float(np.median(lm0)),
            "base_cost_median_not_failed": float(
                np.median(data["lm_residual0"][not_failed])
            ),
            "share_failed_cost_above_2x_floor": _share(lm0 > FLOOR_FACTOR * floor),
            "share_failed_truth_start_cost_lower": _share(
                truth_cost < lm0 * (1 - 1e-6)
            ),
            "share_failed_truth_start_cost_lower_by_half": _share(
                truth_cost < 0.5 * lm0
            ),
            "median_state_sq_failed": float(np.median(base_sq)),
            "median_state_sq_not_failed": float(
                np.median(oracle["oracle_est_seed_sq_0"][not_failed])
            ),
            "share_failed_state_sq_above_1e-2": _share(base_sq > 1e-2),
            "share_failed_state_sq_above_5x_not_failed_median": _share(
                base_sq
                > 5 * np.median(oracle["oracle_est_seed_sq_0"][not_failed])
            ),
        }
        entry["candidates"] = {}
        for name, iterations in MULTISTART.items():
            rng = make_rng(seed, system, "rq5-11b-starts")
            began = time.time()
            extra = candidate_starts(name, estimator, library, flat, rng)
            pred, est, lm_new, counts = multistart_forecast(
                setup, estimator, flat[:, None, :], steps, extra, iterations
            )
            wall = time.time() - began
            err, clips = driver._arm_errors(pred, truth[states], "plp")
            new_sq = estimate_seed_sq(ctx, est, times, 1)[:, 0]
            result = _scores(
                weight, cp0, plp0, err[:, 0], rows, base_sq, new_sq, lm0,
                lm_new.reshape(-1), failed, seed, f"{system}-{name}",
            )
            result["counts"] = counts | clips
            result["starts"] = int(extra.shape[1]) + 1
            result["iterations"] = iterations
            result["wall_seconds_on_backend"] = wall
            entry["candidates"][name] = result
            print(system, name, result["V4_share_g_ge_0.05"],
                  result["V5_log_ratio"]["upper_97_5"], flush=True)
        report["systems"][system] = entry
    out.write_text(json.dumps(report, indent=1, sort_keys=True))


def run_cost(root: Path, out: Path) -> None:
    """Time the baseline and the candidates on the CPU from the DEV-1 dump.

    Each timing first runs once on 50 origins to compile. The cost is the
    median of ``COST_REPEATS`` runs, in seconds for each origin.

    Raises
    ------
    SystemExit
        If the JAX backend is not the CPU.
    """
    # Import here: only the two modes need jax.
    import jax

    if jax.default_backend() != "cpu":
        raise SystemExit("cost mode needs JAX_PLATFORMS=cpu")
    seed_id = "DEV-1"
    seed = resolve_seed(seed_id)
    study = driver.build_study(seed_id, "phasej", REPO / "runs/dev/rq5/scratch-cpu" / seed_id)
    steps = np.arange(1, STEPS + 1)
    report: dict[str, object] = {"threads": "LPC_THREADS=4", "systems": {}}
    for system in SYSTEMS:
        data = store.read_deployable(_cell(root, seed_id, system))
        with open(root / seed_id / "validation" / f"state_{system}.pkl", "rb") as f:
            state = pickle.load(f)
        ctx = state["ctx"]
        study._contexts[(system, ctx.embed_dim)] = ctx
        study._networks[(system, ctx.embed_dim, ctx.delay, NOISE)] = state["network"]
        setup = study.setup(ctx, NOISE)
        library = AnalogLibrary.build(ctx, NOISE, SIZE, study.config.horizon_max)
        inputs = val._inputs(data["history"], ctx).reshape(-1, ctx.embed_dim)
        pick = make_rng(seed, system, "rq5-11b-cost").choice(
            inputs.shape[0], COST_ORIGINS, replace=False
        )
        flat = inputs[pick]
        row: dict[str, float] = {}
        # Import here: only the cost mode uses plp_forecast.
        from lpcstudy.rq5.interventions import plp_forecast

        plp_forecast(setup, setup.estimator, flat[:50, None, :], steps)
        times = []
        for _ in range(COST_REPEATS):
            began = time.time()
            plp_forecast(setup, setup.estimator, flat[:, None, :], steps)
            times.append(time.time() - began)
        row["base"] = float(np.median(times)) / COST_ORIGINS
        for name, iterations in MULTISTART.items():
            rng = make_rng(seed, system, "rq5-11b-cost-starts")
            warm = candidate_starts(name, setup.estimator, library, flat[:50], rng)
            multistart_forecast(
                setup, setup.estimator, flat[:50, None, :], steps, warm, iterations
            )
            times = []
            for _ in range(COST_REPEATS):
                began = time.time()
                extra = candidate_starts(name, setup.estimator, library, flat, rng)
                multistart_forecast(
                    setup, setup.estimator, flat[:, None, :], steps, extra,
                    iterations,
                )
                times.append(time.time() - began)
            row[name] = float(np.median(times)) / COST_ORIGINS
        report["systems"][system] = row
        print(system, row, flush=True)
    out.write_text(json.dumps(report, indent=1, sort_keys=True))


def main(argv: list[str]) -> int:
    """Run one mode and return the exit code 0.

    Parameters
    ----------
    argv : list[str]
        Command-line arguments, without the program name.
    """
    parser = argparse.ArgumentParser(allow_abbrev=False, description=__doc__)
    parser.add_argument("mode", choices=("eval", "cost"))
    parser.add_argument("--root", type=Path, required=True)
    parser.add_argument("--seed-id", default="DEV-1")
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args(argv)
    if args.mode == "eval":
        run_eval(args.root, args.seed_id, args.out)
    else:
        run_cost(args.root, args.out)
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
