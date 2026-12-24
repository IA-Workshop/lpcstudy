"""Run every cell of a manifest for one seed, in one process and one study.

The study design is docs/study/proposal_and_methods_v3.md (v3). The tests
of research question 5 (RQ5) share this driver. A *cell* is one (system,
noise, library size) setting, and the *manifest* of a seed lists the cells
(``sweep.build_manifest``). One process and one ``Study`` run all cells of
a seed. Separate processes can train different weights of the PLP state
estimator, so one process makes sure that all tests use the same weights.
See AM-3 (one driver per seed) in docs/agent/notes/rq5/plan-master.md.

For each cell, the driver runs the hybrid of CP and PLP (``run_hybrid``,
with ``fit_rules`` and ``rule_weights``), the origins, the training series
and the intervention conditions of the failure diagnosis (test T5b). An
*origin* is a pair (test state, noise draw). For the cells of the
condition pairs of the shift test (T5c), it also computes the oracle
moments. It writes one store cell for each manifest cell, and logs the
peak resident memory and the timings. The ``weights_digest`` of the
estimator at each noise level goes into ``meta.json`` of each cell, so
that an analysis can make sure that the weights are equal.

Key table
---------
A cell is the directory ``<root>/<DEV-n>/<system>/<label>/``. In the shapes,
``n`` is the number of test states (4000 at preset ``phasej``), ``E`` the
number of evaluation draws, ``H`` the censoring horizon (steps) and ``W``
the longest history window (steps). ``R`` is the number of shift-test
rows: every construction and calibration state, then the first
``moment_states`` test states. A horizon axis covers steps 1 to ``H``
unless stated.

``deployable.npz``, every cell:

* ``test_times`` ``(n,)``: time index of each test state.
* ``cp_err``, ``plp_err``, ``verify_noise`` ``(n, E, H)``: the errors
  against the noise-free truth after the v3 clip, and the verification
  noise.
* ``errors_a5`` ``(n, E, H)``: blended error of the deployable rule A5
  (key ``t5a.ERRORS_A_KEY``). ``weight_a5`` ``(n, E, H)`` is its CP
  weight. A5 blends CP and PLP with a weight from the LPC profile.
* ``errors_a2``, ``errors_a3``, ``errors_a4`` ``(n, E, nE)``: the other
  deployable rules at the ``nE`` evaluation horizons ``eval_horizons``.
* ``eval_horizons`` ``(nE,)``, in steps.
* ``profile_test`` ``(n, E, 4)``: the LPC profile of the test states.
* ``distance0``, ``lm_residual0`` ``(n, E)``: the baseline CP distance
  and the final cost of the Levenberg-Marquardt (LM) fit of PLP.
* ``history`` ``(n, E, W)``: matched noisy windows from ``rq5.origins``.
* ``training_series`` ``(L,)``: the noisy library series of CP.
* ``a5_feature``, ``a5_threshold``, ``a5_left``, ``a5_right`` ``(T,)``:
  the arrays of the fitted A5 regime tree, as in sklearn ``tree_``. A
  node goes left if ``float32(x[feature]) <= threshold``. A leaf has
  ``a5_left == -1``. ``a5_leaf_ids`` ``(K,)`` are the leaf nodes, and
  ``a5_weights`` ``(K, nH)`` the regime weights over steps 1 to ``nH``.
  ``a5_background`` ``(B, 4)`` holds ``A5_BACKGROUND`` profiles of the
  construction split, drawn with
  ``make_rng(seed, system, "rq5-t5d-background")`` for test T5d.
* ``errors_ngrc`` ``(n, E, H)``: only if the driver has an NGRC hook
  (key ``t5a.ERRORS_B_KEY``). The NGRC stage of T5a (``rq5.ngrc_stage``)
  writes it to ``ngrc_errors.npz`` beside the cell instead, and the T5a
  analysis reads that file.

``deployable.npz``, every cell, steps 1 to 36. Condition 1 exists only if
``ENHANCED_SIZE`` has a larger library for the cell:

* ``cp_err1`` ``(n, E, 36)``, ``distance1`` ``(n, E)``: condition 1, CP
  with the library of ``ENHANCED_SIZE``.
* ``plp_err2_g2`` ``(n, E, 36)``, ``lm_residual2_g2`` ``(n, E)``:
  condition 2, the PLP intervention G2, for every origin. Its label is
  ``PLP_INTERVENTION`` ("G2, not validated"). The F2 candidates do not
  run.

``deployable.npz``, shift-test cells (the pairs of
``sweep.CHANGED_PAIRS``):

* ``state_index`` ``(R,)``, ``is_test`` ``(R,)`` bool.
* ``profile_deployable`` ``(R, E, 4)``, ``delay_eval`` ``(R, E, D)``.

``oracle.npz``, every cell:

* ``w_star`` ``(n, H)``: best CP weight of the test states from the
  M = 200 oracle moments of the core cell.
* ``oracle_errors_a4o``, ``oracle_errors_astar`` ``(n, E, nE)``: the rules
  that use oracle seeds or moments, at the evaluation horizons.
* ``oracle_analog_seed_sq_0``, ``oracle_est_seed_sq_0`` and
  ``oracle_est_seed_sq_g2`` ``(n, E)``, and ``oracle_analog_seed_sq_1``
  where condition 1 exists.

``oracle.npz``, shift-test cells:

* ``oracle_sq_cp``, ``oracle_sq_plp``, ``oracle_cross`` ``(R, G, nH)``,
  ``oracle_horizons`` ``(nH,)``, ``oracle_analog_seed_sq`` and
  ``oracle_est_seed_sq`` ``(R, G)``, for ``G`` groups of draws.
* ``oracle_handled`` ``(R, 8)`` int64 (sum over the groups) and
  ``oracle_clip_entries`` ``(3,)`` int64 (sum over groups and splits).
* ``profile_oracle`` ``(R, E, 4)``: the oracle profile, repeated over the
  ``E`` draws to give it the shape of the other input sets.

The labels and predictions of T5b (``t5b_label``, ``t5b_pred_lpc``,
``t5b_pred_emp``) are not driver outputs. The T5b analysis stage computes
the labels from ``cp_err``, ``plp_err``, ``errors_a5`` and the condition
arrays. It computes the predictions from ``profile_test``,
``lm_residual0`` and ``history``, and writes them to
``t5b_predictions.npz`` (``store.write_predictions``).

``meta.json`` holds these keys:

* ``commit``, ``device``, ``timings`` (seconds for each step),
  ``taps`` (embedding dimension and delay) and ``peak_rss_mb``.
* ``costs``: seconds per origin of each action on the device of the
  driver, from the timings of the conditions. The keys are ``cp`` for
  condition 1 where it ran, ``plp_g2`` for condition 2, and ``origins``,
  the number of origins. Test T5e reads them if it has no frozen
  constants.
* ``plp_intervention`` ("G2, not validated").
* ``digests``: ``main_digest`` and the ``weights_digest`` entries of the
  estimator.
* ``counters`` (draw counters, clip entries, condition checks) and
  ``label``.
"""

from __future__ import annotations

import logging
import resource
import subprocess
import time
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path

import jax
import numpy as np

from lpc.blend.profile import deployable_profile
from lpc.blend.weight import oracle_weight
from lpc.forecast.analog import AnalogLibrary
from lpc.forecast.clipping import DRAW_COUNTERS, ENTRY_COUNTERS
from lpc.randomness import make_rng
from lpcstudy.cells.study import Study
from lpcstudy.config import PRESETS
from lpcstudy.phase_j.analysis import LABEL
from lpcstudy.records import oracle_profile
from lpcstudy.rq5 import store
from lpcstudy.rq5.baseline import HybridResult, run_hybrid
from lpcstudy.rq5.guard import resolve_seed
from lpcstudy.rq5.interventions import (
    MULTISTART,
    analog_seed_sq,
    candidate_starts,
    condition_errors,
    cp_forecast,
    estimate_seed_sq,
    multistart_forecast,
    plp_forecast,
)
from lpcstudy.rq5.moments import GroupMoments, grouped_moments
from lpcstudy.rq5.origins import EvalOrigins, build_origins, training_series
from lpcstudy.rq5.spec import CellSpec, Manifest
from lpcstudy.rq5.sweep import CHANGED_PAIRS, ENHANCED_SIZE, PLP_INTERVENTION
from lpcstudy.seeds import with_seed

LOG = logging.getLogger("rq5_driver")
PLP_ACTION = "G2"
"""The PLP intervention of condition 2 that the driver stores.

G2 starts the state fit of PLP from the latent states of the 8 nearest
library neighbors.
"""
# Length of the intervention forecasts (steps, 30 steps = 1 Lyapunov time).
INTERVENTION_STEPS = 36
# Oracle draws M of each state for the shift-test moments.
MOMENT_DRAWS = 800
# Number of draw groups G of the shift-test moments.
MOMENT_GROUPS = 8
# Random stream label of the shift-test oracle draws.
MOMENT_LABEL = "rq5-t5c-oracle"
# Horizons of the shift-test moments (Lyapunov times).
MOMENT_LYAPUNOV_TIMES = (1, 2, 4)
# Number of test states in the shift-test rows.
MOMENT_TEST_STATES = 1000
# Number of construction profiles of the A5 background for test T5d.
A5_BACKGROUND = 200
# Optional hook that returns the NGRC errors of the test split.
NgrcHook = Callable[[Study, CellSpec, HybridResult], np.ndarray]


@dataclass(frozen=True)
class DriverSettings:
    """Hold the sizes of the shift-test moment cells.

    Attributes
    ----------
    moment_draws : int
        Number of oracle draws ``M`` of each state.
    moment_groups : int
        Number of draw groups ``G``. It must divide ``moment_draws``.
    moment_states : int
        Number of test states in the shift-test rows.
    """

    moment_draws: int = MOMENT_DRAWS
    moment_groups: int = MOMENT_GROUPS
    moment_states: int = MOMENT_TEST_STATES


def moment_pairs() -> set[tuple[float, int]]:
    """Return the ``(noise, size)`` conditions of the shift-test pairs."""
    return {condition for pair in CHANGED_PAIRS for condition in pair}


def peak_memory_mb() -> float:
    """Return the peak resident memory of this process (MB)."""
    return resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024.0


def build_study(seed_id: str, preset: str, scratch: Path) -> Study:
    """Return a new ``Study`` on the configuration of one development seed.

    Raises
    ------
    lpcstudy.rq5.guard.RQ5Refusal
        For a sealed id, DEV-5 to DEV-9, or DEV-10 to DEV-14 before the
        freeze.
    lpcstudy.seeds.SeedRefusal
        If the id is malformed or unregistered.
    KeyError
        For an unknown preset.
    """
    seed = resolve_seed(seed_id)
    return Study(with_seed(PRESETS[preset], seed_id, seed), scratch)


def _commit() -> str:
    """Return the HEAD commit, or "unknown" if git fails."""
    try:
        out = subprocess.run(
            ["git", "rev-parse", "HEAD"], capture_output=True, text=True, check=True
        )
        return out.stdout.strip()
    except (OSError, subprocess.CalledProcessError):
        return "unknown"


def _digests(study: Study, system: str) -> dict[str, object]:
    """Return the context digest and the estimator digests of one system."""
    ctx = study.context(system)
    return {
        "main_digest": ctx.meta["main_digest"],
        "weights": {
            key: entry["weights_digest"]
            for key, entry in study.estimator_log.items()
            if f"'{system}'" in key
        },
    }


def _entry_vector(entries: dict[str, int]) -> np.ndarray:
    """Return the entry counters in ``ENTRY_COUNTERS`` order."""
    return np.array([entries[name] for name in ENTRY_COUNTERS], dtype=np.int64)


def _arm_errors(
    pred: np.ndarray, truth: np.ndarray, arm: str
) -> tuple[np.ndarray, dict[str, int]]:
    """Return the clipped error of one forecaster and its clip counts.

    ``arm`` is "cp" or "plp". Any other value gives the PLP error.
    """
    cp_err, plp_err, counts = condition_errors(pred, pred, truth)
    if arm == "cp":
        return cp_err, {"error_clips_cp": counts["error_clips_cp"]}
    keys = ("error_clips_plp", "error_clips_nonfinite")
    return plp_err, {key: counts[key] for key in keys}


def _conditions(
    study: Study, spec: CellSpec, result: HybridResult, origins: EvalOrigins
) -> tuple[dict[str, np.ndarray], dict[str, np.ndarray], dict[str, object]]:
    """Run the conditions 0, 1 and 2 of test T5b on the test split.

    Condition 0 repeats the baseline forecasts, and the record counts the
    errors that differ from the stored ones. Condition 1 is CP with the
    enhanced library, if it exists. Condition 2 is the PLP intervention
    ``PLP_ACTION``.

    Returns
    -------
    tuple of dict
        The deployable arrays, the oracle arrays and the record of counts
        and timings (seconds).
    """
    cell, cfg = result.cell, study.config
    ctx, setup = cell.ctx, cell.setup
    evals = cell.splits["test"].evals
    steps = np.arange(1, INTERVENTION_STEPS + 1)
    truth = origins.future_clean[:, :INTERVENTION_STEPS]
    times = origins.times
    n_draws = evals.inputs.shape[1]
    library = AnalogLibrary.build(ctx, spec.noise, spec.size, cfg.horizon_max)
    cp0, _, lib_idx = cp_forecast(library, evals.inputs, steps, setup.n_analogs)
    plp0, est0, _, _ = plp_forecast(setup, setup.estimator, evals.inputs, steps)
    cp_err0, _ = _arm_errors(cp0, truth, "cp")
    plp_err0, _ = _arm_errors(plp0, truth, "plp")
    deployable: dict[str, np.ndarray] = {}
    oracle = {
        "oracle_analog_seed_sq_0": analog_seed_sq(ctx, lib_idx, times, n_draws),
        "oracle_est_seed_sq_0": estimate_seed_sq(ctx, est0, times, n_draws),
    }
    record: dict[str, object] = {
        "cond0_cp_differing": int(
            np.count_nonzero(cp_err0 != evals.cp_err[:, :, :INTERVENTION_STEPS])
        ),
        "cond0_plp_differing": int(
            np.count_nonzero(plp_err0 != evals.plp_err[:, :, :INTERVENTION_STEPS])
        ),
        "clips": {},
        "seconds": {},
    }
    big = ENHANCED_SIZE.get(spec.size)
    if big is not None:
        start = time.time()
        library_big = AnalogLibrary.build(ctx, spec.noise, big, cfg.horizon_max)
        cp1, distance, lib_big = cp_forecast(
            library_big, evals.inputs, steps, setup.n_analogs
        )
        deployable["cp_err1"], record["clips"]["cond1"] = _arm_errors(
            cp1, truth, "cp"
        )
        deployable["distance1"] = distance
        oracle["oracle_analog_seed_sq_1"] = analog_seed_sq(
            ctx, lib_big, times, n_draws
        )
        record["seconds"]["cond1"] = time.time() - start
    start = time.time()
    extra = candidate_starts(
        PLP_ACTION, setup.estimator, library, evals.inputs.reshape(-1, ctx.embed_dim),
        make_rng(cfg.seed, spec.system, "rq5-11b-starts"),
    )
    plp2, est2, lm2, counts = multistart_forecast(
        setup, setup.estimator, evals.inputs, steps, extra,
        MULTISTART[PLP_ACTION],
    )
    key = PLP_ACTION.lower()
    deployable[f"plp_err2_{key}"], clips = _arm_errors(plp2, truth, "plp")
    clips["replaced"] = counts["replaced"]
    clips["nonfinite_cost"] = counts["nonfinite_cost"]
    clips["nonfinite_jacobian"] = counts["nonfinite_jacobian"]
    record["clips"][f"cond2_{key}"] = clips
    record["extra_selected"] = counts["extra_selected"]
    deployable[f"lm_residual2_{key}"] = lm2.reshape(len(times), n_draws)
    oracle[f"oracle_est_seed_sq_{key}"] = estimate_seed_sq(
        ctx, est2, times, n_draws
    )
    record["seconds"][f"cond2_{key}"] = time.time() - start
    return deployable, oracle, record


def _moment_rows(
    study: Study, spec: CellSpec, result: HybridResult, settings: DriverSettings
) -> tuple[dict[str, np.ndarray], dict[str, np.ndarray]]:
    """Return the shift-test rows and the oracle moments of one cell.

    The rows are every construction and calibration state, then the first
    ``settings.moment_states`` test states. The moment horizons are the
    ``MOMENT_LYAPUNOV_TIMES`` that do not exceed the censoring horizon.

    Returns
    -------
    tuple of dict
        The deployable arrays and the oracle arrays.
    """
    cell, cfg = result.cell, study.config
    ctx, noise = cell.ctx, spec.noise
    library = AnalogLibrary.build(ctx, noise, spec.size, cfg.horizon_max)
    lt = cfg.steps_per_lyapunov
    horizons = np.array(
        [k * lt for k in MOMENT_LYAPUNOV_TIMES if k * lt <= cfg.horizon_max]
    )
    parts: list[GroupMoments] = []
    rows: dict[str, list[np.ndarray]] = {
        k: [] for k in ("index", "test", "profile", "delay", "oracle")
    }
    for split in ("construction", "calibration", "test"):
        keep = settings.moment_states if split == "test" else None
        times = np.asarray(ctx.split_indices[split])
        n_split = len(times)
        unit = make_rng(
            cfg.seed, ctx.spec.name, ctx.embed_dim, split, MOMENT_LABEL
        ).standard_normal((n_split, settings.moment_draws, ctx.embed_dim))
        count = n_split if keep is None else min(keep, n_split)
        parts.append(
            grouped_moments(
                cell.setup, library, split, unit[:count], horizons,
                settings.moment_groups, reference_horizon=cfg.reference_horizon,
            )
        )
        evals = cell.splits[split].evals
        draws = evals.inputs.shape[1]
        rows["index"].append(times[:count])
        rows["test"].append(np.full(count, split == "test"))
        rows["profile"].append(
            deployable_profile(evals, result.rules.proxies, noise, lt)[:count]
        )
        rows["delay"].append(evals.inputs[:count])
        profile = oracle_profile(cell, split, cfg)[:count]
        rows["oracle"].append(np.repeat(profile[:, None, :], draws, axis=1))
    deployable = {
        "state_index": np.concatenate(rows["index"]),
        "is_test": np.concatenate(rows["test"]),
        "profile_deployable": np.concatenate(rows["profile"]),
        "delay_eval": np.concatenate(rows["delay"]),
    }
    oracle = {
        "oracle_sq_cp": np.concatenate([p.moments["sq_cp"] for p in parts]),
        "oracle_sq_plp": np.concatenate([p.moments["sq_plp"] for p in parts]),
        "oracle_cross": np.concatenate([p.moments["cross"] for p in parts]),
        "oracle_horizons": horizons,
        "oracle_analog_seed_sq": np.concatenate([p.analog_seed_sq for p in parts]),
        "oracle_est_seed_sq": np.concatenate([p.est_seed_sq for p in parts]),
        "oracle_handled": np.concatenate([p.handled for p in parts]),
        "oracle_clip_entries": sum(_entry_vector(p.clip_entries) for p in parts),
        "profile_oracle": np.concatenate(rows["oracle"]),
    }
    return deployable, oracle


def _a5_arrays(
    study: Study, spec: CellSpec, result: HybridResult
) -> dict[str, np.ndarray]:
    """Return the A5 tree arrays and the background profiles of test T5d.

    The background is at most ``A5_BACKGROUND`` profiles of the
    construction split, drawn without replacement, in index order.
    """
    cell, cfg = result.cell, study.config
    regime_map = result.rules.regimes[result.rules.chosen_regimes]
    tree = regime_map.tree.tree_
    profile = deployable_profile(
        cell.splits["construction"].evals,
        result.rules.proxies,
        spec.noise,
        cfg.steps_per_lyapunov,
    ).reshape(-1, 4)
    pick = make_rng(cfg.seed, spec.system, "rq5-t5d-background").choice(
        len(profile), size=min(A5_BACKGROUND, len(profile)), replace=False
    )
    return {
        "a5_feature": tree.feature.astype(np.int64),
        "a5_threshold": tree.threshold.astype(np.float64),
        "a5_left": tree.children_left.astype(np.int64),
        "a5_right": tree.children_right.astype(np.int64),
        "a5_leaf_ids": regime_map.leaf_ids.astype(np.int64),
        "a5_weights": regime_map.weights,
        "a5_background": profile[np.sort(pick)],
    }


def _costs(record: dict[str, object], origins: int) -> dict[str, float]:
    """Return the seconds per origin of each timed action.

    The key ``origins`` holds the number of origins.
    """
    seconds: dict[str, float] = record["seconds"]  # type: ignore[assignment]
    names = {"cond1": "cp"}
    return {
        **{
            names.get(key, "plp_" + key.removeprefix("cond2_")): value / origins
            for key, value in seconds.items()
        },
        "origins": float(origins),
    }


def run_cell_record(
    study: Study,
    spec: CellSpec,
    root: Path,
    settings: DriverSettings = DriverSettings(),
    ngrc: NgrcHook | None = None,
) -> dict[str, object]:
    """Run one manifest cell and write it to the store.

    Parameters
    ----------
    study : Study
        The study of the seed, one for each process.
    spec : CellSpec
        The cell. The variant ``D10`` needs a study at embedding dimension
        10 (preset ``rq5hd``). Another variant needs a study at another
        embedding dimension.
    root : Path
        Store root.
    settings : DriverSettings
        Sizes of the shift-test moments.
    ngrc : callable, optional
        ``ngrc(study, spec, result)`` returns the NGRC errors of the test
        split, ``(n, E, H)``. The cell stores them as ``errors_ngrc``.

    Returns
    -------
    dict
        The cell name, the timings (seconds) and the peak memory (MB).

    Raises
    ------
    ValueError
        If the variant does not agree with the embedding dimension of the
        study, or if the origins and the evaluation draws differ at the
        shared delay taps.
    """
    cfg = study.config
    if (spec.variant == "D10") != (cfg.embedding_dim == 10):
        raise ValueError(
            f"cell {spec.label} (variant {spec.variant!r}) does not match the "
            f"study's embedding dimension {cfg.embedding_dim} (AM-43)"
        )
    timings: dict[str, float] = {}
    start = time.time()
    result = run_hybrid(study, spec.system, spec.noise, spec.size)
    timings["run_hybrid"] = time.time() - start
    cell = result.cell
    ctx = cell.ctx
    evals = cell.splits["test"].evals
    origins = build_origins(
        study, ctx, "test", spec.noise, evals.inputs.shape[1],
        length=2 * ctx.history + 1, seed_id=cfg.seed_id,
    )
    # The delay taps of the history windows must equal the evaluation inputs.
    shared = origins.windows[
        ..., origins.windows.shape[-1] - 1 - np.arange(ctx.embed_dim) * ctx.delay
    ]
    if shared.shape != evals.inputs.shape or not np.array_equal(
        shared, evals.inputs
    ):
        raise ValueError("origins and evaluation draws disagree at shared taps")
    lt = cfg.steps_per_lyapunov
    cols = np.array(cfg.eval_horizons) - 1
    weights = result.weights
    deployable: dict[str, np.ndarray] = {
        "test_times": origins.times,
        "cp_err": evals.cp_err,
        "plp_err": evals.plp_err,
        "verify_noise": evals.verify_noise,
        "errors_a5": result.errors("A5"),
        "weight_a5": weights["A5"],
        "eval_horizons": np.array(cfg.eval_horizons),
        "profile_test": deployable_profile(
            evals, result.rules.proxies, spec.noise, lt
        ),
        "distance0": evals.distance,
        "lm_residual0": evals.lm_residual,
        "history": origins.windows,
        "training_series": training_series(
            ctx, spec.noise, spec.size, cfg.horizon_max
        ),
    }
    for rule in ("A2", "A3", "A4"):
        deployable[f"errors_{rule.lower()}"] = result.errors(rule)[:, :, cols]
    moments = cell.splits["test"].moments
    oracle: dict[str, np.ndarray] = {"w_star": oracle_weight(moments)}
    oracle["oracle_errors_a4o"] = result.errors("A4o")[:, :, cols]
    oracle["oracle_errors_astar"] = result.errors("A*")[:, :, cols]
    counters: dict[str, object] = {
        "draw_counters": {
            split: {
                name: int(part.evals.handled[:, i].sum())
                for i, name in enumerate(DRAW_COUNTERS)
            }
            for split, part in cell.splits.items()
        },
        "clip_entries": {
            split: dict(part.evals.clip_entries)
            for split, part in cell.splits.items()
        },
    }
    start = time.time()
    extra_dep, extra_ora, record = _conditions(study, spec, result, origins)
    timings["conditions"] = time.time() - start
    deployable |= extra_dep
    deployable |= _a5_arrays(study, spec, result)
    oracle |= extra_ora
    counters["conditions"] = record
    if (spec.noise, spec.size) in moment_pairs():
        start = time.time()
        more_dep, more_ora = _moment_rows(study, spec, result, settings)
        timings["moments"] = time.time() - start
        deployable |= more_dep
        oracle |= more_ora
    if ngrc is not None:
        deployable["errors_ngrc"] = ngrc(study, spec, result)
    memory = peak_memory_mb()
    meta = {
        "commit": _commit(),
        "device": jax.default_backend(),
        "timings": timings,
        "digests": _digests(study, spec.system),
        "taps": [int(ctx.embed_dim), int(ctx.delay)],
        "plp_intervention": PLP_INTERVENTION,
        "counters": counters,
        "label": LABEL.format(seed_id=cfg.seed_id),
        "costs": _costs(record, origins.times.size * evals.inputs.shape[1]),
        "peak_rss_mb": memory,
    }
    directory = store.cell_directory(root, cfg.seed_id, spec.system, spec.label)
    store.write_cell(directory, deployable, oracle, meta)
    LOG.info(
        "cell %s %s done: %s, peak RSS %.0f MB", spec.system, spec.label,
        {k: round(v, 1) for k, v in timings.items()}, memory,
    )
    return {"cell": f"{spec.system}/{spec.label}", "timings": timings, "peak_rss_mb": memory}


def run_manifest(
    study: Study,
    manifest: Manifest,
    root: Path,
    settings: DriverSettings = DriverSettings(),
    ngrc: NgrcHook | None = None,
) -> list[dict[str, object]]:
    """Run every cell of a manifest that is not in the store.

    The driver skips a cell if its ``meta.json`` exists, and logs the skip.

    Returns
    -------
    list[dict]
        One record for each cell that ran.

    Raises
    ------
    ValueError
        If the seed of the manifest is not the seed of the study.
    """
    if manifest.seed_id != study.config.seed_id:
        raise ValueError("manifest seed id differs from the study's")
    records = []
    for spec in manifest.cells:
        directory = store.cell_directory(
            root, manifest.seed_id, spec.system, spec.label
        )
        if (directory / store.META_FILE).exists():
            LOG.info("skip %s %s: already stored", spec.system, spec.label)
            continue
        records.append(run_cell_record(study, spec, root, settings, ngrc))
    return records
