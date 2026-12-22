#!/usr/bin/env python3
"""Run the RQ5 analyses on the held-out development seeds, each stage once.

RQ5 is the fifth research question of the study. Its tests T5a to T5f use
the five *held-out* seeds DEV-10 to DEV-14. The models of these tests are
trained only on the *training* seeds DEV-1 to DEV-4. This tool is the only
way to run the held-out analyses. See AM-43 (pre-freeze fixes), item (h),
in docs/agent/notes/rq5/plan-master.md.

This is a development tool. Each value that a held-out reading depends on
is a module constant: the stream seed id, the store and analysis roots,
the model files and their SHA-256 digests, and the Holm levels. The same
values are in section "heldout" of ``rq5-frozen.json``.
``tools/rq5_freeze_check.py`` checks that they agree. No option of a stage
changes them.

For each stage, the tool does these steps in sequence:

1. It runs ``rq5_freeze_check.run_checks("run")``. It stops if a check
   fails: the freeze checks P1 to P3 that ``tools/rq5_freeze_check.py``
   defines, the spec against the code, or the model digests.
2. It refuses to start the stage if ``<root>/stages.jsonl`` already has a
   start record for it, because each analysis runs once. The exception is
   a stage with a start and no end, together with ``--restart-aborted``.
   Then the outputs of that stage move to ``<root>/aborted/``, and the tool
   counts them. The tool never restarts an aborted ``ngrc`` stage.
3. It refuses to overwrite an output.

The stages, in order of use:

* ``ngrc``: fit the next-generation reservoir computer (NGRC), for one seed.
* ``t5a``: the error ratio Q of the hybrid forecaster A5 over NGRC, and
  the supporting outcomes S1 to S4.
* ``t5b``, ``t5d``, ``t5e``: the diagnosis, explanation and policy tests.
  The plans are docs/agent/notes/rq5/plan-t5a.md and plan-t5bde.md.
* ``family``: the Holm step-down adjustment of the H5a and H5b p-values,
  and each qualifier at the level that Holm used.
* ``t5c``: the shift test for each seed, then the 4-of-5 rule.
* ``t5f``: the persistence of the readings under variations. The plan of
  T5c and T5f is docs/agent/notes/rq5/plan-t5cf.md.

Usage::

    python tools/rq5_heldout.py t5a
    python tools/rq5_heldout.py ngrc --seed-id DEV-10

Exit codes: 0 if the stage is done, 1 if a check fails or the tool refuses
the stage, and 64 if the tool refuses an argument.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import logging
import shutil
import subprocess
import sys
import time
from collections import Counter
from collections.abc import Callable, Mapping, Sequence
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
for path in (REPO, REPO / "tools"):
    if str(path) not in sys.path:
        sys.path.insert(0, str(path))

import numpy as np  # noqa: E402

from lpcstudy.rq5 import (  # noqa: E402
    diagnosis, explain, family, ngrc_stage, persistence, policy, shift, store,
    sweep, t5a, variation,
)
from lpcstudy.rq5.constants import (  # noqa: E402
    HELD_OUT_SEEDS,
    T5B_CATEGORIES_FILE,
    T5B_MODELS_FILE,
    T5D_MODELS_FILE,
    T5E_MODELS_FILE,
    TRAIN_SEEDS,
)
from lpcstudy.rq5.guard import EXIT_REFUSED, RQ5Refusal, refuse_arguments  # noqa: E402
from lpcstudy.rq5.spec import CellSpec, RQ5Spec, manifest_from_dict  # noqa: E402

LOG = logging.getLogger("rq5_heldout")
STREAM_SEED_ID = "DEV-10"
"""Seed id of every pooled bootstrap stream of T5a, T5b, T5d and T5e."""
# Held-out seed ids.
HELD_OUT: tuple[str, ...] = HELD_OUT_SEEDS
# Training seed ids.
TRAIN: tuple[str, ...] = TRAIN_SEEDS
# Store root of the RQ5 runs, relative to the repository.
STORE_RELATIVE = "runs/dev/rq5"
# Name of the held-out analysis root under the store root.
ROOT_NAME = "heldout"
TRAIN_NAME = "analysis"
"""Name of the analysis root of the training stages.

The frozen models are under this root.
"""
# Frozen model files of each test, relative to the training root.
MODEL_FILES: dict[str, tuple[str, ...]] = {
    "t5b": (T5B_MODELS_FILE, T5B_CATEGORIES_FILE),
    "t5d": (T5D_MODELS_FILE,),
    "t5e": (T5E_MODELS_FILE,),
}
# Stage names, in order of use.
STAGES = ("ngrc", "t5a", "t5b", "t5d", "t5e", "family", "t5c", "t5f")
# Spec and run function of each stage that uses frozen models.
RUNNERS = {
    "t5b": (diagnosis.SPEC, diagnosis.run),
    "t5d": (explain.SPEC, explain.run),
    "t5e": (policy.SPEC, policy.run),
}
# Name of the stage log file in the analysis root.
STAGE_LOG = "stages.jsonl"
# Output directories of each stage. An aborted attempt moves them aside.
OUTPUTS: dict[str, tuple[str, ...]] = {
    "t5a": ("t5a",), "t5b": ("t5b",), "t5d": ("t5d",), "t5e": ("t5e",),
    "family": ("family",), "t5c": ("t5c",), "t5f": ("t5f",),
}
CONSISTENT_SEEDS = 4
"""Fewest held-out seeds of 5 with the same T5c reading for "consistent".

The seeds are counted, not pooled.
"""
# Note in the S5 cost record: which costs the tool stores.
TIMING_NOTE = (
    "S5 cost harness: stored measurements only (driver costs and NGRC fit "
    "seconds); the median-of-repeats timing harness is not run here"
)


def heldout_spec(repo: Path = REPO) -> dict[str, object]:
    """Return the ``heldout`` section of the frozen spec from the constants."""
    store_root = repo / STORE_RELATIVE
    return {
        "stream_seed_id": STREAM_SEED_ID,
        "seeds": list(HELD_OUT),
        "training_seeds": list(TRAIN),
        "store_root": STORE_RELATIVE,
        "analysis_root": f"{STORE_RELATIVE}/{ROOT_NAME}",
        "training_root": f"{STORE_RELATIVE}/{TRAIN_NAME}",
        "stages": list(STAGES),
        "stage_log": STAGE_LOG,
        "holm": {
            "alpha": family.ALPHA, "levels": list(t5a.HOLM_LEVELS),
            "rule": "smaller p at 1 - alpha/2, larger p at 1 - alpha; qualifiers read at that level",
        },
        "models": "trained on DEV-1 to DEV-4 before the tag, never retrained; digests checked at every stage",
        "model_digests": model_digests(store_root / TRAIN_NAME),
        "t5c_consistency": f"same reading on >= {CONSISTENT_SEEDS} of {len(HELD_OUT)} held-out seeds",
        "t5f_cache": "fresh root, a non-empty cache refuses the stage; hits counted in each summary",
        "costs": "policy.COSTS (per system), passed to T5e and its T5f rows",
    }


def sha256(path: Path) -> str:
    """Return the SHA-256 digest of a file, as a hexadecimal string."""
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def model_digests(train_root: Path) -> dict[str, str]:
    """Return the digest of each frozen model file.

    The keys are ``"<test>/<file name>"``. The value of a missing file is
    ``"missing"``.
    """
    return {
        f"{test}/{name}": sha256(train_root / test / name)
        if (train_root / test / name).is_file() else "missing"
        for test, names in MODEL_FILES.items() for name in names
    }


def verify_models(frozen: Mapping[str, object], train_root: Path) -> None:
    """Make sure that each model file has its frozen digest.

    Raises
    ------
    RuntimeError
        If the frozen spec holds no digest, if a frozen digest is
        "missing", or if a file is missing or has a different digest.
    """
    wanted = frozen.get("heldout", {}).get("model_digests")  # type: ignore[union-attr]
    if not wanted:
        raise RuntimeError("the frozen spec holds no model digests")
    have = model_digests(train_root)
    bad = sorted(k for k in set(wanted) | set(have) if wanted.get(k) != have.get(k))
    if bad or "missing" in wanted.values():
        raise RuntimeError(f"model files differ from the frozen digests: {bad}")


def prepare_root(root: Path, store_root: Path) -> None:
    """Create the analysis root with a relative link to the store of each seed.

    An existing link or path is kept.

    Raises
    ------
    FileNotFoundError
        If the store of a training or held-out seed is not a directory.
    """
    root.mkdir(parents=True, exist_ok=True)
    for seed in (*TRAIN, *HELD_OUT):
        link = root / seed
        if link.is_symlink() or link.exists():
            continue
        if not (store_root / seed).is_dir():
            raise FileNotFoundError(f"no store for {seed} under {store_root}")
        link.symlink_to(Path("..") / seed)


def _commit(repo: Path) -> str:
    """Return the commit id of HEAD, or an empty string if git fails."""
    done = subprocess.run(
        ["git", "rev-parse", "HEAD"], cwd=repo, capture_output=True, text=True, check=False
    )
    return done.stdout.strip()


def _records(root: Path) -> list[dict[str, object]]:
    """Return the records of the stage log, or an empty list if it is absent."""
    path = root / STAGE_LOG
    if not path.exists():
        return []
    return [json.loads(line) for line in path.read_text().splitlines() if line]


def begin_stage(
    root: Path, key: str, repo: Path = REPO, restart_aborted: bool = False,
    before_start: Callable[[], None] | None = None,
) -> None:
    """Write the start record of a stage, and refuse a second start.

    For an aborted attempt, the outputs move to ``aborted/`` first. Then
    ``before_start`` runs (for t5f, the empty-cache check). Then the start
    record is written. A refusal before that point writes no start record.

    Parameters
    ----------
    root : Path
        Analysis root.
    key : str
        Stage key: the stage name, or ``"ngrc:<seed id>"``.
    restart_aborted : bool
        True to restart a stage that has a start record and no end record.
    before_start : callable or None
        Check to run just before the start record is written.

    Raises
    ------
    RuntimeError
        If the stage has an end record, if it has a start record and
        ``restart_aborted`` is False, or if it is an aborted ngrc stage.
    """
    mine = [r for r in _records(root) if r["stage"] == key]
    if mine:
        done = any(r["event"] == "end" for r in mine)
        if done or not restart_aborted:
            raise RuntimeError(
                f"stage {key} already ran once ({'finished' if done else 'no end record'}); "
                "an aborted stage needs --restart-aborted"
            )
        stage = key.split(":")[0]
        if stage == "ngrc":
            raise RuntimeError("an aborted ngrc stage is restarted by hand with the owner")
        count = len(list((root / "aborted").glob(f"{key.replace(':', '-')}*")))
        for name in OUTPUTS.get(stage, ()):
            if (root / name).exists():
                target = root / "aborted" / f"{key.replace(':', '-')}-{count + 1}"
                target.mkdir(parents=True, exist_ok=True)
                shutil.move(str(root / name), str(target / name))
    if before_start is not None:
        before_start()
    _log(root, key, "start", repo)


def _log(root: Path, key: str, event: str, repo: Path = REPO) -> None:
    """Append one event record, with the time and the commit, to the log."""
    root.mkdir(parents=True, exist_ok=True)
    record = {"stage": key, "event": event, "time": time.time(), "commit": _commit(repo)}
    with (root / STAGE_LOG).open("a") as handle:
        handle.write(json.dumps(record) + "\n")


def _write_once(path: Path, record: Mapping[str, object]) -> None:
    """Write a record as JSON to a new file.

    Raises
    ------
    FileExistsError
        If the file exists.
    """
    if path.exists():
        raise FileExistsError(f"{path} already written")
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(record, indent=2, sort_keys=True, default=float))


def require_empty_cache(root: Path) -> None:
    """Make sure that the T5f model cache is empty.

    A held-out run starts with no cached model.

    Raises
    ------
    RuntimeError
        If the cache directory holds an entry.
    """
    cache = root / variation.SWEEP_DIR / variation.CACHE_DIR
    if cache.exists() and any(cache.iterdir()):
        raise RuntimeError("the t5f cache is not empty; a held-out run starts from none")


def stage_models(test: str, root: Path, train_root: Path) -> Path:
    """Copy the frozen model files of one test into the analysis root.

    The freeze checks have already compared the digests of these files.

    Returns
    -------
    Path
        Output directory of the test.

    Raises
    ------
    FileNotFoundError
        If a model file is missing.
    FileExistsError
        If a model file is already in the analysis root.
    """
    target = root / test
    for name in MODEL_FILES[test]:
        source = train_root / test / name
        if not source.is_file():
            raise FileNotFoundError(f"{source} is missing")
        if (target / name).exists():
            raise FileExistsError(f"{target / name} already staged")
        target.mkdir(parents=True, exist_ok=True)
        shutil.copy2(source, target / name)
    return target


# T5a supporting outcomes S1 to S5.

def _seed_errors(
    root: Path, seed: str, system: str, cell: CellSpec, states: int, horizons: int
) -> dict[str, np.ndarray]:
    """Return the stored errors of one seed and cell for the first states.

    The keys are ``"a5"`` (the hybrid A5), ``"ngrc"`` and ``"verify"`` (the
    verification noise). Each array keeps the first ``states`` states and
    the first ``horizons`` steps.

    Raises
    ------
    FileNotFoundError
        If a store file of the cell is missing.
    """
    directory = store.cell_directory(root, seed, system, cell.label)
    dep = store.read_deployable(directory)
    ngrc = store.read_ngrc(directory)
    first = slice(0, states)
    return {
        "a5": dep[t5a.ERRORS_A_KEY][first, :, :horizons],
        "ngrc": ngrc[t5a.ERRORS_B_KEY][first, :, :horizons],
        "verify": dep["verify_noise"][first, :, :horizons],
    }


def supporting(root: Path, rng_seed: int) -> dict[str, object]:
    """Return the T5a supporting outcomes over the held-out seeds.

    The outcomes, for each system of T5a:

    * S1: the horizon curves at the core cell.
    * S2: the realized valid prediction time, in each sweep row.
    * S3, S4: the noise and library sweep rows, and the smallest library
      within 20 % of the error at 1e5 (``t5a.smallest_within``).
    * S5: the stored driver costs per origin, and the NGRC fit time (s).

    The tool lists a cell without stored errors as missing.

    Parameters
    ----------
    root : Path
        Analysis root.
    rng_seed : int
        Master seed of the bootstrap streams.
    """
    out: dict[str, object] = {"systems": {}, "S5": {"note": TIMING_NOTE}}
    horizons = max(t5a.CURVE_HORIZONS)
    for system in t5a.SPEC.systems:
        entry: dict[str, object] = {"sweep": {}, "missing": []}
        for cell in ngrc_stage.t5a_cells(system):
            try:
                parts = [
                    _seed_errors(root, s, system, cell, t5a.PRIMARY_ORIGINS, horizons)
                    for s in HELD_OUT
                ]
            except FileNotFoundError as error:
                entry["missing"].append({"cell": cell.label, "reason": str(error)})
                continue
            a = [p["a5"] for p in parts]
            b = [p["ngrc"] for p in parts]
            if cell.noise == sweep.BASE_NOISE and cell.size == sweep.BASE_SIZE:
                curves = t5a.horizon_curves({"a5": a, "ngrc": b}, "a5", "ngrc", rng_seed, system)
                entry["S1"] = {k: v.tolist() for k, v in curves.items()}
            theta = t5a.theta_primary(cell.noise)
            entry["sweep"][cell.label] = {
                **t5a.sweep_row(a, b, rng_seed, STREAM_SEED_ID, system, cell.label),
                "S2": t5a.vpt_summary(a, b, [p["verify"] for p in parts], theta, rng_seed, system),
            }
        rows = {
            k: v for k, v in entry["sweep"].items()
            if k.startswith(f"rho{sweep.BASE_NOISE:g}_n")
        }
        if rows:
            sizes = [int(k.split("_n")[1]) for k in rows]
            for name in ("nmse_a", "nmse_b"):
                values = [rows[k][name][str(t5a.H_REF)] for k in rows]
                entry[f"smallest_library_{name}"] = t5a.smallest_within(sizes, values)
        costs = {}
        for seed in HELD_OUT:
            directory = store.cell_directory(
                root, seed, system, CellSpec(system, sweep.BASE_NOISE, sweep.BASE_SIZE).label
            )
            costs[seed] = {
                "driver_costs": store.read_meta(directory).get("costs"),
                "ngrc_seconds": json.loads(
                    (directory / store.NGRC_META_FILE).read_text()
                ).get("seconds"),
            }
        out["S5"][system] = costs
        out["systems"][system] = entry
    return out


# Holm step.

def family_record(
    t5a_record: Mapping[str, object], t5b_record: Mapping[str, object],
    seed_id: str | Sequence[str],
) -> dict[str, object]:
    """Apply the Holm step once, and read each hypothesis at its Holm level.

    The family is H5a (T5a) and H5b (T5b). With two hypotheses, Holm tests
    the smaller p-value at alpha / 2 and the larger at alpha
    (``family.holm_levels``). The record keeps the unadjusted readings too.
    See AM-43 (pre-freeze fixes), item (e), in
    docs/agent/notes/rq5/plan-master.md.

    Parameters
    ----------
    t5a_record, t5b_record : Mapping
        Analysis records of T5a and T5b.
    seed_id : str or sequence of str
        Seed id or ids of the label.
    """
    p_a = float(t5a_record["p_intersection_union"])  # type: ignore[arg-type]
    h5b = t5b_record["h5b"]
    result = family.holm_family(
        p_a, float(h5b["p_value"]), float(h5b["delta_hat"]),  # type: ignore[index]
        len(h5b["systems"]), seed_id,  # type: ignore[index]
    )
    level_a, level_b = family.holm_levels(result.p_a, result.p_b)
    key_a, key_b = f"{level_a:g}", f"{level_b:g}"
    systems = {
        s: {
            "q_hat": t5a_record[s]["q"]["q_hat"],  # type: ignore[index]
            "u95": t5a_record[s]["q"]["u95"],  # type: ignore[index]
            "u975": t5a_record[s]["q"]["u975"],  # type: ignore[index]
            "p_value": t5a_record[s]["q"]["p_value"],  # type: ignore[index]
            "at_holm_level": t5a_record[s]["q"]["by_level"][key_a],  # type: ignore[index]
        }
        for s in t5a.SPEC.systems
    }
    return {
        "holm": {
            "p_a": result.p_a, "p_b": result.p_b,
            "adjusted_a": result.adjusted_a, "adjusted_b": result.adjusted_b,
            "level_a": level_a, "level_b": level_b,
            "h5a_holds": result.h5a_holds, "h5b_holds": result.h5b_holds,
            "h5a_unadjusted": result.h5a_unadjusted,
            "h5b_unadjusted": result.h5b_unadjusted,
            "h5b_inconclusive": result.h5b_inconclusive,
        },
        "h5a_systems": systems,
        "h5b": {
            "delta_hat": h5b["delta_hat"],  # type: ignore[index]
            "lower_95": h5b["lower_95"],  # type: ignore[index]
            "lower_975": h5b["lower_975"],  # type: ignore[index]
            "at_holm_level": h5b.get("by_level", {}).get(key_b),  # type: ignore[union-attr]
            "refit_delta_avg": t5b_record.get("refit_delta_avg"),
            "block_sensitivity": t5b_record.get("block_sensitivity"),
            "systems": h5b["systems"],  # type: ignore[index]
        },
        "label": result.label,
    }


def t5c_consistency(root: Path, seeds: Sequence[str] = HELD_OUT) -> dict[str, object]:
    """Apply the 4-of-5 rule to the T5c readings of each seed.

    The reading of a (system, modification) pair is the wording of
    ``mae_empirical_over_lpc`` at the reference horizon. The reading is
    consistent if the most common wording occurs on at least
    ``CONSISTENT_SEEDS`` seeds. The seeds are counted, not pooled.
    """
    horizon = str(shift.REFERENCE_HORIZON)
    wording: dict[str, dict[str, str]] = {}
    for seed in seeds:
        record = json.loads((root / seed / "t5c_analysis.json").read_text())
        for system, entry in record["systems"].items():
            for name, per_horizon in entry.items():
                row = per_horizon[horizon]["readings"]["mae_empirical_over_lpc"]
                wording.setdefault(f"{system}|{name}", {})[seed] = row["wording"]
    out = {}
    for key, by_seed in wording.items():
        counts = Counter(by_seed.values())
        top, count = counts.most_common(1)[0]
        out[key] = {
            "by_seed": by_seed, "counts": dict(counts), "modal": top,
            "consistent": count >= CONSISTENT_SEEDS,
        }
    return {
        "rule": f"same reading on >= {CONSISTENT_SEEDS} of {len(seeds)} seeds",
        "horizon_steps": shift.REFERENCE_HORIZON, "rows": out,
    }


# Stages.

def _frozen(repo: Path) -> dict[str, object]:
    """Return the frozen spec file as a dictionary."""
    # Import here: rq5_freeze_check imports this module (circular import).
    from rq5_freeze_check import FROZEN_RELATIVE

    return json.loads((repo / FROZEN_RELATIVE).read_text())


def check_freeze(repo: Path, store_root: Path) -> list[dict]:
    """Run the freeze checks of phase ``run`` and return the failing ones."""
    # Import here: rq5_freeze_check imports this module (circular import).
    import rq5_freeze_check as checks

    return [r for r in checks.run_checks("run", repo, store_root) if not r["pass"]]


def run_ngrc(seed_id: str, repo: Path, store_root: Path) -> dict[str, object]:
    """Fit the NGRC of the T5a manifest cells of one held-out seed.

    The cells include the D10 variant of the hyperchaotic system at the core
    cell. The fits run on the CPU, with the study contexts that the driver
    builds on the GPU.

    Returns
    -------
    dict
        For each ``"<system>/<cell label>"``, the keys ``skipped`` and
        ``alpha`` of the fit record.
    """
    # Import here: only the ngrc stage uses the driver, and the driver
    # imports jax.
    from lpcstudy.rq5 import driver

    frozen = _frozen(repo)
    manifest = manifest_from_dict(frozen["manifests"][seed_id])  # type: ignore[index]
    wanted = {
        (c.system, c.label) for s in sweep.CORE_SYSTEMS + (sweep.HYPER_SYSTEM,)
        for c in ngrc_stage.t5a_cells(s)
    } | {
        (sweep.HYPER_SYSTEM, CellSpec(sweep.HYPER_SYSTEM, n, s, sweep.D10_VARIANT).label)
        for n, s in ((sweep.BASE_NOISE, sweep.BASE_SIZE),)
    }
    studies: dict[str, object] = {}
    records = {}
    for cell in manifest.cells:
        if (cell.system, cell.label) not in wanted:
            continue
        preset = "rq5hd" if cell.variant == sweep.D10_VARIANT else "phasej"
        if preset not in studies:
            studies[preset] = driver.build_study(
                seed_id, preset, store_root / "scratch" / seed_id / preset
            )
        records[f"{cell.system}/{cell.label}"] = ngrc_stage.run_cell(
            studies[preset], store_root, cell.system, cell, seed_id
        )
    return {k: {"skipped": v.get("skipped"), "alpha": v.get("alpha")} for k, v in records.items()}


def execute(
    stage: str,
    seed_id: str | None = None,
    repo: Path = REPO,
    restart_aborted: bool = False,
    checker: Callable[[Path, Path], list[dict]] = check_freeze,
) -> dict[str, object]:
    """Run one stage under the held-out rules and return its record.

    Parameters
    ----------
    stage : str
        Stage name, one of ``STAGES``.
    seed_id : str or None
        Held-out seed id for the ngrc stage. None for the other stages.
    restart_aborted : bool
        True to restart a stage with a start record and no end record.
    checker : callable
        Function that returns the failing freeze checks.

    Raises
    ------
    ValueError
        If the stage name is not known.
    RQ5Refusal
        If the seed id is not held out, if the ngrc stage has no seed id, or
        if another stage has a seed id.
    RuntimeError
        If a freeze check fails, if the "heldout" section of the frozen spec
        differs from the tool, if the stage already ran, or if a model
        digest differs.
    FileExistsError, FileNotFoundError
        From a write-once output, or a missing store, model or categories
        file.
    """
    store_root = repo / STORE_RELATIVE
    root, train_root = store_root / ROOT_NAME, store_root / TRAIN_NAME
    if stage not in STAGES:
        raise ValueError(f"unknown stage {stage!r}")
    if (stage == "ngrc") != (seed_id is not None):
        raise RQ5Refusal("--seed-id belongs to the ngrc stage and to no other")
    if seed_id is not None and seed_id not in HELD_OUT:
        raise RQ5Refusal(f"{seed_id} is not a held-out seed")
    failing = checker(repo, store_root)
    if failing:
        raise RuntimeError(f"freeze checks fail: {[r['id'] for r in failing]}")
    frozen = _frozen(repo)
    if frozen.get("heldout") != heldout_spec(repo):
        raise RuntimeError("the heldout section of the frozen spec differs from the tool")
    key = f"{stage}:{seed_id}" if seed_id else stage
    if stage not in ("ngrc", "family") and stage != "t5c":
        verify_models(frozen, train_root)
    prepare_root(root, store_root)
    begin_stage(
        root, key, repo, restart_aborted,
        (lambda: require_empty_cache(root)) if stage == "t5f" else None,
    )
    try:
        record = _run(stage, seed_id, repo, root, train_root, store_root)
    except BaseException:
        _log(root, key, "error", repo)
        raise
    _log(root, key, "end", repo)
    return record


def _run(
    stage: str, seed_id: str | None, repo: Path, root: Path, train_root: Path,
    store_root: Path,
) -> dict[str, object]:
    """Run the analysis of one stage and return its short record."""
    seed = STREAM_SEED_ID
    if stage == "ngrc":
        return run_ngrc(seed_id, repo, store_root)  # type: ignore[arg-type]
    if stage == "t5a":
        summary = dict(t5a.run(t5a.SPEC, seed, "analyze", root / "t5a"))
        rng_seed = t5a.SPEC.check(seed, "analyze")
        _write_once(root / "t5a" / "t5a_supporting.json", supporting(root, rng_seed))
        return {"p_a": summary["p_intersection_union"]}
    if stage in RUNNERS:
        spec, run = RUNNERS[stage]
        out = stage_models(stage, root, train_root)
        kwargs = {"costs": policy.COSTS} if stage == "t5e" else {}
        summary = run(spec, seed, "heldout", out, **kwargs)
        return {"written": f"{stage}_analysis.json", "systems": list(summary["systems"])}
    if stage == "family":
        a = json.loads((root / "t5a" / "t5a_analysis.json").read_text())
        b = json.loads((root / "t5b" / "t5b_analysis.json").read_text())
        record = family_record(a, b, HELD_OUT)
        _write_once(root / "family" / "family_analysis.json", record)
        return record["holm"]  # type: ignore[return-value]
    if stage == "t5c":
        spec = RQ5Spec("t5c", ("analyze",), t5a.SPEC.systems)
        for held in HELD_OUT:
            shift.run(spec, held, "analyze", root)
        record = t5c_consistency(root)
        _write_once(root / "t5c" / "t5c_consistency.json", record)
        return {k: v["consistent"] for k, v in record["rows"].items()}  # type: ignore[union-attr]
    record = persistence.analyze(root, HELD_OUT)
    record["cache"] = dict(variation.CACHE_STATS)
    _write_once(root / "t5f" / "persistence_analysis.json", record)
    return {"missing": len(record["missing"]), "cache": record["cache"]}  # type: ignore[arg-type]


def main(argv: list[str]) -> int:
    """Parse the arguments, run one stage, and return the exit code."""
    try:
        refuse_arguments(argv)
    except RQ5Refusal as err:
        print(f"refused: {err}", file=sys.stderr)
        return EXIT_REFUSED
    parser = argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
    parser.add_argument("stage", choices=STAGES)
    parser.add_argument("--seed-id", help="ngrc stage only: one held-out seed")
    parser.add_argument("--restart-aborted", action="store_true")
    args = parser.parse_args(argv)
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s")
    try:
        record = execute(args.stage, args.seed_id, REPO, args.restart_aborted)
    except RQ5Refusal as err:
        print(f"refused: {err}", file=sys.stderr)
        return EXIT_REFUSED
    except (RuntimeError, FileExistsError, FileNotFoundError) as err:
        print(f"stopped: {err}", file=sys.stderr)
        return 1
    print(json.dumps(record, default=float))
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
