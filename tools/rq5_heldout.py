#!/usr/bin/env python3
"""The single entry point of the RQ5 held-out analyses (RQ5-17 to RQ5-20, AM-43).

DEVELOPMENT tool. Every choice that the held-out readings depend on is a
constant here, mirrored in ``rq5-frozen.json`` section ``heldout`` and checked
by ``tools/rq5_freeze_check.py``: the stream seed id, the store and analysis
roots, the model files and their SHA-256 digests, and the Holm level. A stage
takes no option that changes them.

Each stage:

1. runs ``rq5_freeze_check.run_checks("run")`` and stops if any check fails
   (P1 to P3, spec equals code, model digests);
2. refuses to start if its start record is already in
   ``<root>/stages.jsonl`` (each analysis runs once, P3) unless
   ``--restart-aborted`` is given for a stage that has a start and no end, in
   which case its outputs move to ``<root>/aborted/`` and are counted;
3. refuses to overwrite any output.

Stages, in order: ``ngrc`` (per seed), ``t5a`` (Q and S1 to S4), ``t5b``,
``t5d``, ``t5e``, ``family`` (Holm step and the qualifiers at the level it
used), ``t5c`` (per seed, then the 4-of-5 rule), ``t5f`` (persistence).

Usage::

    python tools/rq5_heldout.py t5a
    python tools/rq5_heldout.py ngrc --seed-id DEV-10

Exit codes: 0 done; 1 a check or refusal; 64 a refused argument.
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
from lpcstudy.rq5.guard import EXIT_REFUSED, RQ5Refusal, refuse_arguments  # noqa: E402
from lpcstudy.rq5.spec import CellSpec, RQ5Spec, manifest_from_dict  # noqa: E402

LOG = logging.getLogger("rq5_heldout")
STREAM_SEED_ID = "DEV-10"
"""Seed id that keys every pooled bootstrap stream (T5a, T5b, T5d, T5e)."""
HELD_OUT: tuple[str, ...] = tuple(f"DEV-{n}" for n in range(10, 15))
TRAIN: tuple[str, ...] = tuple(f"DEV-{n}" for n in range(1, 5))
STORE_RELATIVE = "runs/dev/rq5"
ROOT_NAME = "heldout"
TRAIN_NAME = "analysis"
"""Analysis root of the training stages; the frozen models live under it."""
MODEL_FILES: dict[str, tuple[str, ...]] = {
    "t5b": ("t5b_models.joblib", "t5b_categories.json"),
    "t5d": ("t5d_models.joblib",),
    "t5e": ("t5e_models.joblib",),
}
STAGES = ("ngrc", "t5a", "t5b", "t5d", "t5e", "family", "t5c", "t5f")
RUNNERS = {
    "t5b": (diagnosis.SPEC, diagnosis.run),
    "t5d": (explain.SPEC, explain.run),
    "t5e": (policy.SPEC, policy.run),
}
STAGE_LOG = "stages.jsonl"
OUTPUTS: dict[str, tuple[str, ...]] = {
    "t5a": ("t5a",), "t5b": ("t5b",), "t5d": ("t5d",), "t5e": ("t5e",),
    "family": ("family",), "t5c": ("t5c",), "t5f": ("t5f",),
}
CONSISTENT_SEEDS = 4
"""T5c reading is consistent if the same on at least this many of 5 seeds (AM-1)."""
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
    """Return the SHA-256 of a file."""
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def model_digests(train_root: Path) -> dict[str, str]:
    """Return the digest of each frozen model file; a missing file is ``"missing"``."""
    return {
        f"{test}/{name}": sha256(train_root / test / name)
        if (train_root / test / name).is_file() else "missing"
        for test, names in MODEL_FILES.items() for name in names
    }


def verify_models(frozen: Mapping[str, object], train_root: Path) -> None:
    """Raise if a model file differs from the frozen digest (AM-43).

    Raises
    ------
    RuntimeError
        If the frozen spec holds no digest, or a file is missing or differs.
    """
    wanted = frozen.get("heldout", {}).get("model_digests")  # type: ignore[union-attr]
    if not wanted:
        raise RuntimeError("the frozen spec holds no model digests")
    have = model_digests(train_root)
    bad = sorted(k for k in set(wanted) | set(have) if wanted.get(k) != have.get(k))
    if bad or "missing" in wanted.values():
        raise RuntimeError(f"model files differ from the frozen digests: {bad}")


def prepare_root(root: Path, store_root: Path) -> None:
    """Create the analysis root with a relative link to each seed's store."""
    root.mkdir(parents=True, exist_ok=True)
    for seed in (*TRAIN, *HELD_OUT):
        link = root / seed
        if link.is_symlink() or link.exists():
            continue
        if not (store_root / seed).is_dir():
            raise FileNotFoundError(f"no store for {seed} under {store_root}")
        link.symlink_to(Path("..") / seed)


def _commit(repo: Path) -> str:
    done = subprocess.run(
        ["git", "rev-parse", "HEAD"], cwd=repo, capture_output=True, text=True, check=False
    )
    return done.stdout.strip()


def _records(root: Path) -> list[dict[str, object]]:
    path = root / STAGE_LOG
    if not path.exists():
        return []
    return [json.loads(line) for line in path.read_text().splitlines() if line]


def begin_stage(
    root: Path, key: str, repo: Path = REPO, restart_aborted: bool = False,
    before_start: Callable[[], None] | None = None,
) -> None:
    """Record the start of a stage once (P3); handle an aborted start.

    The outputs of an aborted attempt move aside first, then ``before_start``
    runs (the empty-cache check of t5f, AM-44), then the start record is
    written; a refusal in between writes no start record.

    Raises
    ------
    RuntimeError
        If the stage already started and finished, or started and was not
        marked aborted with ``restart_aborted``.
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
    root.mkdir(parents=True, exist_ok=True)
    record = {"stage": key, "event": event, "time": time.time(), "commit": _commit(repo)}
    with (root / STAGE_LOG).open("a") as handle:
        handle.write(json.dumps(record) + "\n")


def _write_once(path: Path, record: Mapping[str, object]) -> None:
    if path.exists():
        raise FileExistsError(f"{path} already written")
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(record, indent=2, sort_keys=True, default=float))


def require_empty_cache(root: Path) -> None:
    """Raise if the T5f model cache holds anything: a held-out run starts from none (R4)."""
    cache = root / variation.SWEEP_DIR / variation.CACHE_DIR
    if cache.exists() and any(cache.iterdir()):
        raise RuntimeError("the t5f cache is not empty; a held-out run starts from none")


def stage_models(test: str, root: Path, train_root: Path) -> Path:
    """Copy the frozen model files of ``test`` into the analysis root.

    The digests were verified by the checks; a missing file raises (R6), and a
    file already in the root is not overwritten.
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


# --- T5a supporting outcomes S1 to S5 ------------------------------------------------

def _seed_errors(
    root: Path, seed: str, system: str, cell: CellSpec, states: int, horizons: int
) -> dict[str, np.ndarray]:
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
    """Return S1 to S4 for the core systems over the held-out seeds, and S5's stored data.

    S1 horizon curves and S2 realized valid prediction time at the core cell;
    S3 and S4 the noise and library sweep rows and the smallest library
    within 20 % of 1e5 (``smallest_within``); S5 the stored per-origin costs
    and NGRC fit seconds. A cell without NGRC errors is listed as missing.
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


# --- Holm step ----------------------------------------------------------------------

def family_record(
    t5a_record: Mapping[str, object], t5b_record: Mapping[str, object],
    seed_id: str | Sequence[str],
) -> dict[str, object]:
    """Apply the Holm step once and read each hypothesis at the level it used (AM-8, AM-43)."""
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
    """Apply the 4-of-5 rule to the per-seed T5c readings (AM-1, AM-43).

    The reading of a (system, modification) is the wording of
    ``mae_empirical_over_lpc`` at the reference horizon. It is consistent if
    the most common wording appears on at least ``CONSISTENT_SEEDS`` seeds;
    seeds are counted, never pooled.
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


# --- stages -------------------------------------------------------------------------

def _frozen(repo: Path) -> dict[str, object]:
    from rq5_freeze_check import FROZEN_RELATIVE

    return json.loads((repo / FROZEN_RELATIVE).read_text())


def check_freeze(repo: Path, store_root: Path) -> list[dict]:
    """Run the freeze checks of phase ``run`` and return the failing ones."""
    import rq5_freeze_check as checks

    return [r for r in checks.run_checks("run", repo, store_root) if not r["pass"]]


def run_ngrc(seed_id: str, repo: Path, store_root: Path) -> dict[str, object]:
    """Fit the NGRC of the manifest cells of one held-out seed (CPU fits, GPU context)."""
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

    Raises
    ------
    RQ5Refusal
        For a seed id that is not held out, or a seed given to a stage that
        takes none.
    RuntimeError
        If a freeze check fails, the stage already ran, or a model digest differs.
    FileExistsError, FileNotFoundError
        From a write-once output or a missing model or categories file.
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
    """Command line entry point."""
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
