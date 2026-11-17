#!/usr/bin/env python3
"""Development analyses on DEV-1 to DEV-4 (RQ5-15). CPU only.

DEVELOPMENT tool. Outputs go under ``runs/dev/rq5/analysis/`` and every record
carries the development label and "provisional thresholds". The analysis root
holds a symlink per seed to the store, so the stages that write beside the
cells find them. Stages: the train stages ``t5b``, ``t5d``, ``t5e`` and the secondaries ``t5b2`` and ``t5c``.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np

REPO = Path(__file__).resolve().parents[1]
if str(REPO) not in sys.path:
    sys.path.insert(0, str(REPO))

from lpcstudy.contribution import Learner  # noqa: E402
from lpcstudy.rq5 import diagnosis, explain, policy, shift, store, sweep, t5a, t5b_secondary  # noqa: E402
from lpcstudy.rq5.spec import RQ5Spec, manifest_to_dict  # noqa: E402
from lpcstudy.rq5.guard import EXIT_REFUSED, RQ5Refusal, refuse_arguments, resolve_seed  # noqa: E402

ANALYSIS = REPO / "runs/dev/rq5/analysis"
SEEDS = ("DEV-1", "DEV-2", "DEV-3", "DEV-4")
RUNNERS = {
    "t5b": (diagnosis.SPEC, diagnosis.run),
    "t5d": (explain.SPEC, explain.run),
    "t5e": (policy.SPEC, policy.run),
}


def standin_contrast(root: Path, seed_id: str, system: str, label: str) -> tuple[np.ndarray, float]:
    """Return resampled Q of A5 against CP at h = 30 on the first states.

    A stand-in primary for the dry run: no NGRC exists for the sweep cells.
    All cells use the same stream, so the resamples are paired.
    """
    data = store.read_deployable(store.cell_directory(root, seed_id, system, label))
    first = slice(0, t5a.PRIMARY_ORIGINS)
    column = slice(t5a.H_REF - 1, t5a.H_REF)
    loss_a = t5a.origin_losses(data["errors_a5"][first, :, column])[:, 0]
    loss_b = t5a.origin_losses(data["cp_err"][first, :, column])[:, 0]
    record, star = t5a.q_bootstrap(
        [loss_a], [loss_b], 0, system, seed_id, n_resamples=2000
    )
    return star, record.q_hat


def primary_of(star: np.ndarray, hat: float) -> sweep.Primary:
    """Return a ``Primary`` with the two-sided 95 % percentile interval."""
    low, high = np.quantile(star, [0.025, 0.975])
    return sweep.Primary(hat, float(low), float(high), 1.0)


def t5f_dry(seed_id: str) -> dict[str, object]:
    """Dry run of the sweep layer on one seed (RQ5-15e).

    Checks the manifest against the stored manifest and the store, then reads
    every noise and library variation of every core system against the base
    with ``sweep.persistence_reading`` on the stand-in contrast.
    """
    manifest = sweep.build_manifest(seed_id)
    stored = json.loads((REPO / f"runs/dev/rq5/manifest-{seed_id}.json").read_text())
    missing = [
        f"{c.system}/{c.label}" for c in manifest.cells
        if not (store.cell_directory(ANALYSIS, seed_id, c.system, c.label) / "meta.json").exists()
    ]
    out: dict[str, object] = {
        "label": f"DEVELOPMENT ({seed_id}): dry run, stand-in contrast, provisional thresholds",
        "manifest_cells": len(manifest.cells),
        "manifest_equals_stored": manifest_to_dict(manifest) == stored,
        "cells_missing_in_store": missing,
        "systems": {},
    }
    for system in sweep.CORE_SYSTEMS:
        base_star, base_hat = standin_contrast(ANALYSIS, seed_id, system, "rho0.01_n10000")
        base = primary_of(base_star, base_hat)
        rows = {}
        for variation in sweep.VARIATIONS:
            if variation.axis not in ("noise", "library"):
                continue
            noise = float(variation.value) if variation.axis == "noise" else sweep.BASE_NOISE
            size = int(variation.value) if variation.axis == "library" else sweep.BASE_SIZE
            label = f"rho{noise:g}_n{size}"
            star, hat = standin_contrast(ANALYSIS, seed_id, system, label)
            diff = star - base_star
            low, high = np.quantile(diff, [0.025, 0.975])
            reading = sweep.persistence_reading(
                base, primary_of(star, hat), (hat - base_hat, float(low), float(high))
            )
            rows[variation.name] = {"q": hat, "reading": reading.label,
                                    "difference": reading.difference,
                                    "lower": reading.lower, "upper": reading.upper}
        out["systems"][system] = {"base_q": base_hat, "rows": rows,
                                  "counts": sweep.count_readings(
                                      [sweep.Reading(r["reading"], 0, 0, 0) for r in rows.values()])}
    return out


def main(argv: list[str]) -> int:
    """Run one train stage."""
    try:
        refuse_arguments(argv)
    except RQ5Refusal as err:
        print(f"refused: {err}", file=sys.stderr)
        return EXIT_REFUSED
    parser = argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
    parser.add_argument("test", choices=sorted(RUNNERS) + ["t5a", "t5b2", "t5c", "t5f"])
    parser.add_argument("--seed-id", default="DEV-1")
    args = parser.parse_args(argv)
    if args.test == "t5b2":
        seed = resolve_seed(args.seed_id)
        record = t5b_secondary.secondaries(
            ANALYSIS, diagnosis.SPEC.systems, args.seed_id, Learner(seed=seed)
        )
        target = ANALYSIS / "t5b" / "t5b_secondary.json"
        target.write_text(json.dumps(record, indent=2, sort_keys=True, default=float))
        return 0
    if args.test == "t5a":
        seed = resolve_seed(args.seed_id)
        record = t5a.analyze_cells(
            ANALYSIS, SEEDS, t5a.SPEC.systems, seed, args.seed_id
        )
        target = ANALYSIS / "t5a" / "t5a_develop.json"
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_text(json.dumps(record, indent=2, sort_keys=True, default=float))
        print(json.dumps({"p": record["p_intersection_union"]}))
        return 0
    if args.test == "t5f":
        record = t5f_dry(args.seed_id)
        target = ANALYSIS / args.seed_id / "t5f_dry_run.json"
        target.write_text(json.dumps(record, indent=2, sort_keys=True, default=float))
        print(json.dumps({"missing": record["cells_missing_in_store"]}))
        return 0
    if args.test == "t5c":
        spec = RQ5Spec("t5c", ("analyze",), diagnosis.SPEC.systems)
        record = shift.run(spec, args.seed_id, "analyze", ANALYSIS)
        print(json.dumps({"systems": list(record["systems"])}))
        return 0
    spec, run = RUNNERS[args.test]
    out = ANALYSIS / args.test
    out.mkdir(parents=True, exist_ok=True)
    summary = run(spec, args.seed_id, "train", out)
    print(json.dumps({"test": args.test, "systems": list(summary["systems"])}))
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
