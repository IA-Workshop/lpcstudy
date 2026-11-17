#!/usr/bin/env python3
"""Check the RQ5 joint freeze (AM-2, P1 to P3). Reads files and git only.

DEVELOPMENT tool. It never runs an analysis and never touches a seed.

``--write`` writes ``rq5-frozen.json`` from the code constants and the NGRC
structure draft (it refuses to overwrite). ``--phase`` picks the checks:

* ``before``: before the tag. The spec file is complete, equals the code, and
  the held-out manifests equal ``rq5.sweep.build_manifest``.
* ``run``: at a held-out run or analysis. Adds P1, P2 and P3.

Exit codes: 0 every check passes; 1 a check fails; 64 a refused argument.
"""

from __future__ import annotations

import argparse
import json
import subprocess
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
if str(REPO) not in sys.path:
    sys.path.insert(0, str(REPO))

FROZEN_RELATIVE = "docs/agent/notes/rq5/rq5-frozen.json"
DRAFT_RELATIVE = "docs/agent/notes/rq5/rq5-10-ngrc-frozen-draft.json"
TAG = "rq5-freeze"
CODE_PATHS = ("lpcstudy", ":(glob)tools/rq5_*", FROZEN_RELATIVE)
HELD_OUT = tuple(f"DEV-{n}" for n in range(10, 15))
FIXED_DATE = "2026-11-15"
LABEL = "DEVELOPMENT (held-out development seeds): exploratory, not a hypothesis test; provisional thresholds"
SCHEMA = "lpcstudy.rq5-frozen/1"
REQUIRED = (
    "schema", "label", "fixed_on", "code_commit", "thresholds", "seeds",
    "t5a", "t5b", "t5c", "t5d", "t5e", "t5f", "ngrc", "plp", "theta",
    "bootstrap", "holm", "preset", "rng", "manifests",
)
COSTS = {
    "lorenz63": {"cp": 1.6423314809799195e-06, "plp_g2": 0.0011028081625699996},
    "rossler": {"cp": 1.758873462677002e-06, "plp_g2": 0.001822386845946312},
    "chua": {"cp": 1.7746537923812866e-06, "plp_g2": 0.005131279483437538},
}
"""Seconds per origin read from the DEV-1 cell meta (driver device, GPU)."""


def _git(repo: Path, *args: str) -> subprocess.CompletedProcess:
    return subprocess.run(
        ["git", *args], cwd=repo, capture_output=True, text=True, check=False
    )


def _plain(value: object) -> object:
    """Return ``value`` as JSON would round-trip it."""
    return json.loads(json.dumps(value, default=float))


def spec_from_code(repo: Path = REPO) -> dict[str, object]:
    """Return the frozen spec as the code constants define it.

    The code commit is left empty; the main session fills it in before the
    tag. The held-out manifests come from ``rq5.sweep.build_manifest`` on a
    development id with the seed id replaced (the guard refuses the held-out
    ids before the freeze, and the cells do not depend on the seed).
    """
    from lpcstudy import contribution as ctb
    from lpcstudy.config import PRESETS
    from lpcstudy.rq5 import (
        diagnosis, explain, family, interventions, ngrc_stage, policy, shift,
        sweep, t5a, t5b_train, variation,
    )
    from lpcstudy.rq5.spec import manifest_to_dict
    from lpcstudy.statistics import MIN_STATES

    draft = json.loads((repo / DRAFT_RELATIVE).read_text())
    preset = PRESETS["phasej"]
    manifests = {}
    for seed_id in HELD_OUT:
        record = manifest_to_dict(sweep.build_manifest("DEV-1"))
        record["seed_id"] = seed_id
        manifests[seed_id] = record
    grid = [
        {"name": s.name, "max_iter": s.max_iter, "learning_rate": s.learning_rate,
         "max_leaf_nodes": s.max_leaf_nodes, "min_leaf_states": s.min_leaf_states,
         "l2": s.l2}
        for s in ctb.GRID
    ]
    return _plain({
        "schema": SCHEMA,
        "label": LABEL,
        "fixed_on": FIXED_DATE,
        "code_commit": "",
        "thresholds": {
            "h5a_margin_q_upper": t5a.MARGIN,
            "response_gain": interventions.GAIN_THRESHOLD,
            "stability_band": interventions.MARGIN_BAND,
            "stability_windows": interventions.STABILITY_WINDOWS,
            "h5b_practical": diagnosis.PRACTICAL_MARGIN,
            "class_minimum_distinct_states": MIN_STATES,
            "label_instability_flag": 0.40,
            "empty_class_flag": diagnosis.EMPTY_CLASS_FLAG,
            "min_systems_for_average": family.MIN_SYSTEMS,
        },
        "seeds": {
            "design_and_tuning": list(t5b_train.TRAIN_SEEDS),
            "held_out": list(HELD_OUT),
            "never_used": [f"DEV-{n}" for n in range(5, 10)],
        },
        "preset": {
            "name": "phasej", "n_test": preset.n_test,
            "draws": preset.n_eval_draws, "horizon_max": preset.horizon_max,
            "library_sizes": preset.library_sizes,
            "noise_levels": preset.noise_levels,
            "steps_per_lyapunov": preset.steps_per_lyapunov,
            "embedding_dim": preset.embedding_dim,
            "history_window": "(D - 1) tau + 1 (2 (D - 1) tau + 1 stored)",
            "core_cell": {"noise": sweep.BASE_NOISE, "size": sweep.BASE_SIZE},
        },
        "theta": {
            "primary": 0.2,
            "rule": "smallest admissible theta >= 0.2 on the grid 0.1, 0.2, 0.3, 0.5",
            "at_noise_0.05": 0.3,
            "vpt_sensitivity": t5a.THETA_SENSITIVITY,
            "t5b_noise": t5b_train.NOISE,
            "t5b_library": t5b_train.SIZE,
            "t5b_theta": t5b_train.THETA,
            "rossler": {"primary": "not estimable at 0.2 (class-count rule)",
                        "supporting": 0.1, "enters_average": False},
            "supporting_rows": {"t5d_part_b": explain.SUPPORTING_THETA,
                                "t5e": "none: T5e uses all origins and does not depend on theta"},
        },
        "t5a": {
            "primary_states": t5a.PRIMARY_ORIGINS,
            "horizon": t5a.H_REF,
            "hyper_row": "rossler_hyper (D = 7) is a separate row, outside p_a",
            "curve_horizons": t5a.CURVE_HORIZONS,
            "q": "NMSE(A5) / NMSE(NGRC), ratio of means, seed-stratified moving blocks",
            "p": "p_s = (1 + #{Q*_s >= 1.20}) / (B + 1); p_a = max over systems",
            "systems": ["lorenz63", "rossler", "chua", "rossler_hyper"],
            "block_sensitivity": t5a.BLOCK_SENSITIVITY,
            "seed_qualifier": "4-df t-bound on log Q per seed at the Holm level",
            "stored_steps": ngrc_stage.H_STORE,
        },
        "t5b": {
            "primary": "macro-F1 over the categories with >= 50 distinct states",
            "categories_rule": "never merged; below-minimum categories dropped",
            "p": "p_b = (1 + #{dF1*_avg <= 0}) / (B + 1); 1 if inconclusive",
            "reading": "lower 95 % bound > 0 and dF1_avg >= 0.05 and >= 2 systems",
            "learner": "HistGradientBoosting, inverse-frequency class weights",
            "grid": grid,
            "folds": "leave-one-seed-out over the training seeds",
            "empirical_lengths": t5b_train.LENGTHS,
            "features": "profile (4) + residual block (4) + conditions (2); empirical: history + residual + conditions",
            "gain_windows": [interventions.WINDOW, *interventions.STABILITY_WINDOWS],
            "secondaries": "a all failed origins; b no residual; c binary tasks; d refit range; e rossler theta 0.1",
            "empty_class_rule": "flag when more than 1 % of resamples lack a true member",
        },
        "t5c": {
            "delta": shift.DELTA, "delta_sensitivity": shift.SENSITIVITY_DELTAS,
            "groups": shift.GROUPS, "draws_per_state": 800,
            "guard_b1_rms_se": shift.GUARD_B1, "se_ratio_band": shift.SE_RATIO_BAND,
            "min_meaningful": shift.MIN_MEANINGFUL, "min_switches": shift.MIN_SWITCHES,
            "reference_horizon": shift.REFERENCE_HORIZON,
            "relative_floor": shift.RELATIVE_FLOOR, "kappa_floor": shift.KAPPA_FLOOR,
            "resamples": shift.RESAMPLES, "block": shift.BLOCK,
            "modifications": {k: [[c.noise, c.size] for c in v]
                              for k, v in shift.MODIFICATIONS.items()},
            "categories": shift.CATEGORIES,
        },
        "t5d": {
            "sample": explain.SAMPLE, "draws": explain.DRAWS,
            "neighbors": explain.NEIGHBORS, "block": explain.BLOCK,
            "faithful_spearman": explain.FAITHFUL_SPEARMAN,
            "faithful_deletion": explain.FAITHFUL_DELETION,
            "stable_spearman_min_pairwise": explain.STABLE_SPEARMAN,
            "meaningful": explain.MEANINGFUL,
            "horizon_reference": explain.HORIZON_REFERENCE,
        },
        "t5e": {
            "primary_budget": policy.PRIMARY, "budgets": policy.FRACTIONS,
            "policies": policy.POLICIES,
            "cost_weighted_reference": "LP relaxation of the multiple-choice knapsack",
            "random": "analytic expectation recomputed per resample",
            "costs_seconds_per_origin": COSTS,
            "costs_source": "DEV-1 rho0.01_n10000 meta.json, driver device gpu; passed as the costs argument at held-out runs",
        },
        "t5f": {
            "variations": [
                {"name": v.name, "axis": v.axis, "value": v.value,
                 "tests": list(v.tests)}
                for v in sweep.VARIATIONS
            ],
            "enhanced_size": {str(k): v for k, v in sweep.ENHANCED_SIZE.items()},
            "changed_pairs": [[list(a), list(b)] for a, b in sweep.CHANGED_PAIRS],
            "recalibration_budget": sweep.RECALIBRATION_BUDGET,
            "persistence_labels": "AM-40, descriptive, paired difference with interval",
            "hyper": "rossler_hyper at D = 7 runs T5a and T5c only; D = 10 sensitivity",
            "variation_rules": {
                "run": "one held-out seed per run; overrides.json selects the condition, an empty file is the base",
                "retrained": "T5b and T5e models are retrained on DEV-1 to DEV-4 at the condition",
                "stream": list(variation.STREAM),
                "resamples": variation.RESAMPLES,
                "level": variation.LEVEL,
                "steps_per_lyapunov": variation.STEPS_PER_LT,
                "changed_cell": list(variation.CHANGED_CELL),
                "noise_pairs": {str(k): [[c.noise, c.size] for c in v] for k, v in variation.NOISE_PAIRS.items()},
                "library_pairs": {str(k): [[c.noise, c.size] for c in v] for k, v in variation.LIBRARY_PAIRS.items()},
                "transfer_pairs": {k: [[c.noise, c.size] for c in v] for k, v in variation.TRANSFER_PAIRS.items()},
                "transfer_source": variation.TRANSFER_SOURCE,
                "comparator": "at 5 % noise the 1 % base re-read at theta 0.3 (T5b)",
            },
        },
        "ngrc": {
            "structure_source": DRAFT_RELATIVE,
            "mode": draft["mode"],
            "systems": draft["systems"],
            "hyperchaos": draft["hyperchaos"],
            "alpha_grid": [10.0 ** -e for e in range(12, -1, -1)],
            "alpha_extension": ngrc_stage.EDGE_EXTENSION,
            "alpha_rule": draft["alpha_rule"],
            "loss": draft["loss"],
            "taps": draft["taps"],
            "tuned_on": "DEV-1 construction and calibration origins, 4 draws",
            "refit": "per seed on that seed's library series",
        },
        "plp": {
            "action": "G2", "label": sweep.PLP_INTERVENTION,
            "lm_iterations_per_start": interventions.MULTISTART["G2"],
            "neighbours": interventions.NEIGHBOUR_COUNT,
            "stability_band": interventions.MARGIN_BAND,
            "validated": False,
            "amendment": "AM-42",
        },
        "bootstrap": {
            "primary_resamples": 10_000, "other_resamples": 2000,
            "block": 5, "strata": "seeds", "unit": "test states in time order",
        },
        "holm": {
            "family": ["H5a", "H5b"], "level": family.ALPHA,
            "adjustment": "statistics.holm_adjust, applied once",
        },
        "rng": {
            "source": "lpcstudy.data.make_rng(seed, *labels)",
            "t5a": list(t5a.SEED_LABELS),
            "t5b": list(diagnosis.SEED_LABELS),
        },
        "manifests": manifests,
    })


def write_spec(repo: Path = REPO) -> Path:
    """Write the frozen spec file; refuse to overwrite it.

    Raises
    ------
    FileExistsError
        If the file exists.
    """
    target = repo / FROZEN_RELATIVE
    if target.exists():
        raise FileExistsError(f"{target} exists")
    target.write_text(json.dumps(spec_from_code(repo), indent=1, sort_keys=True) + "\n")
    return target


def check_spec(repo: Path = REPO, code: dict | None = None) -> dict[str, object]:
    """Check that the frozen file is complete and equals the code."""
    path = repo / FROZEN_RELATIVE
    if not path.is_file():
        return {"id": "spec", "pass": False, "detail": "frozen file missing"}
    try:
        frozen = json.loads(path.read_text())
    except json.JSONDecodeError as err:
        return {"id": "spec", "pass": False, "detail": f"not JSON: {err}"}
    missing = [k for k in REQUIRED if k not in frozen]
    expected = code if code is not None else spec_from_code(repo)
    differ = sorted(
        k for k in expected if k != "code_commit" and frozen.get(k) != expected[k]
    )
    commit = frozen.get("code_commit", "")
    return {
        "id": "spec",
        "pass": not missing and not differ,
        "detail": {"missing": missing, "differs_from_code": differ,
                   "code_commit": commit or "empty"},
    }


def check_p1(repo: Path, root: Path) -> dict[str, object]:
    """P1: the tag exists, holds the frozen file, and precedes every held-out output."""
    tag = _git(repo, "rev-parse", "--verify", "--quiet", f"refs/tags/{TAG}^{{commit}}")
    held = [p for s in HELD_OUT for p in (root / s,) if p.exists()]
    if tag.returncode != 0:
        return {"id": "P1", "pass": False,
                "detail": "no tag" + ("; held-out outputs exist" if held else "")}
    commit = tag.stdout.strip()
    holds = _git(repo, "cat-file", "-e", f"{commit}:{FROZEN_RELATIVE}").returncode == 0
    when = float(_git(repo, "show", "-s", "--format=%ct", commit).stdout.strip())
    earliest = [
        f.stat().st_mtime for p in held for f in p.rglob("*") if f.is_file()
    ]
    early = [t for t in earliest if t < when]
    return {"id": "P1", "pass": holds and not early,
            "detail": {"tag_commit": commit, "holds_frozen_file": holds,
                       "outputs_before_tag": len(early)}}


def check_p2(repo: Path) -> dict[str, object]:
    """P2: no difference from the tag in code, rq5 tools and the frozen file."""
    diff = _git(repo, "diff", "--name-only", TAG, "--", *CODE_PATHS)
    new = _git(repo, "ls-files", "--others", "--exclude-standard", "--", *CODE_PATHS)
    names = [n for n in (diff.stdout + new.stdout).splitlines() if n]
    ok = diff.returncode == 0 and not names
    return {"id": "P2", "pass": ok, "detail": {"changed": names}}


def check_p3(repo: Path, root: Path, frozen: dict) -> dict[str, object]:
    """P3: each held-out seed holds exactly its manifest, run once."""
    problems, aborted = [], 0
    tag = _git(repo, "rev-parse", "--verify", "--quiet", f"refs/tags/{TAG}^{{commit}}")
    for seed in HELD_OUT:
        base = root / seed
        if not base.exists():
            continue
        wanted = {
            f"{c['system']}/rho{c['noise']:g}_n{c['size']}"
            + (f"_{c['variant']}" if c.get("variant") else "")
            for c in frozen["manifests"][seed]["cells"]
        }
        have = {
            f"{p.parent.parent.name}/{p.parent.name}"
            for p in base.glob("*/*/meta.json")
        }
        if (have - wanted) or ((wanted - have) and (base / "driver.json").exists()):
            problems.append(f"{seed}: cells differ from the manifest")
        for meta in base.glob("*/*/meta.json"):
            commit = json.loads(meta.read_text()).get("commit", "")
            if tag.returncode == 0 and commit and _git(
                repo, "diff", "--quiet", tag.stdout.strip(), commit, "--", *CODE_PATHS
            ).returncode != 0:
                problems.append(f"{seed}: {meta.parent.name} ran on other code")
        log = root / f"driver-{seed}.log"
        if log.exists() and log.read_text().count("\nexit ") > 1:
            problems.append(f"{seed}: more than one run in the log")
        aborted += len(list((root / "aborted").glob(f"{seed}*"))) if (root / "aborted").exists() else 0
    names: dict[str, int] = {}
    for path in root.rglob("*_analysis.json"):
        if "analysis" in path.relative_to(root).parts[:1]:
            continue
        names[path.name] = names.get(path.name, 0) + 1
    problems += [f"{n} written {c} times" for n, c in names.items() if c > 1]
    return {"id": "P3", "pass": not problems,
            "detail": {"problems": problems, "aborted_outputs": aborted}}


def run_checks(phase: str, repo: Path = REPO, root: Path | None = None) -> list[dict]:
    """Run the checks of one phase and return their records."""
    root = root or repo / "runs/dev/rq5"
    results = [check_spec(repo)]
    if phase == "run":
        frozen_path = repo / FROZEN_RELATIVE
        frozen = json.loads(frozen_path.read_text()) if frozen_path.is_file() else {"manifests": {}}
        results += [check_p1(repo, root), check_p2(repo)]
        if frozen["manifests"]:
            results.append(check_p3(repo, root, frozen))
    return results


def main(argv: list[str]) -> int:
    """Command line entry point."""
    if any("confirmatory" in a.lower() for a in argv):
        print("refused: the confirmatory path is not available", file=sys.stderr)
        return 64
    parser = argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
    parser.add_argument("--phase", choices=("before", "run"), default="before")
    parser.add_argument("--write", action="store_true")
    parser.add_argument("--repo", type=Path, default=REPO)
    parser.add_argument("--root", type=Path)
    args = parser.parse_args(argv)
    if args.write:
        print(write_spec(args.repo))
        return 0
    results = run_checks(args.phase, args.repo, args.root)
    print(json.dumps(results, indent=1, default=str))
    return 0 if all(r["pass"] for r in results) else 1


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
