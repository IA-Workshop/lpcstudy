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
if str(REPO / "tools") not in sys.path:
    sys.path.insert(0, str(REPO / "tools"))

from lpcstudy.rq5 import guard  # noqa: E402
from lpcstudy.rq5.guard import CODE_PATHS, DRAFT_RELATIVE, FROZEN_RELATIVE  # noqa: E402

TAG = guard.FREEZE_TAG
HELD_OUT = tuple(f"DEV-{n}" for n in range(10, 15))
FIXED_DATE = "2026-11-15"
LABEL = "DEVELOPMENT (held-out development seeds): exploratory, not a hypothesis test; provisional thresholds"
SCHEMA = "lpcstudy.rq5-frozen/1"
REQUIRED = (
    "schema", "label", "fixed_on", "code_commit", "thresholds", "seeds",
    "t5a", "t5b", "t5c", "t5d", "t5e", "t5f", "ngrc", "plp", "theta",
    "bootstrap", "holm", "preset", "rng", "manifests", "heldout",
)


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
    import rq5_heldout as heldout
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
            "label_instability_result": "evaluated on DEV-1 to DEV-4 (rq5-12-label-report.json): no system flagged (lorenz63 0.10, rossler 0.06, chua 0.10)",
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
            "seed_qualifier": "4-df t-bound on log Q per seed at the Holm-used level; stored at 0.95 and 0.975 (by_level), selected in the family stage (AM-43)",
            "d10_row": "rossler_hyper_D10: the core cell at D = 10, variant D10 (AM-43)",
            "stored_steps": ngrc_stage.H_STORE,
        },
        "t5b": {
            "primary": "macro-F1 over the categories with >= 50 distinct states",
            "categories_rule": "categories are fixed on the DEV-1 to DEV-4 pool (>= 50 distinct states, never merged); a held-out category below 50 distinct states in the pooled held-out set makes that system not estimable; no category is dropped at held-out (AM-43)",
            "category_sets": "per system those in t5b_categories.json from the train stage (lorenz63 A, B, C, D; chua A, D; rossler not estimable at theta 0.2); the H5b average mixes a four-class and a two-class macro-F1 and the AM-42 wording 'A and D' is a simplification of this rule (AM-43)",
            "refit_range": "AM-10: four leave-one-training-seed-out refits (three seeds each) of both families with the selected candidate and setting fixed; the dF1_avg of each refit on the held-out seeds; (min, max) is passed to h5b_reading as refit_range (AM-43)",
            "block_sensitivity": {"blocks": list(diagnosis.BLOCK_SENSITIVITY), "resamples": diagnosis.BLOCK_RESAMPLES, "statistic": "dF1_avg (AM-11)"},
            "held_out_checks": "equal number of test states in every held-out seed (raises); never-predicted classes counted per model; a missing models or categories file raises",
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
            "consistency": "same reading on >= 4 of 5 held-out seeds, counted per (system, modification), no pooling (AM-1, AM-43)",
            "consistency_reading": "wording of mae_empirical_over_lpc at the reference horizon",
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
            "costs_seconds_per_origin": {
                k: {"cp": v[0], "plp_g2": v[1]} for k, v in policy.COSTS.items()
            },
            "costs_source": "DEV-1 rho0.01_n10000 meta.json, driver device gpu (AM-43); the default of policy.run and of the T5f T5e rows is policy.COSTS, per system",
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
            "hyper": "rossler_hyper at D = 7 runs T5a and T5c only; the D = 10 sensitivity row is the variant D10 (preset rq5hd) of the T5a core cell and of the base T5c pair cells (AM-43)",
            "not_applicable": ["t5c at noise 0.05: no pair starts at 5 % (AM-43)"],
            "variation_rules": {
                "run": "one held-out seed per run; overrides.json selects the condition, an empty file is the base; a run never overwrites primary.json",
                "retrained": "T5b and T5e models are retrained on DEV-1 to DEV-4 at the condition",
                "stream": "T5a rows use ('rq5','t5a','q-boot',system) plus these extra labels; T5b, T5c and T5e rows reuse the streams of their primary analyses, which pairs them with the base",
                "stream_extra_t5a": list(variation.STREAM),
                "recalibration_states": "the earliest 200 test states of the evaluated seed (intervention labels exist only on test states, AM-43); every run keeps all 4000 states in the resampler and gives those states zero weight, in the R = 200 and the R = 0 run alike",
                "costs": "T5e rows use policy.COSTS",
                "cache": "counts of reused and built models are written in every summary; a held-out stage starts from an empty cache",
                "resamples": variation.RESAMPLES,
                "level": variation.LEVEL,
                "steps_per_lyapunov": variation.STEPS_PER_LT,
                "changed_cell": list(variation.CHANGED_CELL),
                "noise_pairs": {str(k): [[c.noise, c.size] for c in v] for k, v in variation.NOISE_PAIRS.items()},
                "library_pairs": {str(k): [[c.noise, c.size] for c in v] for k, v in variation.LIBRARY_PAIRS.items()},
                "lib_pair_at_2pct": [[c.noise, c.size] for c in variation.LIB_AT_2PCT],
                "noise_row_keys": "0.5 % reads |noise only; 2 % reads |noise (2 to 5 %) and |lib (2 %, 1e4 to 1e5)",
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
            "adjustment": "statistics.holm_adjust, applied once, in the family stage of tools/rq5_heldout.py",
            "level_rule": "family.holm_levels: the smaller p is read at 0.975, the larger at 0.95; at-margin labels and seed qualifiers are stored at both and selected there (AM-43)",
        },
        "rng": {
            "source": "lpcstudy.data.make_rng(seed, *labels)",
            "t5a": list(t5a.SEED_LABELS),
            "t5b": list(diagnosis.SEED_LABELS),
            "streams": {
                "t5a": "make_rng(master, 'rq5', 't5a', 'q-boot', system, *extra)",
                "t5b": "make_rng(master, 'rq5', 't5b', 'f1-boot', system, seed_id)",
                "t5c": "make_rng(master, system, 'bootstrap', 'rq5-t5c')",
                "t5d": "make_rng(master, 'rq5', 't5d', 'boot', system, seed_id); samples make_rng(master, system, seed, 't5d-sample'), make_rng(master, system, seed, 't5d-resample')",
                "t5e": "make_rng(master, 'rq5', 't5e', 'boot', system, seed_id)",
                "t5f": "('t5f',) is the extra label of the T5a rows only",
                "driver": "make_rng(seed, system, 'rq5-11b-starts'), make_rng(seed, system, 'rq5-t5d-background'); window fill and moments: make_rng(seed, system, D, split, label)",
            },
            "pooled_stream_seed_id": heldout.STREAM_SEED_ID,
        },
        "heldout": heldout.heldout_spec(repo),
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


def refresh_digests(repo: Path = REPO) -> Path:
    """Rewrite the ``heldout`` section of the frozen file from the tool (before the tag only).

    Use after retraining a training stage before the tag. Refuses if the tag
    exists.

    Raises
    ------
    RuntimeError
        If the freeze tag exists.
    """
    if _git(repo, "rev-parse", "--verify", "--quiet", f"refs/tags/{TAG}").returncode == 0:
        raise RuntimeError("the tag exists; the frozen file is not edited")
    import rq5_heldout as heldout

    target = repo / FROZEN_RELATIVE
    record = json.loads(target.read_text())
    record["heldout"] = _plain(heldout.heldout_spec(repo))
    target.write_text(json.dumps(record, indent=1, sort_keys=True) + "\n")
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
    """P1: the tag exists, holds the frozen file, names its code commit, precedes every held-out output."""
    tag = _git(repo, "rev-parse", "--verify", "--quiet", f"refs/tags/{TAG}^{{commit}}")
    held = [p for s in HELD_OUT for p in (root / s,) if p.exists()]
    if tag.returncode != 0:
        return {"id": "P1", "pass": False,
                "detail": "no tag" + ("; held-out outputs exist" if held else "")}
    commit = tag.stdout.strip()
    holds = _git(repo, "cat-file", "-e", f"{commit}:{FROZEN_RELATIVE}").returncode == 0
    problem = guard.code_commit_problem(repo, commit) if holds else "frozen file not in the tag"
    when = float(_git(repo, "show", "-s", "--format=%ct", commit).stdout.strip())
    earliest = [
        f.stat().st_mtime for p in held for f in p.rglob("*") if f.is_file()
    ]
    early = [t for t in earliest if t < when]
    return {"id": "P1", "pass": holds and not early and not problem,
            "detail": {"tag_commit": commit, "holds_frozen_file": holds,
                       "code_commit_problem": problem or "none",
                       "outputs_before_tag": len(early)}}


def check_p2(repo: Path) -> dict[str, object]:
    """P2: no difference from the code reference in code, rq5 tools, the NGRC structure and the frozen files.

    The reference is ``rq5-freeze-2`` once that tag exists (AM-44), with the
    report tools excluded and the tags' own difference limited to
    ``guard.ALLOWED_2``; before that it is ``rq5-freeze``.
    """
    reference = TAG
    tag_two = guard._git(repo, "rev-parse", "--verify", "--quiet", f"refs/tags/{guard.FREEZE_TAG_2}")
    if tag_two.returncode == 0:
        problem = guard.tag_2_problem(repo)
        if problem:
            return {"id": "P2", "pass": False, "detail": {"changed": [], "error": problem}}
        reference = guard.FREEZE_TAG_2
    try:
        names = guard.changed_paths(repo, reference)
    except RuntimeError as err:
        return {"id": "P2", "pass": False, "detail": {"changed": [], "error": str(err)}}
    return {"id": "P2", "pass": not names, "detail": {"reference": reference, "changed": names}}


def _stage_records(root: Path) -> list[dict]:
    path = root / "heldout" / "stages.jsonl"
    if not path.exists():
        return []
    return [json.loads(line) for line in path.read_text().splitlines() if line]


RESTART_FILE = "restart-authorization-{stage}.json"


def _authorized_restarts(root: Path, problems: list[str]) -> dict[str, int]:
    """Return the restarts the owner authorized (AM-44): only t5f, once, naming a ledger note."""
    path = root / "heldout" / RESTART_FILE.format(stage="t5f")
    if not path.is_file():
        return {}
    try:
        record = json.loads(path.read_text())
        valid = (
            record["stage"] == "t5f" and record["restarts"] == 1
            and bool(str(record["ledger_note"]).strip())
        )
    except (json.JSONDecodeError, KeyError, TypeError):
        valid = False
    if not valid:
        problems.append("the t5f restart authorization file is malformed")
        return {}
    return {"t5f": 1}


def check_p3(repo: Path, root: Path, frozen: dict) -> dict[str, object]:
    """P3: each held-out seed holds exactly its manifest, run once; each analysis stage started once.

    The stage records are those of ``tools/rq5_heldout.py`` (a per-seed T5c
    file is one output of a seed, not a repeat). A stage with a start and no
    end is reported. Overwrites are refused by the writers themselves."""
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
        if log.exists():
            text = log.read_text()
            if text.count("\nexit ") > 1 or text.count("RQ5_DRIVER_START") > 1:
                problems.append(f"{seed}: more than one run in the log")
        aborted += len(list((root / "aborted").glob(f"{seed}*"))) if (root / "aborted").exists() else 0
    records = _stage_records(root)
    restarts = _authorized_restarts(root, problems)
    for stage in sorted({r["stage"] for r in records}):
        events = [r["event"] for r in records if r["stage"] == stage]
        starts = events.count("start")
        allowed = 1 + restarts.get(stage, 0)
        if starts > allowed:
            problems.append(f"stage {stage} started {starts} times")
        elif "end" in events[:-1]:
            problems.append(f"stage {stage} restarted after an end")
        elif events[-1] == "end":
            continue
        elif events[-1] == "error" and starts <= restarts.get(stage, 0):
            continue  # one authorized restart is still unused (AM-44)
        else:
            problems.append(f"stage {stage} has a start and no end")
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
    parser.add_argument("--refresh-digests", action="store_true")
    parser.add_argument("--repo", type=Path, default=REPO)
    parser.add_argument("--root", type=Path)
    args = parser.parse_args(argv)
    if args.write:
        print(write_spec(args.repo))
        return 0
    if args.refresh_digests:
        print(refresh_digests(args.repo))
        return 0
    results = run_checks(args.phase, args.repo, args.root)
    print(json.dumps(results, indent=1, default=str))
    return 0 if all(r["pass"] for r in results) else 1


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
