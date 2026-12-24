#!/usr/bin/env python3
"""Run the phase J experiments A, B and D on one run folder.

DEVELOPMENT, exploratory: every table has the label "DEVELOPMENT (DEV-n):
exploratory, not a hypothesis test". Phase J measures what the four local
predictability conditions (LPC) add to two decisions: the *allocation*
(the CP weight of a state) and the *horizon*. Experiment A drops one
condition, B measures the pairwise interactions, and D compares a ladder
of simpler predictors with the full profile. See section 4 of
docs/archive/notes/2026-10-26-phase-j-lpc-contribution-plan.md.

The tool reads the state dumps of one run (``states/<system>.npz``, schema
/3 with the group ``split/``) and its ``results.json``. For each system, it
runs ``lpcstudy.contribution.analyze_system`` on the CPU. It also runs the
*reproduction check* (output key ``g_wu0039b``). This check recomputes
from the dump the Q-N profile-ablation rows of the oracle profile, and
compares them with the rows that the run stored. The tool writes
``contrib.json`` and ``contrib.md`` to the output folder.

Usage::

    python tools/lpc_contrib.py <run-dir> --out <dir> [--jobs 4]
        [--systems lorenz63 ...] [--replication | --sealed]

Exit codes
    0 if the tool writes the two outputs. 64 if it refuses the input, and
    then it writes nothing. The tool refuses:

    * an argument that contains "confirmatory" (in any case),
    * without ``--sealed``, a run whose ``provenance.seed_kind`` is not
      ``development`` or whose seed ID is not ``DEV-n``,
    * a held-out replication seed (DEV-5 to DEV-9) without
      ``--replication``, because the frozen script analyzes those seeds
      once. See DV-4 (five new development seeds) in
      docs/archive/notes/2026-10-26-phase-j-lpc-contribution-plan.md.
    * a run that is not complete, or a ``run.meta.json`` whose
      ``exit_code`` is not 0,
    * a dump of another seed, or a dump without schema /3,
    * ``--sealed`` together with ``--replication``.

Sealed runs (``--sealed``, phase J confirmatory round)
    With ``--sealed``, the tool accepts only a completed sealed run. Its
    ``provenance.seed_kind`` is "confirmatory", its seed ID is ``CONF-n``,
    and the sha256 of its ``cache/lyapunov.json`` is
    :data:`PINNED_LYAPUNOV_SHA256`, the pre-registered cache. See DC-4
    (official device and regeneration) in
    docs/archive/notes/2026-10-27-phase-j-confirmatory-plan.md.

    A sealed ``results.json`` holds no seed value (``config.seed`` is
    null). The analysis needs the master seed, as on a development run, for
    the bootstrap stream, the seed of the learner and the reproduction
    check. Thus the tool reads it as the command line does, from
    ``LPC_CONF_SEED`` and ``LPC_CONF_SALT``. It checks them against the
    ledger commitment for the ID of the run (``seeds.confirmatory_seed``).
    The tool never writes the value. This path reads the sealed seed.

    Every label of the record and of its tables reads :data:`SEALED_LABEL`
    in place of the DEVELOPMENT label. The record also gets a ``sealed``
    block: the pinned hash and the count of DEVELOPMENT words that stay
    (expected 0). Without ``--sealed``, nothing changes.

The model fits run in ``--jobs`` worker processes with one thread each
(``OMP``, ``MKL`` and ``OPENBLAS`` threads = 1). Thus ``--jobs 4`` uses
four cores, the limit of the project.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import multiprocessing
import os
import re
import subprocess
import sys
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from lpcstudy import contribution as cb  # noqa: E402
from lpcstudy import seeds  # noqa: E402
from lpcstudy.ablation import CONDITIONS  # noqa: E402

HELD_OUT = {f"DEV-{k}" for k in range(5, 10)}
"""The replication seeds of phase J, held out until the freeze."""
# Environment variables that set the thread count of the numerical
# libraries.
THREAD_VARS = ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS")
PINNED_LYAPUNOV_SHA256 = (
    "852ce1f67cdcc55275f388c72817348b1b83e2146b4751c8c8aedc7a85453417"
)
"""sha256 of ``docs/study/preregistration_phase_j/lyapunov.json``.

Every sealed phase J run starts from this Lyapunov cache.
"""
SEALED_LABEL = (
    "PHASE J CONFIRMATORY ({seed_id}): pre-registered analysis, UNPROMOTED"
)
"""The label of every record and table of a sealed run (``--sealed``)."""
LEDGER_PATH = seeds.LEDGER_PATH
"""The ledger that holds the sealed commitments.

Only the Python code sets it, as in ``lpcstudy.__main__``. No flag or
environment variable changes it.
"""


class Refusal(Exception):
    """Hold a reason to stop before the tool writes anything (exit 64)."""


# Input.
def check_pinned_cache(run: Path) -> None:
    """Make sure that ``<run>/cache/lyapunov.json`` is the pinned cache.

    Raises
    ------
    Refusal
        If the file is missing, or its sha256 is not
        ``PINNED_LYAPUNOV_SHA256``.
    """
    path = run / "cache" / "lyapunov.json"
    if not path.exists():
        raise Refusal(f"{path} is missing (the pinned cache, DC-4)")
    digest = hashlib.sha256(path.read_bytes()).hexdigest()
    if digest != PINNED_LYAPUNOV_SHA256:
        raise Refusal(
            f"{path} has sha256 {digest}, not the pinned "
            f"{PINNED_LYAPUNOV_SHA256}"
        )


def check_run(run: Path, replication: bool, sealed: bool = False) -> dict:
    """Read ``results.json`` of a run and make sure that the run is correct.

    The function also reads ``run.meta.json`` if it exists. With
    ``sealed``, only a sealed run with the pinned cache passes. Without it,
    only a development run passes.

    Parameters
    ----------
    run : Path
        Run folder.
    replication : bool
        True to accept a held-out replication seed (DEV-5 to DEV-9).
    sealed : bool
        True to accept only a sealed run.

    Returns
    -------
    dict
        Parsed ``results.json``.

    Raises
    ------
    Refusal
        If the exit code in ``run.meta.json`` is not 0, the seed kind or ID
        is wrong for the mode, the cache is not the pinned cache, the seed
        is held out without ``replication``, or the run is not complete.
    """
    meta_path = run / "run.meta.json"
    if meta_path.exists():
        meta = json.loads(meta_path.read_text())
        if meta.get("exit_code") != 0:
            raise Refusal(f"run.meta.json exit_code is {meta.get('exit_code')}")
    results = json.loads((run / "results.json").read_text())
    prov = results.get("provenance", {})
    seed_id = str(prov.get("seed_id", ""))
    if sealed:
        if prov.get("seed_kind") != "confirmatory" or not re.fullmatch(
            r"CONF-\d+", seed_id
        ):
            raise Refusal(
                f"not a sealed run: seed_kind={prov.get('seed_kind')!r}, "
                f"seed_id={seed_id!r}"
            )
        check_pinned_cache(run)
    elif prov.get("seed_kind") != "development" or not re.fullmatch(
        r"DEV-\d+", seed_id
    ):
        raise Refusal(
            f"not a development run: seed_kind={prov.get('seed_kind')!r}, "
            f"seed_id={seed_id!r}"
        )
    if seed_id in HELD_OUT and not replication:
        raise Refusal(f"{seed_id} is a held-out replication seed")
    if prov.get("complete") is False:
        raise Refusal("the run is not complete")
    return results


def master_seed(results: dict, sealed: bool) -> int:
    """Return the master seed of the run.

    For a development run, the seed is ``config.seed``. For a sealed run,
    it is ``LPC_CONF_SEED``, checked against the ledger. The tool never
    writes it.

    Raises
    ------
    Refusal
        If a sealed ``results.json`` holds a seed value, or the seed check
        refuses.
    """
    config = results["config"]
    if not sealed:
        return int(config["seed"])
    if config.get("seed") is not None:
        raise Refusal("a sealed run's results.json holds a seed value")
    try:
        return seeds.confirmatory_seed(
            os.environ, LEDGER_PATH, str(results["provenance"]["seed_id"])
        )
    except seeds.SeedRefusal as err:
        raise Refusal(str(err)) from None


def relabel(value, old: str, new: str):
    """Return a copy of ``value``, with ``new`` for each string ``old``."""
    if isinstance(value, dict):
        return {k: relabel(v, old, new) for k, v in value.items()}
    if isinstance(value, list):
        return [relabel(v, old, new) for v in value]
    return new if isinstance(value, str) and value == old else value


def seal_record(record: dict, seed_id: str) -> dict:
    """Return the sealed form of a record: its labels and a ``sealed`` block.

    Every DEVELOPMENT label becomes :data:`SEALED_LABEL`. The function
    counts the words "DEVELOPMENT" that stay in the record (expected 0). It
    prints a warning if the count is not 0, and stores the count.
    """
    out = relabel(
        record,
        cb.LABEL.format(seed_id=seed_id),
        SEALED_LABEL.format(seed_id=seed_id),
    )
    left = json.dumps(to_json(out)).count("DEVELOPMENT")
    if left:
        print(
            f"warning: {left} DEVELOPMENT word(s) left in the sealed record",
            file=sys.stderr,
        )
    out["sealed"] = {
        "pinned_lyapunov_sha256": PINNED_LYAPUNOV_SHA256,
        "development_words_left": left,
    }
    return out


def load_dump(path: Path, seed_id: str) -> dict[str, np.ndarray]:
    """Load one dump and make sure that it belongs to the seed of the run.

    Raises
    ------
    Refusal
        If the seed ID of the dump is not ``seed_id``.
    """
    with np.load(path, allow_pickle=False) as loaded:
        arrays = {k: loaded[k] for k in loaded.files}
    if str(arrays.get("meta/seed_id")) != seed_id:
        raise Refusal(f"{path.name}: seed {arrays.get('meta/seed_id')}")
    return arrays


def git_state() -> dict:
    """Return the commit and the dirty flag of the analysis code.

    The code is dirty if ``lpcstudy/`` or ``tools/`` has uncommitted
    changes. The freeze needs both values.
    """

    def run(*args: str) -> str:
        """Run a git command in the repository and return its output."""
        return subprocess.run(
            ["git", "-C", str(ROOT), *args], capture_output=True, text=True
        ).stdout.strip()

    return {
        "commit": run("rev-parse", "HEAD"),
        "dirty": bool(run("status", "--porcelain", "--", "lpcstudy", "tools")),
    }


# Reproduction check.
def compare_leaves(mine, theirs, path: str = "") -> tuple[int, int, float]:
    """Count the equal and different leaves, and find the largest difference.

    The function compares only the dict keys that both trees have, and list
    items up to the shorter length. Two numbers are equal if they are equal
    or both NaN. Other leaves must be equal, and a difference among them
    counts as an infinite difference. ``path`` is not used in the result.

    Returns
    -------
    tuple[int, int, float]
        Count of equal leaves, count of different leaves, and the largest
        absolute difference.
    """
    if isinstance(mine, dict) and isinstance(theirs, dict):
        same = diff = 0
        worst = 0.0
        for key in mine.keys() & theirs.keys():
            s, d, w = compare_leaves(mine[key], theirs[key], f"{path}/{key}")
            same, diff, worst = same + s, diff + d, max(worst, w)
        return same, diff, worst
    if isinstance(mine, (list, tuple)) and isinstance(theirs, (list, tuple)):
        same = diff = 0
        worst = 0.0
        for a, b in zip(mine, theirs):
            s, d, w = compare_leaves(a, b, path)
            same, diff, worst = same + s, diff + d, max(worst, w)
        return same, diff, worst
    if isinstance(mine, (int, float)) and isinstance(theirs, (int, float)):
        a, b = float(mine), float(theirs)
        if a == b or (np.isnan(a) and np.isnan(b)):
            return 1, 0, 0.0
        return 0, 1, abs(a - b)
    return (1, 0, 0.0) if mine == theirs else (0, 1, float("inf"))


def cross_check(data, seed: int, config: dict, leaves: dict) -> dict:
    """Recompute the Q-N profile-ablation rows from the dump, and compare.

    The rows are the leave-one-out, Shapley and R^2-by-subset rows of the
    oracle profile. The function compares them with the stored ``leaves``.

    Returns
    -------
    dict
        For each target, the counts of equal and different leaves and the
        largest absolute difference. Also ``drop_N_reproduced`` (the
        drop-N rows are equal) and ``all_rows_reproduced``.
    """
    mine = cb.qn_cross_check(
        data, seed, config["bootstrap_resamples"], config["bootstrap_block"]
    )
    out = {}
    for target, entry in mine.items():
        same, diff, worst = compare_leaves(
            {k: entry[k] for k in ("leave_one_out", "shapley", "r2_by_subset")},
            leaves[target],
        )
        out[target] = {"equal": same, "different": diff, "max_abs_diff": worst}
    out["drop_N_reproduced"] = all(
        compare_leaves(
            mine[t]["leave_one_out"]["N"], leaves[t]["leave_one_out"]["N"]
        )[1]
        == 0
        for t in mine
    )
    out["all_rows_reproduced"] = all(
        v["different"] == 0 for k, v in out.items() if isinstance(v, dict)
    )
    return out


# Output.
def to_json(value):
    """Return a copy for JSON: arrays become lists, non-finite floats None."""
    if isinstance(value, dict):
        return {str(k): to_json(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [to_json(v) for v in value]
    if isinstance(value, np.ndarray):
        return to_json(value.tolist())
    if isinstance(value, (np.bool_, bool)):
        return bool(value)
    if isinstance(value, (np.integer,)):
        return int(value)
    if isinstance(value, (float, np.floating)):
        return float(value) if np.isfinite(value) else None
    return value


def fmt(value, digits: int = 3) -> str:
    """Format a number for a table, with ``digits`` significant digits.

    None and a non-finite float give "-". An integer is written in full.
    """
    if value is None or (isinstance(value, float) and not np.isfinite(value)):
        return "-"
    if isinstance(value, (int, np.integer)):
        return str(value)
    return f"{value:.{digits}g}"


def ci(row: dict) -> str:
    """Write the interval ``row["ci"]`` as ``[lower, upper]``."""
    lo, hi = row.get("ci", [None, None])
    return f"[{fmt(lo)}, {fmt(hi)}]"


def reading(row: dict) -> str:
    """Return the reading of a row, with its reason in parentheses if any."""
    text = row.get("reading", "")
    return f"{text} ({row['reason']})" if row.get("reason") else text


def markdown(record: dict) -> str:
    """Write the main tables of each system (A, B and D) as Markdown.

    The tables cover all horizons. Each table has the label of the record.
    """
    lines = [f"# Phase J contribution study: {record['run']['seed_id']}", ""]
    label = record["label"]
    lines += [
        f"**{label}.** Run `{record['run']['dir']}`; analysis commit "
        f"`{record['analysis']['commit']}` (dirty: "
        f"{record['analysis']['dirty']}). Every reading is an estimate; "
        "Shapley shares and interactions are predictive, not causal. "
        "Training variance is not in the intervals.",
        "",
    ]
    for system, res in record["systems"].items():
        lines += [f"## {system}", "", f"**{label}.**", ""]
        lines += _checks_table(res)
        lines += _allocation_tables(res, label)
        lines += _horizon_tables(res, label)
    return label_tables("\n".join(lines) + "\n", label)


def label_tables(text: str, label: str) -> str:
    """Put a label paragraph before each table that does not have one.

    A table has a label if the paragraph before it contains ``label``.
    """
    blocks = text.split("\n\n")
    out: list[str] = []
    for block in blocks:
        if block.lstrip().startswith("|") and (not out or label not in out[-1]):
            out.append(f"{label}.")
        out.append(block)
    return "\n\n".join(out)


def _checks_table(res: dict) -> list[str]:
    """Write the table of the checks of one system as Markdown lines.

    The checks are the state MSE from the errors of each draw, the
    reproduction check, the separation formula, the crossing time and the
    dependence bias.
    """
    chk = res["checks"]
    f1 = chk["f1_state_mse"]
    g = chk.get("g_wu0039b", {})
    return [
        "| check | result |",
        "|---|---|",
        "| (f1) state_mse from per-draw errors, max rel diff | "
        + ", ".join(f"{k} {v:.1e}" for k, v in f1["max_rel_diff"].items())
        + f" (within 1e-12: {f1['within_1e-12']}) |",
        f"| (g) WU-0039b (b1), (b2) rows reproduced | drop-N: "
        f"{g.get('drop_N_reproduced')}, all rows: "
        f"{g.get('all_rows_reproduced')} |",
        f"| separation formula on F-hat vs stored A4 at H_ref, max abs | "
        f"{fmt(chk.get('separation_vs_stored_A4_max_abs'))} |",
        f"| T_c: T = 1 / e_(T-1) = theta (train, test) | "
        f"{chk['crossing_time']['train']['n_first_step']}/"
        f"{chk['crossing_time']['train']['n_exact_theta']}, "
        f"{chk['crossing_time']['test']['n_first_step']}/"
        f"{chk['crossing_time']['test']['n_exact_theta']} |",
        f"| (f2) dependence bias, deployable rows (reported, not gating) | "
        f"{_f2_summary(res)} |",
        "",
    ]


def _f2_summary(res: dict) -> str:
    """Summarize the dependence-bias readings of the deployable rows.

    The summary gives the count of rows and of flagged rows. A row is
    flagged if its reading is not "no detectable dependence bias". The
    summary names the first 12 flagged rows.
    """
    rows, flagged = 0, []
    for hkey, blocks in res["allocation"].items():
        for rule, d in (
            blocks.get("deployable", {}).get("dependence_bias", {}).items()
        ):
            rows += 1
            if d["reading"] != "no detectable dependence bias":
                part = d["dependence"]
                flagged.append(
                    f"H={hkey} {rule}: {d['reading']}, t1+t2 / V "
                    f"{fmt(part['rel'])}, z {fmt(d['paired']['z'])}"
                )
    shown = "; ".join(flagged[:12]) + (" ..." if len(flagged) > 12 else "")
    return f"{rows} rows; {len(flagged)} flagged" + (
        f": {shown}" if flagged else ""
    )


def _allocation_tables(res: dict, label: str) -> list[str]:
    """Write the allocation tables of one system as Markdown lines.

    The tables are A (drop-one, Shapley and the summary for each horizon),
    B (pairwise interactions) and D (the ladder and its gaps).
    """
    out = [
        "### A. Allocation: drop-one and Shapley",
        "",
        f"{label}. MSE ratio MSE(F without X)/MSE(F) at level 1 - 0.05/4 "
        "(reading by the 1.05 table, with the n_eff guard); excess ratio "
        "L_A(F without X)/L_A(F) and Holm p (Delta MSE > 0) are estimates. "
        "phi = Shapley share of L_A (95%). Oracle rows: moment form; "
        "deployable rows: realized per draw.",
        "",
        "| horizon | profile | X | MSE ratio [CI] | reading | excess ratio | "
        "Holm p | phi_X [95% CI] | share |",
        "|---|---|---|---|---|---|---|---|---|",
    ]
    for hkey, blocks in res["allocation"].items():
        for kind, b in blocks.items():
            for x in CONDITIONS:
                row = b["drop_one"][x]
                sh = b["shapley_L_A"]["rows"][x]
                out.append(
                    f"| {b['horizon']} | {kind} | {x} | "
                    f"{fmt(row['mse_ratio']['ratio'])} {ci(row['mse_ratio'])} | "
                    f"{reading(row['mse_ratio'])} | "
                    f"{fmt(row['excess_ratio']['ratio'])} | "
                    f"{fmt(row['p_holm'])} | {fmt(sh['phi'])} {ci(sh)} | "
                    f"{fmt(sh['share'])} |"
                )
    out += [
        "",
        "### A. Allocation: summary per horizon",
        "",
        f"{label}. n_eff = Kish size of kappa on the test states; G = 1 - "
        "L_A(rule)/L_A(constant), estimate (95%).",
        "",
        "| horizon | profile | n_eff(kappa) | G(F) [CI] | G(separation) | "
        "MSE(F)/MSE(sep) [CI] | reading | settings (A) |",
        "|---|---|---|---|---|---|---|---|",
    ]
    for hkey, blocks in res["allocation"].items():
        for kind, b in blocks.items():
            full = b["subsets"]["ROIN"]
            g_sep = None
            if "separation" in b["ladder"]["L_A"]:
                g_sep = (
                    1
                    - b["ladder"]["L_A"]["separation"]
                    / b["ladder"]["L_A"]["none"]
                )
            chosen = [
                v["fit"]["A"]["setting"]
                for v in b["subsets"].values()
                if isinstance(v["fit"].get("A"), dict)
            ]
            settings = f"F: {full['fit']['A']['setting']}; " + ", ".join(
                f"{s} {chosen.count(s)}" for s in ("qn", "mid", "low")
            )
            out.append(
                f"| {b['horizon']} | {kind} | {fmt(b['n_eff_kappa'])} | "
                f"{fmt(full['G']['ratio'])} {ci(full['G'])} | {fmt(g_sep)} | "
                f"{fmt(full['mse_vs_separation']['ratio'])} "
                f"{ci(full['mse_vs_separation'])} | "
                f"{reading(full['mse_vs_separation'])} | {settings} |"
            )
    out += [
        "",
        "### B. Allocation: pairwise interactions (logit u, interior states)",
        "",
        f"{label}. Delta = L(additive) - L(additive + pair) on the test "
        "states, models fixed; level 1 - 0.05/6; Holm over the six pairs. "
        "R x I and O x I are primary.",
        "",
        "| horizon | profile | pair | Delta [CI] | Holm p | reading | "
        "loss ratio reading |",
        "|---|---|---|---|---|---|---|",
    ]
    for hkey, kinds in res["interactions"].items():
        for kind, parts in kinds.items():
            part = parts.get("logit", {})
            if "pairs" not in part:
                out.append(f"| {hkey} | {kind} | - | {reading(part)} | | | |")
                continue
            horizon = res["allocation"][hkey][kind]["horizon"]
            for name in ("RI", "OI", "RO", "RN", "ON", "IN"):
                row = part["pairs"][name]
                star = " (primary)" if row["primary"] else ""
                out.append(
                    f"| {horizon} | {kind} | {name}{star} | "
                    f"{fmt(row['difference'])} {ci(row)} | "
                    f"{fmt(row['p_holm'])} | {row['reading']} | "
                    f"{reading(row['loss_ratio'])} |"
                )
    out += [
        "",
        "### D. Allocation ladder (rung against the full profile)",
        "",
        f"{label}. MSE ratio MSE(rung)/MSE(F) at level 1 - 0.05/m (m rungs); "
        "Holm p for Delta MSE > 0. Theory gap L_A(oracle F) is an upper "
        "bound; estimation gap = L_A(deployable F) - L_A(oracle F) (95%).",
        "",
        "| horizon | profile | rung | MSE | MSE ratio vs F [CI] | reading | "
        "Holm p |",
        "|---|---|---|---|---|---|---|",
    ]
    for hkey, blocks in res["allocation"].items():
        for kind, b in blocks.items():
            lad = b["ladder"]
            for rung in lad["rungs"]:
                if rung == "ROIN":
                    out.append(
                        f"| {b['horizon']} | {kind} | F (ROIN) | "
                        f"{fmt(lad['mse'][rung])} | 1 | | |"
                    )
                    continue
                row = lad["vs_full"][rung]
                out.append(
                    f"| {b['horizon']} | {kind} | {rung} | "
                    f"{fmt(lad['mse'][rung])} | "
                    f"{fmt(row['mse_ratio']['ratio'])} {ci(row['mse_ratio'])}"
                    f" | {reading(row['mse_ratio'])} | {fmt(row['p_holm'])} |"
                )
    out += [
        "",
        "| horizon | theory gap (upper bound) [CI] | estimation gap [CI] | "
        + " | ".join(f"gap with {x} estimated" for x in CONDITIONS)
        + " |",
        "|---|---|---|" + "---|" * len(CONDITIONS),
    ]
    for hkey, gap in res.get("gaps", {}).items():
        horizon = res["allocation"][hkey]["oracle"]["horizon"]
        th, est = gap["theory_gap_upper_bound"], gap["estimation_gap"]
        cells = [
            f"{fmt(gap['by_condition'][x]['estimate'])} "
            f"{ci(gap['by_condition'][x])}"
            for x in CONDITIONS
        ]
        out.append(
            f"| {horizon} | {fmt(th['estimate'])} {ci(th)} | "
            f"{fmt(est['estimate'])} {ci(est)} | " + " | ".join(cells) + " |"
        )
    out.append("")
    return out


def _horizon_tables(res: dict, label: str) -> list[str]:
    """Write the horizon tables of one system as Markdown lines.

    The tables are drop-one, the ladder with Harrell's C and the coverage,
    and the pairwise interactions.
    """
    out = [
        "### Horizon decision (Y = ln min(T_c, H_max))",
        "",
        f"{label}. Pinball loss at tau = 0.5; drop-one ratio at level 1 - "
        "0.05/4; ladder ratio vs F at 1 - 0.05/m; C = Harrell's C (95%); "
        "coverage of q_0.1, q_0.5, q_0.9 and the 80% interval below the cap.",
        "",
        "| profile | X | pinball ratio [CI] | reading | Holm p | phi [CI] |",
        "|---|---|---|---|---|---|",
    ]
    for kind, b in res["horizon"].items():
        for x in CONDITIONS:
            row = b["drop_one"][x]
            sh = b["shapley_pinball"]["rows"][x]
            out.append(
                f"| {kind} | {x} | {fmt(row['pinball_ratio']['ratio'])} "
                f"{ci(row['pinball_ratio'])} | {reading(row['pinball_ratio'])}"
                f" | {fmt(row['p_holm'])} | {fmt(sh['phi'])} {ci(sh)} |"
            )
    out += [
        "",
        "| profile | rung | pinball | ratio vs F [CI] | reading | C [CI] | "
        "cov 0.1 / 0.5 / 0.9 / 80% |",
        "|---|---|---|---|---|---|---|",
    ]
    for kind, b in res["horizon"].items():
        for rung in b["ladder"]["rungs"]:
            r = b["rows"][rung]
            cov = (
                " / ".join(
                    fmt(r["coverage"][t]["coverage_below_cap"])
                    for t in ("0.1", "0.5", "0.9")
                )
                + " / "
                + fmt(r["coverage_80"]["coverage_below_cap"])
            )
            if rung == "ROIN":
                ratio, read = "1", ""
            else:
                row = b["ladder"]["vs_full"][rung]["pinball_ratio"]
                ratio, read = f"{fmt(row['ratio'])} {ci(row)}", reading(row)
            out.append(
                f"| {kind} | {rung} | {fmt(r['pinball_0.5'])} | {ratio} | "
                f"{read} | {fmt(r['c_index']['c_index'])} "
                f"{ci(r['c_index'])} | {cov} |"
            )
        lr = b["lyapunov_rank"]
        out.append(
            f"| {kind} | Lyapunov rank (C only) | | | | "
            f"{fmt(lr['c_index'])} {ci(lr)} | |"
        )
    out += [
        "",
        "| profile | pair | Delta [CI] | Holm p | detected |",
        "|---|---|---|---|---|",
    ]
    for kind, b in res["horizon"].items():
        for name, row in b["interactions"]["pairs"].items():
            star = " (primary)" if row["primary"] else ""
            out.append(
                f"| {kind} | {name}{star} | {fmt(row['difference'])} "
                f"{ci(row)} | {fmt(row['p_holm'])} | {row['detected']} |"
            )
    out.append("")
    return out


def main(argv: list[str] | None = None) -> int:
    """Run the tool on the command-line arguments.

    Returns
    -------
    int
        0 if the tool writes the outputs. 64 if it refuses the input.
    """
    argv = sys.argv[1:] if argv is None else argv
    if any("confirmatory" in a.lower() for a in argv):
        print("lpc_contrib: refused: confirmatory", file=sys.stderr)
        return 64
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("run", type=Path)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--jobs", type=int, default=4)
    parser.add_argument("--systems", nargs="*")
    parser.add_argument("--replication", action="store_true")
    parser.add_argument("--sealed", action="store_true")
    args = parser.parse_args(argv)
    try:
        if args.sealed and args.replication:
            raise Refusal("--sealed and --replication exclude each other")
        results = check_run(args.run, args.replication, args.sealed)
        seed_id = results["provenance"]["seed_id"]
        seed = master_seed(results, args.sealed)
        config = results["config"]
        systems = args.systems or list(results["systems"])
        dumps = {
            s: load_dump(args.run / "states" / f"{s}.npz", seed_id)
            for s in systems
        }
        datas = {s: cb.SystemData.from_arrays(a) for s, a in dumps.items()}
    except (Refusal, ValueError, FileNotFoundError) as err:
        print(f"lpc_contrib: refused: {err}", file=sys.stderr)
        return 64
    for name in THREAD_VARS:
        os.environ[name] = "1"
    record = {
        "label": cb.LABEL.format(seed_id=seed_id),
        "run": {
            "dir": str(args.run),
            "seed_id": seed_id,
            "commit": results["provenance"].get("commit"),
            "preset": results["provenance"].get("preset"),
        },
        "analysis": git_state(),
        "systems": {},
    }
    context = multiprocessing.get_context("spawn")
    with ProcessPoolExecutor(args.jobs, mp_context=context) as pool:

        def mapper(func, items):
            """Map ``func`` over ``items`` in the worker pool."""
            return pool.map(func, items, chunksize=2)

        for system, data in datas.items():
            start = time.time()
            res = cb.analyze_system(
                data,
                seed,
                n_resamples=int(config["bootstrap_resamples"]),
                block=int(config["bootstrap_block"]),
                mapper=mapper,
            )
            leaves = results["systems"][system]["ablation"][
                "profile_conditions"
            ]["oracle"]
            res["checks"]["g_wu0039b"] = cross_check(
                data, seed, config, leaves
            )
            res["seconds"] = time.time() - start
            record["systems"][system] = res
            print(f"{system}: {res['seconds']:.0f} s", file=sys.stderr)
    if args.sealed:
        record = seal_record(record, seed_id)
    args.out.mkdir(parents=True, exist_ok=True)
    (args.out / "contrib.json").write_text(
        json.dumps(to_json(record), indent=1, allow_nan=False) + "\n"
    )
    (args.out / "contrib.md").write_text(markdown(record))
    print(f"wrote {args.out / 'contrib.json'} and contrib.md", file=sys.stderr)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
