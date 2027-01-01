"""Combine the runs of ``tools/fair_runs.py`` over the seeds. Read only.

Usage::

    python3 tools/fair_results.py runs/fair --rule runs/dev/cautious/cautious.json

The tool writes ``fair.json`` and ``fair.md`` in the folder of the runs. The
file of ``--rule`` decides which naming rule counts for wrong equations. The
other rule is in the tables too. The claims, and how five seeds give one
verdict, are in ``docs/agent/notes/2027-01-01-fair-runs-rules.md``. A result
that is missing is listed and never filled in.
"""

from __future__ import annotations

import argparse
import json
import os
import sys
from collections.abc import Iterable
from functools import partial
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
SYSTEMS = ("lorenz63", "rossler", "chua")
WRONG_CLAIMS = {
    "never_worse": "N1, never worse than the two-step rule",
    "two_step_names": "N2, better names than the two-step rule",
    "wrong_equations": "E1, names right above 75% and above one fixed name",
    "false_alarm": "E2, right equations blamed below 10%",
}
RIGHT_CLAIMS = {
    "physics": "S1, names for the equations forecast",
    "data": "S2, names for the copy forecast",
    "other_record": "C1, a longer record beats another record",
    "physics_direction": "C2, names beat a random direction (equations)",
    "data_direction": "C2, names beat a random direction (copy)",
}
NEEDED_SYSTEMS = {"two_step_names": 2}
"""Systems on which a claim must hold, if that is not all three."""

USE_CORRECTION = "use the correction"


def main_part(cell: dict) -> dict:
    """Return the part of a claim that has the estimate."""
    for key in ("accuracy", "error"):
        if key in cell:
            return cell[key]
    return cell


def combine_claim(name: str, cells: dict[str, list[dict]]) -> dict:
    """Combine one claim over the seeds and the systems.

    Parameters
    ----------
    name : str
        Key of the claim.
    cells : dict[str, list[dict]]
        For each system, the cell of each seed.

    Returns
    -------
    dict
        ``by_system`` has the verdict of each system (``combine_seeds``), the
        counts of the words and the mean estimate. ``holds`` is True if enough
        systems pass.
    """
    from lpcstudy.error_law.judge import combine_seeds

    found = {}
    for system, parts in cells.items():
        words = [part["verdict"] for part in parts]
        estimates = [main_part(part).get("estimate") for part in parts]
        known = [value for value in estimates if value is not None]
        found[system] = {
            "verdict": combine_seeds(words),
            "pass": words.count("pass"),
            "fail": words.count("fail"),
            "seeds": len(words),
            "estimate": float(np.mean(known)) if known else None,
        }
    passed = sum(cell["verdict"] == "pass" for cell in found.values())
    needed = NEEDED_SYSTEMS.get(name, len(SYSTEMS))
    return {"by_system": found, "holds": passed >= needed}


def group_cells(
    results: Iterable[dict], names: Iterable[str]
) -> dict[str, dict]:
    """Sort the claims of a run by claim and system, and combine them."""
    listed = list(results)
    return {
        name: combine_claim(
            name,
            {
                system: [
                    result["claims"][name]
                    for result in listed
                    if result["system"] == system
                ]
                for system in SYSTEMS
            },
        )
        for name in names
    }


def correct_results(folder: Path, results: list[dict]) -> list[dict]:
    """Judge the stored arrays again with the corrected naming rule."""
    from lpc.randomness import make_rng
    from lpcstudy.causes.caution import correct_predictions
    from lpcstudy.causes.judge_equations import judge_equations
    from lpcstudy.config import FULL

    corrected = []
    for result in results:
        stem = f"{result['system']}_{result['seed_id']}"
        with np.load(folder / f"{stem}.npz") as stored:
            arrays = correct_predictions(dict(stored))
        # Resampling only. The stored verdicts keep their own stream.
        claims = judge_equations(
            arrays,
            partial(make_rng, 0, "fair-results", stem),
            FULL.bootstrap_resamples,
            FULL.bootstrap_block,
            result["groups"],
        )
        corrected.append({"system": result["system"], "claims": claims})
    return corrected


def read_names(folder: Path) -> dict:
    """Combine the runs of the cause names that are finished."""
    found = {}
    for label in ("names", "names-long"):
        path = folder / label / "causes.json"
        if path.exists():
            results = json.loads(path.read_text())["results"]
            found[label] = group_cells(results, RIGHT_CLAIMS)
    for label in ("names-wrong", "names-wrong-long"):
        path = folder / label / "causes.json"
        if path.exists():
            results = json.loads(path.read_text())["results"]
            other = correct_results(path.parent, results)
            found[label] = {
                "present rule": group_cells(results, WRONG_CLAIMS),
                "corrected rule": group_cells(other, WRONG_CLAIMS),
            }
    return found


def read_study(folder: Path) -> dict | None:
    """Combine the verdicts of the original study over the seeds.

    Returns
    -------
    dict or None
        For each hypothesis and system, the combined verdict and the words of
        the seeds. None if no seed is finished.
    """
    from lpcstudy.error_law.judge import combine_seeds
    from lpcstudy.hypotheses.identifiers import HYPOTHESIS_TABLE

    runs = {}
    for path in sorted((folder / "study").glob("DEV-*/*/run.meta.json")):
        finished = json.loads(path.read_text())["exit_code"] == 0
        if finished and ".stopped-" not in str(path):
            results = json.loads((path.parent / "results.json").read_text())
            runs[path.parent.parent.name] = results["systems"]
    if not runs:
        return None
    rows = {}
    for row in HYPOTHESIS_TABLE:
        if row.role not in ("primary", "secondary"):
            continue
        rows[row.key] = {}
        for system in SYSTEMS:
            words = [
                run[system][row.key]["verdict"]
                for run in runs.values()
                if system in run and row.key in run[system]
            ]
            rows[row.key][system] = {
                "verdict": combine_seeds(words),
                "pass": words.count("pass"),
                "fail": words.count("fail"),
                "seeds": len(words),
            }
    return {"seeds": list(runs), "hypotheses": rows}


def show_table(rows: dict[str, dict[str, dict]], titles: dict) -> list[str]:
    """Return a Markdown table with one row for each claim."""
    lines = [
        "| Claim | " + " | ".join(SYSTEMS) + " |",
        "|---" * (len(SYSTEMS) + 1) + "|",
    ]
    for name, cells in rows.items():
        shown = []
        for system in SYSTEMS:
            cell = cells[system]
            text = f"{cell['verdict']} ({cell['pass']} of {cell['seeds']}"
            text += f", {cell['fail']} fail)" if cell["fail"] else ")"
            if cell.get("estimate") is not None:
                text += f" {cell['estimate']:+.3f}"
            shown.append(text)
        lines.append(f"| {titles.get(name, name)} | {' | '.join(shown)} |")
    return [*lines, ""]


def write_report(found: dict) -> str:
    """Return the report in Markdown."""
    lines = [
        "# Results for the fair and the website",
        "",
        "Development seeds, not a sealed result. A cell has the verdict over "
        "the seeds, how many of them pass, and the mean estimate.",
        "",
        f"Naming rule that counts with wrong equations: **{found['rule']}**.",
        "",
    ]
    if found["missing"]:
        lines += [f"**Missing:** {', '.join(found['missing'])}.", ""]
    for label, part in found["names"].items():
        tables = {"": part} if "physics" in part else part
        for rule, claims in tables.items():
            lines += [f"## {label} {rule}".rstrip(), ""]
            rows = {name: cell["by_system"] for name, cell in claims.items()}
            lines += show_table(rows, RIGHT_CLAIMS | WRONG_CLAIMS)
            held = [name for name, cell in claims.items() if cell["holds"]]
            lines += [f"Holds in general: {', '.join(held) or 'none'}.", ""]
    if found["law"]:
        lines += ["## Law for the size of the errors", ""]
        for system, words in found["law"].items():
            shown = ", ".join(f"{k} {word}" for k, word in words.items())
            lines += [f"- {system}: {shown}"]
        lines += [""]
    if found["study"]:
        lines += ["## Original study with the four conditions", ""]
        lines += show_table(found["study"]["hypotheses"], {})
    if found["pendulum"]:
        lines += ["## Real pendulum, 14 open launches", ""]
        for noise, cells in found["pendulum"].items():
            for name, cell in cells.items():
                if cell.get("right") is not None:
                    low, high = cell["interval"]
                    lines += [
                        f"- {noise} rad, {name}: right {cell['right']:.3f} "
                        f"[{low:.3f}, {high:.3f}], best single name "
                        f"{cell['best_single']:.3f}, {cell['named']}"
                    ]
        lines += [""]
    return "\n".join(lines)


def main(argv: list[str] | None = None) -> int:
    """Run the tool and return its exit code."""
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("folder", type=Path)
    parser.add_argument("--rule", type=Path, required=True)
    args = parser.parse_args(argv)
    os.environ["JAX_PLATFORMS"] = "cpu"
    sys.path.insert(0, str(ROOT))

    def read(name: str) -> dict | None:
        """Return a stored file, or None if it is missing."""
        path = args.folder / name
        return json.loads(path.read_text()) if path.exists() else None

    rule = "unknown, the check of the corrected rule is missing"
    if args.rule.exists():
        choice = json.loads(args.rule.read_text())["result"]
        rule = "corrected" if choice == USE_CORRECTION else "present"
    law = read("law/law.json")
    found = {
        "kind": "development runs, not a sealed result",
        "rule": rule,
        "names": read_names(args.folder),
        "law": law["combined"] if law else None,
        "study": read_study(args.folder),
        "pendulum": read("pendulum/causes/causes.json"),
    }
    wanted = ("names", "names-wrong", "names-long", "names-wrong-long")
    missing = [name for name in wanted if name not in found["names"]]
    missing += [k for k in ("law", "study", "pendulum") if not found[k]]
    if not args.rule.exists():
        missing.append("rule")
    found["missing"] = missing
    (args.folder / "fair.json").write_text(json.dumps(found, indent=1))
    report = write_report(found)
    (args.folder / "fair.md").write_text(report)
    print(report)
    return 0


if __name__ == "__main__":
    sys.exit(main())
