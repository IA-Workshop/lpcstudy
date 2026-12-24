"""Fill the generated tables of the RQ5 held-out development report.

The report is ``docs/agent/notes/rq5/report.md``. Its section "Terms used"
defines the words and symbols of the tables. The report holds generated
blocks ``<!-- GEN Tn -->`` ... ``<!-- /GEN Tn -->``. Here ``Tn`` is the
number of a table in the report, for example T7. The names T5a to T5f are
different: they are the six held-out tests, and the summary table of the
report gives the question of each test.

The tool replaces the body of each block with a Markdown table. It reads:

* the held-out outputs ``runs/dev/rq5/heldout/{t5a,t5b,t5d,t5e,family,t5c}``,
* the stores of the seeds ``runs/dev/rq5/DEV-10`` to ``DEV-14``
  (``t5c_analysis.json``, ``meta.json``, ``ngrc_meta.json``,
  ``ngrc_errors.npz`` and ``t5b_predictions.npz``),
* the design-seed output ``runs/dev/rq5/analysis/t5b/t5b_secondary.json``.

The tool runs no analysis stage. It computes only sums, means, minima,
maxima and the F1 score of each class. The F1 scores come from
``tools/rq5_report_figures.py``, which checks them against the stored
macro-F1. The source line of each block names the file and the keys.

Usage::

    .venv/bin/python tools/rq5_report_tables.py [--report PATH]

The default report path is ``docs/agent/notes/rq5/report.md``.

Exit codes: 0 if the tool fills all blocks. 1 if a block is not in the
report, and then the tool writes nothing. A missing stored value or a
stored minimum that is not met stops the tool with an exception (nonzero
exit). The tool skips nothing silently.
"""

from __future__ import annotations

import argparse
import json
import re
import sys
from collections import Counter
from pathlib import Path
from typing import Any

import numpy as np

# Root of the repository.
ROOT = Path(__file__).resolve().parents[1]
# Import the figure tool from tools/, which is not a package.
sys.path.insert(0, str(ROOT / "tools"))
import rq5_report_figures as figs  # noqa: E402

# Held-out output folder and the folder of the seed stores, from the figure
# tool.
HELD, STORE = figs.HELD, figs.STORE
# Held-out seeds, the three core systems and their display names.
SEEDS, SYSTEMS, NAMES = figs.SEEDS, figs.SYSTEMS, figs.NAMES
# Frozen thresholds of the held-out tests.
FROZEN = ROOT / "docs/agent/notes/rq5/rq5-frozen.json"
# Development label at the end of each source paragraph.
HELD_LABEL = f"Label: {figs.LABEL}."


def load_json(path: Path) -> dict[str, Any]:
    """Read a JSON file.

    Parameters
    ----------
    path : Path
        File to read.

    Returns
    -------
    dict[str, Any]
        Parsed content.

    Raises
    ------
    FileNotFoundError
        If the file does not exist.
    json.JSONDecodeError
        If the file is not valid JSON.
    """
    return json.loads(path.read_text())


def format_number(value: float | None, digits: int = 3) -> str:
    """Format a number with fixed decimals, or in scientific form.

    A nonzero value below ``10**-digits`` in magnitude, or at least 1e5,
    uses scientific form with ``digits`` significant digits. A value of at
    least 100 in magnitude uses one decimal.

    Parameters
    ----------
    value : float or None
        Number to format. None gives "n/a", and NaN gives "nan".
    digits : int
        Number of decimals in fixed form.

    Returns
    -------
    str
        Formatted number.
    """
    if value is None:
        return "n/a"
    if value != value:
        return "nan"
    if value != 0 and (abs(value) < 10 ** -(digits) or abs(value) >= 1e5):
        return f"{value:.{digits - 1}e}"
    return f"{value:.{digits}f}" if abs(value) < 100 else f"{value:.1f}"


def format_sig(value: float, digits: int) -> str:
    """Format a number with a number of significant digits (``.{digits}g``).

    Parameters
    ----------
    value : float
        Number to format.
    digits : int
        Significant digits.

    Returns
    -------
    str
        Formatted number.
    """
    return f"{value:.{digits}g}"


def markdown_table(header: list[str], rows: list[list[str]]) -> str:
    """Build a Markdown table.

    Parameters
    ----------
    header : list[str]
        Column titles.
    rows : list[list[str]]
        Table rows. The function converts each cell with ``str``.

    Returns
    -------
    str
        Markdown text.
    """
    lines = ["| " + " | ".join(header) + " |", "|" + "---|" * len(header)]
    lines += ["| " + " | ".join(str(c) for c in r) + " |" for r in rows]
    return "\n".join(lines)


def family_table() -> str:
    """Build table T6: the readings of the formal hypotheses H5a and H5b.

    The sources are ``heldout/family/family_analysis.json``, keys
    ``h5a_systems``, ``h5b`` and ``holm``, and
    ``heldout/t5b/t5b_analysis.json``, key ``h5b.bound_p_disagree``.

    Returns
    -------
    str
        Markdown tables and the source paragraph.
    """
    fam = load_json(HELD / "family/family_analysis.json")
    t5b = load_json(HELD / "t5b/t5b_analysis.json")
    rows = []
    for system in SYSTEMS:
        est = fam["h5a_systems"][system]
        level = est["at_holm_level"]
        rows.append([
            f"H5a {NAMES[system]}", format_number(est["q_hat"]), format_number(est["u95"]),
            format_number(est["u975"]), format_number(est["p_value"], 4), f"{level['level']}",
            format_number(level["upper_bound"]), format_sig(level["mc_error"], 2),
            str(level["at_margin"]), str(level["not_replicated"]),
            format_number(level["seed_bound"]), level["reading"],
        ])
    h5b, holm = fam["h5b"], fam["holm"]
    level_b = h5b["at_holm_level"]
    rows.append([
        "H5b (lorenz63, chua)", format_number(h5b["delta_hat"], 4),
        f"lower 95%: {format_number(h5b['lower_95'], 4)}",
        f"lower 97.5%: {format_number(h5b['lower_975'], 4)}", format_number(holm["p_b"], 4),
        f"{level_b['level']}", format_number(level_b["lower_bound"], 4),
        format_sig(level_b["mc_error"], 2), str(level_b["at_margin"]),
        "refit range " + f"[{format_number(min(h5b['refit_delta_avg']), 4)}, "
        f"{format_number(max(h5b['refit_delta_avg']), 4)}]",
        "n/a", level_b["reading"],
    ])
    head = ["Item", "Estimate", "U95 / lower 95%", "U97.5 / lower 97.5%", "p (unadjusted)",
            "Holm level", "Bound at Holm level", "MC error", "At margin", "Not replicated / refit range",
            "Seed t-bound", "Stored reading"]
    out = markdown_table(head, rows)
    out += "\n\n" + markdown_table(
        ["p_a", "p_b", "adjusted p_a", "adjusted p_b", "h5a_holds", "h5b_holds",
         "h5a_unadjusted", "h5b_unadjusted", "h5b_inconclusive"],
        [[format_number(holm["p_a"], 4), format_number(holm["p_b"], 4),
          format_number(holm["adjusted_a"], 4), format_number(holm["adjusted_b"], 4),
          str(holm["h5a_holds"]), str(holm["h5b_holds"]), str(holm["h5a_unadjusted"]),
          str(holm["h5b_unadjusted"]), str(holm["h5b_inconclusive"])]])
    out += "\n\n" + markdown_table(
        ["dF1_avg block", "lower 95%", "lower 97.5%", "p", "disagrees", "failed resamples"],
        [["5 (primary)", format_number(h5b["lower_95"], 4), format_number(h5b["lower_975"], 4),
          format_number(holm["p_b"], 4), str(t5b["h5b"]["bound_p_disagree"]), "not stored"]]
        + [[k, format_number(v["lower_95"], 4), format_number(v["lower_975"], 4),
            format_number(v["p_value"], 4), str(v["disagrees"]), str(v["failed_resamples"])]
           for k, v in h5b["block_sensitivity"].items()])
    out += ("\n\nSource: `heldout/family/family_analysis.json`, keys `h5a_systems`, `h5b`, `holm`; "
            "primary-block `disagrees` is `heldout/t5b/t5b_analysis.json` key `h5b.bound_p_disagree` "
            "(failed resamples are stored for blocks 20 and 40 only). " + HELD_LABEL)
    return out


def q_table() -> str:
    """Build table T7: the error ratio Q of each system and each seed.

    Q is NMSE(A5) / NMSE(NGRC) (dimensionless). The table also gives the
    rows for bootstrap blocks of 20 and 40 states. The source is
    ``heldout/t5a/t5a_analysis.json``, keys ``<system>.q`` and
    ``<system>.sensitivity.blocks``.

    Returns
    -------
    str
        Markdown tables and the source paragraph.
    """
    analysis = load_json(HELD / "t5a/t5a_analysis.json")
    rows, rows_seed = [], []
    for system in (*SYSTEMS, "rossler_hyper", "rossler_hyper_D10"):
        q = analysis[system]["q"]
        blocks = analysis[system]["sensitivity"]["blocks"]
        label = NAMES.get(system, system.replace("_", " "))
        rows.append([
            label, format_number(q["q_hat"]), format_number(q["u95"]), format_number(q["u975"]),
            format_number(q["p_value"], 4), format_number(q["seed_bound"]), str(q["not_replicated"]),
            str(q["at_margin"]), q["reading"],
        ])
        rows_seed.append([label] + [format_number(x) for x in q["q_seed"]]
                         + [format_number(blocks["20"]["upper_bound"]), format_number(blocks["20"]["p_value"], 4),
                            format_number(blocks["40"]["upper_bound"]), format_number(blocks["40"]["p_value"], 4)])
    out = markdown_table(["System (1 LT, 1% noise, library 1e4)", "Q", "U95", "U97.5", "p_s", "Seed t-bound",
                          "Not replicated", "At margin", "Stored reading"], rows)
    out += "\n\n" + markdown_table(
        ["System"] + [f"Q_s {s}" for s in SEEDS]
        + ["U95 block 20", "p block 20", "U95 block 40", "p block 40"], rows_seed)
    out += ("\n\nSource: `heldout/t5a/t5a_analysis.json`, keys `<system>.q` (`q_hat`, `u95`, `u975`, "
            "`p_value`, `seed_bound`, `not_replicated`, `at_margin`, `reading`, `q_seed`) and "
            "`<system>.sensitivity.blocks`. `p_intersection_union` = "
            f"{analysis['p_intersection_union']}. Q is NMSE(A5) / NMSE(NGRC); the first three systems enter "
            "p_a, the last two rows are outside the family. " + HELD_LABEL)
    return out


def cost_table() -> str:
    """Build table T8: the computational cost and the data needs.

    The source is ``heldout/t5a/t5a_supporting.json``, keys
    ``S5.<system>.<seed>`` and ``systems.<system>.{smallest_library_nmse_a,
    smallest_library_nmse_b, missing}``.

    Returns
    -------
    str
        Markdown table and the source paragraph.
    """
    supporting = load_json(HELD / "t5a/t5a_supporting.json")
    rows = []
    for system in SYSTEMS:
        cell = supporting["S5"][system]
        ngrc = [cell[d]["ngrc_seconds"] for d in SEEDS]
        cp = [cell[d]["driver_costs"]["cp"] for d in SEEDS]
        plp = [cell[d]["driver_costs"]["plp_g2"] for d in SEEDS]
        entry = supporting["systems"][system]
        rows.append([
            NAMES[system], f"{min(ngrc):.0f} to {max(ngrc):.0f}", f"{min(cp):.1e} to {max(cp):.1e}",
            f"{min(plp):.1e} to {max(plp):.1e}", str(entry["smallest_library_nmse_a"]),
            str(entry["smallest_library_nmse_b"]), str(len(entry["missing"])),
        ])
    return markdown_table(["System", "NGRC fit s per seed (core cell)", "CP s per origin (driver)",
                           "PLP (G2) s per origin (driver)", "Smallest library, A5 NMSE within 20% of 1e5",
                           "Same, NGRC", "Missing sweep cells"], rows) + (
        "\n\nSource: `heldout/t5a/t5a_supporting.json`, keys `S5.<system>.<seed>` and "
        "`systems.<system>.{smallest_library_nmse_a, smallest_library_nmse_b, missing}`. "
        "Library size of 1e5 is the reference; the rule is `t5a.smallest_within` at h = 30 and 1% noise. "
        "The repeated-timing harness was not run (`S5.note`); the numbers are single stored measurements, "
        "taken on different devices (NGRC fits on CPU, driver costs on the GPU run) and not comparable. "
        + HELD_LABEL)


def macro_f1_table() -> str:
    """Build table T9: the macro-F1 of each model and system, and dF1.

    The source is ``heldout/t5b/t5b_analysis.json``, keys ``systems.<system>``
    and ``h5b``. The keys ``by_system.<s>.{lower_95, upper_95}`` are the 5 %
    and 95 % bounds, a two-sided 90 % interval. ``diagnosis.py`` computes
    them with the level 0.90.

    Returns
    -------
    str
        Markdown table and the source paragraph.
    """
    analysis = load_json(HELD / "t5b/t5b_analysis.json")
    rows = []
    for system in SYSTEMS:
        entry = analysis["systems"][system]
        if not entry.get("estimable"):
            rows.append([NAMES[system], "not estimable", entry.get("reason", ""), "n/a", "n/a", "n/a", "n/a"])
            continue
        bounds = analysis["h5b"]["by_system"][system]
        rows.append([NAMES[system], "".join(entry["categories"]), format_number(entry["f1_lpc"]),
                     format_number(entry["f1_emp"]), format_number(entry["delta_hat"], 4),
                     f"[{format_number(bounds['lower_95'], 4)}, {format_number(bounds['upper_95'], 4)}]",
                     f"{entry['unpredicted_lpc']} / {entry['unpredicted_emp']}"])
    h5b = analysis["h5b"]
    rows.append(["Average (lorenz63, chua)", "", "", "", format_number(h5b["delta_hat"], 4),
                 f"lower 95% {format_number(h5b['lower_95'], 4)}; lower 97.5% {format_number(h5b['lower_975'], 4)}", ""])
    return markdown_table(
        ["System", "Categories", "Macro-F1 LPC", "Macro-F1 empirical", "dF1",
         "dF1 5% and 95% bounds (two-sided 90%, system level)", "Never-predicted classes (LPC / emp)"], rows) + (
        f"\n\np = {format_number(h5b['p_value'], 4)}, resamples {h5b['n_resamples']}, "
        f"empty-class flag {h5b['empty_flag']}, reading `{h5b['reading']}`, not_replicated "
        f"{h5b['not_replicated']}. Per-system intervals are the stored `by_system` 5% lower and 95% upper "
        "bounds, a two-sided 90% interval.\n\n"
        "Source: `heldout/t5b/t5b_analysis.json`, keys `systems.<system>` and `h5b`. " + HELD_LABEL)


def class_f1_table() -> str:
    """Build table T10: the F1 and the frequency of each class.

    The source paragraph also gives the calibration note. The sources are
    ``heldout/t5b/t5b_analysis.json`` and the stored predictions of
    ``DEV-10`` to ``DEV-14``, through ``rq5_report_figures.class_table``.

    Returns
    -------
    str
        Markdown table and the source paragraph.
    """
    analysis = load_json(HELD / "t5b/t5b_analysis.json")
    rows = []
    for system in SYSTEMS:
        entry = analysis["systems"][system]
        if not entry.get("estimable"):
            continue
        counts = figs.class_table(system, analysis)
        total = sum(counts["true"].values())
        for i, cls in enumerate(counts["categories"]):
            rows.append([
                NAMES[system], cls, str(entry["distinct_states"][cls]), str(counts["true"][cls]),
                format_number(counts["true"][cls] / total), format_number(counts["lpc"]["predicted"][cls] / total),
                format_number(counts["emp"]["predicted"][cls] / total), format_number(float(counts["lpc"]["f1"][i])),
                format_number(float(counts["emp"]["f1"][i])),
            ])
    return markdown_table(["System", "Class", "Distinct states (5 seeds)", "Origins", "Observed share",
                           "LPC predicted share", "Empirical predicted share", "F1 LPC", "F1 empirical"], rows) + (
        "\n\nSource: per-class F1, shares and confusion counts are formed by "
        "`tools/rq5_report_figures.py` (`class_table`) from the stored labels and predictions "
        "`DEV-10..14/<system>/rho0.01_n10000/t5b_predictions.npz` (keys `t5b_label`, `t5b_pred_lpc`, "
        "`t5b_pred_emp`), restricted to the system's categories; the mean of the per-class F1 equals the stored "
        "`f1_lpc` and `f1_emp` (checked to 1e-9). Distinct states: `t5b_analysis.json` `systems.<s>.distinct_states`. "
        "**Calibration:** the stored predictions are hard labels without class probabilities, so a reliability "
        "diagram cannot be formed from stored outputs and none is reported. The predicted-share against "
        "observed-share columns are the only calibration-type reading available. " + HELD_LABEL)


def secondary_table() -> str:
    """Build table T11: the secondary analyses of the diagnosis test.

    The rows include Rössler at the tolerance theta 0.1. The sources are
    ``analysis/t5b/t5b_secondary.json`` (design seeds) and
    ``heldout/t5b/t5b_analysis.json``, keys ``refit_delta_avg`` and
    ``systems.<s>.refit_delta_hat``.

    Returns
    -------
    str
        Markdown tables and the source paragraph.
    """
    secondary = load_json(STORE / "analysis/t5b/t5b_secondary.json")
    rows = []
    for key, label in (("primary", "primary (reference)"),
                       ("a_all_failed_point_labels", "a. all failed origins, point labels"),
                       ("b_no_residual_block", "b. no residual block"),
                       ("c_binary_cp", "c. binary CP-responsive"),
                       ("c_binary_plp", "c. binary PLP-responsive")):
        average = secondary[key]["average"]
        by_system = average["by_system"]
        delta, lower = average["delta_hat"], average["lower_95"]
        if delta != delta:
            avg_text, lower_text = "not estimable", "n/a"
        else:
            avg_text, lower_text = format_number(delta, 4), format_number(lower, 4)
        rows.append([label,
                     format_number(by_system["lorenz63"]["delta_hat"], 4) if "lorenz63" in by_system else "not estimable",
                     format_number(by_system["chua"]["delta_hat"], 4) if "chua" in by_system else "not estimable",
                     avg_text, lower_text, average["reading"]])
    rossler = secondary["e_rossler_theta_0.1"]
    rows.append(["e. Rössler theta 0.1 (supporting; never in the average)", "n/a", "n/a",
                 format_number(rossler["delta_hat"], 4) + " (Rössler)", "n/a",
                 f"A {rossler['distinct_states']['A']}, D {rossler['distinct_states']['D']}, "
                 f"C {rossler['distinct_states']['C']}; fold range "
                 f"[{format_number(rossler['delta_range'][0], 4)}, {format_number(rossler['delta_range'][1], 4)}]"])
    out = markdown_table(["Secondary (DESIGN seeds DEV-1 to DEV-4, out of fold)", "dF1 lorenz63", "dF1 chua",
                          "dF1 average", "Lower 95%", "Reading / counts"], rows)
    analysis = load_json(HELD / "t5b/t5b_analysis.json")
    out += "\n\n" + markdown_table(
        ["Held-out item (DEV-10 to DEV-14)", "Value"],
        [["d. refit dF1_avg, four leave-one-training-seed-out refits",
          ", ".join(format_number(x, 4) for x in analysis["refit_delta_avg"])],
         ["d. per-system refit dF1 lorenz63",
          ", ".join(format_number(x, 4) for x in analysis["systems"]["lorenz63"]["refit_delta_hat"])],
         ["d. per-system refit dF1 chua",
          ", ".join(format_number(x, 4) for x in analysis["systems"]["chua"]["refit_delta_hat"])],
         ["a, b, c, e at held-out", "not run: the frozen held-out stage list has no secondary stage"],
         ["Rössler theta 0.1 at held-out, T5b", "not run (see T5d row for the only held-out theta 0.1 row)"]])
    out += ("\n\nSource: design-seed rows `runs/dev/rq5/analysis/t5b/t5b_secondary.json` keys `primary`, "
            "`a_all_failed_point_labels`, `b_no_residual_block`, `c_binary_cp`, `c_binary_plp`, "
            "`e_rossler_theta_0.1` (label `DEVELOPMENT (DEV-1)`, B = 2000). Held-out: `heldout/t5b/t5b_analysis.json` "
            "keys `refit_delta_avg`, `systems.<s>.refit_delta_hat`. The design-seed rows are out-of-fold readings on "
            "the pool the models were tuned on and are not held-out estimates. "
            + "Label: DEVELOPMENT (DEV-1 to DEV-4) for the design-seed rows and DEVELOPMENT (DEV-10 to DEV-14) for "
            "the held-out rows: exploratory, not a hypothesis test; provisional thresholds.")
    return out


def fidelity_table() -> str:
    """Build table T12: the fidelity and stability of allocator explanations.

    The source is ``heldout/t5d/t5d_analysis.json``, keys
    ``systems.<s>.allocation.{fidelity, deletion, faithful, stability}``.

    Returns
    -------
    str
        Markdown table and the source paragraph.
    """
    analysis = load_json(HELD / "t5d/t5d_analysis.json")
    rows = []
    excluded = {}
    for system in SYSTEMS:
        alloc = analysis["systems"][system]["allocation"]
        excluded[system] = alloc["fidelity"]["n_excluded"]
        fid, dele, stab = alloc["fidelity"], alloc["deletion"], alloc["stability"]
        rows.append([NAMES[system], str(alloc["n_origins"]), format_number(fid["mean"]),
                     f"[{format_number(fid['ci_95'][0])}, {format_number(fid['ci_95'][1])}]",
                     f"{fid['n_used']} / {fid['n_excluded']}",
                     format_number(dele["rate"]), f"[{format_number(dele['ci_95'][0])}, {format_number(dele['ci_95'][1])}]",
                     f"{dele['n_ties']}", str(alloc["faithful"]),
                     format_number(stab["mean_pairwise"]), format_number(stab["min_pairwise"]),
                     format_number(stab["kendall_w_mean"]), str(stab["stable"])])
    detail = ", ".join(f"{NAMES[s]} {n}" for s, n in sorted(excluded.items(), key=lambda kv: -kv[1]))
    return markdown_table(["System", "Origins", "Fidelity (mean Spearman)", "95% interval (unadjusted)",
                           "Used / excluded", "Deletion rate", "95% interval (unadjusted)", "Ties (scored 0.5)",
                           "Faithful", "Stability mean pairwise", "Min pairwise (need >= 0.8)", "Kendall W", "Stable"], rows) + (
        "\n\nSource: `heldout/t5d/t5d_analysis.json`, keys `systems.<s>.allocation.{fidelity, deletion, faithful, stability}`. "
        "Fidelity exclusions (origins with constant |phi| or constant response) sum to "
        f"{sum(excluded.values())} ({detail}). " + HELD_LABEL)


def format_check(entry: dict[str, Any]) -> str:
    """Write one failure-explanation check as a table cell.

    The checks are B1, B2, B4 and B5 of the explanation test (table T13).

    Parameters
    ----------
    entry : dict[str, Any]
        Stored check. It has ``estimable`` and ``distinct_states``, or
        ``point`` and ``ci_95``, or ``agreement``, ``majority`` and ``n``.

    Returns
    -------
    str
        Cell text.
    """
    if "estimable" in entry and not entry["estimable"]:
        return "not estimable (" + ", ".join(f"{k} {v}" for k, v in entry["distinct_states"].items()) + ")"
    if "point" in entry:
        return (f"{format_number(entry['point'])} [{format_number(entry['ci_95'][0])}, "
                f"{format_number(entry['ci_95'][1])}] {entry.get('reading', '')}").strip()
    return f"agreement {format_number(entry['agreement'])} against majority {format_number(entry['majority'])} (n {entry['n']})"


def format_b3(entry: dict[str, Any]) -> str:
    """Write one stored B3 check with its interval and modification reading.

    Parameters
    ----------
    entry : dict[str, Any]
        Stored ``failures.b3.<item>``.

    Returns
    -------
    str
        Cell fragment.
    """
    if "point" not in entry:
        return "not estimable"
    return (f"{format_number(entry['point'])} [{format_number(entry['ci_95'][0])}, "
            f"{format_number(entry['ci_95'][1])}] {entry['modification']}")


def failure_table() -> str:
    """Build table T13: the failure-explanation checks (part B).

    The source is ``heldout/t5d/t5d_analysis.json``, keys
    ``systems.<s>.failures.{b1,b2,b3,b4,b5_cp,b5_plp,gates}`` and
    ``systems.rossler.supporting``.

    Returns
    -------
    str
        Markdown table and the source paragraph.
    """
    analysis = load_json(HELD / "t5d/t5d_analysis.json")
    rows = []
    for system in SYSTEMS:
        failures = analysis["systems"][system]["failures"]
        if not failures.get("estimable"):
            rows.append([NAMES[system], "not estimable", failures.get("reason", ""), "", "", "", ""])
            supporting = analysis["systems"][system].get("supporting")
            if supporting:
                rows.append([f"{NAMES[system]} theta {supporting['theta']} (supporting)", "not estimable",
                             supporting["failures"].get("reason", ""), "", "", "", ""])
            continue
        rows.append([NAMES[system], format_check(failures["b1"]), format_check(failures["b2"]),
                     format_check(failures["b4"]), format_check(failures["b5_cp"]),
                     format_check(failures["b5_plp"]),
                     "; ".join(f"{k}: {format_b3(failures['b3'][k])}"
                               for k in ("b1_by_I", "b1_by_N", "b2_by_I", "b2_by_N"))])
    return markdown_table(["System", "B1 (CP: recurrence)", "B2 (PLP: observability)", "B4 (agreement)", "B5 CP",
                           "B5 PLP", "B3 (point [95%], stored modification reading)"], rows) + (
        "\n\nSource: `heldout/t5d/t5d_analysis.json`, keys `systems.<s>.failures.{b1,b2,b3,b4,b5_cp,b5_plp,gates}` "
        "and `systems.rossler.supporting`. Intervals are unadjusted 95% (AM-25). 'not estimable' rows give the "
        "distinct states on and off that gate. " + HELD_LABEL)


def utility_table() -> str:
    """Build table T14: the reduction, cost, negative share and regret.

    The table uses the budget 0.25 and the cost-weighted budgets. The source
    is ``heldout/t5e/t5e_analysis.json``, keys
    ``systems.<s>.{budgets,cost_weighted,summary}``, ``average`` and
    ``cost_weighted_binding``.

    Returns
    -------
    str
        Markdown tables and the source paragraph.
    """
    analysis = load_json(HELD / "t5e/t5e_analysis.json")

    def interval(ci: list[float]) -> str:
        """Write an interval with 3 significant digits for each bound."""
        return f"[{format_sig(ci[0], 3)}, {format_sig(ci[1], 3)}]"

    rows = []
    for system in SYSTEMS:
        budget = analysis["systems"][system]["budgets"]["0.25"]
        summary = analysis["systems"][system]["summary"]
        rows.append([NAMES[system]] + [
            format_number(budget[k]["reduction"]) for k in ("lpc", "emp", "oracle")] + [
            format_number(budget["random_reduction"], 4)] + [
            format_number(budget["lpc"]["negative_share"]), format_number(budget["emp"]["negative_share"]),
            format_number(budget["lpc"]["regret"]), format_number(budget["emp"]["regret"]),
            format_number(budget["lpc"]["cost"], 3), format_number(budget["emp"]["cost"], 3),
            interval(summary["lpc_minus_emp"]["ci_95"]), summary["reading"]])
    average = analysis["average"]
    rows.append(["Average (3 systems)", format_number(average["point_reduction_lpc"]),
                 format_number(average["point_reduction_emp"]), "", "", "", "", "", "", "", "",
                 interval(average["lpc_minus_emp"]["ci_95"]), average["reading"]])
    out = markdown_table(["System (budget 0.25)", "Reduction LPC", "Reduction empirical", "Reduction oracle", "Random",
                          "Negative share LPC", "Negative share emp", "Regret LPC", "Regret emp",
                          "Stored cost LPC (`cost`)", "Stored cost emp", "LPC minus emp, 95% interval",
                          "Stored reading"], rows)
    weighted = []
    for system in SYSTEMS:
        for beta, value in analysis["systems"][system]["cost_weighted"].items():
            if beta == "summary":
                continue
            weighted.append([NAMES[system], beta, format_number(value["lpc"]["gain"], 3),
                             format_number(value["emp"]["gain"], 3), format_number(value["bound_gain"], 3),
                             format_number(value["lpc"]["gap_to_bound"]), format_number(value["emp"]["gap_to_bound"]),
                             f"{value['binding_seeds']} / {value['seeds']}"])
    out += "\n\n" + markdown_table(["System", "Beta (cost-weighted)", "Gain LPC", "Gain emp", "LP bound", "Gap LPC",
                                    "Gap emp", "Binding seeds"], weighted)
    binding = analysis["cost_weighted_binding"]
    out += (f"\n\nCost-weighted budget binds in {binding['binding']} of "
            f"{binding['budget_seeds']} (system, beta, seed) cases. LPC-minus-random and "
            f"empirical-minus-random (average): [{format_number(average['lpc_minus_random']['ci_95'][0])}, "
            f"{format_number(average['lpc_minus_random']['ci_95'][1])}] and "
            f"[{format_number(average['emp_minus_random']['ci_95'][0])}, "
            f"{format_number(average['emp_minus_random']['ci_95'][1])}]. "
            "PLP action is G2, not validated.\n\n"
            "Source: `heldout/t5e/t5e_analysis.json`, keys `systems.<s>.{budgets,cost_weighted,summary}`, `average`, "
            "`cost_weighted_binding`. " + HELD_LABEL)
    return out


def t5c_by_seed() -> dict[str, dict[str, Any]]:
    """Load the ``t5c_analysis.json`` store of each held-out seed.

    Returns
    -------
    dict[str, dict[str, Any]]
        Parsed analysis of each seed, by seed ID.
    """
    return {seed: load_json(STORE / seed / "t5c_analysis.json") for seed in SEEDS}


def clip_table() -> str:
    """Build table T15: the clip categories and the jackknife error of dw*.

    The table also gives the label-noise guard (output keys "b1_*"). The
    source is ``DEV-10..14/t5c_analysis.json``, keys
    ``systems.<s>.<mod>.30.{handling.categories, guards}``.

    Returns
    -------
    str
        Markdown table and the source paragraph.
    """
    per_seed = t5c_by_seed()
    n_seeds = len(SEEDS)
    rows = []
    for system in SYSTEMS:
        for modification in ("lib", "noise"):
            cats, fire_all, fire_inner, rms, ratio, thin = Counter(), 0, 0, [], [], 0
            unreliable = 0
            for seed in SEEDS:
                row = per_seed[seed]["systems"][system][modification]["30"]
                cats.update(row["handling"]["categories"])
                guards = row["guards"]
                fire_all += guards["b1_all"]["fires"]
                fire_inner += guards["b1_interior"]["fires"]
                rms.append(guards["b1_all"]["rms_se"])
                ratio.append(guards["se_ratio"]["median"])
                unreliable += guards["se_ratio"]["b1_unreliable"]
                thin += guards["thin_meaningful"]
            rows.append([NAMES[system], modification] + [str(cats[k]) for k in ("II", "IB", "BI", "BB-same", "BB-cross")] + [
                f"{min(rms):.3f} to {max(rms):.3f}", f"{fire_all} / {n_seeds}", f"{fire_inner} / {n_seeds}",
                f"{min(ratio):.2f} to {max(ratio):.2f}", f"{unreliable} / {n_seeds}", f"{thin} / {n_seeds}"])
    return markdown_table(["System", "Modification", "II", "IB", "BI", "BB-same", "BB-cross",
                           "RMS SE_J (all states), range over seeds", "B1 fires (all)", "B1 fires (interior)",
                           "SE ratio M=400 / 800, median range", "SE ratio flagged unreliable (`b1_unreliable`)",
                           "Thin meaningful flag"], rows) + (
        f"\n\nCategories are state counts summed over the {n_seeds} seeds (1000 test states each; II = interior at both "
        "conditions, B = boundary 0 or 1 weight). Source: `DEV-10..14/t5c_analysis.json`, keys "
        "`systems.<s>.<mod>.30.{handling.categories, guards}`. Horizon 30 steps (1 LT). The B1 guard fires at "
        "RMS SE_J above 0.05 and turns the MAE reading to 'undetermined'. Counters in the same files "
        "(clip entries, kappa floor, flagged, ties, learner fold failures) are summed in T21. " + HELD_LABEL)


def ratio_table() -> str:
    """Build table T16: the MAE and MSE ratios of the shift predictors.

    The sources are ``DEV-10..14/t5c_analysis.json``, keys
    ``systems.<s>.<mod>.30.readings.{mae,mse}_empirical_over_lpc``, and
    ``heldout/t5c/t5c_consistency.json``, keys
    ``rows.<s>|<mod>.{counts,consistent,modal}``.

    Returns
    -------
    str
        Markdown table and the source paragraph.
    """
    per_seed = t5c_by_seed()
    consistency = load_json(HELD / "t5c/t5c_consistency.json")
    rows = []
    for system in SYSTEMS:
        for modification in ("lib", "noise"):
            mae, mse = [], []
            for seed in SEEDS:
                readings = per_seed[seed]["systems"][system][modification]["30"]["readings"]
                mae.append(readings["mae_empirical_over_lpc"]["value"])
                mse.append(readings["mse_empirical_over_lpc"]["value"])
            row = consistency["rows"][f"{system}|{modification}"]
            rows.append([NAMES[system], modification, f"{min(mae):.3f} to {max(mae):.3f}",
                         f"{min(mse):.3f} to {max(mse):.3f}",
                         "; ".join(f"{k} x{v}" for k, v in row["counts"].items()),
                         str(row["consistent"]), row["modal"]])
    return markdown_table(["System", "Modification", "MAE(emp) / MAE(LPC), range over seeds",
                           "MSE(emp) / MSE(LPC), range", "Stored MAE wording counts (5 seeds)",
                           "Consistent (>= 4 of 5 seeds)", "Modal wording"], rows) + (
        "\n\nSource: `DEV-10..14/t5c_analysis.json` keys `systems.<s>.<mod>.30.readings.{mae,mse}_empirical_over_lpc` "
        "(`value`, `wording`) and `heldout/t5c/t5c_consistency.json` keys `rows.<s>|<mod>.{counts,consistent,modal}`. "
        "Ratios above 1 favor LPC. 'x n' means on n of the 5 seeds. 'Consistent' means the same wording on at "
        "least 4 of 5 seeds, including the wording 'undetermined'; a consistent 'undetermined' (Chua noise) is "
        "not a finding about LPC. Seeds are counted, not pooled. " + HELD_LABEL)


def direction_table() -> str:
    """Build table T17: the direction accuracy and the switch F1.

    The source is ``DEV-10..14/t5c_analysis.json``, keys
    ``systems.<s>.<mod>.30.{rows.<model>.direction,
    rows.<model>.switch.f1, meaningful, switches,
    readings.delta_rows.0.1.direction_lpc_minus_empirical.reading}``.
    The frozen minimum switch count is ``rq5-frozen.json``, key
    ``t5c.min_switches``.

    Returns
    -------
    str
        Markdown table and the source paragraph.

    Raises
    ------
    RuntimeError
        If a row has fewer switches than the frozen minimum.
    """
    per_seed = t5c_by_seed()
    n_seeds = len(SEEDS)
    minimum = load_json(FROZEN)["t5c"]["min_switches"]
    rows = []
    lowest = None
    for system in SYSTEMS:
        for modification in ("lib", "noise"):
            accuracy = {m: [] for m in ("lpc", "empirical", "constant", "oracle")}
            switch_f1 = {m: [] for m in accuracy}
            switches, meaningful = [], []
            wording = Counter()
            for seed in SEEDS:
                row = per_seed[seed]["systems"][system][modification]["30"]
                for model in accuracy:
                    accuracy[model].append(row["rows"][model]["direction"][0])
                    switch_f1[model].append(row["rows"][model]["switch"]["f1"])
                switches.append(row["switches"])
                meaningful.append(row["meaningful"])
                wording[row["readings"]["delta_rows"]["0.1"]["direction_lpc_minus_empirical"]["reading"]] += 1
            lowest = min(switches) if lowest is None else min(lowest, min(switches))
            rows.append([NAMES[system], modification, f"{min(meaningful)}-{max(meaningful)}",
                         f"{min(switches)}-{max(switches)}"]
                        + [f"{sum(accuracy[m]) / n_seeds:.3f}" for m in ("lpc", "empirical", "constant", "oracle")]
                        + [f"{sum(switch_f1[m]) / n_seeds:.3f}" for m in ("lpc", "empirical", "oracle")]
                        + ["; ".join(f"{k} x{v}" for k, v in wording.items())])
    if lowest < minimum:
        raise RuntimeError(f"T17: minimum switch count {lowest} is below the frozen {minimum}")
    return markdown_table(["System", "Mod.", "Meaningful states per seed", "Switches per seed", "Direction acc. LPC",
                           "emp", "constant", "oracle", "Switch F1 LPC", "emp", "oracle",
                           "LPC minus emp direction, stored reading (delta 0.10)"], rows) + (
        f"\n\nSeed means ({n_seeds} seeds, horizon 30 steps). 'x n' means on n of the {n_seeds} seeds. Source: "
        "`DEV-10..14/t5c_analysis.json` keys "
        "`systems.<s>.<mod>.30.{rows.<model>.direction, rows.<model>.switch.f1, meaningful, switches, "
        "readings.delta_rows.0.1.direction_lpc_minus_empirical.reading}`. Direction accuracy is over states with "
        f"|dw*| >= 0.10. The minimum switch count is {minimum} (`rq5-frozen.json` key `t5c.min_switches`); the lowest "
        f"count on any row is {lowest}. " + HELD_LABEL)


def hyper_table() -> str:
    """Build table T19: the error ratio Q of the hyperchaotic Rössler system.

    The rows are the embedding dimensions D = 7 and D = 10. The source is
    ``heldout/t5a/t5a_analysis.json``, keys ``rossler_hyper.q`` and
    ``rossler_hyper_D10.q``.

    Returns
    -------
    str
        Markdown table and the source paragraph.
    """
    analysis = load_json(HELD / "t5a/t5a_analysis.json")
    rows = []
    for key, label in (("rossler_hyper", "D = 7 (chosen)"), ("rossler_hyper_D10", "D = 10 (sensitivity)")):
        q = analysis[key]["q"]
        rows.append([label, format_number(q["q_hat"]), format_number(q["u95"]), format_number(q["p_value"], 4),
                     ", ".join(format_number(x) for x in q["q_seed"]), q["reading"]])
    return markdown_table(["rossler_hyper T5a row", "Q", "U95", "p_s", "Q_s DEV-10 to DEV-14", "Stored reading"],
                          rows) + (
        "\n\nSource: `heldout/t5a/t5a_analysis.json` keys `rossler_hyper.q`, `rossler_hyper_D10.q`. "
        "Neither row enters p_a. The T5c rows for rossler_hyper are not in the held-out T5c output (systems "
        "chua, lorenz63, rossler only); they belong to the T5f stage, which failed. " + HELD_LABEL)


def counter_table() -> str:
    """Build table T21: the driver counters and the NGRC clip counts.

    The sources are ``DEV-10..14/<system>/<cell>/meta.json``, key
    ``counters``, and ``ngrc_meta.json``, keys ``counts.{clipped,
    nonfinite}`` and ``alpha``. The number of entries in a cell is the
    shape of ``ngrc_errors.npz``, key ``errors_ngrc``.

    Returns
    -------
    str
        Markdown tables and the source paragraph.

    Raises
    ------
    RuntimeError
        If the NGRC error arrays of the cells differ in shape.
    """
    core, hyper = Counter(), Counter()
    cells = Counter()
    for seed in SEEDS:
        for cell_dir in sorted((STORE / seed).glob("*/*/")):
            if not (cell_dir / "meta.json").exists():
                continue
            system = cell_dir.parent.name
            target = hyper if system == "rossler_hyper" else core
            cells["hyper" if system == "rossler_hyper" else "core"] += 1
            counters = load_json(cell_dir / "meta.json")["counters"]
            for part in ("test", "construction", "calibration"):
                for key, value in counters["clip_entries"][part].items():
                    target["clip_entries." + key] += value
                for key, value in counters["draw_counters"][part].items():
                    target["draw_counters." + key] += value
            for key, value in counters["conditions"]["clips"].get("cond2_g2", {}).items():
                target["cond2_g2." + key] += value
            target["cond0_plp_differing"] += counters["conditions"]["cond0_plp_differing"]
            target["cond0_cp_differing"] += counters["conditions"]["cond0_cp_differing"]
    keys = sorted(set(core) | set(hyper))
    out = markdown_table(["Driver counter (summed over cells and splits, 5 seeds)", "Core systems (3)",
                          "rossler_hyper (D 7 and 10)"],
                         [[k, f"{core.get(k, 0):,}", f"{hyper.get(k, 0):,}"] for k in keys])
    per_seed = (cells["core"] + cells["hyper"]) / len(SEEDS)
    out += (f"\n\nCells read: core {cells['core']}, rossler_hyper {cells['hyper']} "
            f"({per_seed:g} per seed in all). ")
    out += ("Source: `DEV-10..14/<system>/<cell>/meta.json` key `counters` (`clip_entries.<split>`, "
            "`draw_counters.<split>`, `conditions.clips.cond2_g2`, `conditions.cond0_*_differing`).")
    rows = []
    shapes = set()
    for system in (*SYSTEMS, "rossler_hyper"):
        for cell in ("rho0.01_n10000",) + (("rho0.01_n10000_D10",) if system == "rossler_hyper" else ()):
            values = [load_json(STORE / seed / system / cell / "ngrc_meta.json") for seed in SEEDS]
            for seed in SEEDS:
                with np.load(STORE / seed / system / cell / "ngrc_errors.npz") as archive:
                    shapes.add(archive["errors_ngrc"].shape)
            tag = system + (" D10" if cell.endswith("D10") else "")
            rows.append([tag] + [f"{v['counts']['clipped']} / {v['counts']['nonfinite']}" for v in values]
                        + [f"{sum(v['counts']['clipped'] for v in values)} / "
                           f"{sum(v['counts']['nonfinite'] for v in values)}"]
                        + [", ".join(f"{v['alpha']:g}" for v in values)])
    if len(shapes) != 1:
        raise RuntimeError(f"T21: NGRC error arrays differ in shape: {sorted(shapes)}")
    states, draws, steps = next(iter(shapes))
    out += "\n\n" + markdown_table(["NGRC core cell", *[f"clipped / non-finite {s}" for s in SEEDS], "Total",
                                    "Per-seed alpha"], rows)
    out += (f"\n\n'clipped' counts entries beyond 10 sigma_x and 'nonfinite' counts non-finite predictions replaced by "
            f"the clip, out of {states * draws * steps:,} entries per cell ({states} states x {draws} draws x "
            f"{steps} steps). Source: "
            "`DEV-10..14/<system>/<cell>/ngrc_meta.json` keys `counts.{clipped, nonfinite}`, `alpha`; entries per "
            "cell from the shape of `ngrc_errors.npz` key `errors_ngrc`. " + HELD_LABEL)
    return out


def collect_not_estimable(node: object, path: str) -> list[str]:
    """List the paths of stored entries with ``estimable: false``.

    Parameters
    ----------
    node : object
        Parsed JSON node.
    path : str
        Dotted path of ``node``.

    Returns
    -------
    list[str]
        Paths of all nested dicts whose ``estimable`` is False. A node
        that is not a dict gives an empty list.
    """
    found: list[str] = []
    if isinstance(node, dict):
        if node.get("estimable") is False:
            found.append(path)
        for key, value in node.items():
            found += collect_not_estimable(value, path + "." + key)
    return found


def count_summary_table() -> str:
    """Build table T21C: the counts of guarded and not estimable rows.

    The table also gives the run time of each stage and the count of
    overflow warnings in each NGRC log. A lost log reads "log lost". The
    sources are ``DEV-10..14/t5c_analysis.json`` (``handling`` and
    ``learner``), ``heldout/t5d/t5d_analysis.json``,
    ``heldout/t5b/t5b_analysis.json``, ``heldout/stages.jsonl`` and
    ``runs/dev/rq5/logs/ngrc-DEV-n.log``.

    Returns
    -------
    str
        Markdown tables and the source paragraphs.
    """
    per_seed = t5c_by_seed()
    guarded: Counter = Counter()
    counters: Counter = Counter()
    for seed in SEEDS:
        for system in SYSTEMS:
            for modification in ("lib", "noise"):
                row = per_seed[seed]["systems"][system][modification]["30"]
                mae = row["readings"]["mae_empirical_over_lpc"]
                if mae["wording"] == "undetermined":
                    guarded[(NAMES[system], modification, mae["reason"])] += 1
                handling = row["handling"]
                for part in ("clip_entries_base", "clip_entries_mod", "draw_counters_base", "draw_counters_mod"):
                    for key, value in handling[part].items():
                        counters[key] += value
                for key in ("flagged", "kappa_floor", "ties"):
                    counters[key] += handling[key]
                counters["learner_folds_failed"] += row["learner"]["folds_failed"]
                counters["learner_base_clips"] += row["learner"]["base_clips"]
    n_rows = len(SEEDS) * len(SYSTEMS) * 2
    out = markdown_table([f"T5c counter at 30 steps (sum over {n_rows} rows: {len(SYSTEMS)} systems x 2 modifications "
                          f"x {len(SEEDS)} seeds)", "Sum"],
                         [[k, f"{v:,}"] for k, v in sorted(counters.items())])
    out += "\n\n" + markdown_table(["Guarded T5c row (MAE reading 'undetermined')", "Seeds"],
                                   [[f"{a} {b}: {c}", str(n)] for (a, b, c), n in sorted(guarded.items())])
    t5d = load_json(HELD / "t5d/t5d_analysis.json")
    not_estimable = collect_not_estimable(t5d["systems"], "t5d")
    t5b = load_json(HELD / "t5b/t5b_analysis.json")
    t5b_names = [k for k, v in t5b["systems"].items() if not v.get("estimable")]
    out += ("\n\n**Not estimable (stored `estimable: false`):** T5d " + str(len(not_estimable)) + " entries: "
            + "; ".join(p.replace("t5d.", "") for p in not_estimable) + ". T5b: " + ", ".join(t5b_names)
            + f" ({len(t5b_names)} system{'s' if len(t5b_names) != 1 else ''}). Source: ")
    out += "`heldout/t5d/t5d_analysis.json`, `heldout/t5b/t5b_analysis.json`."
    lines = [json.loads(x) for x in (HELD / "stages.jsonl").read_text().splitlines()]
    starts = {r["stage"]: r["time"] for r in lines if r["event"] == "start"}
    rows = []
    for record in lines:
        if record["event"] != "start":
            wall = record["time"] - starts[record["stage"]]
            rows.append([record["stage"], record["event"], f"{wall:.0f}", f"{wall / 3600:.2f}"])
    out += "\n\n" + markdown_table(["Stage", "Final event", "Wall s", "Wall h"], rows)
    out += (f"\n\nSource: `heldout/stages.jsonl` ({len(lines)} records, one start per stage; events `end` or `error`).")
    logs = []
    for seed in SEEDS:
        path = ROOT / "runs/dev/rq5/logs" / f"ngrc-{seed}.log"
        logs.append([seed, str(path.read_text().count("RuntimeWarning: overflow encountered in multiply"))
                     if path.exists() else "log lost"])
    out += "\n\n" + markdown_table(["NGRC stage", "Overflow RuntimeWarnings (ngrc.py:357) in stdout log"], logs)
    out += ("\n\nSource: `runs/dev/rq5/logs/ngrc-DEV-n.log`; the DEV-11 log was lost (see deviations). "
            + HELD_LABEL)
    return out


def class_counts_table() -> str:
    """Build table T5: the class counts, exclusions and estimable systems.

    The sources are ``heldout/t5b/t5b_analysis.json``, keys
    ``systems.<s>.{categories, distinct_states, origins_dropped,
    estimable}``, and ``heldout/t5d/t5d_analysis.json``, keys
    ``systems.<s>.failures.gates``.

    Returns
    -------
    str
        Markdown table and the source paragraph.
    """
    t5b = load_json(HELD / "t5b/t5b_analysis.json")
    t5d = load_json(HELD / "t5d/t5d_analysis.json")
    rows = []
    for system in SYSTEMS:
        entry = t5b["systems"][system]
        if "distinct_states" in entry:
            states = entry["distinct_states"]
            heldout = f"A {states['A']}, B {states['B']}, C {states['C']}, D {states['D']}"
            dropped = ", ".join(f"{k} {v}" for k, v in entry["origins_dropped"].items()) or "none"
        else:
            heldout, dropped = "not stored (no trained model, not estimable)", "n/a"
        gates = t5d["systems"][system]["failures"].get("gates")
        gate_text = ("CP on {} / off {}; PLP on {} / off {}".format(
            gates["cp"]["distinct_states"]["on"], gates["cp"]["distinct_states"]["off"],
            gates["plp"]["distinct_states"]["on"], gates["plp"]["distinct_states"]["off"])
            if gates else "not estimable")
        rows.append([NAMES[system], "".join(entry.get("categories", [])) or "none", heldout, dropped,
                     str(entry["estimable"]), gate_text])
    return markdown_table(["System", "Categories kept (fixed on DEV-1 to DEV-4)",
                           "Held-out distinct states per class (5 seeds)",
                           "Origins dropped (class not among the training-pool categories)",
                           "Estimable at held-out", "T5d gate counts (distinct states)"], rows) + (
        "\n\nSource: `heldout/t5b/t5b_analysis.json` keys `systems.<s>.{categories, distinct_states, origins_dropped, "
        "estimable}`; `heldout/t5d/t5d_analysis.json` keys `systems.<s>.failures.gates`. Minimum is 50 distinct states "
        "per class (AM-27). The pooled held-out Rössler class counts were never written (T5b stops at 'no trained "
        "model'). " + HELD_LABEL)


def persistence_table() -> str:
    """Build table T18: the count of each reading in the robustness test.

    Each row is one variation of one test. The counts are sums over the
    system pairs and the seeds. The source is
    ``heldout/t5f/persistence_analysis.json``, key ``counts``.

    Returns
    -------
    str
        Markdown table, with no source paragraph.
    """
    counts = load_json(HELD / "t5f" / "persistence_analysis.json")["counts"]
    readings = ["persists", "attenuated", "attenuated (sign change)", "appears", "reversed",
                "none in either", "undetermined"]
    rows = []
    for test, by_row in counts.items():
        for row, by_pair in by_row.items():
            total = {name: 0 for name in readings}
            for pair in by_pair.values():
                for name, number in pair.items():
                    total[name] += number
            rows.append([test, row, *[str(total[name]) for name in readings], str(sum(total.values()))])
    return markdown_table(["Test", "Variation", *readings, "Total"], rows)


# Builder function of each generated block, by the table number in the
# report.
BUILDERS = {"T5": class_counts_table, "T6": family_table, "T7": q_table, "T8": cost_table,
            "T9": macro_f1_table, "T10": class_f1_table, "T11": secondary_table, "T12": fidelity_table,
            "T13": failure_table, "T14": utility_table, "T15": clip_table, "T16": ratio_table,
            "T17": direction_table, "T18": persistence_table, "T19": hyper_table, "T21": counter_table, "T21C": count_summary_table}


def main(argv: list[str]) -> int:
    """Fill every generated block of the report.

    Parameters
    ----------
    argv : list[str]
        Command-line arguments: the optional ``--report`` path.

    Returns
    -------
    int
        0 if the tool fills all blocks. 1 if a block is not in the report,
        and then the tool writes nothing.
    """
    parser = argparse.ArgumentParser()
    parser.add_argument("--report", default=str(ROOT / "docs/agent/notes/rq5/report.md"))
    args = parser.parse_args(argv)
    path = Path(args.report)
    text = path.read_text()
    missing = []
    for name, build in BUILDERS.items():
        pattern = re.compile(rf"(<!-- GEN {name} -->\n).*?(\n<!-- /GEN {name} -->)", re.S)
        if not pattern.search(text):
            missing.append(name)
            continue
        body = build()
        text = pattern.sub(lambda m: m.group(1) + body + m.group(2), text)
    if missing:
        print("blocks missing from the report, nothing written:", ", ".join(missing), file=sys.stderr)
        return 1
    path.write_text(text)
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
