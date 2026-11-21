"""Fill the generated tables of ``docs/agent/notes/rq5/report.md`` (RQ5-21).

The report holds blocks ``<!-- GEN Tn -->`` ... ``<!-- /GEN Tn -->``. This tool
replaces each block's body with a markdown table built from stored files:
``runs/dev/rq5/heldout/{t5a,t5b,t5d,t5e,family,t5c}``, the per-seed stores
``runs/dev/rq5/DEV-10`` to ``DEV-14`` (``t5c_analysis.json``, ``meta.json``,
``ngrc_meta.json``, ``t5b_predictions.npz``) and the design-seed outputs
``runs/dev/rq5/analysis/t5b/t5b_secondary.json``. It runs no analysis stage and
computes no statistic beyond sums, means, minima, maxima and the per-class F1
of ``tools/rq5_report_figures.py`` (checked there against the stored macro-F1).
Each block's source line names the file and keys.

Usage::

    .venv/bin/python tools/rq5_report_tables.py [--report docs/agent/notes/rq5/report.md]
"""

from __future__ import annotations

import argparse
import json
import re
import sys
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "tools"))
import rq5_report_figures as figs  # noqa: E402

HELD, STORE = figs.HELD, figs.STORE
SEEDS, SYSTEMS, NAMES = figs.SEEDS, figs.SYSTEMS, figs.NAMES


def load(path: Path) -> dict:
    return json.loads(path.read_text())


def g(x: float, digits: int = 3) -> str:
    """Format a float with significant digits; small values in scientific form."""
    if x is None:
        return "n/a"
    if x != x:
        return "nan"
    if x != 0 and (abs(x) < 10 ** -(digits) or abs(x) >= 1e5):
        return f"{x:.{digits - 1}e}"
    return f"{x:.{digits}f}" if abs(x) < 100 else f"{x:.1f}"


def table(header: list[str], rows: list[list[str]]) -> str:
    lines = ["| " + " | ".join(header) + " |", "|" + "---|" * len(header)]
    lines += ["| " + " | ".join(str(c) for c in r) + " |" for r in rows]
    return "\n".join(lines)


def t6() -> str:
    f = load(HELD / "family/family_analysis.json")
    rows = []
    for s in SYSTEMS:
        a = f["h5a_systems"][s]
        h = a["at_holm_level"]
        rows.append([
            f"H5a {NAMES[s]}", g(a["q_hat"]), g(a["u95"]), g(a["u975"]), g(a["p_value"], 4),
            f"{h['level']}", g(h["upper_bound"]), g(h["mc_error"], 2), str(h["at_margin"]),
            str(h["not_replicated"]), g(h["seed_bound"]), h["reading"],
        ])
    b, ho = f["h5b"], f["holm"]
    hb = b["at_holm_level"]
    rows.append([
        "H5b (lorenz63, chua)", g(b["delta_hat"], 4), f"lower 95%: {g(b['lower_95'], 4)}",
        f"lower 97.5%: {g(b['lower_975'], 4)}", g(ho["p_b"], 4), f"{hb['level']}",
        g(hb["lower_bound"], 4), g(hb["mc_error"], 2), str(hb["at_margin"]),
        "refit range " + f"[{g(min(b['refit_delta_avg']), 4)}, {g(max(b['refit_delta_avg']), 4)}]",
        "n/a", hb["reading"],
    ])
    head = ["Item", "Estimate", "U95 / lower 95%", "U97.5 / lower 97.5%", "p (unadjusted)",
            "Holm level", "Bound at Holm level", "MC error", "At margin", "Not replicated / refit range",
            "Seed t-bound", "Stored reading"]
    out = table(head, rows)
    out += "\n\n" + table(
        ["p_a", "p_b", "adjusted p_a", "adjusted p_b", "h5a_holds", "h5b_holds",
         "h5a_unadjusted", "h5b_unadjusted", "h5b_inconclusive"],
        [[g(ho["p_a"], 4), g(ho["p_b"], 4), g(ho["adjusted_a"], 4), g(ho["adjusted_b"], 4),
          str(ho["h5a_holds"]), str(ho["h5b_holds"]), str(ho["h5a_unadjusted"]),
          str(ho["h5b_unadjusted"]), str(ho["h5b_inconclusive"])]])
    out += "\n\n" + table(
        ["dF1_avg block", "lower 95%", "lower 97.5%", "p", "disagrees", "failed resamples"],
        [["5 (primary)", g(b["lower_95"], 4), g(b["lower_975"], 4), g(ho["p_b"], 4), "False", "0"]]
        + [[k, g(v["lower_95"], 4), g(v["lower_975"], 4), g(v["p_value"], 4),
            str(v["disagrees"]), str(v["failed_resamples"])]
           for k, v in b["block_sensitivity"].items()])
    out += ("\n\nSource: `heldout/family/family_analysis.json`, keys `h5a_systems`, `h5b`, `holm`.")
    return out


def t7() -> str:
    a = load(HELD / "t5a/t5a_analysis.json")
    rows, rows2 = [], []
    for s in (*SYSTEMS, "rossler_hyper", "rossler_hyper_D10"):
        q = a[s]["q"]
        sens = a[s]["sensitivity"]["blocks"]
        rows.append([
            NAMES.get(s, s.replace("_", " ")), g(q["q_hat"]), g(q["u95"]), g(q["u975"]),
            g(q["p_value"], 4), g(q["seed_bound"]), str(q["not_replicated"]),
            str(q["at_margin"]), q["reading"],
        ])
        rows2.append([NAMES.get(s, s.replace("_", " "))] + [g(x) for x in q["q_seed"]]
                     + [g(sens["20"]["upper_bound"]), g(sens["20"]["p_value"], 4),
                        g(sens["40"]["upper_bound"]), g(sens["40"]["p_value"], 4)])
    out = table(["System (1 LT, 1% noise, library 1e4)", "Q", "U95", "U97.5", "p_s", "Seed t-bound",
                 "Not replicated", "At margin", "Stored reading"], rows)
    out += "\n\n" + table(
        ["System"] + [f"Q_s {s}" for s in SEEDS]
        + ["U95 block 20", "p block 20", "U95 block 40", "p block 40"], rows2)
    out += ("\n\nSource: `heldout/t5a/t5a_analysis.json`, keys `<system>.q` (`q_hat`, `u95`, `u975`, "
            "`p_value`, `seed_bound`, `not_replicated`, `at_margin`, `reading`, `q_seed`) and "
            "`<system>.sensitivity.blocks`. `p_intersection_union` = "
            f"{a['p_intersection_union']}. Q is NMSE(A5) / NMSE(NGRC); the first three systems enter "
            "p_a, the last two rows are outside the family.")
    return out


def t8() -> str:
    s = load(HELD / "t5a/t5a_supporting.json")
    rows = []
    for system in SYSTEMS:
        c = s["S5"][system]
        ngrc = [c[d]["ngrc_seconds"] for d in SEEDS]
        cp = [c[d]["driver_costs"]["cp"] for d in SEEDS]
        plp = [c[d]["driver_costs"]["plp_g2"] for d in SEEDS]
        e = s["systems"][system]
        rows.append([
            NAMES[system], f"{min(ngrc):.0f} to {max(ngrc):.0f}", f"{min(cp):.1e} to {max(cp):.1e}",
            f"{min(plp):.1e} to {max(plp):.1e}", str(e["smallest_library_nmse_a"]),
            str(e["smallest_library_nmse_b"]), str(len(e["missing"])),
        ])
    return table(["System", "NGRC fit s per seed (core cell)", "CP s per origin (driver)",
                  "PLP (G2) s per origin (driver)", "Smallest library, A5 NMSE within 20% of 1e5",
                  "Same, NGRC", "Missing sweep cells"], rows) + (
        "\n\nSource: `heldout/t5a/t5a_supporting.json`, keys `S5.<system>.<seed>` and "
        "`systems.<system>.{smallest_library_nmse_a, smallest_library_nmse_b, missing}`. "
        "Library size of 1e5 is the reference; the rule is `t5a.smallest_within` at h = 30 and 1% noise. "
        "The repeated-timing harness was not run (`S5.note`); the numbers are single stored measurements, "
        "taken on different devices (NGRC fits on CPU, driver costs on the GPU run) and not comparable.")


def t9() -> str:
    b = load(HELD / "t5b/t5b_analysis.json")
    rows = []
    for s in SYSTEMS:
        e = b["systems"][s]
        if not e.get("estimable"):
            rows.append([NAMES[s], "not estimable", e.get("reason", ""), "n/a", "n/a", "n/a", "n/a"])
            continue
        bs = b["h5b"]["by_system"][s]
        rows.append([NAMES[s], "".join(e["categories"]), g(e["f1_lpc"]), g(e["f1_emp"]),
                     g(e["delta_hat"], 4), f"[{g(bs['lower_95'], 4)}, {g(bs['upper_95'], 4)}]",
                     f"{e['unpredicted_lpc']} / {e['unpredicted_emp']}"])
    h = b["h5b"]
    rows.append(["Average (lorenz63, chua)", "", "", "", g(h["delta_hat"], 4),
                 f"lower 95% {g(h['lower_95'], 4)}; lower 97.5% {g(h['lower_975'], 4)}", ""])
    return table(["System", "Categories", "Macro-F1 LPC", "Macro-F1 empirical", "dF1",
                  "dF1 two-sided 95% interval (system level)", "Never-predicted classes (LPC / emp)"], rows) + (
        f"\n\np = {g(h['p_value'], 4)}, resamples {h['n_resamples']}, empty-class flag {h['empty_flag']}, "
        f"reading `{h['reading']}`, not_replicated {h['not_replicated']}. Per-system intervals are the stored "
        "`by_system` lower and upper 95% values.\n\n"
        "Source: `heldout/t5b/t5b_analysis.json`, keys `systems.<system>` and `h5b`.")


def t10() -> str:
    b = load(HELD / "t5b/t5b_analysis.json")
    rows = []
    for s in SYSTEMS:
        e = b["systems"][s]
        if not e.get("estimable"):
            continue
        tb = figs.class_table(s, b)
        total = sum(tb["true"].values())
        for i, c in enumerate(tb["categories"]):
            rows.append([
                NAMES[s], c, str(e["distinct_states"][c]), str(tb["true"][c]),
                g(tb["true"][c] / total), g(tb["lpc"]["predicted"][c] / total),
                g(tb["emp"]["predicted"][c] / total), g(float(tb["lpc"]["f1"][i])),
                g(float(tb["emp"]["f1"][i])),
            ])
    return table(["System", "Class", "Distinct states (5 seeds)", "Origins", "Observed share",
                  "LPC predicted share", "Empirical predicted share", "F1 LPC", "F1 empirical"], rows) + (
        "\n\nSource: per-class F1, shares and confusion counts are formed by "
        "`tools/rq5_report_figures.py` (`class_table`) from the stored labels and predictions "
        "`DEV-10..14/<system>/rho0.01_n10000/t5b_predictions.npz` (keys `t5b_label`, `t5b_pred_lpc`, "
        "`t5b_pred_emp`), restricted to the system's categories; the mean of the per-class F1 equals the stored "
        "`f1_lpc` and `f1_emp` (checked to 1e-9). Distinct states: `t5b_analysis.json` `systems.<s>.distinct_states`. "
        "**Calibration:** the stored predictions are hard labels without class probabilities, so a reliability "
        "diagram cannot be formed from stored outputs and none is reported. The predicted-share against "
        "observed-share columns are the only calibration-type reading available.")


def t11() -> str:
    sec = load(STORE / "analysis/t5b/t5b_secondary.json")
    rows = []
    for key, label in (("primary", "primary (reference)"),
                       ("a_all_failed_point_labels", "a. all failed origins, point labels"),
                       ("b_no_residual_block", "b. no residual block"),
                       ("c_binary_cp", "c. binary CP-responsive"),
                       ("c_binary_plp", "c. binary PLP-responsive")):
        av = sec[key]["average"]
        by = av["by_system"]
        rows.append([label, g(by.get("lorenz63", {}).get("delta_hat", float("nan")), 4) if "lorenz63" in by else "not estimable",
                     g(by["chua"]["delta_hat"], 4) if "chua" in by else "not estimable",
                     g(av["delta_hat"], 4), g(av["lower_95"], 4), av["reading"]])
    e = sec["e_rossler_theta_0.1"]
    rows.append(["e. Rössler theta 0.1 (supporting; never in the average)", "n/a", "n/a",
                 g(e["delta_hat"], 4) + " (Rössler)", "n/a",
                 f"A {e['distinct_states']['A']}, D {e['distinct_states']['D']}, C {e['distinct_states']['C']}; "
                 f"fold range [{g(e['delta_range'][0], 4)}, {g(e['delta_range'][1], 4)}]"])
    out = table(["Secondary (DESIGN seeds DEV-1 to DEV-4, out of fold)", "dF1 lorenz63", "dF1 chua",
                 "dF1 average", "Lower 95%", "Reading / counts"], rows)
    b = load(HELD / "t5b/t5b_analysis.json")
    out += "\n\n" + table(
        ["Held-out item (DEV-10 to DEV-14)", "Value"],
        [["d. refit dF1_avg, four leave-one-training-seed-out refits",
          ", ".join(g(x, 4) for x in b["refit_delta_avg"])],
         ["d. per-system refit dF1 lorenz63",
          ", ".join(g(x, 4) for x in b["systems"]["lorenz63"]["refit_delta_hat"])],
         ["d. per-system refit dF1 chua",
          ", ".join(g(x, 4) for x in b["systems"]["chua"]["refit_delta_hat"])],
         ["a, b, c, e at held-out", "not run: the frozen held-out stage list has no secondary stage"],
         ["Rössler theta 0.1 at held-out, T5b", "not run (see T5d row for the only held-out theta 0.1 row)"]])
    out += ("\n\nSource: design-seed rows `runs/dev/rq5/analysis/t5b/t5b_secondary.json` keys `primary`, "
            "`a_all_failed_point_labels`, `b_no_residual_block`, `c_binary_cp`, `c_binary_plp`, "
            "`e_rossler_theta_0.1` (label `DEVELOPMENT (DEV-1)`, B = 2000). Held-out: `heldout/t5b/t5b_analysis.json` "
            "keys `refit_delta_avg`, `systems.<s>.refit_delta_hat`. The design-seed rows are out-of-fold readings on "
            "the pool the models were tuned on and are not held-out estimates.")
    return out


def t12() -> str:
    d = load(HELD / "t5d/t5d_analysis.json")
    rows = []
    for s in SYSTEMS:
        a = d["systems"][s]["allocation"]
        rows.append([NAMES[s], str(a["n_origins"]), g(a["fidelity"]["mean"]),
                     f"[{g(a['fidelity']['ci_95'][0])}, {g(a['fidelity']['ci_95'][1])}]",
                     f"{a['fidelity']['n_used']} / {a['fidelity']['n_excluded']}",
                     g(a["deletion"]["rate"]), f"[{g(a['deletion']['ci_95'][0])}, {g(a['deletion']['ci_95'][1])}]",
                     f"{a['deletion']['n_ties']}", str(a["faithful"]),
                     g(a["stability"]["mean_pairwise"]), g(a["stability"]["min_pairwise"]),
                     g(a["stability"]["kendall_w_mean"]), str(a["stability"]["stable"])])
    return table(["System", "Origins", "Fidelity (mean Spearman)", "95% interval (unadjusted)",
                  "Used / excluded", "Deletion rate", "95% interval (unadjusted)", "Ties (scored 0.5)",
                  "Faithful", "Stability mean pairwise", "Min pairwise (need >= 0.8)", "Kendall W", "Stable"], rows) + (
        "\n\nSource: `heldout/t5d/t5d_analysis.json`, keys `systems.<s>.allocation.{fidelity, deletion, faithful, stability}`. "
        "Fidelity exclusions (origins with constant |phi| or constant response) sum to "
        f"{sum(d['systems'][s]['allocation']['fidelity']['n_excluded'] for s in SYSTEMS)} "
        "(Chua 108, Rössler 1, Lorenz-63 0).")


def t13() -> str:
    d = load(HELD / "t5d/t5d_analysis.json")
    rows = []
    for s in SYSTEMS:
        f = d["systems"][s]["failures"]
        if not f.get("estimable"):
            rows.append([NAMES[s], "not estimable", f.get("reason", ""), "", "", "", ""])
            sup = d["systems"][s].get("supporting")
            if sup:
                rows.append([f"{NAMES[s]} theta {sup['theta']} (supporting)", "not estimable",
                             sup["failures"].get("reason", ""), "", "", "", ""])
            continue

        def one(k):
            v = f[k]
            if "estimable" in v and not v["estimable"]:
                return "not estimable (" + ", ".join(f"{a} {b}" for a, b in v["distinct_states"].items()) + ")"
            if "point" in v:
                return f"{g(v['point'])} [{g(v['ci_95'][0])}, {g(v['ci_95'][1])}] {v.get('reading', '')}".strip()
            return f"agreement {g(v['agreement'])} against majority {g(v['majority'])} (n {v['n']})"
        rows.append([NAMES[s], one("b1"), one("b2"), one("b4"), one("b5_cp"), one("b5_plp"),
                     "; ".join(f"{k}: " + (g(f['b3'][k]['point']) if 'point' in f['b3'][k] else 'not estimable')
                               for k in ("b1_by_I", "b1_by_N", "b2_by_I", "b2_by_N"))])
    return table(["System", "B1 (CP: recurrence)", "B2 (PLP: observability)", "B4 (agreement)", "B5 CP", "B5 PLP",
                  "B3 (point values)"], rows) + (
        "\n\nSource: `heldout/t5d/t5d_analysis.json`, keys `systems.<s>.failures.{b1,b2,b3,b4,b5_cp,b5_plp,gates}` "
        "and `systems.rossler.supporting`. Intervals are unadjusted 95% (AM-25). 'not estimable' rows give the "
        "distinct states on and off that gate.")


def t14() -> str:
    d = load(HELD / "t5e/t5e_analysis.json")
    rows = []
    for s in SYSTEMS:
        r = d["systems"][s]["budgets"]["0.25"]
        sm = d["systems"][s]["summary"]
        rows.append([NAMES[s]] + [
            g(r[k]["reduction"]) for k in ("lpc", "emp", "oracle")] + [g(r["random_reduction"], 4)] + [
            g(r["lpc"]["negative_share"]), g(r["emp"]["negative_share"]), g(r["lpc"]["regret"]),
            g(r["emp"]["regret"]), g(r["lpc"]["cost"], 3), g(r["emp"]["cost"], 3),
            f"[{g(sm['lpc_minus_emp']['ci_95'][0], 3)}, {g(sm['lpc_minus_emp']['ci_95'][1], 3)}]", sm["reading"]])
    av = d["average"]
    rows.append(["Average (3 systems)", g(av["point_reduction_lpc"]), g(av["point_reduction_emp"]), "", "", "", "", "", "", "", "",
                 f"[{g(av['lpc_minus_emp']['ci_95'][0], 3)}, {g(av['lpc_minus_emp']['ci_95'][1], 3)}]", av["reading"]])
    out = table(["System (budget 0.25)", "Reduction LPC", "Reduction empirical", "Reduction oracle", "Random",
                 "Negative share LPC", "Negative share emp", "Regret LPC", "Regret emp",
                 "Stored cost LPC (`cost`)", "Stored cost emp", "LPC minus emp, 95% interval", "Stored reading"], rows)
    cw = []
    for s in SYSTEMS:
        for b, v in d["systems"][s]["cost_weighted"].items():
            if b == "summary":
                continue
            cw.append([NAMES[s], b, g(v["lpc"]["gain"], 3), g(v["emp"]["gain"], 3), g(v["bound_gain"], 3),
                       g(v["lpc"]["gap_to_bound"]), g(v["emp"]["gap_to_bound"]), f"{v['binding_seeds']} / {v['seeds']}"])
    out += "\n\n" + table(["System", "Beta (cost-weighted)", "Gain LPC", "Gain emp", "LP bound", "Gap LPC", "Gap emp",
                           "Binding seeds"], cw)
    out += (f"\n\nCost-weighted budget binds in {d['cost_weighted_binding']['binding']} of "
            f"{d['cost_weighted_binding']['budget_seeds']} (system, beta, seed) cases. LPC-minus-random and "
            f"empirical-minus-random (average): [{g(av['lpc_minus_random']['ci_95'][0])}, {g(av['lpc_minus_random']['ci_95'][1])}] and "
            f"[{g(av['emp_minus_random']['ci_95'][0])}, {g(av['emp_minus_random']['ci_95'][1])}]. "
            "PLP action is G2, not validated.\n\n"
            "Source: `heldout/t5e/t5e_analysis.json`, keys `systems.<s>.{budgets,cost_weighted,summary}`, `average`, "
            "`cost_weighted_binding`.")
    return out


def _t5c_all() -> dict:
    return {s: load(STORE / s / "t5c_analysis.json") for s in SEEDS}


def t15() -> str:
    allp = _t5c_all()
    rows = []
    for s in SYSTEMS:
        for mod in ("lib", "noise"):
            cats, fire_all, fire_in, rms, ratio, thin, n_int = Counter(), 0, 0, [], [], 0, []
            unrel = 0
            for seed in SEEDS:
                r = allp[seed]["systems"][s][mod]["30"]
                cats.update(r["handling"]["categories"])
                gd = r["guards"]
                fire_all += gd["b1_all"]["fires"]
                fire_in += gd["b1_interior"]["fires"]
                rms.append(gd["b1_all"]["rms_se"])
                ratio.append(gd["se_ratio"]["median"])
                unrel += gd["se_ratio"]["b1_unreliable"]
                thin += gd["thin_meaningful"]
                n_int.append(gd["b1_interior"]["n_states"])
            rows.append([NAMES[s], mod] + [str(cats[k]) for k in ("II", "IB", "BI", "BB-same", "BB-cross")] + [
                f"{min(rms):.3f} to {max(rms):.3f}", f"{fire_all} / 5", f"{fire_in} / 5",
                f"{min(ratio):.2f} to {max(ratio):.2f}", f"{unrel} / 5", f"{thin} / 5"])
    return table(["System", "Modification", "II", "IB", "BI", "BB-same", "BB-cross", "RMS SE_J (all states), range over seeds",
                  "B1 fires (all)", "B1 fires (interior)", "SE ratio M=400 / 800, median range",
                  "SE ratio flagged unreliable (`b1_unreliable`)", "Thin meaningful flag"], rows) + (
        "\n\nCategories are state counts summed over the five seeds (1000 test states each; II = interior at both "
        "conditions, B = boundary 0 or 1 weight). Source: `DEV-10..14/t5c_analysis.json`, keys "
        "`systems.<s>.<mod>.30.{handling.categories, guards}`. Horizon 30 steps (1 LT). The B1 guard fires at "
        "RMS SE_J above 0.05 and turns the MAE reading to 'undetermined'. Counters in the same files "
        "(clip entries, kappa floor, flagged, ties, learner fold failures) are summed in T21.")


def t16() -> str:
    allp = _t5c_all()
    cons = load(HELD / "t5c/t5c_consistency.json")
    rows = []
    for s in SYSTEMS:
        for mod in ("lib", "noise"):
            vals_mae, vals_mse, words = [], [], []
            for seed in SEEDS:
                rd = allp[seed]["systems"][s][mod]["30"]["readings"]
                vals_mae.append(rd["mae_empirical_over_lpc"]["value"])
                vals_mse.append(rd["mse_empirical_over_lpc"]["value"])
                words.append(rd["mae_empirical_over_lpc"]["wording"])
            row = cons["rows"][f"{s}|{mod}"]
            rows.append([NAMES[s], mod, f"{min(vals_mae):.3f} to {max(vals_mae):.3f}",
                         f"{min(vals_mse):.3f} to {max(vals_mse):.3f}",
                         "; ".join(f"{k} x{v}" for k, v in row["counts"].items()),
                         str(row["consistent"]), row["modal"]])
    return table(["System", "Modification", "MAE(emp) / MAE(LPC), range over seeds",
                  "MSE(emp) / MSE(LPC), range", "Stored MAE wording counts (5 seeds)",
                  "Consistent (>= 4 of 5 seeds)", "Modal wording"], rows) + (
        "\n\nSource: `DEV-10..14/t5c_analysis.json` keys `systems.<s>.<mod>.30.readings.{mae,mse}_empirical_over_lpc` "
        "(`value`, `wording`) and `heldout/t5c/t5c_consistency.json` keys `rows.<s>|<mod>.{counts,consistent,modal}`. "
        "Ratios above 1 favor LPC. 'Consistent' means the same wording on at least 4 of 5 seeds, including the wording "
        "'undetermined'; a consistent 'undetermined' (Chua noise) is not a finding about LPC. Seeds are counted, not pooled.")


def t17() -> str:
    allp = _t5c_all()
    rows = []
    for s in SYSTEMS:
        for mod in ("lib", "noise"):
            acc = {m: [] for m in ("lpc", "empirical", "constant", "oracle")}
            swf = {m: [] for m in acc}
            sw, mn = [], []
            dirr = Counter()
            for seed in SEEDS:
                r = allp[seed]["systems"][s][mod]["30"]
                for m in acc:
                    acc[m].append(r["rows"][m]["direction"][0])
                    swf[m].append(r["rows"][m]["switch"]["f1"])
                sw.append(r["switches"])
                mn.append(r["meaningful"])
                dirr[r["readings"]["delta_rows"]["0.1"]["direction_lpc_minus_empirical"]["reading"]] += 1
            rows.append([NAMES[s], mod, f"{min(mn)}-{max(mn)}", f"{min(sw)}-{max(sw)}"]
                        + [f"{sum(acc[m]) / 5:.3f}" for m in ("lpc", "empirical", "constant", "oracle")]
                        + [f"{sum(swf[m]) / 5:.3f}" for m in ("lpc", "empirical", "oracle")]
                        + ["; ".join(f"{k} x{v}" for k, v in dirr.items())])
    return table(["System", "Mod.", "Meaningful states per seed", "Switches per seed", "Direction acc. LPC",
                  "emp", "constant", "oracle", "Switch F1 LPC", "emp", "oracle",
                  "LPC minus emp direction, stored reading (delta 0.10)"], rows) + (
        "\n\nSeed means (5 seeds, horizon 30 steps). Source: `DEV-10..14/t5c_analysis.json` keys "
        "`systems.<s>.<mod>.30.{rows.<model>.direction, rows.<model>.switch.f1, meaningful, switches, "
        "readings.delta_rows.0.1.direction_lpc_minus_empirical.reading}`. Direction accuracy is over states with "
        "|dw*| >= 0.10. The minimum switch count of 20 is met on every row.")


def t19() -> str:
    a = load(HELD / "t5a/t5a_analysis.json")
    rows = []
    for key, lab in (("rossler_hyper", "D = 7 (chosen)"), ("rossler_hyper_D10", "D = 10 (sensitivity)")):
        q = a[key]["q"]
        rows.append([lab, g(q["q_hat"]), g(q["u95"]), g(q["p_value"], 4), ", ".join(g(x) for x in q["q_seed"]),
                     q["reading"]])
    return table(["rossler_hyper T5a row", "Q", "U95", "p_s", "Q_s DEV-10 to DEV-14", "Stored reading"], rows) + (
        "\n\nSource: `heldout/t5a/t5a_analysis.json` keys `rossler_hyper.q`, `rossler_hyper_D10.q`. "
        "Neither row enters p_a. The T5c rows for rossler_hyper are not in the held-out T5c output (systems "
        "chua, lorenz63, rossler only); they belong to the T5f stage, which failed.")


def t21() -> str:
    core, hyper = Counter(), Counter()
    cells = Counter()
    for seed in SEEDS:
        for cell_dir in sorted((STORE / seed).glob("*/*/")):
            if not (cell_dir / "meta.json").exists():
                continue
            system = cell_dir.parent.name
            tgt = hyper if system == "rossler_hyper" else core
            cells[("hyper" if system == "rossler_hyper" else "core")] += 1
            c = load(cell_dir / "meta.json")["counters"]
            for part in ("test", "construction", "calibration"):
                for k, v in c["clip_entries"][part].items():
                    tgt["clip_entries." + k] += v
                for k, v in c["draw_counters"][part].items():
                    tgt["draw_counters." + k] += v
            for k, v in c["conditions"]["clips"].get("cond2_g2", {}).items():
                tgt["cond2_g2." + k] += v
            tgt["cond0_plp_differing"] += c["conditions"]["cond0_plp_differing"]
            tgt["cond0_cp_differing"] += c["conditions"]["cond0_cp_differing"]
    keys = sorted(set(core) | set(hyper))
    out = table(["Driver counter (summed over cells and splits, 5 seeds)", "Core systems (3)", "rossler_hyper (D 7 and 10)"],
                [[k, str(core.get(k, 0)), str(hyper.get(k, 0))] for k in keys])
    out += f"\n\nCells read: core {cells['core']}, rossler_hyper {cells['hyper']} (45 per seed). "
    out += ("Source: `DEV-10..14/<system>/<cell>/meta.json` key `counters` (`clip_entries.<split>`, "
            "`draw_counters.<split>`, `conditions.clips.cond2_g2`, `conditions.cond0_*_differing`).")
    # NGRC counts
    rows = []
    for s in (*SYSTEMS, "rossler_hyper"):
        for cell in ("rho0.01_n10000",) + (("rho0.01_n10000_D10",) if s == "rossler_hyper" else ()):
            vals = [load(STORE / seed / s / cell / "ngrc_meta.json") for seed in SEEDS]
            tag = s + (" D10" if cell.endswith("D10") else "")
            rows.append([tag] + [f"{v['counts']['clipped']} / {v['counts']['nonfinite']}" for v in vals]
                        + [f"{sum(v['counts']['clipped'] for v in vals)} / {sum(v['counts']['nonfinite'] for v in vals)}"]
                        + [", ".join(f"{v['alpha']:g}" for v in vals)])
    out += "\n\n" + table(["NGRC core cell", *[f"clipped / non-finite {s}" for s in SEEDS], "Total",
                           "Per-seed alpha"], rows)
    out += ("\n\n'clipped' counts entries beyond 10 sigma_x and 'nonfinite' counts non-finite predictions replaced by the "
            "clip, out of 960000 entries per cell (1000 states x 4 draws x 240 steps). Source: "
            "`DEV-10..14/<system>/<cell>/ngrc_meta.json` keys `counts.{clipped, nonfinite}`, `alpha`.")
    return out


def t21c() -> str:
    """Counts of guarded, not estimable and missing items, and run times."""
    allp = _t5c_all()
    guarded = Counter()
    ctr = Counter()
    for seed in SEEDS:
        for s in SYSTEMS:
            for mod in ("lib", "noise"):
                r = allp[seed]["systems"][s][mod]["30"]
                m = r["readings"]["mae_empirical_over_lpc"]
                if m["wording"] == "undetermined":
                    guarded[(NAMES[s], mod, m["reason"])] += 1
                h = r["handling"]
                for part in ("clip_entries_base", "clip_entries_mod", "draw_counters_base", "draw_counters_mod"):
                    for k, v in h[part].items():
                        ctr[k] += v
                for k in ("flagged", "kappa_floor", "ties"):
                    ctr[k] += h[k]
                ctr["learner_folds_failed"] += r["learner"]["folds_failed"]
                ctr["learner_base_clips"] += r["learner"]["base_clips"]
    out = table(["T5c counter at 30 steps (sum over 30 rows: 3 systems x 2 modifications x 5 seeds)", "Sum"],
                [[k, str(v)] for k, v in sorted(ctr.items())])
    out += "\n\n" + table(["Guarded T5c row (MAE reading 'undetermined')", "Seeds"],
                          [[f"{a} {b}: {c}", str(n)] for (a, b, c), n in sorted(guarded.items())])
    d = load(HELD / "t5d/t5d_analysis.json")
    notest = []

    def walk(o, path):
        if isinstance(o, dict):
            if o.get("estimable") is False:
                notest.append(path)
            for k, v in o.items():
                walk(v, path + "." + k)
    walk(d["systems"], "t5d")
    b = load(HELD / "t5b/t5b_analysis.json")
    out += "\n\n**Not estimable (stored `estimable: false`):** T5d " + str(len(notest)) + " entries: " + "; ".join(
        p.replace("t5d.", "") for p in notest) + ". T5b: " + ", ".join(
        k for k, v in b["systems"].items() if not v.get("estimable")) + " (1 system). Source: "
    out += "`heldout/t5d/t5d_analysis.json`, `heldout/t5b/t5b_analysis.json`."
    lines = [json.loads(x) for x in (HELD / "stages.jsonl").read_text().splitlines()]
    starts = {r["stage"]: r["time"] for r in lines if r["event"] == "start"}
    rows = []
    for r in lines:
        if r["event"] != "start":
            end = r["time"] - starts[r["stage"]]
            rows.append([r["stage"], r["event"], f"{end:.0f}", f"{end / 3600:.2f}"])
    out += "\n\n" + table(["Stage", "Final event", "Wall s", "Wall h"], rows)
    out += "\n\nSource: `heldout/stages.jsonl` (24 records, one start per stage; events `end` or `error`)."
    logs = []
    for seed in ("DEV-10", "DEV-11", "DEV-12", "DEV-13", "DEV-14"):
        f = ROOT / "runs/dev/rq5/logs" / f"ngrc-{seed}.log"
        logs.append([seed, str(f.read_text().count("RuntimeWarning: overflow encountered in multiply")) if f.exists() else "log lost"])
    out += "\n\n" + table(["NGRC stage", "Overflow RuntimeWarnings (ngrc.py:357) in stdout log"], logs)
    out += "\n\nSource: `runs/dev/rq5/logs/ngrc-DEV-n.log`; the DEV-11 log was lost (see deviations)."
    return out


def t5() -> str:
    b = load(HELD / "t5b/t5b_analysis.json")
    d = load(HELD / "t5d/t5d_analysis.json")
    rows = []
    for s in SYSTEMS:
        e = b["systems"][s]
        if "distinct_states" in e:
            ds = e["distinct_states"]
            heldout = f"A {ds['A']}, B {ds['B']}, C {ds['C']}, D {ds['D']}"
            drop = ", ".join(f"{k} {v}" for k, v in e["origins_dropped"].items()) or "none"
        else:
            heldout, drop = "not stored (no trained model, not estimable)", "n/a"
        f = d["systems"][s]["failures"]
        gates = f.get("gates")
        gt = ("CP on {} / off {}; PLP on {} / off {}".format(
            gates["cp"]["distinct_states"]["on"], gates["cp"]["distinct_states"]["off"],
            gates["plp"]["distinct_states"]["on"], gates["plp"]["distinct_states"]["off"])
            if gates else "not estimable")
        rows.append([NAMES[s], "".join(e.get("categories", [])) or "none", heldout, drop,
                     str(e["estimable"]), gt])
    return table(["System", "Categories kept (fixed on DEV-1 to DEV-4)", "Held-out distinct states per class (5 seeds)",
                  "Origins dropped (class below the minimum)", "Estimable at held-out", "T5d gate counts (distinct states)"], rows) + (
        "\n\nSource: `heldout/t5b/t5b_analysis.json` keys `systems.<s>.{categories, distinct_states, origins_dropped, "
        "estimable}`; `heldout/t5d/t5d_analysis.json` keys `systems.<s>.failures.gates`. Minimum is 50 distinct states "
        "per class (AM-27). The pooled held-out Rössler class counts were never written (T5b stops at 'no trained model').")


BUILDERS = {"T5": t5, "T6": t6, "T7": t7, "T8": t8, "T9": t9, "T10": t10, "T11": t11, "T12": t12,
            "T13": t13, "T14": t14, "T15": t15, "T16": t16, "T17": t17, "T19": t19, "T21": t21, "T21C": t21c}


def main(argv: list[str]) -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--report", default=str(ROOT / "docs/agent/notes/rq5/report.md"))
    args = parser.parse_args(argv)
    path = Path(args.report)
    text = path.read_text()
    for name, fn in BUILDERS.items():
        pattern = re.compile(rf"(<!-- GEN {name} -->\n).*?(\n<!-- /GEN {name} -->)", re.S)
        if not pattern.search(text):
            print("no block", name)
            continue
        body = fn()
        text = pattern.sub(lambda m: m.group(1) + body + m.group(2), text)
    path.write_text(text)
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
