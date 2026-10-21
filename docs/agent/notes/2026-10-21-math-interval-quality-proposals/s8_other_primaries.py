"""S8: do H2b and H3c share the H2a(ii) power issue? Arithmetic on intervals.

(1) Sealed CONF-1 intervals (traced values of the findings trace, read as data;
    power arithmetic only, never a re-verdict): SE = width / (2 x 2.394) and the
    distance of the deciding bound from the band edge in SE units.
(2) DEVELOPMENT planning (DEV-1..DEV-4 full, s3_seeds.json): single-seed pass
    probability for a one-sided band, with the per-seed truth drawn from the
    between-seed distribution (random-effects mean m, tau) and the bootstrap
    SE s at n test states: pass iff est + z s <= edge (upper band) or
    est - z s > edge (lower band); est ~ N(m, tau^2 + s^2). s scales as
    sqrt(1000 / n); tau does not shrink with n (it is the fitted-rule /
    realization variation that the state bootstrap conditions on).
Usage: python s8_other_primaries.py > s8.log
"""
import csv
import json

import numpy as np
from scipy import stats

import common as c

TRACE = "/home/brianm/projects/physics/chaos/lpcstudy-wt/wu/def0022-power/docs/agent/notes/2026-10-20-prelim-findings-conf1.trace.csv"
rows = {r["path"]: r["raw"] for r in csv.DictReader(open(TRACE))}
print("(1) sealed CONF-1 intervals, arithmetic only")
specs = [("H2b/noise/ci", 0.0, "lower"), ("H2b/library_change/ci", 0.0, "lower"), ("H3c/ci", 1.05, "upper"),
         ("H2a/part_ii/zero/ci", 0.1, "both"), ("H2a/part_ii/interior/ci", 0.1, "both")]
sealed = {}
for system in c.SYSTEMS:
    for path, edge, kind in specs:
        lo, hi = json.loads(rows[f"systems/{system}/{path}"])
        se = (hi - lo) / (2 * c.Z_TWO)
        if kind == "lower":
            dist = lo - edge
        elif kind == "upper":
            dist = edge - hi
        else:
            dist = min(edge - hi, lo + edge)
        sealed[f"{system}|{path}"] = {"ci": [lo, hi], "se": se, "margin": dist, "margin_se": dist / se,
                                      "width_over_band": (hi - lo) / 0.2 if kind == "both" else None}
        print(f"  {system:9s} {path:26s} [{lo:+.4f}, {hi:+.4f}] SE {se:.4f} "
              f"bound-to-edge {dist:+.4f} ({dist / se:+.2f} SE)"
              + (f" width/band {(hi - lo) / 0.2:.2f}" if kind == "both" else ""))

s3 = json.load(open("s3_seeds.json"))["by_part"]
print("\n(2) DEVELOPMENT planning: single-seed pass probability vs n (tau kept; normal approximation)")
plan = {}
for part, edge, kind in [("H2b(i) noise", 0.0, "lower"), ("H2b(ii) library", 0.0, "lower"), ("H3c ratio", 1.05, "upper")]:
    for system in c.SYSTEMS:
        r = s3[f"{part}|{system}"]
        m, tau, s1000 = r["pooled_random"][0], r["tau"], r["rms_boot_se"]
        cells = []
        for n in (1000, 2000, 4000, 16000, float("inf")):
            s = 0.0 if n == float("inf") else s1000 * np.sqrt(1000 / n)
            sd = np.sqrt(tau**2 + s**2)
            if kind == "lower":
                p = stats.norm.sf((edge + c.Z_TWO * s - m) / sd) if sd > 0 else float(m > edge)
            else:
                p = stats.norm.cdf((edge - c.Z_TWO * s - m) / sd) if sd > 0 else float(m <= edge)
            cells.append(p)
        plan[f"{part}|{system}"] = {"m": m, "tau": tau, "se1000": s1000, "p_by_n": cells}
        print(f"  {part:16s} {system:9s} m {m:.4f} tau {tau:.4f} SE@1000 {s1000:.4f} | P(pass) n=1000 {cells[0]:.2f} "
              f"2000 {cells[1]:.2f} 4000 {cells[2]:.2f} 16000 {cells[3]:.2f} inf {cells[4]:.2f}")
json.dump({"sealed_arithmetic": sealed, "dev_planning": plan}, open("s8_other_primaries.json", "w"), indent=1)
