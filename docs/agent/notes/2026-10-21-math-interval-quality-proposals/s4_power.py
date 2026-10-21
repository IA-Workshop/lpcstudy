"""S4: pass probability and required n for H2a(ii) under candidate rules.

DEVELOPMENT planning values; exploratory, post hoc. Normal approximation:
rho_hat ~ N(rho, sigma1^2 / n_domain), sigma1 from S2 (DEV-2 bootstrap SD x
sqrt(n_domain), block 5), interior fraction from DEV-2. The approximation is
checked against the actual percentile bootstrap by simulation in S6.
Rules: R0 current (two-sided 1 - alpha, z 2.394, margin 0.1); R1 TOST (z 2.128,
margin 0.1); R2 margin 0.15 two-sided; R3 margin 0.15 TOST; R4 margin 0.2.
Group-sequential (candidate 6): looks at n = 1000, 2000, 4000 (one, two,
four seeds of the full preset), O'Brien-Fleming-type boundaries for each
one-sided equivalence test at alpha = 0.05/3, calibrated by simulation
(2 000 000 paths, make_rng(20261021, "wu0032-gs")).
Usage: python s4_power.py > s4.log
"""
import json

import numpy as np
from scipy import stats

import common as c
from lpcstudy.data import make_rng

s2 = json.load(open("s2_widths.json"))
SIG = {}
for system in c.SYSTEMS:
    for part in ("zero", "interior"):
        row = s2[f"DEV-2 full|{system}|{part}"]
        SIG[(system, part)] = (row["sigma1_boot"], row["n"] / 1000)
DEV_POOLED = {("lorenz63", "zero"): 0.0023, ("rossler", "zero"): -0.0444,
              ("chua", "zero"): -0.0435, ("rossler", "interior"): 0.0085,
              ("lorenz63", "interior"): 0.1736, ("chua", "interior"): 0.2068}  # s3.log
RULES = {"R0 current": (c.Z_TWO, 0.10), "R1 TOST": (c.Z_TOST, 0.10),
         "R2 m0.15": (c.Z_TWO, 0.15), "R3 m0.15 TOST": (c.Z_TOST, 0.15),
         "R4 m0.20": (c.Z_TWO, 0.20)}
out = {"pass_prob": {}, "n_needed": {}}
print("P(pass) per part at total n = 1000 / 4000; n_total for P >= 0.8 (inf: unreachable)")
for (system, part), (sig, frac) in SIG.items():
    for rho_name, rho in [("0", 0.0), ("0.02", 0.02), ("0.05", 0.05), ("dev-pooled", DEV_POOLED[(system, part)])]:
        cells = []
        for rule, (z, m) in RULES.items():
            p1 = c.pass_prob(rho, sig / np.sqrt(1000 * frac), z, m)
            p4 = c.pass_prob(rho, sig / np.sqrt(4000 * frac), z, m)
            nn = c.n_needed(rho, sig, z, m) / frac
            out["pass_prob"][f"{system}|{part}|{rho_name}|{rule}"] = [p1, p4, nn]
            cells.append(f"{rule}: {p1:.2f}/{p4:.2f} n {nn:,.0f}")
        print(f"{system:9s} {part:8s} rho {rho_name:10s} (sigma1 {sig:.3f}, frac {frac:.3f}) | " + " | ".join(cells))

# joint pass of both parts per system (bivariate normal; correlation from S2)
print("\nJoint P(pass both parts) at total n, rho = dev-pooled (zero) and 0 / dev-pooled (interior)")
for system in c.SYSTEMS:
    rcorr = s2[f"DEV-2 full|{system}|zero"]["corr_parts_boot"]
    for n_tot in (1000, 2000, 4000, 8000):
        cells = []
        for rule, (z, m) in RULES.items():
            ses = [SIG[(system, p)][0] / np.sqrt(n_tot * SIG[(system, p)][1]) for p in ("zero", "interior")]
            mus = [DEV_POOLED[(system, "zero")], DEV_POOLED[(system, "interior")]]
            lo = [(-m + z * s - mu) / s for s, mu in zip(ses, mus)]
            hi = [(m - z * s - mu) / s for s, mu in zip(ses, mus)]
            if any(h <= l for l, h in zip(lo, hi)):
                cells.append(f"{rule}: 0.00")
                continue
            mvn = stats.multivariate_normal(mean=[0, 0], cov=[[1, rcorr], [rcorr, 1]])
            p = (mvn.cdf([hi[0], hi[1]]) - mvn.cdf([lo[0], hi[1]])
                 - mvn.cdf([hi[0], lo[1]]) + mvn.cdf([lo[0], lo[1]]))
            cells.append(f"{rule}: {p:.2f}")
        print(f"{system:9s} n {n_tot:5d} | " + " | ".join(cells))

# group-sequential TOST, looks at information 1/4, 1/2, 1 (n 1000, 2000, 4000)
rng = make_rng(20261021, "wu0032-gs")
npath = 2_000_000
t = np.array([0.25, 0.5, 1.0])
inc = rng.standard_normal((npath, 3)) * np.sqrt(np.diff(np.r_[0, t]))
bm = np.cumsum(inc, axis=1)
zstat = bm / np.sqrt(t)  # Z at each look under the null boundary (drift 0)


def crossing(cfin):
    bnd = cfin / np.sqrt(t)  # OBF shape: c_k = c_final / sqrt(t_k)
    return np.mean(np.any(zstat > bnd, axis=1))


lo_c, hi_c = 1.5, 3.5
for _ in range(60):
    mid = (lo_c + hi_c) / 2
    lo_c, hi_c = (mid, hi_c) if crossing(mid) > c.ALPHA else (lo_c, mid)
cfin = hi_c
bnd = cfin / np.sqrt(t)
mc = np.sqrt(c.ALPHA * (1 - c.ALPHA) / npath)
print(f"\nOBF boundaries (one-sided alpha {c.ALPHA:.5f}): {np.round(bnd, 4)}; fixed-n z {c.Z_TOST:.4f}; "
      f"size {crossing(cfin):.5f} (MC se {mc:.5f})")
out["gs_bounds"] = bnd.tolist()


def gs_run(rho, sig, frac, m=0.10, nlook=(1000, 2000, 4000), reps=200_000, seed_label="x"):
    """Pass/fail/inconclusive and expected n of the 3-look TOST design."""
    g = make_rng(20261021, "wu0032-gs-power", seed_label)
    nd = np.array(nlook) * frac
    se = sig / np.sqrt(nd)
    # rho_hat at each look: cumulative mean of independent stage estimates
    stage_n = np.diff(np.r_[0, nd])
    stage = rho + g.standard_normal((reps, 3)) * sig / np.sqrt(stage_n)
    est = np.cumsum(stage * stage_n, axis=1) / nd
    decided = np.zeros(reps, bool)
    res = np.full(reps, "inc", dtype=object)
    used = np.full(reps, nlook[-1], float)
    for k in range(3):
        lo, hi = est[:, k] - bnd[k] * se[k], est[:, k] + bnd[k] * se[k]
        p = (~decided) & (lo > -m) & (hi < m)
        f = (~decided) & ((lo >= m) | (hi <= -m))
        res[p], res[f] = "pass", "fail"
        used[p | f] = nlook[k]
        decided |= p | f
    return {"pass": float(np.mean(res == "pass")), "fail": float(np.mean(res == "fail")),
            "E_n": float(used.mean())}


print("Group-sequential (looks 1000/2000/4000 total states), margin 0.1, rho = dev-pooled and 0")
for (system, part), (sig, frac) in SIG.items():
    for rho_name, rho in [("0", 0.0), ("dev-pooled", DEV_POOLED[(system, part)])]:
        r = gs_run(rho, sig, frac, seed_label=f"{system}{part}{rho_name}")
        fixed = c.pass_prob(rho, sig / np.sqrt(4000 * frac), c.Z_TOST, 0.10)
        out[f"gs|{system}|{part}|{rho_name}"] = r
        print(f"{system:9s} {part:8s} rho {rho_name:10s} pass {r['pass']:.3f} fail {r['fail']:.3f} "
              f"E[n] {r['E_n']:.0f} (fixed n=4000 TOST pass {fixed:.3f})")
json.dump(out, open("s4_power.json", "w"), indent=1)
