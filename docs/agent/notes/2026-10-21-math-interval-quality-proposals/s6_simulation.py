"""S6: size and pass probability of candidate H2a(ii) procedures, by simulation.

Synthetic data only (no seed of the study): the C7 design of the WU-0006
harness (tests/slow/wu0006_harness.py: seeds AR(1) 2-d; target = 0.5 s0 -
0.3 s1^2 + e0; growth = 0.4 s1 + 0.2 s0 s1 + e1; (e0, e1) AR(1) with
contemporaneous correlation rho), so the partial correlation given the
quadratic controls is exactly rho. Procedures (each on the same data):
  P0 current : moving-block percentile, block 5, two-sided 1 - alpha (z 2.394)
  P1 TOST    : the same resamples, two-sided 1 - 2 alpha (one-sided alpha each)
  P2 HAC-TOST: rho_hat +- 2.128 x Newey-West(5) SE of the influence function
  P3 Fisher  : tanh(atanh(rho_hat) +- 2.128 / sqrt(n - 8)) (iid normal theory)
alpha = 0.05/3. "pass" = interval inside (-0.1, 0.1). Truth 0.1 (edge): pass
rate is the size of the pass claim; truth 0: pass rate is the power.
B = 1000 resamples (the endpoint MC error at B = 1000 is a small, symmetric
noise; production uses 2000). Randomness: make_rng(20261021, "wu0032-s6", ...).
Monte Carlo SE of a rate p over R replications: sqrt(p (1 - p) / R).
Usage: python s6_simulation.py > s6.log
"""
import json
import sys

import numpy as np

import common as c
from lpcstudy.data import make_rng

R = int(sys.argv[1]) if len(sys.argv) > 1 else 4000
B, BLOCK = 1000, 5


def ar1(rng, n, phi, corr):
    cov = np.array([[1.0, corr], [corr, 1.0]])
    e = rng.multivariate_normal([0, 0], cov, size=n)
    x = np.empty_like(e)
    x[0] = e[0]
    s = np.sqrt(1 - phi**2)
    for t in range(1, n):
        x[t] = phi * x[t - 1] + s * e[t]
    return x


def counts_fast(rng, n, b, block):
    k = -(-n // block)
    starts = rng.integers(0, n - block + 1, size=(b, k))
    idx = (starts[:, :, None] + np.arange(block)).reshape(b, -1)[:, :n]
    flat = (idx + n * np.arange(b)[:, None]).ravel()
    return np.bincount(flat, minlength=b * n).reshape(b, n).astype(float)


def one(rng, n, phi, rho):
    seeds = ar1(rng, n, phi, 0.0)
    noise = ar1(rng, n, phi, rho)
    target = 0.5 * seeds[:, 0] - 0.3 * seeds[:, 1] ** 2 + noise[:, 0]
    growth = 0.4 * seeds[:, 1] + 0.2 * seeds[:, 0] * seeds[:, 1] + noise[:, 1]
    q = c.quadratic_controls(seeds)
    zrows = np.column_stack([np.ones(n), q, target, growth])
    mask = np.ones(n, bool)
    r, inf = c.influence(zrows, mask)
    vals = c.pcorr_from_counts(zrows, counts_fast(rng, n, B, BLOCK))
    out = {}
    out["P0"] = c.pct(vals, c.LEVEL)
    out["P1"] = c.pct(vals, 1 - 2 * c.ALPHA)
    se = c.hac_se(inf, 5)
    out["P2"] = (r - c.Z_TOST * se, r + c.Z_TOST * se)
    zf = np.arctanh(r)
    out["P3"] = (np.tanh(zf - c.Z_TOST / np.sqrt(n - 8)), np.tanh(zf + c.Z_TOST / np.sqrt(n - 8)))
    return r, out


configs = [(1000, 0.0, 0.1), (1000, 0.0, 0.0), (1000, 0.3, 0.1), (1000, 0.3, 0.0),
           (4000, 0.0, 0.1), (4000, 0.0, 0.0)]
res = {}
for n, phi, rho in configs:
    rng = make_rng(20261021, "wu0032-s6", n, phi, rho)
    reps = R if n == 1000 else R // 4
    passes = {p: 0 for p in ("P0", "P1", "P2", "P3")}
    cover_hi = {p: 0 for p in passes}  # upper bound above the truth (one-sided coverage)
    widths = {p: [] for p in passes}
    for _ in range(reps):
        r, iv = one(rng, n, phi, rho)
        for p, (lo, hi) in iv.items():
            passes[p] += (lo > -0.1) and (hi < 0.1)
            cover_hi[p] += hi > rho
            widths[p].append(hi - lo)
    row = {}
    for p in passes:
        rate = passes[p] / reps
        row[p] = {"pass": rate, "pass_mcse": float(np.sqrt(max(rate * (1 - rate), 1e-12) / reps)),
                  "upper_miss": 1 - cover_hi[p] / reps, "mean_width": float(np.mean(widths[p]))}
    res[f"n{n}|phi{phi}|rho{rho}"] = {"reps": reps, **row}
    print(f"n {n} phi {phi} rho {rho} R {reps}: " + " | ".join(
        f"{p} pass {v['pass']:.4f}+-{v['pass_mcse']:.4f} upper-miss {v['upper_miss']:.4f} W {v['mean_width']:.4f}"
        for p, v in row.items()), flush=True)
json.dump(res, open("s6_simulation.json", "w"), indent=1)
