"""S5: a decision-scale estimand for separation (candidate 5b), on stored dumps.

DEVELOPMENT (DEV-2 full, DEV-1 pilot). Exploratory, post hoc; not a verdict.

Estimand. V_i(w) = w^2 E_C + (1 - w)^2 E_P + 2 w (1 - w) C at H_ref (oracle
moments, M = 200). Two weight rules fitted by curvature-weighted least squares
(weights c_i = E_C + E_P - 2C, so that V_i(w) - V_i(w*) = c_i (w - w*)^2 for
interior w*), clipped to [0, 1], cross-fitted over 5 contiguous folds:
  S   : w on [1, Q]                (the seeds, as the H2a(ii) controls)
  S+L : w on [1, Q, L, L^2, L x1, L x2]   (seeds plus instability L = Lambda~)
G = mean V(w_S) / mean V(w_S+L) - 1 : the relative MSE cost of ignoring
instability once the seeds are known. Also the share of the seed rule's excess
over A* that instability removes: (V_S - V_SL) / (V_S - V*).
Interval: moving-block bootstrap (block 5, B = 2000) over test states, level
1 - 0.05/3, conditional on the cross-fitted predictions (as H3c conditions on
the fitted rules). Scratch seed make_rng(20261021, "wu0032-s5", system).
Usage: python s5_decision_estimand.py > s5.log
"""
import json

import numpy as np

import common as c
from lpcstudy.data import make_rng


def v_of(w, ec, ep, cc):
    return w**2 * ec + (1 - w) ** 2 * ep + 2 * w * (1 - w) * cc


def crossfit(x, w_star, curv, folds=5):
    n = len(w_star)
    pred = np.empty(n)
    edges = np.linspace(0, n, folds + 1).astype(int)
    sw = np.sqrt(np.maximum(curv, 0.0))
    for a, b in zip(edges[:-1], edges[1:]):
        train = np.r_[0:a, b:n]
        beta = np.linalg.lstsq(x[train] * sw[train, None], w_star[train] * sw[train], rcond=None)[0]
        pred[a:b] = x[a:b] @ beta
    return np.clip(pred, 0.0, 1.0)


out = {}
for run, tag in [(c.DEV2, "DEV-2 full"), (c.DEV1P, "DEV-1 pilot")]:
    for system in c.SYSTEMS:
        d = c.load(run, system)
        z, k = d["z"], d["k"]
        ec, ep, cc = z["core/E_C"][:, k], z["core/E_P"][:, k], z["core/C"][:, k]
        curv = ec + ep - 2 * cc
        w_star = d["w"]
        lam = d["lam"] - d["lam"].mean()
        q = d["q"]
        x_s = np.column_stack([np.ones(len(lam)), q])
        x_sl = np.column_stack([x_s, lam, lam**2, lam * q[:, 0], lam * q[:, 1]])
        w_s, w_sl = crossfit(x_s, w_star, curv), crossfit(x_sl, w_star, curv)
        vs, vsl, vstar = v_of(w_s, ec, ep, cc), v_of(w_sl, ec, ep, cc), v_of(w_star, ec, ep, cc)
        a4 = z["core/state_mse/A4"][:, k]
        n = len(vs)
        stat = lambda cnt: np.stack([(cnt @ vs) / (cnt @ vsl) - 1,
                                     (cnt @ (vs - vsl)) / (cnt @ (vs - vstar))], axis=1)
        point = stat(np.ones((1, n)))[0]
        cnt = c.mbb_counts(n, 2000, 5, make_rng(20261021, "wu0032-s5", system, tag))
        vals = stat(cnt)
        g_ci = c.pct(vals[:, 0], c.LEVEL)
        sh_ci = c.pct(vals[:, 1], c.LEVEL)
        row = {"n": n, "G": float(point[0]), "G_ci": g_ci, "G_ci_width": g_ci[1] - g_ci[0],
               "share_removed": float(point[1]), "share_ci": sh_ci,
               "mean_V_seed": float(vs.mean()), "mean_V_seed_lambda": float(vsl.mean()),
               "mean_V_star": float(vstar.mean()), "mean_A4_realized": float(a4.mean())}
        out[f"{tag}|{system}"] = row
        print(f"{tag:12s} {system:9s} n {n} G {row['G']:+.4f} CI [{g_ci[0]:+.4f}, {g_ci[1]:+.4f}] "
              f"share {row['share_removed']:+.3f} CI [{sh_ci[0]:+.3f}, {sh_ci[1]:+.3f}] "
              f"V_S {row['mean_V_seed']:.5f} V_SL {row['mean_V_seed_lambda']:.5f} V* {row['mean_V_star']:.5f} A4 {row['mean_A4_realized']:.5f}")
json.dump(out, open("s5_decision_estimand.json", "w"), indent=1)
