"""S7: why the H3c interval is wide on Lorenz-63 and Chua; variance-reduction checks.

DEVELOPMENT (DEV-2 full, n = 1000). Exploratory, post hoc; not a verdict.
(a) reproduce the stored H3c ratio mean(A5)/mean(A4) from state_mse at H_ref;
(b) tail share: fraction of sum(A4) and of the bootstrap variance carried by
    the top 1% / 5% of states;
(c) conditional-expectation (Rao-Blackwell-type) version: replace each state's
    realized 4-draw squared error by mean_j V_i(w_ij), V from the 200-draw
    oracle moments and w_ij the rule's weight on evaluation draw j. This is a
    different estimand when weight and error share the draw's noise; the
    difference of means is reported;
(d) width of the stored-procedure interval (block 5, B 2000, 1 - 0.05/3) for
    each version, scratch seed make_rng(20261021, "wu0032-s7", ...).
Usage: python s7_h3c.py > s7.log
"""
import json

import numpy as np

import common as c
from lpcstudy.data import make_rng

out = {}
res = json.load(open(f"{c.DEV2}/results.json"))
for system in c.SYSTEMS:
    z = np.load(f"{c.DEV2}/states/{system}.npz")
    k = int(z["core/ref_index"])
    a5, a4 = z["core/state_mse/A5"][:, k], z["core/state_mse/A4"][:, k]
    ec, ep, cc = z["core/E_C"][:, k], z["core/E_P"][:, k], z["core/C"][:, k]
    ratio = a5.mean() / a4.mean()
    ref = res["systems"][system]["H3c"]["A5_over_A4_mse"]
    srt = np.sort(a4)[::-1]
    top1, top5 = srt[:10].sum() / srt.sum(), srt[:50].sum() / srt.sum()
    # influence of the ratio of means: (a5 - R a4) / mean(a4)
    infl = (a5 - ratio * a4) / a4.mean()
    si = np.sort(infl**2)[::-1]
    var_top1 = si[:10].sum() / si.sum()

    def v_of(w):
        return w**2 * ec[:, None] + (1 - w) ** 2 * ep[:, None] + 2 * w * (1 - w) * cc[:, None]

    # weight_href holds the rule's weight per evaluation draw (4) at H_ref
    w4, w5 = z["core/weight_href/A4"], z["core/weight_href/A5"]
    rb4, rb5 = v_of(w4).mean(1), v_of(w5).mean(1)
    n = len(a4)
    cnt = c.mbb_counts(n, 2000, 5, make_rng(20261021, "wu0032-s7", system))
    vals_real = (cnt @ a5) / (cnt @ a4)
    vals_rb = (cnt @ rb5) / (cnt @ rb4)
    ci_real, ci_rb = c.pct(vals_real, c.LEVEL), c.pct(vals_rb, c.LEVEL)
    # median of per-state log ratios (a different, robust estimand)
    lr = np.log(rb5 / rb4)
    out[system] = {
        "ratio_dump": ratio, "ratio_stored": ref, "top1pct_share_A4": top1, "top5pct_share_A4": top5,
        "top1pct_share_var": var_top1, "ci_realized": ci_real, "width_realized": ci_real[1] - ci_real[0],
        "ratio_rb": rb5.mean() / rb4.mean(), "ci_rb": ci_rb, "width_rb": ci_rb[1] - ci_rb[0],
        "mean_rb4_over_realized4": rb4.mean() / a4.mean(), "median_log_ratio_rb": float(np.median(lr)),
    }
    r = out[system]
    print(f"{system:9s} ratio {ratio:.4f} (stored {ref:.4f}) top1% share A4 {top1:.2f} top5% {top5:.2f} "
          f"top1% share of var {var_top1:.2f} | realized CI [{ci_real[0]:.3f}, {ci_real[1]:.3f}] W {r['width_realized']:.3f} "
          f"| RB ratio {r['ratio_rb']:.4f} CI [{ci_rb[0]:.3f}, {ci_rb[1]:.3f}] W {r['width_rb']:.3f} "
          f"| mean V(w)/realized (A4) {r['mean_rb4_over_realized4']:.3f} | median log ratio {r['median_log_ratio_rb']:+.4f}")
json.dump(out, open("s7_h3c.json", "w"), indent=1)
