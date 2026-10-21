"""S2: interval width of H2a(ii) under alternative procedures, on stored dumps.

DEVELOPMENT (DEV-2 full, n = 1000; DEV-1 pilot, n = 500). Exploratory, post hoc.
Bootstrap randomness for the alternatives: make_rng(20261021, "wu0032", ...)
(scratch seed). The production interval is reproduced with the run's own seed
as a check of the fast moment-matrix bootstrap.
Usage: python s2_widths.py > s2.log
"""
import json

import numpy as np
from scipy import stats

import common as c
from lpcstudy.data import make_rng

B = 2000
out = {}
for run, tag in [(c.DEV2, "DEV-2 full"), (c.DEV1P, "DEV-1 pilot")]:
    res = json.load(open(f"{run}/results.json"))
    seed = res["config"]["seed"]
    for system in c.SYSTEMS:
        d = c.load(run, system)
        n = len(d["w"])
        # (0) check: production resamples, fast statistic
        b_run = res["config"]["bootstrap_resamples"]  # 2000 full, 500 pilot
        counts = c.mbb_counts(n, b_run, 5, make_rng(seed, system, "h2a-two-part"))
        for part in ("zero", "interior"):
            zrows, mask = c.design(d, part)
            vals = c.pcorr_from_counts(zrows, counts * mask)
            lo, hi = c.pct(vals, c.LEVEL)
            ref = res["systems"][system]["H2a"]["part_ii"][part]
            chk = max(abs(lo - ref["ci"][0]), abs(hi - ref["ci"][1]))
            r, inf = c.influence(zrows, mask)
            nd = int(mask.sum())
            row = {"n": nd, "r": r, "r_ref": ref["partial_corr"],
                   "prod_ci": ref["ci"], "fast_check_maxdiff": chk,
                   "prod_width": hi - lo, "boot_sd_b5": float(np.std(vals, ddof=1))}
            # (1) block length and level (scratch seed, same seed for every block)
            for block in (1, 2, 5, 10, 20, 40):
                cts = c.mbb_counts(n, B, block, make_rng(20261021, "wu0032", system, part, block))
                v = c.pcorr_from_counts(zrows, cts * mask)
                l2, h2 = c.pct(v, c.LEVEL)
                l1, h1 = c.pct(v, 1 - 2 * c.ALPHA)
                row[f"b{block}"] = {"sd": float(np.std(v, ddof=1)),
                                    "width_two_sided": h2 - l2,
                                    "width_tost": h1 - l1,
                                    "ci_two_sided": [l2, h2], "ci_tost": [l1, h1]}
                if block == 5:
                    # bias-corrected percentile (BC)
                    z0 = stats.norm.ppf(np.mean(v < r))
                    a = (1 - c.LEVEL) / 2
                    qlo = stats.norm.cdf(2 * z0 + stats.norm.ppf(a))
                    qhi = stats.norm.cdf(2 * z0 + stats.norm.ppf(1 - a))
                    row["bc_b5"] = {"z0": float(z0),
                                    "ci": [float(np.quantile(v, qlo)), float(np.quantile(v, qhi))]}
            # (2) analytic standard errors
            p = 5
            row["se_fisher_iid"] = float((1 - r**2) / np.sqrt(nd - p - 3))
            row["se_if_iid"] = float(np.std(inf, ddof=1) / np.sqrt(nd))
            # HAC on the time-ordered domain series (zero-filled keeps the time gaps)
            full = np.zeros(n)
            full[mask] = inf - inf.mean()
            row["se_if_hac5"] = c.hac_se(full, 5) * n / nd
            row["se_if_hac10"] = c.hac_se(full, 10) * n / nd
            row["acf_if_1_5"] = c.acf(full, 5)
            row["kappa_boot_over_fisher"] = row["b5"]["sd"] / row["se_fisher_iid"]
            row["sigma1_boot"] = row["b5"]["sd"] * np.sqrt(nd)
            row["width_coef_prod"] = row["prod_width"] * np.sqrt(n)  # per sqrt(total n)
            # (3) oracle Monte Carlo: two 100-draw halves of the M = 200 draws
            da, db = c.load(run, system, "_A"), c.load(run, system, "_B")
            za, ma = c.design(da, part)
            zb, mb = c.design(db, part)
            ra, _ = c.influence(za, ma)
            rb, _ = c.influence(zb, mb)
            if part == "zero":
                ta, tb = za[:, -2], zb[:, -2]
                agree = float(np.mean(ta == tb))
                rel_half = float(np.corrcoef(ta, tb)[0, 1])
            else:
                both = ma & mb
                agree = float(np.mean(ma == mb))
                rel_half = float(np.corrcoef(za[both, -2], zb[both, -2])[0, 1])
            rel_full = 2 * rel_half / (1 + rel_half)  # Spearman-Brown to M = 200
            rel_50 = (0.5 * rel_half) / (1 + (0.5 - 1) * rel_half)  # k = M/100 = 0.5
            row["oracle"] = {"r_half_A": ra, "r_half_B": rb, "target_agreement_AB": agree,
                             "reliability_half_M100": rel_half,
                             "reliability_M200_spearman_brown": rel_full,
                             "reliability_M50_spearman_brown": rel_50,
                             "attenuation_sqrt_rel_M200": float(np.sqrt(rel_full))}
            out[f"{tag}|{system}|{part}"] = row
        # (4) contiguous sub-samples (DEV-2 only): width scaling
        if tag == "DEV-2 full":
            for part in ("zero", "interior"):
                zrows, mask = c.design(d, part)
                scal = {}
                for m in (250, 500, 1000):
                    ws, ses = [], []
                    for s0 in range(0, n, m):
                        sl = slice(s0, s0 + m)
                        cts = c.mbb_counts(m, B, 5, make_rng(20261021, "wu0032-sub", system, part, m, s0))
                        v = c.pcorr_from_counts(zrows[sl], cts * mask[sl])
                        l2, h2 = c.pct(v, c.LEVEL)
                        ws.append(h2 - l2)
                    scal[m] = {"mean_width": float(np.mean(ws)), "k": len(ws),
                               "width_x_sqrt_m": float(np.mean(ws) * np.sqrt(m))}
                out[f"{tag}|{system}|{part}"]["subsample_scaling"] = scal
            # (5) correlation of the two parts across resamples (joint pass)
            z0r, m0 = c.design(d, "zero")
            z1r, m1 = c.design(d, "interior")
            v0 = c.pcorr_from_counts(z0r, counts * m0)
            v1 = c.pcorr_from_counts(z1r, counts * m1)
            out[f"{tag}|{system}|zero"]["corr_parts_boot"] = float(np.corrcoef(v0, v1)[0, 1])

json.dump(out, open("s2_widths.json", "w"), indent=1)
for k, row in out.items():
    print(k, "n", row["n"], "r %.4f" % row["r"], "(ref %.4f)" % row["r_ref"],
          "fastchk %.1e" % row["fast_check_maxdiff"], "prodW %.4f" % row["prod_width"],
          "W*sqrt(N) %.3f" % row["width_coef_prod"])
    print("   sd by block:", {b: round(row[f"b{b}"]["sd"], 4) for b in (1, 2, 5, 10, 20, 40)},
          "fisher %.4f ifiid %.4f hac5 %.4f hac10 %.4f" % (row["se_fisher_iid"], row["se_if_iid"], row["se_if_hac5"], row["se_if_hac10"]))
    print("   width two-sided b5 %.4f tost b5 %.4f; BC ci %s z0 %.3f" % (
        row["b5"]["width_two_sided"], row["b5"]["width_tost"],
        [round(x, 4) for x in row["bc_b5"]["ci"]], row["bc_b5"]["z0"]))
    print("   acf IF", [round(x, 3) for x in row["acf_if_1_5"]], "kappa %.3f sigma1 %.3f" % (row["kappa_boot_over_fisher"], row["sigma1_boot"]))
    print("   oracle", {kk: round(vv, 4) for kk, vv in row["oracle"].items()})
    if "subsample_scaling" in row:
        print("   scaling", row["subsample_scaling"])
    if "corr_parts_boot" in row:
        print("   corr(zero, interior) over resamples %.3f" % row["corr_parts_boot"])
