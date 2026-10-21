"""S3: between-seed spread against the bootstrap SE, and a pooled-over-seeds
interval, for the primaries; DEVELOPMENT (DEV-1, DEV-2, DEV-3, DEV-4 full runs).

Exploratory, post hoc. Reads stored results.json only. SE of a stored interval
is (upper - lower) / (2 z), z = 2.394 (level 1 - 0.05/3, normal approximation).
Pooled: inverse-variance mean over the four seeds (fixed effect), with Cochran's
Q; a random-effects (DerSimonian-Laird) interval is printed beside it.
Usage: python s3_seeds.py > s3.log
"""
import json

import numpy as np
from scipy import stats

import common as c

RUNS = {
    "DEV-1": "/home/brianm/projects/physics/chaos/lpcstudy-wt/run/ens-3dec086/runs/dev/ens-DEV-1/full",
    "DEV-2": c.DEV2,
    "DEV-3": "/home/brianm/projects/physics/chaos/lpcstudy-wt/run/ens-3dec086/runs/dev/ens-DEV-3/full",
    "DEV-4": "/home/brianm/projects/physics/chaos/lpcstudy-wt/run/ens-3dec086/runs/dev/ens-DEV-4/full",
}
PARTS = {
    "H2a(ii) zero": (lambda s: s["H2a"]["part_ii"]["zero"]["partial_corr"], lambda s: s["H2a"]["part_ii"]["zero"]["ci"]),
    "H2a(ii) interior": (lambda s: s["H2a"]["part_ii"]["interior"]["partial_corr"], lambda s: s["H2a"]["part_ii"]["interior"]["ci"]),
    "H2b(i) noise": (lambda s: s["H2b"]["noise"]["mean_state_spearman"], lambda s: s["H2b"]["noise"]["ci"]),
    "H2b(ii) library": (lambda s: s["H2b"]["library_change"]["mean_change"], lambda s: s["H2b"]["library_change"]["ci"]),
    "H3c ratio": (lambda s: s["H3c"]["A5_over_A4_mse"], lambda s: s["H3c"]["ci"]),
}
import sys
# optional argument: comma-separated seed ids (e.g. DEV-1,DEV-3,DEV-4 = the freeze-1 code runs of 3dec086;
# DEV-2 is the R5 run at 6f1a8c8, an earlier code version)
if len(sys.argv) > 1:
    RUNS = {k: RUNS[k] for k in sys.argv[1].split(",")}
TAG = "" if len(sys.argv) == 1 else "_" + sys.argv[1].replace(",", "_")
data = {k: json.load(open(f"{v}/results.json")) for k, v in RUNS.items()}
for k, d in data.items():
    assert d["provenance"]["seed_id"] == k and d["config"]["bootstrap_resamples"] == 2000
out, pooled_var_ratio = {}, {}
for part, (get_est, get_ci) in PARTS.items():
    num = den = dof = 0.0
    for system in c.SYSTEMS:
        est = np.array([get_est(data[k]["systems"][system]) for k in RUNS])
        ci = np.array([get_ci(data[k]["systems"][system]) for k in RUNS])
        se = (ci[:, 1] - ci[:, 0]) / (2 * c.Z_TWO)
        sd_between = float(np.std(est, ddof=1))
        rms_se = float(np.sqrt(np.mean(se**2)))
        w = 1 / se**2
        mean = float(np.sum(w * est) / np.sum(w))
        se_pool = float(1 / np.sqrt(np.sum(w)))
        q = float(np.sum(w * (est - mean) ** 2))
        kdf = len(est) - 1
        tau2 = max(0.0, (q - kdf) / (np.sum(w) - np.sum(w**2) / np.sum(w)))
        wr = 1 / (se**2 + tau2)
        mean_re = float(np.sum(wr * est) / np.sum(wr))
        se_re = float(1 / np.sqrt(np.sum(wr)))
        out[f"{part}|{system}"] = {
            "estimates": est.tolist(), "se": se.tolist(), "sd_between": sd_between,
            "rms_boot_se": rms_se, "ratio_sd_over_se": sd_between / rms_se,
            "pooled_fixed": [mean, mean - c.Z_TWO * se_pool, mean + c.Z_TWO * se_pool],
            "Q": q, "Q_df": kdf, "Q_p": float(stats.chi2.sf(q, kdf)), "tau": float(np.sqrt(tau2)),
            "pooled_random": [mean_re, mean_re - c.Z_TWO * se_re, mean_re + c.Z_TWO * se_re],
        }
        num += kdf * sd_between**2
        den += kdf * rms_se**2
        dof += kdf
    ratio = num / den
    lo, hi = dof / stats.chi2.ppf(0.975, dof), dof / stats.chi2.ppf(0.025, dof)
    pooled_var_ratio[part] = {"var_ratio": ratio, "sd_ratio": ratio**0.5,
                              "sd_ratio_95": [(ratio * lo) ** 0.5, (ratio * hi) ** 0.5], "dof": dof}
json.dump({"by_part": out, "pooled_ratio": pooled_var_ratio}, open(f"s3_seeds{TAG}.json", "w"), indent=1)
for k, r in out.items():
    print(f"{k:28s} est {np.round(r['estimates'], 4)} se {np.round(r['se'], 4)} "
          f"sd_b {r['sd_between']:.4f} rms_se {r['rms_boot_se']:.4f} ratio {r['ratio_sd_over_se']:.2f} "
          f"Q {r['Q']:.2f} (p {r['Q_p']:.2f}) tau {r['tau']:.4f}")
    print(f"{'':28s} pooled fixed {np.round(r['pooled_fixed'], 4)} random {np.round(r['pooled_random'], 4)}")
for k, r in pooled_var_ratio.items():
    print(f"{k:20s} SD(between seeds)/SE(bootstrap) pooled over systems: {r['sd_ratio']:.2f} "
          f"95% [{r['sd_ratio_95'][0]:.2f}, {r['sd_ratio_95'][1]:.2f}] ({r['dof']:.0f} df)")
