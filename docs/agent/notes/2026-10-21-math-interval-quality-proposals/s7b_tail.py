"""S7b: Hill tail-index estimates of the per-state H3c losses (DEVELOPMENT, DEV-2 full).

Hill estimator on the k largest values, k in {20, 50, 100}; alpha < 2 means an
infinite variance, where the normal theory of a mean (and the plain bootstrap
of a mean) does not hold. Also the per-state influence of the ratio of means.
Usage: python s7b_tail.py > s7b.log
"""
import numpy as np
import common as c


def hill(x, k):
    s = np.sort(np.abs(x))[::-1]
    return float(1 / np.mean(np.log(s[:k] / s[k])))


for system in c.SYSTEMS:
    z = np.load(f"{c.DEV2}/states/{system}.npz")
    k = int(z["core/ref_index"])
    a5, a4 = z["core/state_mse/A5"][:, k], z["core/state_mse/A4"][:, k]
    infl = a5 - (a5.mean() / a4.mean()) * a4
    print(system, "Hill alpha A4", [round(hill(a4, kk), 2) for kk in (20, 50, 100)],
          "A5", [round(hill(a5, kk), 2) for kk in (20, 50, 100)],
          "influence", [round(hill(infl, kk), 2) for kk in (20, 50, 100)])
