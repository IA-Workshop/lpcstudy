"""S1: reproduce the DEV-2 H2a(ii) results from the stored state dump.

DEVELOPMENT (DEV-2). Reads states/<system>.npz of the DEV-2 full run and
calls the run's own h2a_part_ii (code tree r1-c9bb981) with the run's seed.
Usage: python s1_reproduce.py <run_dir> <code_dir>
"""
import json, sys
import numpy as np
run, code = sys.argv[1], sys.argv[2]
sys.path.insert(0, code)
from lpcstudy.analysis import h2a_part_ii
from lpcstudy.data import make_rng
res = json.load(open(f"{run}/results.json"))
seed = res["config"]["seed"]
for system in ["lorenz63", "rossler", "chua"]:
    z = np.load(f"{run}/states/{system}.npz")
    k = int(z["core/ref_index"])
    w = z["core/w_star"][:, k]
    lam = 30.0 * z["core/Lambda_bar"]
    seeds = np.column_stack([np.log(z["core/eps_s"] / 0.01), np.log(z["core/delta"] / 0.01)])
    out = h2a_part_ii(w, lam, seeds, n_resamples=2000, block=5,
                      seed=make_rng(seed, system, "h2a-two-part"))
    ref = res["systems"][system]["H2a"]["part_ii"]
    for part in out["part_ii"]:
        a, b = out["part_ii"][part], ref[part]
        print(system, part, "point", a["partial_corr"], b["partial_corr"],
              "ci", a["ci"], b["ci"], "equal", a["ci"] == b["ci"] and a["partial_corr"] == b["partial_corr"])
