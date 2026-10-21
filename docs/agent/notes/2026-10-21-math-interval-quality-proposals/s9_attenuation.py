"""S9: attenuation of the H2a(ii) partial correlation by oracle Monte Carlo noise.

DEVELOPMENT (DEV-2 full). Exploratory. The oracle weight from M = 200 draws
and from the two 100-draw halves (A, B) stored in the dump. Classical
measurement error in the target gives r(M) = r_inf / sqrt(1 + kappa / M); from
q = mean(r_A, r_B) / r_200 one gets kappa = (1 - q^2) / (q^2/100 - 1/200) and
the attenuation at M: 1 / sqrt(1 + kappa / M). MBB (block 5, B 2000, scratch
seed make_rng(20261021, "wu0032-s9", system, part)) gives the 95% percentile
interval of q on the same resamples. Only parts with |r| well above its SE
are informative (interior, Lorenz-63 and Chua).
Usage: python s9_attenuation.py > s9.log
"""
import numpy as np
import common as c
from lpcstudy.data import make_rng

for system in c.SYSTEMS:
    d, da, db = c.load(c.DEV2, system), c.load(c.DEV2, system, "_A"), c.load(c.DEV2, system, "_B")
    print(system, "half_n_draws", d["z"]["core/half_n_draws"].tolist())
    for part in ("zero", "interior"):
        (z0, m0), (za, ma), (zb, mb) = c.design(d, part), c.design(da, part), c.design(db, part)
        cnt = c.mbb_counts(len(d["w"]), 2000, 5, make_rng(20261021, "wu0032-s9", system, part))
        r0 = c.pcorr_from_counts(z0, cnt * m0)
        ra = c.pcorr_from_counts(za, cnt * ma)
        rb = c.pcorr_from_counts(zb, cnt * mb)
        p0, pa, pb = (c.influence(z, m)[0] for z, m in ((z0, m0), (za, ma), (zb, mb)))
        q = (pa + pb) / 2 / p0
        qs = (ra + rb) / 2 / r0
        lo, hi = np.quantile(qs, [0.025, 0.975])
        kappa = (1 - q**2) / (q**2 / 100 - 1 / 200)
        att = 1 / np.sqrt(1 + kappa / 200) if kappa > 0 else float("nan")
        print(f"  {part:8s} r200 {p0:+.4f} rA {pa:+.4f} rB {pb:+.4f} q {q:.3f} 95% [{lo:.3f}, {hi:.3f}] "
              f"kappa {kappa:.1f} attenuation at M=200 {att:.3f}")
