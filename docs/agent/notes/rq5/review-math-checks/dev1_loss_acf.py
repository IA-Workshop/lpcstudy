"""DEVELOPMENT (DEV-1): lag autocorrelation of per-origin h=30 losses on the
test split and block-length sensitivity of a ratio bootstrap (A4 blend / CP as
a stand-in for Q). Usage: python dev1_loss_acf.py <states-dir of the DEV-1 full dump>."""
import sys
import numpy as np
root = sys.argv[1]
for s in ("lorenz63", "rossler", "chua"):
    z = np.load(f"{root}/{s}.npz")
    ce = z["split/test/cp_err_full"][:, :, 29]; pe = z["split/test/plp_err_full"][:, :, 29]
    w = z["split/test/a4_weight"][:, :, 0]
    a = ((w * ce + (1 - w) * pe) ** 2).mean(1); c = (ce ** 2).mean(1)
    for name, x in (("a", a), ("a-c", a - c), ("log a", np.log(a))):
        x = x - x.mean(); ac = [np.dot(x[:-l], x[l:]) / np.dot(x, x) for l in range(1, 11)]
        print(s, name, " ".join(f"{v:+.2f}" for v in ac))
    rng = np.random.default_rng(0); n = len(a)
    for blk in (1, 5, 10, 20, 40):
        nb = n // blk; st = rng.integers(0, n - blk + 1, (4000, nb))
        idx = (st[:, :, None] + np.arange(blk)).reshape(4000, -1)
        print("  block", blk, "SD(Q*)=%.4f" % (a[idx].sum(1) / c[idx].sum(1)).std())
