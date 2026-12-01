"""Pre-freeze check 2: t5a.q_bootstrap against an independent implementation.

(a) Re-implementation from the definition (seed-stratified moving blocks of 5,
    blocks of [start, start + 5), start ~ U{0..n-5}, ceil(n/5) blocks cut to n,
    same rows for A and B, seeds served in order from one generator built with
    the frozen labels). Reference written here from the spec text, not from
    statistics.py. Q* must agree to 1e-12 relative (only float summation order
    differs).
(b) Moving-block inclusion frequencies: the expected count of position i in
    one resample is n_blocks * #{starts covering i} / (n - b + 1). Compared with
    the average over B = 10000 resamples; tolerance 5 Monte Carlo SE.
(c) Bound / p duality at B = 10000: count datasets on which
    (U95 < 1.20) != (p < 0.05), over 200 synthetic datasets near the margin.
(d) Monte Carlo error of U95 at B = 10000: SD of U95 over 30 independent
    streams against endpoint_mc_error.
Synthetic data only, CPU, about 1 min.
"""

from __future__ import annotations

import numpy as np

from lpcstudy.data import make_rng
from lpcstudy.rq5 import t5a
from lpcstudy.statistics import block_resample_indices, endpoint_mc_error

S, N, BLOCK = 5, 1000, 5


def synthetic(seed: int, scale: float) -> tuple[list, list]:
    rng = np.random.default_rng(seed)
    z = rng.standard_normal((3, S, N))
    # AR(1)-like smoothing over states so blocks matter
    for t in range(1, N):
        z[:, :, t] = 0.4 * z[:, :, t - 1] + np.sqrt(1 - 0.16) * z[:, :, t]
    b = np.minimum(np.exp(1.2 * z[1]), 100.0)
    a = np.minimum(np.exp(1.2 * (0.7 * z[1] + 0.714 * z[0])) * scale, 100.0)
    return list(a), list(b)


def reference_qstar(a, b, seed, system, B):
    rng = make_rng(seed, "rq5", "t5a", "q-boot", system)
    tot = np.zeros((B, 2))
    for s in range(len(a)):
        n = len(a[s])
        nb = -(-n // BLOCK)
        for r in range(B):
            starts = rng.integers(0, n - BLOCK + 1, nb)
            idx = np.concatenate([np.arange(st, st + BLOCK) for st in starts])[:n]
            tot[r, 0] += a[s][idx].sum()
            tot[r, 1] += b[s][idx].sum()
    return tot[:, 0] / tot[:, 1]


def check_a() -> float:
    a, b = synthetic(1, 1.0)
    rec, qstar = t5a.q_bootstrap(a, b, 123, "lorenz63", "DEV-1", n_resamples=500)
    ref = reference_qstar(a, b, 123, "lorenz63", 500)
    return float(np.max(np.abs(qstar - ref) / ref))


def check_b() -> float:
    B = 10000
    counts = np.zeros(N)
    for idx in block_resample_indices(N, B, BLOCK, np.random.default_rng(5)):
        counts += np.bincount(idx, minlength=N)
    mean = counts / B
    i = np.arange(N)
    cover = np.minimum.reduce([i + 1, np.full(N, BLOCK), N - i, np.full(N, N - BLOCK + 1)])
    nb = N // BLOCK
    expected = nb * cover / (N - BLOCK + 1)
    p = cover / (N - BLOCK + 1)
    se = np.sqrt(nb * p * (1 - p) / B)
    return float(np.max(np.abs(mean - expected) / se)), expected[0], expected[N // 2]


def check_c() -> tuple[int, int]:
    disagree = near = 0
    for k in range(200):
        scale = 1.0 + 0.004 * (k % 50)  # Q from about 0.97 up past 1.2 region
        a, b = synthetic(1000 + k, scale * 1.18 / 1.0)
        rec, _ = t5a.q_bootstrap(a, b, 77, "chua", "DEV-1", n_resamples=10000)
        disagree += int(rec.bound_p_disagree)
        near += int(abs(rec.upper_bound - 1.2) < 0.02)
    return disagree, near


def check_d() -> tuple[float, float]:
    a, b = synthetic(9, 1.05)
    uppers, mcs = [], []
    for k in range(30):
        rec, qstar = t5a.q_bootstrap(
            a, b, 4242, "rossler", "DEV-1", n_resamples=10000, stream_extra=("mc", k)
        )
        uppers.append(rec.u95)
        mcs.append(endpoint_mc_error(qstar, 0.90)[1])
    return float(np.std(uppers, ddof=1)), float(np.median(mcs))


if __name__ == "__main__":
    print("(a) max relative |Q*_code - Q*_reference| =", check_a())
    z, e0, emid = check_b()
    print(f"(b) inclusion: max |mean - expected| / SE = {z:.2f};"
          f" expected count at i=0: {e0:.4f}, at middle: {emid:.4f}")
    d, near = check_c()
    print(f"(c) bound/p disagreements: {d} of 200 datasets ({near} with |U95 - 1.2| < 0.02)")
    sd, mc = check_d()
    print(f"(d) SD of U95 over 30 streams = {sd:.5f}; median endpoint_mc_error = {mc:.5f}")
