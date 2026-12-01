"""Pre-freeze check 4: shift.jackknife_se and the AM-36 SE-ratio band.

(a) Independent reference: from raw draws (M = 800 per state, 8 groups of 100,
    common random numbers across the two conditions), delete group g from the
    raw draws, recompute E_C, E_P, C from scratch, w* = clip((E_P - C) /
    (E_C + E_P - 2C), 0, 1) per condition, dw_(-g); SE_J = sqrt((G-1)/G *
    sum (dw_(-g) - mean)^2). Compare with shift.jackknife_se on the group
    moments. Tolerance 1e-12 absolute (only summation order differs).
(b) Calibration on interior states: RMS SE_J / SD(dw) over R = 400
    replications (the earlier jackknife_clip.py did the single-condition
    case; this is the paired dw*).
(c) AM-36: median over states of SE_J(M=400, groups 1-4) / SE_J(M=800); the
    band is [1.2, 1.7] around sqrt(2). Reports the per-state spread of the
    ratio, which drives how often the band check fires by chance.
Synthetic Gaussian errors. CPU, < 1 min.
"""

from __future__ import annotations

import numpy as np

from lpcstudy.rq5 import shift

M, G = 800, 8


def wstar(ec, ep, c):
    return np.clip((ep - c) / (ec + ep - 2 * c), 0, 1)


def draws(rng, n, u_base, u_mod, corr_cond=0.8):
    """Errors (n, M, 2 conditions, 2 methods) with interior weights near u."""
    out = np.empty((n, M, 2, 2))
    common = rng.standard_normal((n, M, 2))
    for k, u in enumerate((u_base, u_mod)):
        cc = 0.3
        ep_var = (cc + u * (1 - 2 * cc)) / (1 - u)
        chol = np.linalg.cholesky(np.array([[1.0, cc], [cc, ep_var]]))
        own = rng.standard_normal((n, M, 2))
        z = corr_cond * common + np.sqrt(1 - corr_cond**2) * own
        out[:, :, k, :] = z @ chol.T
    return out


def group_moments(e, k, groups=G):
    ec, ep = e[:, :, k, 0], e[:, :, k, 1]
    n = e.shape[0]
    shape = (n, groups, -1)
    return shift.PairMoments(
        (ec**2).reshape(shape).mean(2), (ep**2).reshape(shape).mean(2),
        (ec * ep).reshape(shape).mean(2),
    )


def reference_se(e):
    n = e.shape[0]
    size = M // G
    loo = np.empty((n, G))
    for g in range(G):
        keep = np.ones(M, bool)
        keep[g * size:(g + 1) * size] = False
        w = []
        for k in range(2):
            ec, ep = e[:, keep, k, 0], e[:, keep, k, 1]
            w.append(wstar((ec**2).mean(1), (ep**2).mean(1), (ec * ep).mean(1)))
        loo[:, g] = w[1] - w[0]
    return np.sqrt((G - 1) / G * ((loo - loo.mean(1, keepdims=True)) ** 2).sum(1))


if __name__ == "__main__":
    rng = np.random.default_rng(31)
    e = draws(rng, 50, 0.45, 0.55)
    code = shift.jackknife_se(group_moments(e, 0), group_moments(e, 1))
    ref = reference_se(e)
    print(f"(a) max |SE_code - SE_ref| = {np.max(np.abs(code - ref)):.2e}")

    R = 400
    est, ses, ratios = [], [], []
    for _ in range(R):
        e = draws(rng, 1, 0.45, 0.55)
        b, m = group_moments(e, 0), group_moments(e, 1)
        t = shift.shift_targets(shift.combine_moments(b), shift.combine_moments(m))
        est.append(t.delta_w[0])
        full = shift.jackknife_se(b, m)[0]
        half = shift.jackknife_se(shift._first(b, 4), shift._first(m, 4))[0]
        ses.append(full)
        ratios.append(half / full)
    est, ses, ratios = map(np.asarray, (est, ses, ratios))
    print(f"(b) interior, paired dw*: RMS SE_J / SD(dw) = {np.sqrt(np.mean(ses**2)) / est.std(ddof=1):.3f}")
    # Each "state" here is one replication; the band check uses the median over states.
    print(f"(c) SE ratio M=400/M=800: median {np.median(ratios):.3f}, RMS {np.sqrt(np.mean(ratios**2)):.3f},"
          f" 10-90 % range [{np.quantile(ratios, 0.1):.2f}, {np.quantile(ratios, 0.9):.2f}]")
    # Median over 200 states, repeated, to see how often the band would fire on a clean case.
    fires = 0
    for rep in range(50):
        sub = rng.choice(ratios, 200, replace=True)
        med, rms = np.median(sub), np.sqrt(np.mean(sub**2))
        fires += int(not (1.2 <= med <= 1.7 and 1.2 <= rms <= 1.7))
    print(f"    band [1.2, 1.7] fires in {fires}/50 resampled sets of 200 interior states")
