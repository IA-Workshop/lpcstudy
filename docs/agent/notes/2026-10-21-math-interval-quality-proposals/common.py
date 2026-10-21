"""Shared helpers for the interval-quality study (WU-0032; DEVELOPMENT data only).

Exploratory, post hoc. Nothing here is a verdict. Reads stored state dumps
(schema lpcstudy.states/2) and stored results.json files only.

Fast partial correlation: for an index multiset with counts c_i, the moment
matrix S = sum c_i z_i z_i^T with z = [1, Q, t, v] gives the partial
correlation of t and v given [1, Q] as -P_tv / sqrt(P_tt P_vv), P = S^-1
(the 2x2 block of P is the inverse of the Schur complement, i.e. of the
residual cross-product matrix of (t, v) after the least-squares fit on
[1, Q]). Verified against the production partial_correlation in s2.
"""
from __future__ import annotations

import sys

import numpy as np
from scipy import stats

CODE = "/home/brianm/projects/physics/chaos/lpcstudy-wt/run/r1-c9bb981"
if CODE not in sys.path:
    sys.path.insert(0, CODE)
from lpcstudy.analysis import quadratic_controls  # noqa: E402
from lpcstudy.statistics import block_resample_indices  # noqa: E402

RHO = 0.01
LT = 30
ALPHA = 0.05 / 3
LEVEL = 1 - ALPHA
Z_TWO = stats.norm.ppf(1 - ALPHA / 2)  # 2.394, current rule
Z_TOST = stats.norm.ppf(1 - ALPHA)  # 2.128, TOST at alpha = 0.05/3
SYSTEMS = ("lorenz63", "rossler", "chua")
DEV2 = "/home/brianm/projects/physics/chaos/lpcstudy-wt/run/r1-c9bb981/runs/r5-gpu-dev2/full"
DEV1P = "/home/brianm/projects/physics/chaos/lpcstudy-wt/run/r1-c9bb981/runs/r1-gpu-dev1/pilot"


def load(run: str, system: str, which: str = "") -> dict:
    """Arrays of H2a(ii) at H_ref; ``which`` in {"", "_A", "_B"} picks the
    oracle weight from all 200 draws or from one 100-draw half."""
    z = np.load(f"{run}/states/{system}.npz")
    k = int(z["core/ref_index"])
    w = z[f"core/w_star{which}"][:, k]
    lam = LT * z["core/Lambda_bar"]
    seeds = np.column_stack(
        [np.log(z["core/eps_s"] / RHO), np.log(z["core/delta"] / RHO)]
    )
    return {"w": w, "lam": lam, "q": quadratic_controls(seeds), "z": z, "k": k}


def logit_interior(w: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    inter = (w > 0) & (w < 1)
    out = np.zeros_like(w)
    out[inter] = np.log(w[inter] / (1 - w[inter]))
    return out, inter


def design(d: dict, part: str) -> tuple[np.ndarray, np.ndarray]:
    """Rows z = [1, Q, t, v] and the domain mask of a part."""
    w = d["w"]
    if part == "zero":
        t, mask = (w == 0).astype(float), np.ones(len(w), bool)
    else:
        t, mask = logit_interior(w)
    zrows = np.column_stack([np.ones(len(w)), d["q"], t, d["lam"]])
    return zrows, mask


def pcorr_from_counts(zrows: np.ndarray, counts: np.ndarray) -> np.ndarray:
    """Partial correlation for each row of a (B, n) count matrix."""
    p = zrows.shape[1]
    outer = np.einsum("ni,nj->nij", zrows, zrows).reshape(len(zrows), p * p)
    s = (counts @ outer).reshape(-1, p, p)
    prec = np.linalg.inv(s)
    return -prec[:, -2, -1] / np.sqrt(prec[:, -2, -2] * prec[:, -1, -1])


def mbb_counts(n: int, b: int, block: int, rng) -> np.ndarray:
    """(B, n) counts of the production moving-block resample indices."""
    out = np.empty((b, n))
    for j, idx in enumerate(block_resample_indices(n, b, block, rng)):
        out[j] = np.bincount(idx, minlength=n)
    return out


def pct(values: np.ndarray, level: float) -> tuple[float, float]:
    a = (1 - level) / 2
    return float(np.quantile(values, a)), float(np.quantile(values, 1 - a))


def influence(zrows: np.ndarray, mask: np.ndarray) -> tuple[float, np.ndarray]:
    """Partial correlation and its influence-function series on the domain.

    IF_i = u_i v_i - r (u_i^2 + v_i^2) / 2 with u, v the standardized
    residuals (regression-coefficient estimation is first-order neutral
    because residuals are orthogonal to the regressors)."""
    zr = zrows[mask]
    x = zr[:, :-2]
    res = zr[:, -2:] - x @ np.linalg.lstsq(x, zr[:, -2:], rcond=None)[0]
    u, v = ((res - res.mean(0)) / res.std(0)).T
    r = float(np.mean(u * v))
    return r, u * v - r * (u**2 + v**2) / 2


def hac_se(series: np.ndarray, lags: int) -> float:
    """Newey-West (Bartlett kernel) standard error of the mean of a series."""
    x = series - series.mean()
    n = len(x)
    var = x @ x / n
    for k in range(1, lags + 1):
        var += 2 * (1 - k / (lags + 1)) * (x[k:] @ x[:-k]) / n
    return float(np.sqrt(var / n))


def acf(series: np.ndarray, lags: int) -> list[float]:
    x = series - series.mean()
    return [float(x[k:] @ x[:-k] / (x @ x)) for k in range(1, lags + 1)]


def pass_prob(rho: float, se: float, z: float, margin: float = 0.1) -> float:
    """P(interval rho_hat +- z se inside (-margin, margin)), rho_hat ~ N(rho, se^2)."""
    hi, lo = margin - z * se, -margin + z * se
    if hi <= lo:
        return 0.0
    return float(stats.norm.cdf((hi - rho) / se) - stats.norm.cdf((lo - rho) / se))


def n_needed(rho: float, sigma1: float, z: float, margin: float = 0.1,
             power: float = 0.8) -> float:
    """Smallest n with pass_prob >= power, se = sigma1 / sqrt(n) (bisection)."""
    if abs(rho) >= margin:
        return float("inf")
    lo, hi = 1.0, 1e9
    for _ in range(200):
        mid = np.sqrt(lo * hi)
        if pass_prob(rho, sigma1 / np.sqrt(mid), z, margin) >= power:
            hi = mid
        else:
            lo = mid
    return float(hi)
