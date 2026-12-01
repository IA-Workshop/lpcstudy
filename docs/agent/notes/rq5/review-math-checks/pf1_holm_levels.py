"""Pre-freeze check 1: the Holm step over {H5a, H5b} and the Holm-used level.

Independent reference: Holm (1979) step-down written out for m = 2:
order p(1) <= p(2); reject H(1) iff p(1) <= alpha/2; then reject H(2) iff
p(2) <= alpha. Adjusted p: p~(1) = min(1, 2 p(1)), p~(2) = max(p~(1), p(2)).
The level at which H(k) is tested is alpha / (m - k + 1); as a one-sided
confidence level 1 - alpha/(m - k + 1): 0.975 for the smaller p, 0.95 for the
larger.

Checks:
  (a) family.holm_family == brute force on a grid of (p_a, p_b), including ties
      and the inconclusive branch (p_b := 1).
  (b) The record fields that the code fixes at level 0.95 (t5a.q_bootstrap
      `reading`, `at_margin`, `seed_bound`; diagnosis.h5b_reading `at_margin`)
      can disagree with the Holm reading. Constructed example only; no data.
CPU, < 5 s.
"""

from __future__ import annotations

import itertools

import numpy as np

from lpcstudy.rq5 import family, t5a


def holm_two(p_a: float, p_b: float, alpha: float = 0.05):
    ps = [p_a, p_b]
    first = 0 if p_a <= p_b else 1  # ties: H5a first, as np.argsort (stable)
    second = 1 - first
    adj = [0.0, 0.0]
    adj[first] = min(1.0, 2.0 * ps[first])
    adj[second] = max(adj[first], min(1.0, ps[second]))
    level = [0.0, 0.0]
    level[first], level[second] = 1 - alpha / 2, 1 - alpha
    return adj, level


def check_a() -> int:
    grid = [1e-4, 0.01, 0.0125, 0.02, 0.025, 0.03, 0.05, 0.0501, 0.2, 1.0]
    bad = 0
    for p_a, p_b in itertools.product(grid, grid):
        res = family.holm_family(p_a, p_b, 0.1, 2, "DEV-1")
        adj, _ = holm_two(p_a, p_b)
        if not (np.isclose(res.adjusted_a, adj[0], rtol=0, atol=1e-15)
                and np.isclose(res.adjusted_b, adj[1], rtol=0, atol=1e-15)):
            bad += 1
        # inconclusive branch: p_b := 1, so H5a is tested at alpha / 2
        inc = family.holm_family(p_a, p_b, 0.1, 1, "DEV-1")
        if not np.isclose(inc.adjusted_a, min(1.0, 2 * p_a), atol=1e-15):
            bad += 1
    return bad


def check_b() -> None:
    # One stratum of 1000 losses with Q near the margin so that 0.025 < p_a < 0.05.
    rng = np.random.default_rng(7)
    best = None
    for shift in np.linspace(0.02, 0.12, 41):
        z = rng.standard_normal((2, 5, 1000))
        b = np.exp(0.8 * z[1])
        a = np.exp(0.8 * (0.6 * z[1] + 0.8 * z[0])) * (1.2 - shift)
        rec, _ = t5a.q_bootstrap(list(a), list(b), 11, "x", "DEV-1", n_resamples=4000)
        if 0.025 < rec.p_value < 0.05:
            best = rec
            break
    assert best is not None, "no example found"
    fam = family.holm_family(best.p_value, 1.0, float("nan"), 0, "DEV-1")
    print("(b) example with H5b inconclusive (p_b := 1):")
    print(f"    p_a = {best.p_value:.4f}, U95 = {best.u95:.4f}, U97.5 = {best.u975:.4f}")
    print(f"    q_bootstrap.reading = {best.reading!r} (level {best.level})")
    print(f"    Holm: adjusted p_a = {fam.adjusted_a:.4f}, h5a_holds = {fam.h5a_holds}")
    print("    -> the stored reading string says 'U95 < 1.20' while the family reading fails;"
          " the matching bound is U97.5.")


if __name__ == "__main__":
    print("(a) holm_family vs brute-force Holm, mismatches:", check_a())
    check_b()
