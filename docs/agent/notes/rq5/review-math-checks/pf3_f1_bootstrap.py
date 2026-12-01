"""Pre-freeze check 3: diagnosis.paired_f1_bootstrap against sklearn.

(a) Independent reference: for each resample, expand the origins by the
    multiplicity of their test state (np.repeat) and score with
    sklearn.metrics.f1_score(average="macro", labels=categories,
    zero_division=0). Same index streams (the frozen labels). Tolerance 1e-12
    absolute (both are exact rational arithmetic in float64 on integer counts).
(b) Empty-class count: a class with few distinct states; the count must equal
    the reference count of resamples in which the class has no true member.
(c) h5b_reading bound directions: lower_95 is the 5 % quantile of the
    system-averaged delta*, lower_975 the 2.5 % quantile; p = (1 + #{<= 0}) /
    (B + 1); ties at 0 counted against.
(d) Discreteness: share of resamples with delta*_avg exactly 0 (atoms), which
    the p-value counts as non-positive.
Synthetic labels only. CPU, < 1 min.
"""

from __future__ import annotations

import numpy as np
from sklearn.metrics import f1_score

from lpcstudy.data import make_rng
from lpcstudy.rq5 import diagnosis
from lpcstudy.statistics import block_resample_indices

CATS = ("A", "D")
SEEDS = ("DEV-10", "DEV-11", "DEV-12")
N_STATES = 400


def synthetic(seed: int, rare: bool = False):
    rng = np.random.default_rng(seed)
    rows = []
    for k in range(len(SEEDS)):
        states = np.sort(rng.choice(N_STATES, 120, replace=False))
        for st in states:
            for _draw in range(rng.integers(1, 4)):
                rows.append((k, st))
    seed_idx = np.array([r[0] for r in rows])
    state = np.array([r[1] for r in rows])
    p_a = 0.003 if rare else 0.4
    y = np.where(rng.random(len(rows)) < p_a, "A", "D")
    flip_l = rng.random(len(rows)) < 0.25
    flip_e = rng.random(len(rows)) < 0.35
    other = {"A": "D", "D": "A"}
    lpc = np.array([other[v] if f else v for v, f in zip(y, flip_l)])
    emp = np.array([other[v] if f else v for v, f in zip(y, flip_e)])
    return y, lpc, emp, state, seed_idx


def reference(y, lpc, emp, state, seed_idx, rng_seed, system, B):
    streams = [
        block_resample_indices(
            N_STATES, B, 5, make_rng(rng_seed, "rq5", "t5b", "f1-boot", system, lab)
        )
        for lab in SEEDS
    ]
    out_l, out_e, empty = [], [], 0
    for draws in zip(*streams):
        rows = []
        for k, draw in enumerate(draws):
            mult = np.bincount(draw, minlength=N_STATES)
            own = np.flatnonzero(seed_idx == k)
            rows.append(np.repeat(own, mult[state[own]]))
        r = np.concatenate(rows)
        empty += int(any(np.sum(y[r] == c) == 0 for c in CATS))
        out_l.append(f1_score(y[r], lpc[r], average="macro", labels=list(CATS), zero_division=0))
        out_e.append(f1_score(y[r], emp[r], average="macro", labels=list(CATS), zero_division=0))
    return np.array(out_l), np.array(out_e), empty


def run_case(rare: bool) -> None:
    y, lpc, emp, state, seed_idx = synthetic(3 if not rare else 4, rare)
    B = 300
    boot = diagnosis.paired_f1_bootstrap(
        y, lpc, emp, state, seed_idx, N_STATES, 99, "lorenz63", SEEDS,
        n_resamples=B, labels=CATS,
    )
    rl, re_, empty = reference(y, lpc, emp, state, seed_idx, 99, "lorenz63", B)
    hat = f1_score(y, lpc, average="macro", labels=list(CATS), zero_division=0)
    print(f"  rare={rare}: max|F1_lpc - ref| = {np.max(np.abs(boot.f1_lpc - rl)):.2e}, "
          f"max|F1_emp - ref| = {np.max(np.abs(boot.f1_emp - re_)):.2e}, "
          f"|hat - ref| = {abs(boot.f1_lpc_hat - hat):.2e}, "
          f"empty code/ref = {boot.empty_class_resamples}/{empty}")


def check_c() -> None:
    rng = np.random.default_rng(0)
    star = {"lorenz63": rng.normal(0.06, 0.03, 4000), "chua": rng.normal(0.04, 0.03, 4000)}
    star["chua"][:40] = -star["lorenz63"][:40]  # make some exact zeros in the average
    rd = diagnosis.h5b_reading(star, {"lorenz63": 0.06, "chua": 0.04}, "DEV-10")
    avg = (star["lorenz63"] + star["chua"]) / 2
    print(f"  lower_95 {rd.lower_95:.6f} vs np.quantile(0.05) {np.quantile(avg, 0.05):.6f}")
    print(f"  lower_975 {rd.lower_975:.6f} vs np.quantile(0.025) {np.quantile(avg, 0.025):.6f}")
    p_ref = (1 + np.sum(avg <= 0)) / (len(avg) + 1)
    print(f"  p {rd.p_value:.6f} vs reference {p_ref:.6f} (exact zeros in avg: {int(np.sum(avg == 0))})")


def check_d() -> None:
    y, lpc, emp, state, seed_idx = synthetic(5)
    # identical predictors except on a handful of origins -> many atoms at 0
    emp2 = lpc.copy()
    emp2[:6] = np.where(emp2[:6] == "A", "D", "A")
    boot = diagnosis.paired_f1_bootstrap(
        y, lpc, emp2, state, seed_idx, N_STATES, 1, "chua", SEEDS, n_resamples=1000, labels=CATS,
    )
    print(f"  share of delta* exactly 0 with 6 differing origins: {np.mean(boot.delta == 0):.3f}")


if __name__ == "__main__":
    print("(a,b) paired_f1_bootstrap vs sklearn reference")
    run_case(False)
    run_case(True)
    print("(c) h5b_reading directions")
    check_c()
    print("(d) atoms")
    check_d()
