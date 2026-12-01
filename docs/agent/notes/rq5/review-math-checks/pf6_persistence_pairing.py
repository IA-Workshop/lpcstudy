"""Pre-freeze check 6: is the T5f paired difference (variation - base) paired?

persistence.read_pair takes var_star - base_star elementwise and reads the
2.5/97.5 % quantiles. That is a paired interval only if resample b selects the
same test states in both runs.

Model: a per-state statistic x_i (i = 0..3999, 4 draws each), and a variation
whose per-state statistic is x_i + small noise. The paired-difference SD under
aligned resamples is small; under misaligned resamples it approaches the
unpaired SD. Cases, using the code's own resample generators:
  T5b: paired_f1_bootstrap keeps n_states = 4000 and masks the recalibration
       states (variation._after) -> aligned.
  T5e: variation._t5e_system slices the first R = 200 states away, so
       evaluate_system / explain.state_resamples draw over 3800 states, and
       state k of the variation is state k + 200 of the base -> misaligned.
CPU, < 30 s.
"""

from __future__ import annotations

import numpy as np

from lpcstudy.rq5.explain import state_resamples

N_STATES, DRAWS, B, R = 4000, 4, 400, 200


def resampled_means(values, n_states, rng_seed=5, system="lorenz63", seed_id="DEV-10"):
    state = np.arange(n_states * DRAWS) // DRAWS
    owner = np.zeros(n_states * DRAWS, dtype=int)
    out = []
    for rows in state_resamples(state, owner, n_states, B, rng_seed, system, (seed_id,)):
        out.append(values[rows].mean())
    return np.array(out)


if __name__ == "__main__":
    rng = np.random.default_rng(0)
    x = np.repeat(np.cumsum(rng.standard_normal(N_STATES)) * 0.05 + rng.standard_normal(N_STATES), DRAWS)
    y = x + 0.05 * rng.standard_normal(x.size)
    base = resampled_means(x, N_STATES)
    aligned = resampled_means(y, N_STATES)
    # T5e recalibration row: the variation evaluates states 200..3999 only.
    misaligned = resampled_means(y[R * DRAWS:], N_STATES - R)
    # Correct alternative: keep 4000 states and zero-weight the first 200.
    weight = np.ones(N_STATES * DRAWS)
    weight[: R * DRAWS] = 0.0
    state = np.arange(N_STATES * DRAWS) // DRAWS
    owner = np.zeros(N_STATES * DRAWS, dtype=int)
    masked = np.array([
        (y[rows] * weight[rows]).sum() / weight[rows].sum()
        for rows in state_resamples(state, owner, N_STATES, B, 5, "lorenz63", ("DEV-10",))
    ])
    sd_unpaired = np.sqrt(base.var() + aligned.var())
    print(f"SD(base*)={base.std():.4f}  unpaired SD of difference={sd_unpaired:.4f}")
    print(f"aligned (T5b pattern):        SD(var* - base*) = {(aligned - base).std():.4f},"
          f" corr = {np.corrcoef(aligned, base)[0, 1]:.3f}")
    print(f"sliced 3800 (T5e R=200 rows): SD(var* - base*) = {(misaligned - base).std():.4f},"
          f" corr = {np.corrcoef(misaligned, base)[0, 1]:.3f}")
    print(f"masked 4000 (proposed fix):   SD(var* - base*) = {(masked - base).std():.4f},"
          f" corr = {np.corrcoef(masked, base)[0, 1]:.3f}")
