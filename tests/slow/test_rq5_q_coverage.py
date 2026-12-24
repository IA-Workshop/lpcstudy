"""Check the coverage of the one-sided 95 % bound of ``q_bootstrap``.

``Q = NMSE(A) / NMSE(NGRC)`` is the ratio of the normalized mean squared
errors of the deployable hybrid (method A) and of the next-generation
reservoir computer, pooled over the seeds. See test T5a in
docs/agent/notes/rq5/plan-t5a.md, section 2.4.

Reference: the true Q of the generating process, the ratio of capped means
computed by a 2e6-draw Monte Carlo. Losses are lognormal with
a coefficient of variation (CV) of 2.5 per origin, an AR(1) latent
(coefficient 0.3, block-correlated), a cross-method correlation of 0.5, and
a cap at 100 as the clipped errors have.
The scale of method A is set so that the true Q is 1.15.

Setup: 5 strata of 1000 origins, 1000 replications, B = 2000. Acceptance:
coverage >= 0.93. The Monte Carlo SE of a coverage near 0.95 is
sqrt(0.95 * 0.05 / 1000) = 0.0069, so 0.93 is the nominal level minus 3 SE.
The true-Q Monte Carlo error is below 0.3 % of Q (CV 2.5 over 2e6 draws,
capped), far under the 0.0069 coverage resolution.
"""

from __future__ import annotations

import numpy as np

from lpc.randomness import make_rng
from lpcstudy.rq5 import t5a

CV = 2.5
CAP = 100.0
TRUE_Q = 1.15
PHI = 0.3
CROSS = 0.5
N_STRATA = 5
N_ORIGINS = 1000
N_REPS = 1000
N_BOOT = 2000
SIGMA = float(np.sqrt(np.log(1.0 + CV**2)))
MASTER = 20261115


def _latent(rng: np.random.Generator, n_series: int, length: int) -> np.ndarray:
    shared = rng.standard_normal((n_series, length))
    own = rng.standard_normal((n_series, length))
    mixed = np.stack(
        [shared, CROSS * shared + np.sqrt(1.0 - CROSS**2) * own], axis=-1
    )
    out = np.empty_like(mixed)
    out[:, 0] = mixed[:, 0]
    scale = np.sqrt(1.0 - PHI**2)
    for t in range(1, length):
        out[:, t] = PHI * out[:, t - 1] + scale * mixed[:, t]
    return out


def _capped(latent: np.ndarray, shift: float) -> np.ndarray:
    return np.minimum(np.exp(shift + SIGMA * latent), CAP)


def _solve_shift() -> tuple[float, float]:
    rng = make_rng(MASTER, "rq5", "t5a", "coverage-truth")
    latent = _latent(rng, 20, 100_000)
    mean_b = _capped(latent[..., 1], 0.0).mean()
    low, high = -1.0, 1.0
    for _ in range(60):
        mid = 0.5 * (low + high)
        ratio = _capped(latent[..., 0], mid).mean() / mean_b
        low, high = (mid, high) if ratio < TRUE_Q else (low, mid)
    shift = 0.5 * (low + high)
    return shift, _capped(latent[..., 0], shift).mean() / mean_b


def test_q_bound_coverage() -> None:
    """The bound U95 covers the true Q in at least 93 % of 1000 replications."""
    shift, true_q = _solve_shift()
    assert abs(true_q - TRUE_Q) < 0.003
    hits = 0
    for rep in range(N_REPS):
        rng = make_rng(MASTER, "rq5", "t5a", "coverage-data", rep)
        latent = _latent(rng, N_STRATA, N_ORIGINS)
        loss_a = list(_capped(latent[..., 0], shift))
        loss_b = list(_capped(latent[..., 1], 0.0))
        record, _ = t5a.q_bootstrap(
            loss_a, loss_b, MASTER, "coverage", "DEV-1", n_resamples=N_BOOT
        )
        hits += record.u95 >= true_q
    assert hits / N_REPS >= 0.93
