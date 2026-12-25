# Methods version 4: the error law

**ON HOLD since 2026-12-25. Do not freeze this version.** The owner approved a new study design that names why each forecast fails, and a new text will replace this one. Its freeze needs a separate approval by the owner.

**Status before the hold:** final text for the owner's approval, 2026-12-24. It governs only when the owner freezes it: a ledger entry names the commit, and the tag `freeze-v4` follows. No sealed seed is drawn before that ledger entry.

Version 4 tests one claim: the geometry around a state explains how large each forecast error becomes, and why. It does not revise an earlier result. The sealed results of CONF-1 and CONF-5 to CONF-9 keep their four conditions and their verdicts.

What changes from [version 3](proposal_and_methods_v3.md):

- *Gain at the horizon* replaces the growth rate, which stays as the comparison.
- *Alignment* is added.
- Recurrence, observability and noise sensitivity stay.
- *Curvature* is a warning, not a condition.
- Each physics fit runs from two starts on every system (see "Forecasters").

The systems, the embedding, the normalization and the time unit are those of version 3. One Lyapunov time (LT) is the mean time in which a small error grows by a factor e, and equals 30 steps. The noise level ρ is the standard deviation of the reading noise, as a fraction of the standard deviation of the observed variable x. All errors are root-mean-square (r.m.s.) values over the noise draws, measured against the noise-free truth.

## The law

For a state s and a forecast H steps ahead:

```
E_P(s,H) = ρ ν(s) g_H(s) a_P(s,H)
E_C(s,H) = sqrt( [ε(s) g_H(s) a_C(s,H)]² + ρ² )
ε(s)²    = ε₀(s)² + [ρ ν(s) N(s)]²
```

E_P is the error of the physics forecast (PLP) and E_C the error of the analog forecast (CP). The term ρ² is the reading noise on the copied analog value. No coefficient is fitted. State distances are *whitened*: the state variables are scaled so that their covariance over a long orbit is the identity.

| Symbol | Name | Definition |
|---|---|---|
| ε₀ | Recurrence | Whitened distance from s to the analog that a noise-free query retrieves |
| ν | Observability | R.m.s. whitened error of the estimated present state, for unit reading noise, to first order |
| g_H | Gain at the horizon | Largest growth of a small whitened state error in x after H steps: the norm of the sensitivity Γ_H of x(H) to the state |
| a_P, a_C | Alignment | R.m.s. of Γ_H e over the starting errors e of a forecaster, divided by g_H times the r.m.s. size of e. It lies between 0 and 1 |
| N | Noise sensitivity | Spread of the delay vectors of the retrieved analogs over noise draws, for each coordinate, divided by ρ |
| Λ | Growth rate (comparison) | Least-squares slope of ln g_h against h = 1 to 30 steps. It implies the gain exp(ΛH) |
| c | Curvature (warning) | Second-order part of the physics error divided by the first-order part. The warning is c > 1 |

The analog's ε in the predictions is the measured r.m.s. starting error over the forecast draws. Hypothesis G6 tests its split into ε₀ and N. N comes from a second set of draws, independent of the forecasts.

## Hypotheses

The *explained share* of a log error by a prediction is S = 1 − Var(log error − log prediction) / Var(log error), over the test states. The slope is fixed at 1 and the offset is free. S = 1 is perfect, and S < 0 is worse than a constant.

| Hypothesis | Statement | Statistic at 1 LT | Band that passes |
|---|---|---|---|
| G1 Gain | Gain at the horizon explains errors better than the growth rate | S(gain) − S(growth rate), for E_P and for E_C | above 0, both |
| G2 Alignment | Direction carries information that size and gain do not | S(gain and alignment) − S(gain), for E_P and for E_C | above 0.05, both |
| G3 Error law | The physics error is proportional to the prediction | Least-squares slope of log E_P on the log of its prediction | 0.8 to 1.2 |
| G4 Blend | Alignment helps to explain which forecaster is better | For log(E_P/E_C): S(starting errors and alignments) − S(starting errors) | above 0 |
| G5 Without the truth | The physics prediction still works at the estimated state | S for E_P, computed at the fitted state of one noise draw | above 0.5 |
| G6 Noise sensitivity | Search noise explains part of the analog error | (i) For log ε: S(ε₀ and N) − S(ε₀). (ii) For log E_C, with gain and alignment: S(ε₀ and noise spread) − S(ε₀) | above 0, both |

G1, G2, G3 and G6 are primary. G4 and G5 are secondary. In G4, "starting errors" are ρν and ε, and the first prediction is the ratio of the two full laws.

**Rules of decision**

1. *Interval.* 95% percentile interval of a moving-block bootstrap: blocks of 5 consecutive states, 2,000 resamples.
2. *One system and seed.* A statistic passes if its interval is entirely in the band, fails if the interval is entirely outside, and otherwise is inconclusive. It is also inconclusive with fewer than 50 states. A hypothesis with two statistics passes if both pass, and fails if one fails.
3. *One system.* Pass if at least 4 of the 5 seeds pass and none fails. Fail if at least 4 fail and none passes. Otherwise inconclusive.
4. *The hypothesis.* Supported if Lorenz-63, Rössler and Chua all pass. Not supported if one of them fails. Otherwise inconclusive.

The verdicts use 1 LT. No correction for the number of hypotheses is made: each one is read by itself.

**Reported without a verdict:** all statistics at 2 LT, the shares behind each difference, the slopes without alignment and with the growth rate, and the number of states with c > 1 with the miss of the law there.

## Forecasters and size

| Item | Value |
|---|---|
| Core systems, which decide the hypotheses | Lorenz-63, Rössler, Chua |
| Other systems, reported one by one | `rossler_hyper`, `lorenz63_r166`, `rossler_z`, `hindmarsh_rose`, `hyper_jha`, `lorenz96_4` |
| Systems with conditions that nobody has seen | `lorenz84` (a = 0.25, b = 4, F = 8, G = 1; [arXiv:2507.04921](https://arxiv.org/abs/2507.04921)) and `thomas` (b = 0.18; [arXiv:1810.06137](https://arxiv.org/abs/1810.06137)) |
| Test states, noise draws | 1,000 and 200 |
| Stored analogs, analogs per forecast | 10,000 and 1 |
| Noise level ρ | 0.01 |
| Training pairs of the state estimator | 100,000 |
| Seeds | CONF-10 to CONF-14 |
| Arithmetic and device | float64, on the GPU of the owner's PC. The orbits are made on the CPU |

The equations are exact, so version 4 says nothing about errors from wrong equations.

The physics forecaster fits the state to the seven readings of the delay vector by damped least squares. Version 3 starts each fit on the core systems from a neural network. Version 4 starts from the network and from the nearest training example, and keeps the fit with the lower cost. The reason: with the network alone, some fits on Lorenz-63 end in a wrong minimum, which the law does not describe. In a run with 600 states and 16 draws on DEV-0, G3 and G5 were then inconclusive.

## The sealed run

1. The owner freezes with `tools/freeze_v4.sh`. A ledger entry names the frozen commit. Then CONF-10 to CONF-14 are drawn and their commitments go into the ledger. The tag `freeze-v4` marks the commit with these ledger entries, which differs from the frozen commit only in the ledger.
2. The owner starts `tools/run_sealed_v4.sh` one time on the tag. It runs each seed two times, first all official runs and then all second runs, and combines the official runs.
3. The official run counts. The second run shows whether the values repeat, and the number of values that differ is reported.
4. A run that crashes is not repeated. Its seed is reported as missing and counts as neither pass nor fail.
5. No state is removed because of its error, a poor fit or its curvature. A state is dropped only if a measured or predicted error is not finite or not positive. Clipped errors, dropped states and poor fits (misfit above the 0.999 quantile of its chi-square distribution) are counted and reported.
6. All verdicts are reported, whatever they are. Nothing in this document changes after the first sealed seed is drawn.

## What was seen before the freeze

- The conditions were chosen on DEV-0 to DEV-2, where shares were already known.
- G1 to G5 and their bands were written down before any interval was computed, and before DEV-3 to DEV-5 were used. G6 was written down after DEV-0 to DEV-2 were read for it, and before DEV-3 to DEV-5 were.
- A rehearsal at full size on DEV-3 to DEV-5 passed G1 to G6 in all 9 combinations of core system and seed, at 1 and at 2 LT. No error was clipped and no state was dropped.
- With the faster screening code on DEV-0 to DEV-2, G1 failed on `lorenz63_r166`, G2 did not pass on `rossler_z`, and results on `hyper_jha` were mixed.
- On the owner's GPU, two full-size runs of the nine development systems on DEV-0 agreed in all 207,000 values (2026-12-24).
- For `lorenz84` and `thomas` only the numerics were checked: the Lyapunov exponent, the integrator and the quality of the fits. On `thomas`, 84 of 4,800 fits had a large misfit where about 5 are expected.

## Limits

- **The core systems are expected to pass.** The conditions were chosen on these systems. The sealed seeds protect against luck in the seeds, not against a choice that suits these systems. The two unseen systems address that risk, but they do not decide a hypothesis.
- **The law is first-order.** More noise, longer horizons and high curvature should break it.
- **The analog result uses the truth.** The analog's starting error is measured against the true state. G5 covers physics only.
- **G4 is about explanation.** In exploratory tests, alignment did not make a state-dependent blend more accurate than one constant weight.
- **Not tested again:** the allocation rules and the regimes of version 3.

## Code

`lpcstudy/error_law/` holds the law, the bands and the rules 1 to 3. `tools/error_law.py` holds the size, the systems and rule 4.
