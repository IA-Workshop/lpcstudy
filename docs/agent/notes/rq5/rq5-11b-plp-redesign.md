# RQ5-11b PLP intervention redesign (AM-41b)

DEVELOPMENT (DEV-1, DEV-3): exploratory, not a hypothesis test; provisional thresholds. Branch `rq5-11b` (from `wu/rq5-central-fair`). Candidates, selection rule and thresholds were fixed in `plan-master.md` AM-41b (commit 335f9d1) before any run. No threshold, N, K, s_val or iteration count was changed after a result. Seeds used: DEV-1 (selection), DEV-3 (one V4 check). Code: `lpcstudy/rq5/interventions.py` (`multistart_estimate`, `multistart_forecast`, `candidate_starts`, `perturbed_starts`, `neighbour_starts`), tests in `tests/unit/test_rq5_interventions.py` (10 existing + 2 new pass; importers' tests 36 pass), tool `tools/rq5_redesign.py`. Raw output: `runs/dev/rq5/redesign-DEV-1.json`, `redesign-DEV-3.json`, `redesign-cost.json` (ignored by git).

## Outcome

**No candidate is validated: none passes V2, V4 and V5 on all three systems, so by the fixed rule no PLP variant is selected and the PLP intervention stays "not validated" per system, as in RQ5-11.** G1, G2 and G3 pass V2 and V5 on Lorenz-63 and Chua and fail V4 on all three systems. Rössler fails V4 and V5. G4 (longer fit window) was dropped before any run because the estimator does not support it (AM-41b).

The diagnosis explains why no change of start can pass V4 here: the share of failed origins in which any lower-cost basin exists (an oracle diagnostic, a truth-started fit) is itself below the 10% bar on all three systems.

## Diagnosis on the stored DEV-1 failed origins (oracle diagnostic; not deployable)

Window cost = final LM cost of the baseline (15 iterations from the network). A correct fit has cost near (D - m) rho^2 = 4.0e-4 (rho = 0.01). "Truth start" = the same 15-iteration LM started at the true window-start state (never used by a candidate). Medians in units of 1e-4.

| | Lorenz-63 | Rössler (0.1) | Chua |
|---|---|---|---|
| failed origins / 16000 | 2027 | 371 | 1195 |
| median window cost, failed / not failed | 3.80 / 3.38 | 3.53 / 3.40 | 3.49 / 3.36 |
| failed origins with cost > 2 x floor | 16.5% | 8.9% | 10.9% |
| failed origins where truth start reaches a lower cost (>1e-6 relative) | **8.6%** | **0.0%** | **1.7%** |
| ... by more than half | 8.4% | 0.0% | 1.5% |
| median whitened state sq. error, failed / not failed | 2.56 / 1.19 | 6.63 / 0.81 | 10.8 / 3.37 |
| failed origins with state sq. error > 1e-2 | 9.0% | 7.3% | 1.3% |

Reading. At the typical failed origin the window residual is already at the noise floor and equal to that of the origins that do not fail: the estimate is a converged fit of the noisy window, and its state error is noise-limited (amplified by the dynamics), not a wrong basin. Only 8.6% (Lorenz-63), 1.7% (Chua) and 0% (Rössler) of the failed origins have a lower-cost basin to move to. That is an upper bound for any intervention that changes the start of the same fit, and it is below the V4 bar of 10% (and the 15% bar on |g|) on every system. It also matches RQ5-11: F2 gave 8.4% / 1.5% / 0%, so F2 already took essentially all of the available basin changes.

## Candidates on DEV-1 failed origins (V2, V4, V5; CPU cost)

V4 needs share(g >= 0.05) >= 0.10 and share(|g| >= 0.05) >= 0.15. V5 needs a negative median change of the squared state error and an upper 97.5% block-bootstrap bound of the mean log ratio below 0. V2: LM cost not above the baseline's (diagnostic, AM-23). "Kept != network" = failed origins whose lowest-cost start is not the network start (mostly round-off-level cost differences between fits of the same minimum, as in the V7 diagnosis section 6).

| System | Cand. | Starts x iterations | V4 g>=0.05 | V4 abs(g)>=0.05 | V4 | V5 upper 97.5% (mean) | V5 | V2 viol. | kept != network |
|---|---|---|---|---|---|---|---|---|---|
| Lorenz-63 | F2-30 (RQ5-11) | 3 x 30 | 0.084 | n/a | fail | -0.68 | pass | 0 | n/a |
| Lorenz-63 | G1 | 17 x 30 | 0.079 | 0.081 | **fail** | -0.590 (-0.765) | pass | 0 | 1920 |
| Lorenz-63 | G2 | 9 x 30 | 0.083 | 0.083 | **fail** | -0.630 (-0.814) | pass | 0 | 1830 |
| Lorenz-63 | G3 | 25 x 60 | 0.084 | 0.084 | **fail** | -0.645 (-0.835) | pass | 0 | 1964 |
| Rössler | G1 | 17 x 30 | 0.0027 | 0.0027 | **fail** | +0.0021 (+0.0003) | **fail** | 0 | 342 |
| Rössler | G2 | 9 x 30 | 0.0027 | 0.0027 | **fail** | +0.0021 (+0.0003) | **fail** | 0 | 324 |
| Rössler | G3 | 25 x 60 | 0.0027 | 0.0027 | **fail** | +0.0021 (+0.0003) | **fail** | 0 | 351 |
| Chua | G1 | 17 x 30 | 0.0151 | 0.0151 | **fail** | -0.043 (-0.115) | pass | 0 | 1136 |
| Chua | G2 | 9 x 30 | 0.0151 | 0.0151 | **fail** | -0.042 (-0.115) | pass | 0 | 1057 |
| Chua | G3 | 25 x 60 | 0.0151 | 0.0151 | **fail** | -0.041 (-0.115) | pass | 0 | 1146 |

Counters (all candidates, all systems, both seeds): error clips 0, non-finite replacements 0, non-finite estimates replaced 0. Algorithm-internal LM non-finite counts: 1 cost and 1 Jacobian entry in each of Rössler G1 and G3 on DEV-1 (the step is rejected by the algorithm; reported, not handled). Of the three, G2 is the cheapest, G1 next, G3 dearest, but no cost comparison selects anything, because no candidate passes.

## Cost (CPU, 4 threads, seconds per origin, 1000 random origins, median of 3; the two GPU jobs of this work were running and used host threads, so the absolute values are upper bounds)

The baseline here is the single compiled call on 1000 origins; RQ5-11's table (2000-origin batches including the F2 start pipeline) is not comparable in absolute value.

| | PLP base (15 it.) | G1 | G2 | G3 |
|---|---|---|---|---|
| Lorenz-63 | 7.8e-5 | 6.0e-3 | 2.9e-3 | 1.6e-2 |
| Rössler | 1.0e-4 | 1.0e-2 | 3.6e-3 | 2.1e-2 |
| Chua | 2.6e-4 | 1.5e-2 | 8.4e-3 | 4.7e-2 |

G2 includes the library neighbour query (library built once, outside the timing).

## DEV-3 check of V4 (check only; no tuning; DEV-3 baseline cells made by `tools/rq5_driver.py`, device GPU)

| System (failed origins) | G1 | G2 | G3 | truth start lower-cost share | V4 (all three) |
|---|---|---|---|---|---|
| Lorenz-63 (2492) | 0.069 | 0.073 | 0.073 | 7.6% | fail |
| Rössler (402) | 0.000 | 0.000 | 0.000 | 0.0% | fail |
| Chua (1418) | 0.0127 | 0.0134 | 0.0134 | 1.9% | fail |

V5 on DEV-3: Lorenz-63 and Chua pass (upper 97.5% bound -0.50 to -0.57 and -0.043 to -0.045); Rössler's bound is 0.0 (no change), a fail. V2 violations: 0 everywhere. The DEV-3 reading agrees with DEV-1.

## What this means for T5b (for the owner; nothing decided here)

1. By the fixed rule the PLP intervention is not validated on any of the three systems, with the original F2 and with all three redesigned candidates, so the 4-class T5b is not available on DEV-1 or DEV-3 as the plan stands.
2. The cause is not the choice among starts. Most failed origins have a converged, noise-limited estimate. The 10% V4 bar exceeds what any start-changing PLP intervention can reach on these systems (upper bounds 8.6%, 1.7%, 0%).
3. Options that need an owner decision, none taken here: (a) keep V4 unchanged and report T5b as the two-class CP-response analysis with PLP "not validated"; (b) a different PLP intervention that changes the information rather than the start (for example a retrained estimator with a longer window, or a smoothed window, which changes psi and so needs a new AM and a new development pass); (c) revise V4 for PLP, which would be a threshold change after results and is reported only as a post-hoc variant beside this reading (plan-master section 0).

## Verification of the new code

- `test_g_multistart_equals_bruteforce_over_single_starts`: reference is a brute force over single-start `StateEstimator` runs on a Lorenz window (network start plus three starts, one the truth); residuals and states agree to relative 1e-9 and the extra-selection count matches.
- `test_g_start_builders`: hand-computed neighbour latents, Gaussian start moments within 5 standard errors, refusals.
- Blast radius, once: `tools/run_tests.sh unit tests/unit/test_rq5_interventions.py` (10 passed), and the importers `test_rq5_policy`, `test_rq5_diagnosis`, `test_rq5_explain`, `test_rq5_t5b_train` (36 passed).
- Process note: the commit of `tools/rq5_redesign.py` lacks the `Agent:` trailer (not amended, per the no-amend rule).
