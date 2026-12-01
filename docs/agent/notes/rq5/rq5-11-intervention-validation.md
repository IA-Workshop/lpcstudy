# RQ5-11 intervention validation, DEV-1

DEVELOPMENT (DEV-1): not a hypothesis test. Store: `runs/dev/rq5/DEV-1` (analysis in `validation/analyze.json`). Rule applied as fixed in plan-t5bde §3 and AM-23 to AM-25; no threshold changed.

## Outcome

**Both PLP candidates fail V4 on all three systems, so no PLP variant is selected.** By the fixed rule, the PLP intervention is "not validated" on Lorenz-63, Rössler and Chua, and none gets a 4-class T5b. CP passes V4 and V5 on all three. b stays 0.01 (V6 and V7 q99 are at most 4.6e-7, far below 0.002; the rule only widens). F2-30 and F2-60 give identical V4 shares and identical class counts.

## V1 to V7 (failed origins; theta 0.2, Rössler 0.1)

| Check | Lorenz-63 | Rössler (0.1) | Chua |
|---|---|---|---|
| failed origins / 16000 | 2027 | 371 | 1195 |
| V1 no oracle info | code check, covered by T6/T7 tests, not rerun here | | |
| V2 violations F2-30 / F2-60 (diagnostic, AM-23) | 0 / 0 | 0 / 0 | 0 / 0 |
| V2 CPU recheck | 0 / 0 | 0 / 0 | 0 / 0 |
| V3 violations | 0 | 0 | 0 |
| V4 CP: share g>=0.05 (need 0.10), share abs(g)>=0.05 (need 0.15) | 0.586, 0.808 pass | 0.221, 0.337 pass | 0.454, 0.737 pass |
| V4 F2-30 and F2-60 | 0.084, 0.084 **fail** | 0.000, 0.000 **fail** | 0.015, 0.015 **fail** |
| V5 CP (upper 95% of mean log ratio < 0) | -1.72 pass | -0.94 pass | -0.79 pass |
| V5 F2-30 / F2-60 | -0.68 / -0.68 pass | +7.3e-9 / +7.4e-9 **fail** | -0.051 / -0.052 pass |
| V5 median change F2 | 0 | 0 | 0 |
| V6 same-device bitwise (CPU, 500 origins) | **no** | yes (371 origins) | **no** |
| V6 q99 abs dg CPU vs GPU (max) | 1.6e-7 (1.3e-6) | 2.0e-7 (3.8e-7) | 1.4e-7 (4.8e-7) |
| V7 q99 abs g60-g30 (CPU) | 6.4e-13 | 1.1e-10 | 4.6e-7 |
| V7 q99 abs g30-g15 | 1.1e-5 | 6.2e-8 | 2.0e-4 |
| V7 category change 60 vs 30, 15 vs 30 | 0, 0 | 0, 0 | 0, 0 |
| V7 on GPU, q99 abs dg 30 vs 60 / flips | 4.2e-12 / 0 | 5.9e-15 / 0 | 4.6e-7 / 0 |

Findings:
1. **V4 fails for PLP.** Failed origins in which F2 gives a gain of 5% or more are 8.4% (Lorenz-63, 170 of 2027), 1.5% (Chua) and 0% (Rössler). The V4 binomial SE is about 1 point (AM-25 gives 1.3), so Lorenz-63 at 8.4% is below the 10% bar by more than one SE; Chua and Rössler are far below.
2. **Rössler V5 fails for PLP** (mean log ratio about 2e-9, effectively no change): F2 does not move the estimate on the failed Rössler origins.
3. **V6 bitwise repeat fails on Lorenz-63 and Chua** (CPU, 4 threads). The size is at round-off level (max abs dg 1.3e-6 and 4.8e-7), and no category changes. Cause not traced (threaded reductions are the likely source). Not run again; reported as a failure of the check as stated.
4. V2 shows no violations, so AM-23's origin trace is not needed.

## Script bugs found on real data (fixed, tools/rq5_validate.py)
- `cpu` rebuilt the context on the CPU, but the Lorenz-63 trajectory differs between GPU and CPU (main_digest f2ded137 vs 50e7a743; histories differ by up to 4.3), so the rerun could not reproduce the GPU truth. Added a `dump` mode (GPU, slot 2) that pickles the GPU context and trained network after checking its main_digest against the store; `cpu` loads it. The CPU-vs-GPU comparison is therefore of the same context and weights.
- `weight_a5` (240 steps) was not sliced to 36 steps in `_failed` and `analyze`.
- Stale text in the V6 `weights_digest_note` ("psi retrained") corrected.
- Not run: `tools/run_tests.sh` (no library code changed; tool only).

## Costs (CPU, 4 threads, seconds per origin)

| | PLP base | PLP F2-30 | PLP F2-60 | CP build 10k + query (amortized) | CP 100k (amortized) |
|---|---|---|---|---|---|
| Lorenz-63 | 4.6e-4 | 2.89e-3 | 5.29e-3 | 3.0e-6 | 8.6e-6 |
| Rössler | 6.5e-4 | 4.27e-3 | 7.84e-3 | 3.4e-6 | 9.9e-6 |
| Chua | 1.82e-3 | 1.18e-2 | 2.17e-2 | 3.2e-6 | 9.0e-6 |

## Class counts (point labels at window 30; stable in brackets; stable = not borderline, not unstable)

F2-30 and F2-60 give the same counts. Need 50 stable per class.

| System (theta) | failed | A | B | C | D | stable / borderline / unstable |
|---|---|---|---|---|---|---|
| Lorenz-63 (0.2) | 2027 | 1146 (1057) | 128 (124) | 42 (33) | 711 (608) | 1822 / 34 / 171 |
| Chua (0.2) | 1195 | 534 (487) | 10 (9) | 8 (7) | 643 (594) | 1097 / 32 / 66 |
| Rössler (0.2) | 21 | 4 (4) | 0 | 0 | 17 (17) | 21 / 0 / 0 |
| Rössler (0.1) | 371 | 82 (79) | 0 | 0 | 289 (284) | 363 / 5 / 3 |

Against the 50-stable minimum, Lorenz-63 fails class C (33), Chua fails B and C, and Rössler fails B and C at both thetas. Rössler failures at theta 0.2 are 21 here (the plan's expectation said 26 from an earlier run); at 0.1 they are 371. Since PLP is not validated, these 4-class counts are for the record; no system is estimable for 4-class T5b on DEV-1.

Owner checkpoint: the plan stops here for the owner to read this report.
