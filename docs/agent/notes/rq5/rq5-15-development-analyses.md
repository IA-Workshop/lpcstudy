# RQ5-15: development analyses on DEV-1 to DEV-4

DEVELOPMENT (DEV-1 to DEV-4): exploratory, not a hypothesis test; provisional thresholds. A pipeline check: no threshold, grid, rule or bound was changed after a result. The words "confirmed", "supported", "refuted" and "significant" are not used; "meets" and "does not meet" are the stored labels of `diagnosis.h5b_reading`. Seeds read: DEV-1 to DEV-4 only. Outputs under `runs/dev/rq5/analysis/` (git-ignored); the stages that write beside the cells go through symlinks `analysis/DEV-n -> ../DEV-n`. Code commits: a2d88c8, cbdbe43. Driver store commit: b497409.

Tool: `tools/rq5_dev_analysis.py` (stages `t5a`, `t5b`, `t5b2`, `t5c`, `t5d`, `t5e`, `t5f`); NGRC stage `tools/rq5_ngrc_stage.py` over `lpcstudy/rq5/ngrc_stage.py`; secondaries `lpcstudy/rq5/t5b_secondary.py`.

## Code defects found and fixed (each stated)

1. **T5e cost-weighted bound in the wrong unit** (`policy.evaluate_system`). `bound_gain` was the seed total over N origins and `gain` was per origin, so `gap_to_bound` read 0.99997. Fixed: the bound is divided by N (commit cbdbe43; new test against a sorted-sum reference). Only the cost-weighted secondary changed (point reductions and intervals are identical); the T5e train outputs were rerun, and the first outputs are kept in `analysis/t5e/superseded/`. This is a defect fix after a result was seen, so the corrected value is the reported one and the old one is on file.
2. **No stage wrote `errors_ngrc`** (the driver hook was never used). New `ngrc_stage` writes `ngrc_errors.npz` and `ngrc_meta.json` per cell (`store.write_ngrc`, once); `t5a.analyze_cells` reads them (test updated).

Nothing else failed. No threshold was touched.

## (a) T5a: NGRC refit per seed, Q per system (develop readings)

Procedure as frozen in `rq5-10-ngrc-frozen-draft.json`: structure of the core cell, alpha chosen per seed on the 13-value grid (1e-12 to 1e0, one edge extension) by the AM-17 loss on that seed's construction and calibration origins (3000 states x 4 draws), exclusion by more than 1 % divergent rollouts. The first 1000 test states x 4 draws are scored to 240 steps. Tool log time: lorenz63 7 min, rossler 18 min, chua 11 min per seed (CPU fits; peak RSS 1.5 to 2.0 GB).

**Device note.** The CPU context differs from the store's GPU context (DEF-0033: lorenz63 DEV-1 CPU `main_digest` 8ff10ae8 against 50e7a743 stored), so the stage builds the study on the GPU under the lock and checks `main_digest`, the library series and the test windows bitwise against the store (all passed). The fits are CPU numpy. The plan's "CPU" for this stage is therefore not enough by itself.

Per-seed alpha (and the counts; "clipped" are entries beyond 10 sigma_x, "non-finite" are non-finite predictions replaced by the clip, out of 960 000 entries):

| System | DEV-1 | DEV-2 | DEV-3 | DEV-4 | clipped / non-finite (DEV-1, 2, 3, 4) |
|---|---|---|---|---|---|
| lorenz63 | 1e-13 (extended) | 1e-11 | 1e-8 | 1e-12 (extended) | 46/1108, 55/1418, 0/0, 4/102 |
| rossler | 1e-10 | 1e-9 | 1e-9 | 1e-9 | 0/0 in all |
| chua | 1e-4 | 1e-4 | 1e-3 | 1e-6 | 0/0 in all |

Lorenz-63's pick sits at or beside the lower grid edge for DEV-1 and DEV-4 (loss differences between 1e-12 and 1e-13 are in the third digit). Excluded penalties (more than 1 % divergence): chua 5, 4, 2, 2 of 13; none elsewhere. Test divergence share within 120 steps: lorenz63 0.1 %, 0.18 %, 0, 0.

Q = NMSE(A5) / NMSE(NGRC) at h = 30, B = 10 000, block 5, level 0.95 (provisional margin 1.20):

| System | Q (pooled) | Q DEV-1 / 2 / 3 / 4 | U95 | U97.5 | p_s | U95 at blocks 20 / 40 | Seed-level t bound | Reading |
|---|---|---|---|---|---|---|---|---|
| lorenz63 | 2.22 | 3.13 / 1.25 / 2.74 / 3.11 | 3.16 | 3.38 | 0.9998 | 3.13 / 3.18 | 4.03 | U95 not below 1.20 |
| rossler | 1.98 | 2.07 / 1.90 / 1.88 / 2.08 | 2.07 | 2.09 | 1.0000 | 2.07 / 2.08 | 2.11 | U95 not below 1.20 |
| chua | 1.51 | 0.77 / 2.14 / 1.75 / 2.09 | 1.91 | 2.01 | 0.9673 | 1.86 / 1.83 | 2.76 | U95 not below 1.20 |

p_a (intersection-union) = 1.0. No system is at the margin, no bound/p disagreement, no block-sensitivity disagreement. On these four seeds the hybrid's h = 30 NMSE is above the NGRC's on every system (Q above 1.2), so the H5a reading would not hold; Q for Lorenz-63 varies by a factor of 2.5 over seeds (heavy-tailed losses). The NGRC non-finite entries are clipped to 10, which raises NGRC loss and so lowers Q; the sign of the reading does not depend on them (rossler and chua have none).

## (b) T5b: leave-one-seed-out tuning and the training-pool readings

Rössler at theta 0.2 is not estimable (A 23, D 42 distinct states of 50); lorenz63 keeps A, B, C, D (2452, 316, 75, 1377); chua keeps A and D (1329, 1844; B 28 and C 10 dropped, not merged). These counts equal the RQ5-12 report. Both models: HistGradientBoosting, the 3-setting grid, folds = leave one seed out. LPC selected `lpc` / "qn" for both systems; the empirical side selected `history_full` (lorenz63) and `history_base` (chua), all with "qn".

Out-of-fold paired bootstrap on the training pool (B = 2000, block 5, per-seed strata; this is the pool the models were tuned on, so it is a development reading of the training pipeline, not a held-out estimate):

| System | F1 LPC | F1 empirical | dF1 | dF1 per training seed (1/2/3/4) | range |
|---|---|---|---|---|---|
| lorenz63 | 0.801 | 0.768 | +0.033 | +0.017 / +0.032 / +0.028 / +0.056 | 0.017 to 0.056 |
| chua | 0.803 | 0.797 | +0.006 | -0.003 / -0.003 / +0.019 / +0.011 | -0.003 to 0.019 |
| average (2 systems) | | | **+0.0196** | | lower 95 % bound +0.0065, 2.5 % bound +0.0040, p_b = 0.006 |

Reading: "does not meet; not replicated across training seeds": the lower bound is above 0 but dF1_avg is below the 0.05 practical criterion, and the range over seeds contains 0 (chua). Empty-class resamples: 0.

Secondaries (same procedure, out of fold; `analysis/t5b/t5b_secondary.json`):

| Secondary | lorenz63 dF1 | chua dF1 | Average | Reading |
|---|---|---|---|---|
| a. all failed origins, point labels | +0.033 | +0.007 | +0.0199, lower +0.0073 | does not meet; not replicated |
| b. no residual block | -0.026 | +0.037 | +0.0059, lower -0.014 | does not meet; not replicated |
| c. binary CP-responsive (A or C) | +0.012 | +0.004 | +0.0083, lower +0.0037 | does not meet; not replicated |
| c. binary PLP-responsive (B or C) | -0.005 | not estimable (only D) | one system | inconclusive |
| e. Rössler, theta 0.1 (supporting; never in the average) | A 359, D 905 distinct states, C 1, B 0: estimable with A, D | | +0.024 | |

Dropping the residual block lowers macro-F1 from about 0.80 to 0.55 to 0.58: the residual features carry most of the signal for both families. (d) is the range column above. The PLP-responsive binary task is empty on chua and on Rössler because G2 produces (almost) no PLP-responsive origin (AM-42).

## (c) T5d and T5e train stages (DEV-1 to DEV-4, out-of-fold where models are used)

T5d part A (allocator explanation, 2000 origins per system; unadjusted intervals):

| System | Fidelity (mean Spearman) | Deletion rate | Faithful (both >= 0.5) | Stability: mean / min pairwise Spearman (need min >= 0.8) | Kendall W |
|---|---|---|---|---|---|
| lorenz63 | 0.877 | 0.998 | yes | 0.733 / 0.600, not stable | 0.76 |
| chua | 0.829 | 0.948 | yes | 0.779 / 0.632, not stable | 0.75 |
| rossler | 0.653 | 0.896 | yes | 0.816 / 0.632, not stable | 0.82 |

T5d part B (failure explanations, stable failed origins, gated per intervention): lorenz63 B1 +0.208 consistent, B2 +0.064 inconclusive, B4 agreement 0.539 against majority rate 0.898, B5 CP +0.408 and PLP +0.214 consistent. Chua: B1 +0.147 consistent, B5 CP +0.104; the PLP gate (33 origins "on" states) fails, so B2, B4, B5-PLP are not estimable. Rössler: not estimable at theta 0.2 (as AM-22 expects).

T5e (all origins, primary budget beta = 0.25, mean relative reduction of the 30-step window loss; costs from the DEV-1 cell meta; the PLP action is G2, not validated):

| System | LPC policy | Empirical policy | Oracle | LPC minus empirical, unadjusted 95 % interval | Reading |
|---|---|---|---|---|---|
| lorenz63 | 0.313 | 0.382 | 0.498 | [-0.091, -0.045] | empirical better |
| chua | 0.082 | 0.069 | 0.210 | [-0.061, 0.093] | not resolved |
| rossler | 0.012 | 0.007 | 0.073 | [0.002, 0.007] | LPC policy better (tiny scale) |
| average | 0.136 | 0.153 | | [-0.043, 0.010] | not resolved |

Cost-weighted budget (after the fix): the LP bound per origin is 0.0141 (lorenz63), 0.0012 (chua), 2e-5 (rossler); the realized gap to the bound is 0.28 to 0.31 (LPC) and 0.19 (empirical) on lorenz63, 0.56 to 0.58 on chua, 0.82 to 0.86 on rossler. The bound and the gains are the same for beta 0.1, 0.25 and 0.5 on every system: the budget beta N c_PLP always buys every useful CP action (CP costs about 1e-6 s, PLP 1e-3 to 5e-3 s per origin), so the cost-weighted budget does not bind.

## (d) T5c dry run on DEV-2 (shift targets, jackknife precision, clip categories)

`shift.run` on the stored DEV-2 cells, resamples 2000, horizons 30, 60 and 120 steps, modifications `lib` (1e4 to 1e5) and `noise` (1 % to 2 %); 1000 test states, M = 800 in G = 8 groups. Horizon 30 (1 LT, the reference), per system and modification:

| System | Mod. | B1 RMS SE_J all states (fires > 0.05) | interior | SE ratio M = 400 / 800: median, RMS | Categories II / IB / BI / BB-same / BB-cross | MAE empirical / LPC | MAE reading |
|---|---|---|---|---|---|---|---|
| lorenz63 | lib | 0.040 no | 0.039 no | 1.44, 1.49 | 1832 / 872 / 755 / 535 / 6 | 1.032 | LPC better, size undetermined |
| lorenz63 | noise | 0.050 no | 0.056 **yes** | 1.41, 1.59 | 2244 / 460 / 369 / 925 / 2 | 0.972 | empirical better |
| chua | lib | 0.054 **yes** | 0.061 yes | 1.37, 1.55 | 2072 / 715 / 616 / 587 / 10 | 0.975 | undetermined (guard) |
| chua | noise | 0.065 **yes** | 0.071 yes | 1.37, 1.51 | 2340 / 447 / 409 / 803 / 1 | 1.002 | undetermined (guard) |
| rossler | lib | 0.027 no | 0.031 no | 1.34, 1.41 | 2139 / 754 / 628 / 477 / 2 | 1.002 | no practical difference |
| rossler | noise | 0.028 no | 0.032 no | 1.34, 1.39 | 2448 / 445 / 337 / 769 / 1 | 1.008 | no practical difference |

At 60 steps B1 also fires for lorenz63 (both modifications) and chua (both); at 120 steps only the chua noise interior row fires (0.0525). Rössler never fires. The SE ratio stays in [1.2, 1.7] in every row (median 1.34 to 1.45, RMS 1.39 to 1.59), so B1 is not marked unreliable. Counters: error clips 0; draw counters 0 except 9 algorithm-internal non-finite LM costs per condition on lorenz63 (reported, rejected by the algorithm); flagged degenerate 0, ties 0, kappa floor 0, learner fold failures 0; thin-meaningful flag false in every row at 30 steps. Meaningful states at 30 steps (lorenz63 lib): 483 (switches 163). BB-cross is rare (0 to 10 at 30 steps), so cross-type states are not analyzed separately.

## (e) T5f dry run on DEV-2 via the sweep layer

`sweep.build_manifest("DEV-2")` lists 42 cells, equals the stored manifest, and every cell is in the store (0 missing). Every noise and library variation (7 rows) of each core system was read against the base with `sweep.persistence_reading` and `count_readings`. There is no T5f primary on the sweep cells yet (NGRC exists for the core cell only, and no analysis `run` consumes `overrides.json`), so the contrast is a stand-in: A5 against CP NMSE at h = 30, first 1000 states, paired resamples (2000), two-sided 95 % percentile intervals. All 21 readings are "persists" (Q about 0.10 to 0.24 in every cell). This checks the wiring (manifest, cell keys, paired difference, readings, counts), not any T5f result.

## Things that would force or suggest a plan change (not applied)

1. **RQ5-18 and T5f NGRC compute and device.** The NGRC stage needs the store's device for the context (GPU lock for the context build), and the fits take about 0.6 h per seed per core cell. T5f's T5a variation rows need NGRC fits for the 7 sweep cells of each system and seed, including n_lib 1e5 (12 GB guard): a few hours per seed, far above the "CPU about 2 h" of RQ5-18. The master plan's RQ5-18 estimate and slot should change.
2. **T5f has no variation-aware analysis entry points.** `sweep.adapt_run` writes `overrides.json`, but no `run` (t5a, t5b, t5c, t5e) reads it, and `t5a.run` and the others return no `primary` key. RQ5-20 needs per-variation primaries (T5a Q on sweep cells, T5b/T5e on enhanced libraries, T5c on pairs) built before the freeze, since the freeze covers `lpcstudy/` code (P2).
3. **T5d part B and T5b secondary rows at Rössler theta 0.1.** The T5b secondary (e) exists in `t5b_secondary`; T5d part B and the T5e supporting row at theta 0.1 are not implemented (`explain.failure_data` fixes theta 0.2). If these rows are wanted, they must be added before the freeze.
4. **T5c label-noise guard B1 fires on Chua (all rows) and on Lorenz-63 (noise, interior), against AM-35's stated expectation of "one system".** B1 turns the MAE readings to "undetermined". This is a reading consequence, not a defect; M = 800 or the guard is a plan decision.
5. **Cost-weighted T5e budget does not bind** (CP is about 1000 times cheaper than PLP), so beta 0.1, 0.25 and 0.5 give identical cost-weighted results. Informational; the secondary as specified is uninformative.
6. **Expected development readings the plan should anticipate.** H5a: Q above 1.2 for all systems (p_a = 1.0). H5b: dF1_avg about 0.02, below the 0.05 practical criterion (two systems only). Both are readings under fixed provisional thresholds, not reasons to change them.
7. **T5d allocator stability** (min pairwise Spearman >= 0.8) is not met on any system at 4 seeds (0.60 to 0.63); the AM-30 rule is the minimum, so this stays a reading.
8. **Lorenz-63 alpha at the grid edge** for two of four seeds after the one extension. The alpha rule allows one extension; held-out seeds may do the same.
9. **Hyperchaos T5a** (`rossler_hyper`, AM-20) was not run in RQ5-15 (its contexts take about 1 h each on the GPU; `t5a.SPEC` lists three systems). If it stays in T5a, the NGRC stage and a spec change are needed before the freeze.
