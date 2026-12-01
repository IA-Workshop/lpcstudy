# RQ5-10: NGRC tuning on DEV-1 (stages 1 and 2, B1 to B4, memory guard)

Branch `rq5-10` from `wu/rq5-central-fair` (after the RQ5-09 merge). DEV-1 only; CPU; `LPC_THREADS=4`, one BLAS thread per worker. Label on every number: **DEVELOPMENT (DEV-1): exploratory, not a hypothesis test; provisional thresholds.** No DEV-3 to DEV-14, no sealed seed, no test-split origin was read: the tuning data are the construction (2000) and calibration (1000) splits with E = 4 draws, plus the library series of the cell.

Code: `lpcstudy/rq5/tuning.py`, `tools/rq5_tune.py` (stages), `tools/rq5_tune_report.py`, `tools/rq5_tune_am18.py`, `tests/unit/test_rq5_tuning.py` (9 tests, run once: 9 passed). Contexts come from `Study.context` on CPU with the Lyapunov cache of the DEV-1 reproduction (lorenz63, rossler, chua) and the RQ5-09 GPU cache (rossler_hyper, same values for D = 7 and D = 10). Raw logs: `rq5-10-search-log/` (one gzipped JSON-lines file per system and stage and per stage 2 cell, one JSON per selection). Draft structure for the freeze file: `rq5-10-ngrc-frozen-draft.json`.

## Procedure as run

- **Loss.** Mean squared error at h = 30 in sigma_x units against the noise-free future, error clipped at 10 sigma_x, non-finite predictions counted as the clip (counted per pair as `nonfinite_h30`). All E = 4 draws on construction and calibration (AM-17).
- **Exclusion.** A pair is excluded when more than 1 % of its 12 000 rollouts are non-finite or leave |y| <= 10 within 120 steps. Ties go to fewer features, then to the smaller tuple.
- **Grid** (plan 2.3): k 2 to 7, s in {1,2,3,4,5,6,8,10} with (k-1)s <= (D-1)tau, m in {2,...,21} with C(k+m,m) <= 3000, monomial or Chebyshev, 13 alphas 1e-12 to 1e0. `odd_only` for lorenz63 and chua only, and only for odd m (an even m adds no feature). Structures: lorenz63 1094, rossler 548, chua 1094, rossler_hyper D = 7 686, D = 10 648 (x 13 alphas each).
- **Screen (a deviation from the plan text, made for cost).** The plan scores every pair on all origins to 120 steps. That was about 100 CPU-hours per system at four cores shared with other work. Instead every (structure, alpha) pair is scored to 30 steps on a fixed subsample of origins (all 4 draws), and only the best pairs by that screen loss are scored on all 3000 origins to 120 steps. **Only the full-data loss selects.** The log keeps both losses for every pair, so what the screen dropped is visible. The screen can drop a pair that the full data would have ranked first; this is not measured. Settings changed during the run for time (see "Deviations"): lorenz63 screen 500 origins and 300 promoted pairs; the other four systems 300 origins and 150 pairs.
- **Edge rule.** If the stage 1 pick sits at the k, m or alpha grid edge, that axis is extended one step once (k + 1, m + 4 or down to 1, alpha x 10 or / 10), the new slab is searched the same way, and the pick is redone. B2 asks whether the final pick is at the (extended) edge.
- **Stage 2.** Seven cells per system (rho 0.5, 2, 5 % at n_lib 10^4; n_lib 1000, 3162, 31 623, 10^5 at 1 %): top 10 structures of stage 1 (ranked by their best non-excluded full loss), all 13 alphas screened, the best pairs scored in full. alpha is extended once if the pick is at an alpha edge.
- **Memory guard (AM-19).** `memory_guard(rows, features)` raises `MemoryError` unless MemAvailable >= 12 GB x rows / 1e5 (floor 1 GB); it runs before every fit, and `peak_rss_gb` is logged per pair. It never refused (about 110 GB were free). The largest peak RSS logged by the main process was 7.8 GB (n_lib 10^5, rossler_hyper); worker processes are not included in that figure.

## Selected configurations, stage 1 (core cell: rho 1 %, n_lib 10^4)

| System | k | s | m | basis | odd_only | alpha | features | selection loss | calibration NMSE(30) | persistence | B1 | B2 | B3 divergent |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| lorenz63 | 7 | 5 | 5 | monomial | no | 1e-11 | 791 | 0.0101 | 0.0096 | 1.740 | pass | pass | 0.025 % |
| rossler | 7 | 3 | 6 | monomial | no | 1e-10 | 1715 | 0.00038 | 0.00039 | 3.336 | pass | pass | 0 |
| chua | 4 | 8 | 11 | chebyshev | yes | 1e-4 | 784 | 0.0114 | 0.0081 | 1.841 | pass | pass | 0 |
| rossler_hyper D = 7 | 5 | 5 | 9 | chebyshev | no | 1e-4 | 2001 | 0.0626 | 0.0619 | 2.317 | pass | pass | 0 |
| rossler_hyper D = 10 | 6 | 4 | 7 | chebyshev | no | 1e-4 | 1715 | 0.0786 | 0.0958 | 2.385 | pass | pass | 0.05 % |

Selection loss is on construction + calibration (3000 origins x 4); the calibration NMSE and the checks use the 1000 calibration origins x 4 draws only. Climatology (predict the mean) gives 0.955, 1.021, 0.983, 1.003 and 1.079 on the same origins; B1 is read against the plan's 0.5 (climatology = 1) and against half the persistence value. All five pass B1 by a wide margin (largest ratio to persistence: 0.04).

- **B2 and the extension.** lorenz63 and rossler picked k = 7 (the grid edge) first. The k = 8 slab was searched (lookback limits it to s <= 4 and s <= 2); k = 7 stayed best, so the final pick is interior to the extended grid and B2 passes. chua and both hyperchaos cases were never at an edge. s was at an edge (1 or 10) for none. B2 covers alpha, k and m as the edge rule does.
- **B3.** Divergence within 120 steps on the calibration origins is at most 0.05 %. Excursions outside the training range (rollout steps, not rollouts): lorenz63 155, rossler 0, chua 17, D = 7 0, D = 10 22 (counted, never clamped).
- **Exclusions.** Pairs excluded by the divergence rule among those scored in full: lorenz63 2, rossler 1, chua 2, D = 7 60, D = 10 59. The hyperchaos systems have many pairs with unstable rollouts at small alpha; none of them was selected.
- **AM-18.** The unconstrained h = 30 optimum (lowest full loss including excluded pairs) is the selected configuration for all five systems (`rq5-10-search-log/am18.json`). The selection objective is the h = 30 loss itself, so the optimum and the pick coincide, and there is no sensitivity row to carry.

Stage 1 sizes: pairs scored by the screen 14 846, 7332, 14 222, 8918, 8424 (including the extension slabs); pairs scored in full 360, 210, 150, 150, 150 (lorenz63's count includes the extension). Non-finite screen losses: 0 in every system (non-finite predictions are clipped, not dropped; the per-pair counts are in the logs).

## Stage 2 selections (structure and alpha per cell; full loss on 3000 x 4 origins)

| System | cell | k | s | m | basis | odd | alpha | loss | pairs promoted |
|---|---|---|---|---|---|---|---|---|---|
| lorenz63 | rho 0.5 % | 8 | 4 | 5 | chebyshev | yes | 1e-9 | 0.0044 | 30 |
| lorenz63 | rho 2 % | 7 | 5 | 5 | chebyshev | yes | 1e-9 | 0.0262 | 30 |
| lorenz63 | rho 5 % | 8 | 4 | 5 | chebyshev | no | 1e-6 | 0.0985 | 30 |
| lorenz63 | n 1000 | 8 | 4 | 5 | chebyshev | yes | 1e-6 | 0.0146 | 30 |
| lorenz63 | n 3162 | 8 | 4 | 5 | monomial | yes | 1e-7 | 0.0140 | 30 |
| lorenz63 | n 31 623 | 8 | 4 | 5 | chebyshev | no | 1e-10 | 0.0115 | 30 |
| lorenz63 | n 10^5 | 7 | 5 | 5 | monomial | yes | 1e-9 | 0.0127 | 30 |
| rossler | rho 0.5 % | 7 | 3 | 6 | monomial | no | 1e-11 | 0.0001 | 12 |
| rossler | rho 2 % | 7 | 3 | 6 | monomial | no | 1e-10 | 0.0015 | 12 |
| rossler | rho 5 % | 7 | 3 | 6 | monomial | no | 1e-7 | 0.0085 | 12 |
| rossler | n 1000 | 7 | 3 | 6 | monomial | no | 1e-6 | 0.0007 | 12 |
| rossler | n 3162 | 7 | 3 | 6 | monomial | no | 1e-8 | 0.0005 | 12 |
| rossler | n 31 623 | 7 | 3 | 6 | monomial | no | **1e-13** | 0.0003 | 12 |
| rossler | n 10^5 | 7 | 3 | 6 | chebyshev | no | **1e-13** | 0.0003 | 12 |
| chua | rho 0.5 % | 4 | 8 | 11 | chebyshev | yes | 1e-5 | 0.0045 | 6 |
| chua | rho 2 % | 5 | 6 | 9 | chebyshev | yes | 1e-5 | 0.0324 | 6 |
| chua | rho 5 % | 6 | 5 | 7 | chebyshev | yes | 1e-6 | 0.1293 | 6 |
| chua | n 1000 | 6 | 5 | 7 | monomial | yes | 1e-6 | 0.0167 | 6 |
| chua | n 3162 | 5 | 6 | 9 | monomial | yes | 1e-9 | 0.0121 | 6 |
| chua | n 31 623 | 5 | 6 | 9 | monomial | yes | 1e-12 | 0.0087 | 6 |
| chua | n 10^5 | 5 | 6 | 9 | chebyshev | yes | **1e-13** | 0.0083 | 6 |
| hyper D = 7 | rho 0.5 % | 5 | 5 | 9 | chebyshev | no | 1e-4 | 0.0590 | 18 |
| hyper D = 7 | rho 2 % | 6 | 4 | 7 | chebyshev | no | 1e-5 | 0.1424 | 6 |
| hyper D = 7 | rho 5 % | 6 | 4 | 6 | chebyshev | no | 1e-6 | 0.1664 | 6 |
| hyper D = 7 | n 1000 | 6 | 4 | 7 | chebyshev | no | 1e-3 | 0.2381 | 6 |
| hyper D = 7 | n 3162 | 5 | 4 | 9 | chebyshev | no | 1e-5 | 0.1922 | 6 |
| hyper D = 7 | n 31 623 | 5 | 5 | 9 | chebyshev | no | 1e-6 | 0.1428 | 6 |
| hyper D = 7 | n 10^5 | 5 | 5 | 9 | chebyshev | no | 1e-6 | 0.0261 | 18 |
| hyper D = 10 | rho 0.5 % | 4 | 6 | 11 | chebyshev | no | 1e-5 | 0.0877 | 18 |
| hyper D = 10 | rho 2 % | 5 | 6 | 9 | chebyshev | no | 1e-6 | 0.1313 | 6 |
| hyper D = 10 | rho 5 % | 5 | 6 | 9 | chebyshev | no | 1e-5 | 0.1728 | 6 |
| hyper D = 10 | n 1000 | 6 | 5 | 7 | chebyshev | no | 1e-3 | 0.1901 | 6 |
| hyper D = 10 | n 3162 | 6 | 4 | 7 | chebyshev | no | 1e-4 | 0.1313 | 6 |
| hyper D = 10 | n 31 623 | 5 | 6 | 9 | chebyshev | no | 1e-7 | 0.1346 | 6 |
| hyper D = 10 | n 10^5 | 4 | 6 | 11 | chebyshev | no | 1e-10 | 0.2213 | 6 |

("pairs promoted" is the number scored in full in the last pass; where a pass found no admissible pair the promoted count was tripled and the cell searched again: hyper D = 7 and 10 rho 0.5 % and hyper D = 7 n 10^5, which are the 18s.) Each selection is the best of its cell's full-scored pairs, not an exhaustive search of the top 10 structures, because of the screen.

- **Alpha at the extended edge.** rossler n 31 623 and n 10^5 and chua n 10^5 (and chua n 31 623, where 1e-12 beat the extension 1e-13) ended at or beside the lower alpha edge 1e-13 after the single extension. The edge rule allows one extension, so these cells are reported as at an alpha edge. At these sizes the fit is nearly unregularized; the held-out per-seed alpha re-selection runs over the same grid and will probably select the smallest alpha again.
- The hyperchaos loss at n 10^5, D = 10 (0.221) is above its n 3162 and n 31 623 values: the selected structure is not monotone in n_lib there. Not investigated.
- Sweep cells keep the core structure's family (k 4 to 8, s 3 to 8, m 5 to 11) but not always the core pick; structure per cell is frozen (draft file), alpha is re-selected per seed.

## B4: [G] reference mode (deviation from AM-16)

Noise-free full-state Lorenz-63, dt 0.025, k = 2, s = 1, quadratic with a constant (28 features), alpha 2.5e-6 on the summed loss, 400 training points, solve_ivp DOP853 rtol 1e-12; pass means the error stays below 0.2 sigma_x for the 88 steps of 2 Lyapunov times (1.1 time units each). `rq5-10-search-log/b4.json`.

| unit_scale | start 0 | start 40 time units |
|---|---|---|
| 1 (AM-16 as written, no rescaling) | **fail**, leaves the band at step 5 | **fail**, step 16 |
| 10 | pass | **fail**, step 21 |
| 20 | pass | pass |
| 40 | pass | pass |

**B4 does not pass under AM-16 as written.** With no rescaling alpha = 2.5e-6 is negligible against raw features of order 10^3 and the fit is effectively unregularized, so the near-collinear taps amplify the Euler residual. B4 passes only with a fixed divisor of the series (`unit_scale` 20 or 40, the chosen reference value 20 for `ngrc.py`'s test), which deviates from AM-16's "no rescaling". The divisor was chosen after seeing the failure; it is not data dependent, the pass holds at two divisors and two starting points, and the literal reading is kept as a failing documented case (`test_b4_literal_reading_leaves_the_band`). The owner must be told: B4 is a **qualitative** check against a 2 LT bound (no [G] error value was found), and it is satisfied in a modified [G] mode, not in AM-16 mode. B4 does not feed any selection.

## Deviations and things to know

1. **Screen before full evaluation** (above). Not in the plan; chosen for cost.
2. **Search effort differs between systems.** The first system (lorenz63) ran with a 500-origin screen and 300 promoted pairs, and stage 2 with 30 promoted pairs. After its stage 1 took 69 minutes of search on shared CPUs, the budget forced 300 origins and 150 pairs for the other systems, and stage 2 promotion of 12 (rossler) and 6 (chua and both hyperchaos cases), with a tripling retry when no promoted pair was admissible. The differences are in the per-system tables and the logs. They are a procedure inconsistency, not a tuned choice: nothing was changed after any calibration NMSE was read in order to improve it.
3. **B2 reads alpha, k and m** (the plan's edge rule). s is reported separately (at an edge for none of the selected structures).
4. **even `m` for `odd_only`** is skipped as a duplicate of `m - 1`.
5. **Stage 2 top 10** is ranked by stage 1 full loss per structure, over structures in the extension slab too.
6. **Calibration is part of the selection data** (AM-17), so the B1 to B3 numbers are optimistic about out-of-sample behavior by construction; they are credibility checks, not forecasts. The held-out test split was not touched.
7. `odd_only` uses the AM-15 center `c = -obs_mean / obs_scale` as built in `ngrc.py`; nothing new.
8. A first attempt of stage 2 on the hyperchaos systems stopped on its first cell (no admissible pair among 6); the retry was added and the stage rerun from the start of that cell. No result had been read.
9. Wall time: about 7.5 h of elapsed time (17:26 to 00:51) shared with a GPU run on the same machine; the plan estimate was about 8 h.

## Draft NGRC structure for the freeze file

`rq5-10-ngrc-frozen-draft.json` holds, per system and cell, the structure (k, s, m, basis, odd_only) and the DEV-1 alpha, the alpha re-selection rule, the loss, the exclusion rule, the rescaling convention, and the choice D = 7 for rossler_hyper (D = 10 as the sensitivity row, as in RQ5-09). Items the freeze must still state: the screen and promotion sizes above, the 13-value alpha grid with the one extension, and the fact that the structure of every cell was tuned on DEV-1 calibration and construction origins only.

## Reproduce

```
python tools/rq5_tune.py --tag lorenz63 --out runs/dev/rq5/tuning --cache <dir with lyapunov.json> --workers 4
python tools/rq5_tune.py --tag b4 --out runs/dev/rq5/tuning
python tools/rq5_tune_report.py --tuning runs/dev/rq5/tuning --frozen docs/agent/notes/rq5/rq5-10-ngrc-frozen-draft.json
python tools/rq5_tune_am18.py runs/dev/rq5/tuning
```
(tags: lorenz63, rossler, chua, hyper7, hyper10; `--screen`, `--promote`, `--promote2` set the sizes.)
