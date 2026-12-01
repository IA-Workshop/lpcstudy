# RQ5 plan: T5c (state-specific CP weight shifts) and T5f (robustness sweep)

Planner: claude-opus-5-5, 2026-11-15, branch `wu/rq5-central-fair`. Source: "Central Fair Experiments.pdf" §6 (T5c), §9 (T5f), §3, §10, §14. DEVELOPMENT work, development seeds only. Every number it produces carries `DEVELOPMENT (DEV-n): exploratory, not a hypothesis test` (`contribution.LABEL`). No confirmatory seed, no `--confirmatory`, and no sealed dump is read. That includes the `phasej-CONF-*` dumps under `lpcstudy-wt/`.

Companion plans: `plan-t5a.md` (T5a and the shared dataset infra) and `plan-t5bde.md`. Where they fix a shared convention (package layout, seed allocation, raw-history window), that convention governs and this plan adapts.

## 1. Scope

**In.**
- **T5c.** For each state, compute Δw* = w*(modified) − w*(baseline) for two modifications. *lib*: (ρ 1%, n_lib 1e4) → (1%, 1e5). *noise*: (1%, 1e4) → (2%, 1e4). Compare matched predictors of Δw*: deployable LPC against empirical, with a constant baseline and an oracle-LPC reference. Primary horizon H_ref = 1 LT (30 steps). Systems: lorenz63, rossler, chua.
- **T5c variation grid.** Run as part of T5f; it serves the PDF's "variation across systems, noise, and library sizes".
- **T5f.** A sweep layer: parameterized re-runs of the T5a, T5b, T5c and T5e entry points over noise, library size, horizon, labeled-data size and changed conditions, plus one validated higher-dimensional system.

**Out.**
- New forecasters or interventions (T5a and T5b own them).
- Any change to frozen pipeline, verdict or statistics code.
- Any confirmatory round.
- A modified-condition LPC profile as a predictor input (a possible follow-up).
- hyper_jha and lorenz96_4: no published λ_max referent, and their gate was not re-run at HEAD.
- hindmarsh_rose: 3-D.

## 2. What exists and is reused

| Need | Existing code |
| --- | --- |
| Per-state w*, curvature, excess | `oracle.oracle_weight`, `oracle.curvature`, `oracle.excess_mse` (Theorem P1) |
| Oracle moments over observation-noise draws (common random numbers) | `ensemble.ensemble_moments(setup, library, split, unit_noise, horizons, reference_horizon=...)` |
| Forecasters and conditions | `pipeline.Study.context`, `Study.setup` (estimator retrained per ρ), `ensemble.AnalogLibrary.build(ctx, ρ, n_lib, cfg.horizon_max)` (nested libraries, Theiler) |
| Baseline deployable profile and eval draws | `Study.run_cell(system, ρ, n_lib, core=True, with_evals=True)`; `allocation.ProfileProxies.fit(...)` exactly as `pipeline.fit_rules` lines 818–824; `allocation.deployable_profile` |
| Matched learner, blocked CV, jobs | `contribution.GRID`, `Learner`, `FitJob`, `run_job`, `select_setting`, `state_loss` |
| Bootstrap and readings | `statistics.block_resample_indices`, `percentile_interval`, `endpoint_mc_error`; `ablation.ratio_reading_reason` (margin 1.05, 50-state guard) |
| Reproduction reference | DEV-1 dump `lpcstudy-wt/run/phj-f701a47/runs/dev/phj-DEV-1/full/states/<sys>.npz`: groups `sweep/rho=…|n_lib=…/w_star_href` (and E_C, E_P, C, halves), `split/test/profile_deployable`. The forecasting code is identical from f701a47 to HEAD (empty `git diff` on ensemble, estimation, data, systems, pipeline, oracle, dynamics and embedding). |

**Design inspection already done (DEV-1 dump only, M = 200, H_ref; no predictor was fitted).** DEV-1 is therefore the design and reproduction seed, and its numbers enter no estimate.

| Quantity, per system | Measured |
| --- | --- |
| Share of states with w*_base = 0 | 28–30% |
| Share of states with w*_base = 1 | ≤ 2% |
| Smallest relative curvature κ/(E_C+E_P) | 0.34 (none near-degenerate) |
| Half-split SE of Δw*: median | 0.013–0.022 |
| Half-split SE of Δw*: RMS (heavy tail) | 0.048–0.082 |
| Share of states with \|Δw*\| ≥ 0.10 | 39–53% |
| Share of states crossing 0.5 | 12–16% |

## 3. T5c design

**States and splits.** Preset `full`, development seeds. Training is the construction and calibration splits: 3000 states, in time order. Test is the test split: 1000 states, later on the trajectory, so they are independent states. Evaluation noise draws are independent of the oracle draws.

**Conditions.** A condition is a pair (ρ, n_lib). The noise change alters the query noise, the library noise and the PLP estimator (retrained at 2%). This is the same as the H2a sweep.

**Target (oracle label; evaluation only).** For each state and condition, use M = 800 observation-noise draws from a new stream:

```
make_rng(seed, system, D, split, "rq5-t5c-oracle")  # shape (n_split, 800, D)
```

- The same unit noise is used for every condition of a state (common random numbers, so the Monte Carlo errors in Δw* partly cancel).
- The draws are processed as G = 8 groups of 100. For each group, call `ensemble_moments` on `unit_noise[:, 100g:100(g+1)]` with horizons (30, 60, 120) and `reference_horizon=30`.
- The full moments are the mean over groups.
- `shift_targets` gives κ, u, w* = clip(u, 0, 1) and Δw*, using the arithmetic of `oracle_weight`.

**Monte Carlo error (fixed now).**
- **Per-state SE.** Leave-one-group-out jackknife: SE_J(Δw*) = sqrt((G−1)/G · Σ_g (Δw*_(−g) − mean)²).
- **Expected size at M = 800.** Scaled from the DEV-1 inspection by sqrt(200/800): median 0.006–0.011, RMS 0.024–0.041.
- **Guard B1.** If RMS SE_J > 0.05 for a (system, modification) at 1 LT, its MAE rows read "undetermined (label noise)".
- **Label-noise floor.** Each MAE is reported beside its floor, mean_i SE_J,i · sqrt(2/π) (the MAE of a perfect predictor).
- **Effect on the ratio.** Label noise inflates both MAEs, so the ratio is biased toward 1 (conservative).

**Clip.** The primary target is the clipped Δw*, as in the PDF. Each state is put in one of five categories, counted and reported, with no state dropped or replaced:
- II: interior in both conditions;
- IB: interior at baseline, clipped after;
- BI: clipped at baseline, interior after;
- BB-same: clipped at the same bound in both (Δw* = 0 exactly);
- BB-cross: clipped at opposite bounds (0 ↔ 1).

The unclipped Δu is reported, and so is a secondary MAE on the II states.

**Near-degenerate curvature.**
- A state is flagged if κ < 1e-300 (the floor of `oracle_weight`; also a sentinel) or κ/(E_C+E_P) < 0.01 in either condition.
- Flagged states stay in the primary analysis. Their w* is still the exact minimizer of the sample V(w), and SE_J carries their imprecision.
- The flags are counted. If any state is flagged, a sensitivity row excludes the flagged states.
- 0 flags are expected at 1 LT; 2 and 4 LT may have some.

**Meaningful shift.** δ = 0.10, fixed now. Justification:
- it equals the H2a(i) band edge (v3, 0.1 in weight units);
- it is ≥ 9× the expected median SE_J and ≥ 2.4× the expected RMS SE_J;
- it gives balanced classes (39–53% of states at M = 200);
- ignoring such a shift costs exactly κ·0.01 of excess MSE for an interior state (P1(a)). This cost is reported per system and is not claimed as a fixed percentage.

Sensitivity rows use δ = 0.05 and δ = 0.20.

**Switch.** The preferred forecaster is CP if w* > 0.5 and PLP if w* < 0.5. A state switches if its preference flips and |Δw*| ≥ δ; the δ condition guards against Monte Carlo flips. Ties at exactly 0.5 are counted.

**Predictors.** All use the same `contribution.GRID`, the same 5-fold blocked CV in time order, the same training states and rows (E = 4 evaluation draws per state, weight 1/E each), and squared loss. Separate models per system, modification and horizon.

| Row | Inputs |
| --- | --- |
| LPC (primary) | Deployable baseline profile (n, 4, 4) |
| Empirical (primary) | Noisy baseline delay vector X_t + ρz (n, 4, 7): the observation CP and PLP receive. If plan-t5a.md defines a longer raw window, it is added as row "X-long". |
| Constant | Training mean of Δw*: the H2a-type average shift |
| X+F (secondary) | Delay vector and profile |
| Oracle LPC (reference, not deployable) | `profile_oracle` |
| Baseline weight (for switches only) | One allocation model per input set, on u_base with κ-weighted `kappa_excess` loss (phase J A-job form) |

A predicted switch is ŵ_base and ŵ_base + Δŵ on opposite sides of 0.5, together with \|Δŵ\| ≥ δ.

**Outcomes.** Per (system, modification, horizon, seed), each with a paired moving-block bootstrap interval. Blocks of 5 test states in time order, B = 2000, one index set shared by all rows: `make_rng(seed, system, "bootstrap", "rq5-t5c")`.
1. **MAE of Δŵ.** Per state, the mean over draws of |Δŵ_ij − Δw*_i|. The primary contrast is R = MAE(emp)/MAE(LPC). Also MAE(const)/MAE(LPC).
2. **Direction accuracy** on the test states with \|Δw*\| ≥ δ: the share with sign(Δŵ) = sign(Δw*). Also macro-F1 over three classes (down, none, up), with predictions thresholded at ±δ. Constant row as the baseline.
3. **Switch identification:** F1 of the switch class and balanced accuracy.
4. **Variation:** see T5f (§5).

**Readings (no verdict).**
- R is read by `ablation.ratio_reading_reason`, with the words mapped as follows:

  | Ratio reading | T5c wording |
  | --- | --- |
  | lowers | empirical better |
  | negligible | no practical difference |
  | small | LPC better, small |
  | substantial | LPC better, ≥ 5% |
  | needed, size not determined | LPC better, size undetermined |
  | undetermined | undetermined |

- Differences in direction accuracy and switch F1 are read as "LPC higher" or "LPC lower" when the 95% interval excludes 0, and "no difference shown" otherwise.
- Guards: fewer than 50 meaningful test states, or fewer than 20 switches, reads "undetermined (n)", plus guard B1.
- The named primary rows are 6: R at 1 LT × 2 modifications × 3 systems. Everything else is secondary. No Holm adjustment (no formal hypothesis); the intervals are labeled unadjusted 95%.
- Seeds: estimates on DEV-3, DEV-4, DEV-5, DEV-6, DEV-7, per seed, with no pooling. "Consistent" means the same reading on ≥ 4 of the 5 seeds (the DC-2 pattern).

## 4. T5c acceptance criteria (fixed before any T5c result)

| # | Check | Reference | Tolerance and why |
| --- | --- | --- | --- |
| A1 | `shift_targets` against `oracle_weight` and `curvature` on random moments, and a 3-state hand example | Existing tested P1 arithmetic; closed form | Bitwise (same operations); hand example 1e-15 |
| A2 | Combining groups (G = 8 × 100) against a one-pass mean over 800 draws | Synthetic per-draw arrays, and the smoke `ensemble_moments` with groups = 1 against groups = 8 | \|Δ\| ≤ 1e-13 · mean\|e_C e_P\| for C (C can be near 0); ≤ 1e-13 relative for E_C and E_P. Summation round-off is ≤ log2(800)·ε ≈ 2e-15 per term, so this leaves a 50× margin. |
| A3 | SE_J calibration | Bivariate Gaussian (e_C, e_P) with known moments, u = 0.4; the SD of ŵ over R = 2000 replicates, M = 800, G = 8 | RMS SE_J within ±10% of the empirical SD. The MC error of the SD is 1/sqrt(2R) = 1.6%, the mean jackknife variance about 1.2%, and the ratio-estimator bias O(1/100), so 10% is > 5σ. |
| A4 | Reproduction, DEV-1, GPU under the lock. The driver path (label "oracle", M = 200, groups = 1, first 1000 test states, `cfg.eval_horizons`) for (1%, 1e4), (1%, 1e5) and (2%, 1e4) on all 3 systems; the core-cell deployable profile | Dump `sweep/…/w_star_href` and `split/test/profile_deployable` | 0 differing entries (bitwise; GPU regeneration has been bitwise on this host). On a mismatch, no T5c number is reported. A CPU comparison informs only. |
| A5 | LPC and empirical jobs share the training states, order, weights, domain, folds and grid | Assertion and test | Exact equality |
| A6 | Synthetic truth: Δw* = 0.3·tanh(F₀), X pure noise; and the swapped case | Known generating function | Ratio lower bound > 1 in the first case and upper bound < 1 when swapped (designed ratio ≥ 2 ≫ sampling width) |
| A7 | Metrics (MAE, direction accuracy, 3-class F1, switch F1, clip categories) on hand-built arrays | Hand-computed values | 1e-15; the category counts sum to n |
| A8 | Handling | — | Every `DRAW_COUNTERS` column, clip entries, clip categories, degeneracy flags, ties, learner clips and failed folds are written per condition; the totals equal the sums over groups and states |

## 5. T5f design (sweep layer)

`lpcstudy/rq5/sweep.py` holds a frozen table of `Variation(axis, value, base, tests)` and one runner. For each (variation, test, seed), the runner calls the test's entry point with an overridden spec.

**Contract asked of plan-t5a.md's shared infra.** Each test exposes `run(spec: RQ5Spec, seed_id: str, out: Path) -> dict` returning `primary = {estimate, lower, upper, null, guard}`. `RQ5Spec` has these fields: `systems`, `noise`, `library_size`, `horizons_lt`, `train_fraction`, `recalibration` (None, or (condition, n_states)), and `embed_dim`. If the shared infra differs, each test gets an adapter of at most 30 lines.

**Applicability matrix (fixed).**

| Axis | Values | T5a | T5b | T5c | T5e |
| --- | --- | --- | --- | --- | --- |
| Noise | 0.5, 2, 5% (base 1%) | yes | yes; at 5%, θ = 0.3 (see M13) | pairs 0.5→1, 2→5% at 1e4; lib pair at 2% | yes; θ as T5b |
| Library | 1e3, 10^3.5, 10^4.5, 1e5 (base 1e4) | yes | baseline library per the T5b plan (proposed ×10 where it stays ≤ 1e5) | adjacent pairs at 1%: 1e3→3162→1e4→31623→1e5 | as T5b |
| Horizon | 2, 4 LT | yes (supporting curves) | no (defined within 1 LT) | yes | no |
| Labeled data | 100, 30, 10% of training states (the earliest in time order: 3000, 900, 300) | no | yes | yes | yes |
| Changed conditions, recalibration budget R = 200 | Train at base; evaluate on an unseen condition after refitting on training ∪ R new-condition states (the first 200 calibration states in time order; the same R and the same states for LPC and empirical). R = 0 is also reported. | no | yes | C1: lib model from 1% applied at 2%; C2: noise model 1→2% applied to 2→5% | yes |
| Cross-system | Leave-one-system-out (train on 2, test on the 3rd); train on the 3 core systems, test on rossler_hyper at D = 7 | no | per the T5b plan | yes | no |
| Higher-dimensional | rossler_hyper (§5.1) | yes | if T5b's PLP intervention passes its validation there | yes | if T5b does |

T5c grid conditions per system and seed:
- 9 oracle conditions: (1%: 1e3, 3162, 1e4, 31623, 1e5), (2%: 1e4, 1e5), (0.5%: 1e4), (5%: 1e4).
- 6 baseline core cells, for profiles: (1%: 1e3, 3162, 1e4, 31623), (2%, 1e4), (0.5%, 1e4).

**Persistence reading (fixed).** For each variation, compare the primary contrast with the same seed's base condition:

| Base condition | Variation | Reading |
| --- | --- | --- |
| Interval excludes the null | Same sign, interval excludes the null | persists |
| Interval excludes the null | Same sign, interval includes the null | attenuated |
| Interval excludes the null | Opposite sign, interval excludes the null | reversed |
| Interval includes the null | Interval excludes the null | appears |
| Interval includes the null | Interval includes the null | none in either |
| Any | A guard of the test fires | undetermined |

Across seeds, the number of seeds with each reading is reported, with no pooling. Diagnostic macro-F1, decision utility and NMSE come from the T5b, T5e and T5a outputs; they are not recomputed here.

### 5.1 Higher-dimensional system

**rossler_hyper (S1, 4-D hyperchaotic).**
- It passes V1–V7 on DEV-1, DEV-3 and DEV-4 (2026-10-23 extension summary).
- Its λ_max is within +0.56% of the published value.
- It is not formally "admitted": the phase I admission is pending. T5f labels it "validated by gate, not admitted".

**Re-evaluation required by the PDF.**
- **Delay:** AMI, which `build_context` already applies per system; report it.
- **LT normalization:** the observation interval is set from the code's λ_max. Report λ_max and the published referent, and note the second positive exponent.
- **Embedding:** run the gate at HEAD for D = 7 (preset `full`, `--systems rossler_hyper`) and D = 10 (new additive preset `rq5hd`) on DEV-1, DEV-3 and DEV-4.
- **Choice of D, fixed now:** primary D = the smallest D in {7, 10} that passes V1–V7 on all three seeds; the other D is a sensitivity row. If neither passes, T5f reports "higher-dimensional: not run (gate)".
- **Orbit refusal:** reported as a result, with no redraw.

## 6. Compute (GPU, one slot, `flock -n $LPC_GPU_LOCK`; preset `full`, 4000 states per system)

Measured on DEV-5: sweep cells ran at 0.2M forecasts in 5–8 s (lorenz63, rossler) and about 10–16 s (chua). Core cells took 100–200 s at 7000 states.

| Stage | Per seed | 5 seeds |
| --- | --- | --- |
| A4 reproduction (DEV-1, M = 200, 1000 states, 9 cells) | — | about 10 min |
| T5c primary: 3 conditions × 3 systems at 3.2M forecasts, plus 3 core cells | about 30 min | about 2.5 h |
| T5c grid: +6 conditions, +5 core cells | about 70 min | about 6 h |
| rossler_hyper gate: 2 D × 3 seeds | — | 3–6 h (estimate; max_dt 0.005) |
| rossler_hyper T5c | about 30 min | about 2.5 h |
| Analysis (CPU, learners and bootstrap) | about 10 min per stage | — |

- Total: about 15 h GPU on one slot, or half that on two slots (DEC-0039).
- CPU: not timed. Measure on `smoke` first; a CPU run informs only.
- Memory: the largest unit-noise array is (2000, 800, 7) float64 = 90 MB.

## 7. Work packages (in order; one developer agent each)

| WP | Content | Tests and tier | Done when |
| --- | --- | --- | --- |
| C1 | `lpcstudy/rq5/shift.py`, pure functions: `shift_targets`, `clip_category`, `degenerate_flags`, `combine_groups`, `jackknife_se`, `shift_metrics` (MAE, direction accuracy, 3-class F1, switch F1, label-noise floor) | `tests/unit/test_rq5_shift.py` (A1, A2 synthetic, A3, A7); unit, CPU | Tests pass |
| C2 | Driver `condition_moments(study, system, cond, split, rows, label, n_draws, groups, horizons)` and `baseline_features(study, system, cond)` (run_cell core plus ProfileProxies.fit as in fit_rules); CLI `tools/rq5_shift.py compute --seed-id DEV-n --stage {reproduce,t5c,grid} --out runs/dev/rq5`. Writes `<out>/rq5c/<system>.npz` (state_index, split, group moments (n, G, nH) per condition, counters, profiles, delay_eval, profile_oracle) and `run.json` (commit, seed id never the value, device, wall clock, SHA-256) | `tests/integration/test_rq5_shift_smoke.py` (A2 with ensemble_moments on smoke, groups 1 against 8; output schema); `tests/unit/test_rng_hygiene.py`. Then the A4 GPU run on DEV-1 | A4 shows 0 differing entries |
| C3 | `analyze_shift(...)`: jobs through `contribution.run_job`, bootstrap, readings, tables; `tools/rq5_shift.py analyze` | `test_rq5_shift.py` (A5, A6, A8) | Tests pass |
| C4 | T5c primary runs on DEV-3 to DEV-7 (background, lock), analysis, development-labeled table in `docs/agent/notes/rq5/` | Run checks: B1 and the counters are reported | Every number traced to an npz or json |
| F1 | `lpcstudy/rq5/sweep.py`: Variation table, matrix, persistence reading, reduced-data and recalibration subsets, adapters | `tests/unit/test_rq5_sweep.py`: matrix exact; every reading row; subsets nested and in time order; R states identical for both predictors | Tests pass |
| F2 | T5c grid runs (`--stage grid`) and the T5c variation analysis: noise pairs, library pairs, 2 and 4 LT, reduced data, C1, C2, leave-one-system-out | Reuses C1 and C3 | Tables per seed |
| F3 | rossler_hyper: gate at D = 7 and D = 10 (adds preset `rq5hd` to `config.PRESETS`, additive), choice of D by §5.1, T5c on DEV-3 to DEV-7, cross-system row | `tests/unit/test_config.py`, `tests/unit/test___main__.py` | Gate table; D chosen by the rule |
| F4 | T5f over T5a, T5b and T5e, once their entry points land; persistence table | `test_rq5_sweep.py` (adapters) | Table of readings per seed |

## 8. Owner checkpoints and affected checks

**Owner checkpoints.**
- No verdict or statistics code is changed: new modules only, and existing functions are called unchanged.
- No seed-handling or provenance code is changed. New randomness comes only through the new `make_rng` labels "rq5-t5c-oracle" and ("bootstrap", "rq5-t5c").
- No new dependencies.
- F3 touches `config.py` (additive preset): owner review is optional under minimal formality.

**Affected checks:**
- `tests/unit/test_rq5_shift.py`, `tests/unit/test_rq5_sweep.py`, `tests/unit/test_rng_hygiene.py`;
- `tests/integration/test_rq5_shift_smoke.py` (C2 only);
- `tests/unit/test_config.py` and `tests/unit/test___main__.py` (F3 only).

No existing pipeline test is in the radius, because no existing module changes.

## 9. Modifications to the PDF

- **M1. Horizon.** The PDF gives none for T5c. H_ref = 1 LT is primary; 2 and 4 LT run under T5f.
- **M2. "Repeated simulations".** These are M = 800 independent observation-noise realizations at each fixed true state, with the seed's library and trained estimator held fixed. w* is conditional on them; their variability enters through replication across seeds.
- **M3. Noise change.** 1→2% changes the query noise, the library noise and the retrained estimator together, as the H2a sweep did.
- **M4. Clip.** The clipped Δw* is primary, as the PDF writes it. Clip categories and Δu are reported, with nothing dropped.
- **M5. Meaningful shift.** δ = 0.10, which the PDF leaves unspecified, with sensitivity at 0.05 and 0.20.
- **M6. Switch.** The PDF does not define one. Here a switch is a crossing of 0.5 together with |Δw*| ≥ δ. Predicted switches need a deployable baseline-weight model for each input set.
- **M7. "Matched predictors".** These are made concrete: deployable profile against the noisy delay vector, with the same learner, rows, folds and budget. Rows are added for a constant (H2a average), X+F and oracle LPC.
- **M8. Not confirmatory.** The PDF makes only H5a and H5b confirmatory. T5c and T5f are development estimates with readings, on DEV seeds, with held-out test states and seed replication. They have no Holm adjustment and no sealed seeds; any confirmatory round is the owner's decision.
- **M9. Seed roles.** DEV-1 is the design and reproduction seed (its dump was inspected for Monte Carlo error and clip shares). Estimates come from DEV-3 to DEV-7.
- **M10. T5f's horizon axis** applies to T5a and T5c only, and the labeled-data axis to the trained models of T5b, T5c and T5e. Changed conditions are defined with R = 200 recalibration states for both predictors, and R = 0 is also reported.
- **M11. Higher-dimensional system.** rossler_hyper only, with D re-evaluated over {7, 10} by a fixed rule. hyper_jha and lorenz96_4 are excluded: they have no published λ_max, and their gate was not re-run at HEAD.
- **M12. Library sizes.** Limited to ≤ 1e5, the largest library the contexts hold.
- **M13. θ at 5% noise.** At ρ = 5%, θ = 0.2 is below the study's admissibility bound 3√2ρ = 0.212 (`StudyConfig.admissible_thresholds`). θ-based tests (T5b, T5e) therefore use θ = 0.3 there. The T5b and T5e planners should confirm.

## 10. Open questions for the researcher

- The Kaplan–Yorke dimension of rossler_hyper at the code's parameters, to justify D = 7 by D > 2·d (Sauer–Yorke–Casdagli).
