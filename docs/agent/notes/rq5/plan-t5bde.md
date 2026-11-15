# RQ5 plan: T5b (failure diagnosis, H5b), T5d (explanation fidelity), T5e (corrective decision utility)

**DEVELOPMENT plan.** Every number this campaign produces is labelled `DEVELOPMENT (DEV-n): not a hypothesis test`. It uses development seeds only. It never uses the sealed seed or `--confirmatory`, and no development number appears beside a sealed result.
Source: owner's "Central Fair Experiments.pdf" §§5, 7, 8, 10, 12, 14 (repo root). Sibling plans: `plan-t5a.md` (shared baseline/dataset infrastructure, NGRC) and the T5c/T5f plan.
Planner: claude-opus-5-5, 2026-11-15, branch `wu/rq5-central-fair`. Everything in §§4–6 is fixed **before any T5b/d/e result is seen** (VV.3). A tolerance may be tightened, never loosened.

## 0. Grounding facts (read from the code and one stored DEV-1 dump)

- **Baseline hybrid.** `pipeline.rule_weights(...)` gives the weight of every rule per (state, draw, horizon). `"A5"` (LPC regimes, deployable) is defined on the full grid 1..H_max through `regime_map.weights[regime][..., horizons-1]`, and `"A4"` is constant in the horizon. A core cell (`Study.run_cell(..., core=True, with_evals=True)`) stores the evaluation draws `ev.cp_err` and `ev.plp_err`, of shape `(n_test, E, 240)`, against the clean truth, and `ev.verify_noise`. The deployable profile is `allocation.deployable_profile(ev, rules.proxies, rho, 30)`, of shape `(n, E, 4)`, ordered (R, O, I, N).
- **CP.** `ensemble.AnalogLibrary.build(ctx, rho, size, H_max)` takes the first `size` admissible points of one library segment. Libraries are therefore nested by prefix, and the noise realization (`ctx.library_unit_noise`) is shared. The library segment comes before the evaluation trajectory with a gap of `theiler + history + H_max` (`data.build_context`), so there is no future leakage. The segment is sized for `max(library_sizes) = 1e5`.
- **PLP.** `estimation.StateEstimator` runs `refine_steps` LM iterations (config `estimator_refine_steps = 15`). It already supports multi-start: `systems.F1_STARTS = ("network", "pair")` and `F2_STARTS = (..., "continuation")` (WU-0039), keeping the strictly lowest final cost. Core systems use `SINGLE_START`. **Hazard:** `_fn` is an init field, so `dataclasses.replace(est, ...)` copies the compiled baseline function unless `_fn=None` is passed.
- **Failure population is small for Rössler.** From the stored phase J dump of DEV-1 (`phasej` preset, 4000 test states × E = 4 draws = 16 000 origins per system, A4 weight as a stand-in, development only), the counts of origins whose blend error against the noisy observation exceeds θ within 30 steps are:

  | System | θ = 0.2 | θ = 0.1 |
  |---|---|---|
  | Lorenz-63 | 1626 origins (764 states) | 3227 |
  | Chua | 1173 (658) | 2798 |
  | Rössler | **26 (24)** | 424 (336) |

  Rössler cannot support four classes at θ = 0.2 (§4.3).
- **Cost scale.** Phase J DEV-1 on the GPU: context 84–204 s per system, estimator about 20 s, core cell about 75 s.

## 1. Scope

**In scope**
- T5b steps 1–6 on Lorenz-63, Rössler and Chua at ρ = 1%, n_lib = 1e4, θ = 0.2, H = 30 steps.
- T5d parts A and B.
- T5e with three actions, LPC and empirical policies, random and oracle references.
- Intervention validation, label-stability rules and minimum class counts.

**Out of scope**
- T5a (NGRC, the Method A definition, shared data infrastructure): see `plan-t5a.md`.
- T5c, and T5f variations (noise 0.5/2/5%, label budgets, higher-dimensional systems).
- Any sealed run, freeze or promotion.

**Dependencies on `plan-t5a.md`**
- Its Method A rule; the default here is **A5**.
- Its seed partition; the default here is §2.1.
- Its noisy-history generator. If it defines one whose delay coordinates equal `ev.inputs`, use it. Otherwise use `noisy_history` (§2.2).

## 2. Design

### 2.1 Seeds, partitions, origins

- **Origin.** An origin is (test state i, evaluation draw e) of the core cell of preset `phasej`: 4000 × 4 per system-seed. The four draws of a state stay together in every fold and bootstrap block.
- **Seeds**, unless `plan-t5a.md` fixes others:
  - DEV-1: intervention validation, cost measurement and training.
  - DEV-2 to DEV-4: training. Hyperparameters are tuned by leave-one-seed-out over DEV-1 to DEV-4.
  - **DEV-5 to DEV-9: held-out**, standing in for the PDF's "confirmatory" set. They are run and analyzed once, after the freeze commit (WP8).
  - DEV-0 is not used.
  - If the owner prefers seeds untouched by phase J, register DEV-10 to DEV-14 instead (an owner checkpoint).

### 2.2 Modules (new; existing modules unchanged, so `results.json` stays bitwise the same)

**`lpcstudy/interventions.py`** (T5b data)
- Constants: `WINDOW = 30`, `STABILITY_WINDOWS = (24, 36)`, `GAIN_THRESHOLD = 0.05`, `MARGIN_BAND = 0.01`, `CATEGORIES = ("A", "B", "C", "D")`, `PLP_CANDIDATES = (("F2-30", F2_STARTS, 30), ("F2-60", F2_STARTS, 60))`, `BIG_LIBRARY = 100_000`.
- `failed_origins(weight, cp_err, plp_err, verify_noise, theta, window) -> bool (n, E)`. This is `joint_decisions.realized_policy_horizon` with event and duration ≤ window. It follows the run convention: the horizon is measured against the noisy observation.
- `window_loss(weight, cp_err, plp_err, window) -> (n, E)`: the mean over h = 1..window of `(w_h e_C,h + (1 - w_h) e_P,h)^2`, against the clean truth, in units of σ_x². This is the normalized squared error.
- `relative_gain(loss_base, loss_new)`: g = (L0 − L)/L0. It raises if L0 ≤ 0 or is non-finite, after counting.
- `cp_forecast(library, ctx, noisy, times, horizons, n_analogs) -> (pred, distance, lib_idx)` and `plp_forecast(setup, estimator, noisy, horizons) -> (pred, est_phys, lm)`. These are the CP and PLP halves of `ensemble.forecast_draws`, verbatim. Errors then go through `ensemble.clip_errors`, and the clips are counted per condition.
- `enhanced_estimator(estimator, starts, refine_steps) -> StateEstimator`: `replace(..., starts=..., refine_steps=..., _fn=None)`.
- `noisy_history(ctx, times, noisy_delay, rho, length, seed, system)`. The samples at the delay positions are `noisy_delay` exactly. The other samples are `eval_clean + rho z`, with z drawn by `make_rng(seed, system, embed_dim, "test", "rq5-history")`.
- `response_category(g_cp, g_plp, threshold) -> str (n, E)`: A, B, C or D, with ≥ meaning responsive.
- `stable_labels(gains: dict[window, (g_cp, g_plp)], threshold, band) -> (label, status)`, where status is one of `stable`, `borderline` or `unstable` (§4.2).
- `@dataclass ConditionRecord`, with per-origin arrays on h = 1..36:
  - the weight; `cp_err0`, `plp_err0`, `cp_err1`, `plp_err2`; `verify_noise`; the three losses at windows 24, 30 and 36;
  - `distance0` and `distance1`; `lm_residual0` and `lm_residual2`; the profile; the history;
  - the per-condition clip counts and wall times;
  - an `oracle/` group stored separately: `analog_seed_sq` for both libraries and `est_seed_sq` for both estimators.

**`lpcstudy/diagnosis.py`** (T5b models and statistics)
- `residual_block(weight, cp_err, plp_err, verify_noise, theta, window) -> (n, E, 4)`. These are the observed baseline residuals after the fact, against the noisy observations:
  - the first step at which the blend crosses θ;
  - log RMS of the blend residual over 1..30;
  - log RMS of the CP residual over 1..30;
  - log RMS of the PLP residual over 1..30.
- `lpc_features(profile, conditions, residuals)` and `history_features(history, length, conditions, residuals)`. Here `conditions = (rho, log10 n_lib)`.
- `confusion_counts`, `class_f1`, `macro_f1(y, yhat, labels=CATEGORIES)`. A class with no prediction gets F1 = 0 and is counted.
- `fit_matched(features: dict[name, X], y, seed_id, learner) -> MatchedFit`:
  - the estimator is `contribution.make_estimator("classifier", setting, seed, 1)`;
  - the grid is `contribution.GRID`;
  - the folds are leave-one-seed-out;
  - inverse-class-frequency sample weights;
  - selection by CV macro-F1;
  - a refit on all training origins.
- `paired_f1_bootstrap(y, pred_lpc, pred_emp, seed_id, state_order, B, block, rng)`. Within each held-out seed, it draws moving blocks of `block` consecutive test states using `statistics.block_resample_indices`. Strata are seeds, and a state carries all its draws. It recomputes both macro-F1 values from the resampled confusion counts and returns the paired ΔF1 per resample. Systems are resampled independently, and the system average is taken per resample.
- `h5b_reading(delta_by_system, resamples, practical=0.05)` (§4.4).
- Calibration outputs: the multiclass Brier score, and the ECE over 10 equal-count bins of the top-class probability.

**`lpcstudy/explain.py`** (T5d)
- `allocator_function(regime_map, cols)`: F̂ ↦ the mean A5 weight over h = 1..30 (and separately at H_ref = 30).
- `exact_shapley(f, x, background)`: interventional Shapley over the 16 subsets `ablation.SUBSETS`, with weights `ablation.shapley_weight` and 200 background profiles from the construction split.
- `conditional_resample(profile, j, k=20, rng)`: replaces feature j by the value of a neighbour, drawn uniformly from the k nearest neighbours in the standardized space of the other three features. Correlated LPCs are therefore never moved alone off the data manifold (PDF §7A).
- `deletion_agreement(phi, response)`, `seed_stability(phi_by_seed)`.
- `failure_links(profile, g_cp, g_plp, rows)`: Spearman correlations (`statistics.spearman`) plus tercile-stratified links (`mechanisms.terciles`, `mechanisms.pair_spearman` for the profile correlation table).

**`lpcstudy/policy.py`** (T5e)
- `fit_reduction_models(features, dl_cp, dl_plp, seed_id, learner)`: two regressors per policy, `make_estimator("regression")` and the same grid. The selection metric is CV realized reduction at the primary budget, the same for both policies.
- `budget_policy(pred_cp, pred_plp, budget)`: per origin, take a = argmax of the prediction; enhance the top K = ⌊β N⌋ origins by predicted reduction, among those with prediction > 0.
- `oracle_policy(dl_cp, dl_plp, budget)`: the top K of max(ΔL_CP, ΔL_PLP, 0). This is exactly optimal for unit costs.
- `random_expectation(dl_cp, dl_plp, budget)`: the analytic expectation (K/N) × mean((ΔL_CP + ΔL_PLP)/2), so it carries no Monte Carlo error.
- `policy_outcomes(actions, L0, L_cp, L_plp, costs)`: post-intervention NMSE, relative reduction, cost, the share of enhanced origins with ΔL < 0, and regret = (R_oracle − R_policy)/R_oracle.
- `measure_costs(...)`: CPU seconds per origin for each action (§2.5).

**`tools/rq5_interventions.py --seed-id DEV-n --preset phasej --systems ... --plp-variant F2-30 --out runs/dev/rq5`**
- Refusals: any argument containing "confirmatory", a `CONF-n` id, or a seed id outside the registry. Use `seeds.resolve_dev_seed` and the `lpc_contrib.py` refusal pattern.
- Steps:
  1. `Study(cfg, out)`; `cell = study.run_cell(sys, cfg.core_noise, cfg.core_library, core=True, with_evals=True)`; `rules = fit_rules([cell], cfg)`, as in `experiments.run_system`.
  2. `rule_weights(...)["A5"][..., :36]`.
  3. Condition 0 is recomputed through `cp_forecast` and `plp_forecast`, and must equal `ev.cp_err` and `ev.plp_err` bitwise (an in-process check).
  4. Condition 1 uses `AnalogLibrary.build(ctx, rho, 1e5, H_max)` on the same `ev.inputs`.
  5. Condition 2 uses `enhanced_estimator`.
  6. The history comes from `noisy_history`, at the longest length 2(D−1)τ+1.
  7. Write `t5b_<system>.npz` with `meta/` (seed id, commit, preset, variant, label) and a separate `oracle/` group.
- Runs on the GPU under the lock (`tools/run_preset.sh` pattern), in the background.

**`tools/rq5_t5bde.py <rq5-dir> --stage {validate,train,heldout}`**
- Offline, on the CPU.
- Writes `t5bde.json` and `t5bde.md` with DEVELOPMENT labels and the provenance of every number.
- `--stage heldout` refuses unless the analysis files are unchanged since the freeze commit recorded in WP8.

### 2.3 T5b procedure

1. Failed set: `failed_origins(A5 weight, ..., theta=0.2, window=30)`.
2. Losses L0, L_CP, L_PLP at windows 24, 30 and 36. Gains g_CP and g_PLP. The original A5 weight is used in all three conditions (PDF).
3. `stable_labels` → primary population: stable failed origins.
4. Per system: `fit_matched` on DEV-1 to DEV-4 with two feature sets that share the residual block and the conditions:
   - LPC = profile (4);
   - empirical = raw history, with the length L tuned over {D samples at the delay positions, (D−1)τ+1, 2(D−1)τ+1} on top of the same grid (9 configurations against 3).

   Neither model sees intervention outcomes as inputs.
5. Held-out DEV-5 to DEV-9: predictions, macro-F1, ΔF1, paired bootstrap with B = 2000 and block = 5 states (`config.bootstrap_block`). Also per-class F1, confusion matrices, category frequencies and calibration.
6. Secondary analyses, always reported:
   - (a) all failed origins with point labels;
   - (b) no residual block;
   - (c) two binary tasks (CP-responsive, PLP-responsive), each with a 2-class macro-F1;
   - (d) training variability: the spread of held-out ΔF1 over the four leave-one-training-seed-out refits;
   - (e) Rössler at θ = 0.1.

**Fair match (fixed).**
- The same learner family (HistGradientBoosting), complexity grid, folds, selection metric, class weights, sklearn seed label, training origins (identical index arrays, asserted) and residual and condition columns.
- The empirical model also gets the history-length choice, which is conservative toward the empirical side.
- The same held-out origins and the same bootstrap index sets (paired).

### 2.4 T5d procedure

**A, allocation explanations.** On 2000 held-out origins per system, subsampled with `make_rng(seed, system, "t5d-sample")`:
1. φ = `exact_shapley(A5 weight function)`.
2. The response Δw_j is the mean |change| over 20 conditional resamples of feature j.
3. **Fidelity:**
   - the per-origin Spearman between |φ_j| and Δw_j, averaged over origins whose φ is not all zero;
   - the top-versus-bottom deletion rate: the share of origins where Δw of the top-|φ| feature is at least Δw of the bottom one.
4. **Stability:** fit A5 on each training seed (DEV-1 to DEV-4). On the same origins, compute the mean pairwise Spearman of the global mean-|φ| rankings, and the per-origin Kendall W.
5. **Correlation control:** report the profile Spearman matrix. Marginal Shapley is labelled "allocator behaviour, not physical cause". Only the conditional response is read as fidelity.

**B, failure explanations against T5b responses** (stable failed held-out origins):
- B1: Spearman(F̂_R, g_CP) > 0.
- B2: Spearman(F̂_O, g_PLP) > 0.
- B3: modification by I and N, measured as the B1 and B2 Spearman within the terciles of F̂_I and of F̂_N (the difference between the top and bottom tercile).
- B4: rule explanation, "analog-limited" if z(F̂_R) > z(F̂_O), else "reconstruction-limited". Its agreement with category A versus B is computed on the A ∪ B origins and compared with the majority-class rate.
- B5: accuracy of the predicted effects, as the held-out Spearman between g_CP and g_PLP and the predictions of LPC-only regressors trained on DEV-1 to DEV-4 (`make_estimator("regression")`).

### 2.5 T5e procedure

- **Population.** All origins, not just failed ones, because a decision must come before the outcome. Features are those of §2.3 **without** the residual block. Original A5 weight. ΔL_a = L0 − L_a at window 30.
- **Primary budget.** Action-count budget β = 0.25 of origins per (system, seed); each enhancement costs 1 unit. Secondary budgets: β ∈ {0.10, 0.50}, and a cost-weighted budget B = β N c_PLP, with greedy selection by predicted reduction per unit cost and the fractional-knapsack upper bound as the oracle (labelled "bound").
- **Costs** are measured on DEV-1 on the CPU (LPC_THREADS = 4): median over 5 batches of 2000 origins, after a warm-up. The JIT compile time is reported separately. CP-enhance reports the amortized tree build plus query, and +90 000 library observations as the data cost. The costs are frozen as constants before the held-out runs.
- **Compared:** the LPC policy, the empirical policy, random (the analytic expectation) and the oracle. Outcomes are per system and for the system average.

### 2.6 Confidence intervals

- All intervals come from the stratified moving-block bootstrap of §2.2 (strata are seeds, blocks of 5 consecutive test states, all draws of a state together), with B = 2000, conditional on the trained models.
- The one-sided 95% lower bound is `statistics.percentile_interval(values, 0.90)[0]`. Its Monte Carlo error is reported with `statistics.endpoint_mc_error`.
- T5e resamples the per-origin realized reductions under the fixed selection, so the budget holds only in expectation (stated in the report).
- Holm across H5a and H5b (PDF §10) is reported only as a development reading: the one-sided bootstrap p = (1 + #{ΔF1 ≤ 0})/(B + 1) goes to `statistics.holm_adjust` together with T5a's p.

## 3. Intervention validation (WP3, DEV-1 only, before any diagnostic model is fitted)

Each check is per system, on the failed origins at θ = 0.2. For Rössler, which has too few failed origins, θ = 0.1 is used.

- **V1, no oracle information.** Code check: `cp_forecast` and `plp_forecast` receive only `ev.inputs`, the library (past segment) and the estimator's own training pairs. The tests are T6 and T7 of §5.
- **V2, objective monotonicity.** The final LM cost of condition 2 is ≤ the condition-0 cost for every finite estimate. Tolerance: `c2 ≤ c0 (1 + 1e-12)`. This is exact in theory: the network start's first 15 iterations are the baseline path, LM accepts only decreases, and multi-start takes the minimum. The slack covers compiled round-off (unit roundoff 1.1e-16 × fewer than 1e4 operations). Violations: 0 allowed.
- **V3, nesting.** The condition-1 distance is ≤ the condition-0 distance for every origin, exactly (nearest neighbour over a superset).
- **V4, measurable change.**
  - The share of failed origins with g ≥ 0.05 is ≥ 0.10.
  - The share with |g| ≥ 0.05 is ≥ 0.15.

  Justification: the binomial SE at n ≈ 1200 is below 1 percentage point, and a 10% responsive share yields about 120 responsive origins per seed, which the class-count rule needs.
- **V5, mechanism sanity** (oracle used here only, for analysis). The median per-origin change of `est_seed_sq` (PLP) and of `analog_seed_sq` (CP) is ≤ 0. The upper end of the 95% block-bootstrap CI of the mean log ratio is < 0.
- **V6, reproducibility.** Rerunning condition 2 on 500 origins on the same device is bitwise identical. Between the CPU and the GPU, compute q99 of |Δg|. If q99 > 0.002, the margin band becomes b = 5 × q99. This rule only widens the band, so it excludes more and never loosens a criterion.

**Selection rule (fixed).** Use PLP variant `F2-30` if it passes V2, V4 and V5 on every system. Otherwise use `F2-60`. If both fail on a system, its PLP intervention is "not validated", and that system is reported without a 4-class T5b. CP has one candidate: if it fails V4, the system is likewise not validated.

**Owner checkpoint:** the owner reads the validation report (PDF "decisions required") before the held-out runs.

## 4. Acceptance criteria and readings (fixed now)

### 4.1 Labels
- A, B, C, D by the PDF table, with g ≥ 0.05 meaning responsive.
- The labels come from measured outcomes only.

### 4.2 Stable-label rule
- An origin is **borderline** if either gain at window 30 lies in [0.05 − b, 0.05 + b), with b = 0.01. The band is ±1 percentage point, about 5× the expected cross-device q99 (V6). It is widened by V6 if needed.
- An origin is **unstable** if its category at window 24 or 36 differs from its category at window 30. The windows are ±20%, a time-scale perturbation smaller than one e-fold of error growth (30 steps = 1 LT).
- An origin is **stable** otherwise.
- Excluded origins are counted per system and category and reported (PRIME.4).
- If more than 40% of a system's failed origins on the **training** seeds are excluded, the system is flagged "label-unstable" and left out of the primary average. This is decided before any held-out run.

### 4.3 Minimum class counts
- Each category needs **≥ 50 stable origins** in the training pool and **≥ 50** in the held-out pool (`statistics.MIN_STATES`). At 50, the per-class F1 SE is ≤ 0.07, so the macro-F1 SE is about 0.035, below the 0.05 practical margin.
- A system that fails the count is "not estimable" for the 4-class analysis. There is no class merging; the binary tasks of §2.3(c) are still reported.
- **Expectation, stated now:** Rössler at θ = 0.2 is not estimable (DEV-1: 26 failed origins out of 16 000).

### 4.4 H5b development reading
- Over the estimable systems, ΔF1_avg = mean_s (F1_LPC − F1_emp).
- **"meets the H5b criteria (development)"** if the one-sided 95% lower bound is > 0 and ΔF1_avg ≥ 0.05.
- **"does not meet"** otherwise.
- **"inconclusive"** if fewer than 2 systems are estimable.
- System-specific ΔF1 values and intervals are always reported.

### 4.5 T5d readings
- **B1, B2 and B5:** "consistent" if the one-sided 95% bound excludes 0 in the predicted direction and |ρ_S| ≥ 0.1 (the smallest effect taken as meaningful; the SE is about 0.02 at n ≈ 2500); "contradicted" if it excludes 0 in the opposite direction; "inconclusive" otherwise.
- **B3:** a modification is "present" if the 95% CI of the top-minus-bottom tercile difference excludes 0.
- **Fidelity:** "faithful" if the mean per-origin Spearman is ≥ 0.5 with a lower bound > 0, and the deletion rate has a lower bound > 0.5.
- **Stability:** "stable" if the mean pairwise ranking Spearman is ≥ 0.8. For four features this allows at most one adjacent swap.

### 4.6 T5e readings
- **"LPC policy better"** if the lower bound of (reduction_LPC − reduction_emp) is > 0; **"empirical better"** if the upper bound is < 0; otherwise **"not resolved"**.
- A policy is **"useful"** if the lower bound of (reduction − random expectation) is > 0.
- Negative-effect share, regret and cost are always reported.

### 4.7 Baseline validation (WP2)
- On DEV-1, the recomputed condition 0 equals `ev.*` bitwise (in-process).
- `cp_err_full`, `plp_err_full` and `profile_deployable` equal the stored phase J DEV-1 dump bitwise on the GPU (the phase J DC-4 precedent). Otherwise the maximum absolute difference is reported and the cause found before WP4.

## 5. Tests (unit tier unless marked; each names an independent reference and a tolerance)

| # | Test file | What | Reference | Tolerance |
|---|---|---|---|---|
| T1 | `tests/unit/test_interventions.py` | `window_loss` | hand-computed 2×2×4 array | exact (dyadic values) |
| T2 | same | `failed_origins` | explicit Python loop over steps | exact booleans |
| T3 | same | `cp_forecast`, `plp_forecast` | `ensemble.forecast_draws` on the same inputs | bitwise |
| T4 | same | nesting: the 1e4 indices are the prefix of the 1e5 indices; distance1 ≤ distance0 | superset nearest-neighbour property | exact |
| T5 | same | V2 cost monotonicity, and `_fn` not shared after `enhanced_estimator` | LM accept-only-decrease property | `c2 ≤ c0(1+1e-12)` |
| T6 | same | no leakage: forecasts unchanged when `eval_states` and future `eval_clean` (t+1..) are NaN-filled | invariance | bitwise |
| T7 | same | `noisy_history` delay positions equal `noisy_delay`; other samples from a regenerated `make_rng` stream | regeneration | bitwise |
| T8 | same | `response_category` and `stable_labels` at the band edges (0.04, 0.05, 0.06 exactly) and for window flips | truth table | exact |
| T9 | `tests/unit/test_diagnosis.py` | `macro_f1`, `class_f1` | `sklearn.metrics.f1_score(average="macro", labels=..., zero_division=0)` | 1e-12 |
| T10 | same | fairness structure: identical training index arrays and folds; grid sizes 3 vs 9 | assertion | exact |
| T11 | same | `paired_f1_bootstrap` with block 1, one stratum | `statistics.block_resample_indices` | bitwise indices |
| T12 | `tests/slow/test_diagnosis_coverage.py` (slow) | coverage of the one-sided 95% ΔF1 bound on synthetic labels with a known population ΔF1 (flip rates 0.2 vs 0.4), R = 400 | known truth | coverage in [0.917, 0.983] (±3 MC SE) |
| T13 | `tests/unit/test_explain.py` | `exact_shapley` | additive f: φ_j = a_j(x_j − E x_j); efficiency; a one-split tree gives φ = 0 off the split feature | 1e-12 |
| T14 | same | `conditional_resample` | x1 ≡ x2 gives a resampled x1 equal to the neighbour's x2; with independent features the resampled mean matches the marginal within 4 MC SE | exact / 4 SE |
| T15 | `tests/unit/test_policy.py` | `oracle_policy` | brute force over all 3^N assignments, N ≤ 6, K ≤ 3 | exact (integer-valued floats) |
| T16 | same | `random_expectation` | MC mean of 1e5 seeded draws | ≤ 4 MC SE |
| T17 | same | `policy_outcomes`: regret, negative share | hand-computed toy example | exact |
| T18 | `tests/integration/test_rq5_smoke.py` (integration) | driver on `smoke` lorenz63, CPU: shapes, finiteness, failed + not-failed = all, stable + borderline + unstable = failed, `oracle/` group separate, refusal of "confirmatory" | conservation counts | exact; under 2 min |

Blast radius: the new test files above. Existing modules are not edited, so no existing test is affected. If WP2 has to touch `pipeline.py` or `ensemble.py`, add `tests/unit/test_pipeline.py` and `tests/unit/test_ensemble.py`.

## 6. Compute (development estimates)

- **Driver, per system-seed:** context 1.5–3.5 min, estimator about 0.3 min, core cell about 1.3 min, `fit_rules` about 1 min. The extra condition 2 on 16 000 origins costs about 7 LM-equivalents per origin, roughly 8% of a core cell. Total about 4–6 min on the GPU, or about 12–18 min per seed for three systems.
- **All seeds:** 9 seeds take about 2–3 GPU-hours, or about 1.5 h of wall time on two lock slots. A CPU fallback is about 10× slower and not recommended.
- **Storage:** about 40 MB per system-seed npz under `runs/dev/rq5/` (not committed).
- **Offline analysis (CPU, 4 threads):**
  - T5b fits: 3 systems × 12 configurations × 4 folds on about 6000 origins, under 5 min.
  - Bootstrap: seconds.
  - T5d Shapley: 2000 × 16 × 200 tree evaluations × 5 seeds, about 2 min.
  - T5e: 4 regressor sets × 12 configurations × 4 folds on 64 000 rows, about 20 min.

## 7. Work packages (in order; each is one coherent change for one developer agent)

1. **WP1 `interventions.py` core and tests T1–T8** (CPU only). Owner checkpoint: none (no statistics, seed or dependency change).
2. **WP2 `tools/rq5_interventions.py` and T18; baseline validation (§4.7) on DEV-1, GPU, under the lock.** Seed-handling code: owner review of the refusal logic (LPC.PC.11).
3. **WP3 intervention validation (§3) on DEV-1.** Fixes the PLP variant and b. It writes the validation report and costs, and stops for the owner to read it.
4. **WP4 training-seed runs DEV-2 to DEV-4** (GPU), and the label/class-count report on the training pool (§4.2–4.3). Stops if no system is estimable.
5. **WP5 `diagnosis.py` and T9–T12.** Leave-one-seed-out tuning on DEV-1 to DEV-4, and training-pool readings of the secondary analyses. Statistics code: owner review.
6. **WP6 `explain.py` and T13–T14**, run on the training seeds only.
7. **WP7 `policy.py` and T15–T17**, cost constants frozen from DEV-1.
8. **WP8 freeze and held-out.** Commit `tools/rq5_t5bde.py` and record its hash. Run DEV-5 to DEV-9 (GPU), then `--stage heldout` once. Write the report `docs/agent/notes/rq5/report-t5bde.md` with DEVELOPMENT labels. No rerun after a result is seen. Any fix is reported as a post-hoc variant beside the first result.

## 8. Modifications to the PDF

1. **"Confirmatory" becomes held-out development** (DEV-5 to DEV-9, or the seeds `plan-t5a.md` fixes). There is no sealed seed and no confirmatory claim. "H5b criterion" becomes a development reading, and Holm is a development reading only. Reason: LPC.PC.7.
2. **Origin = (test state, evaluation draw)** of the existing `phasej` core cell (4000 × 4). Reason: it reuses the stored noise streams and gives a population large enough for four classes on two systems.
3. **Baseline hybrid = Method A of `plan-t5a.md`, default A5**, with its per-horizon weight kept fixed over 1..30 in all conditions. Reason: the PDF fixes the weight, and A5 is v3's deployable LPC allocator.
4. **Failure is measured against the noisy observation, loss against the clean truth.** Reason: the run's horizon convention, and the PDF's §3 evaluation rule. On DEV-1 the clean and noisy failure rates differ by under 0.2 percentage points.
5. **The PLP intervention is concretized** as multi-start F2 (network, pair, continuation) with 30 LM iterations, falling back to 60, chosen by a fixed rule on DEV-1. Reason: the PDF leaves it open, and the code exists and is tested (WU-0039).
6. **The CP intervention uses the same library noise realization**, nested by prefix: the existing nesting. Reason: paired, with no leakage (past segment, Theiler gap).
7. **Ambiguous labels:** the stable-label rule (±0.01 band, windows of 24 and 36 steps), a minimum of 50 per class, "not estimable" instead of merging, and a 40% exclusion flag. Reason: the PDF requires rules fixed in development.
8. **Rössler is expected not to be estimable at θ = 0.2**, so a supporting θ = 0.1 variant is pre-stated. The system average runs over estimable systems. Reason: DEV-1 has 26 failed origins out of 16 000.
9. **"Shared experimental conditions" (ρ, log10 n_lib) are constant in the primary analysis.** They are kept as columns for T5f. Reason: the primary analysis is a single condition.
10. **"Baseline residual information" is concretized** as the 4-feature residual block, with a secondary analysis without it. Reason: the PDF does not define it, and the residuals of the CP and PLP components are observable after the fact.
11. **Empirical model:** a raw noisy history with tuned length; the samples between delay positions are generated consistently with the delay vector. The learner family, grid, folds, metric and label budget are matched, and the empirical side gets the extra length tuning. Reason: fairness, conservative toward the empirical side.
12. **Models are fit per system**, not pooled. Reason: matches the system-averaged ΔF1 and avoids system-identity leakage.
13. **Intervals:** a seed-stratified moving-block bootstrap over states, conditional on the trained models. Training variability is reported separately (§2.3(d)). Reason: PDF §10, and refitting per resample is unaffordable for no gain in the primary reading.
14. **T5d methods are concretized.** Interventional Shapley is labelled allocator behaviour only; the conditional kNN response is primary; the hypotheses B1–B5 are directional and fixed. Reason: PDF §7A, the correlated-LPC caveat.
15. **T5e:**
    - the action-count budget (β = 0.25) is primary and the cost-weighted budget secondary;
    - the original weight is kept;
    - there is no residual information (no retrospective repair setting is defined);
    - the random baseline is the analytic expectation;
    - regret is relative to the oracle total reduction.

    Reason: device-independent budgets, the PDF's pre-outcome rule, and no Monte Carlo error in the reference.
16. **T5b/d/e get development readings, never verdict words.** No development number is placed beside a sealed result. Reason: CLAUDE.md.

## 9. Open questions (owner, or the researcher for external facts)

- Owner: approve the 5% threshold, the 0.05 macro-F1 margin, b = 0.01, the 50-per-class minimum, the 40% exclusion flag and the Rössler θ = 0.1 supporting variant.
- Owner: is reusing DEV-5 to DEV-9 as the held-out set acceptable, or should DEV-10 to DEV-14 be registered (a seed-registry change)?
- Researcher: whether conditional-permutation importance (Strobl et al. 2008) is the right citation for the kNN conditional response; to be verified with `/verify-citation`, not needed to implement.
