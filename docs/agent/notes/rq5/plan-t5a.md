# RQ5 T5a plan: LPC-guided CP-PLP against partially observed NGRC (H5a), plus shared infrastructure

**DEVELOPMENT plan. Every number this plan produces is labeled `DEVELOPMENT (DEV-n): not a hypothesis test`.** Planner: claude-opus-5-5, 2026-11-15, branch `wu/rq5-central-fair`. Source: owner's "Central Fair Experiments.pdf" (RQ5 protocol, §§3, 4, 10, 12, 14). NGRC literature details: `docs/agent/notes/rq5/ngrc-spec.md` (researcher); not duplicated here. The other planners cover T5b, T5d and T5e, and T5c and T5f. This plan defines the shared dataset interface (§2.1) that they reuse.

## 1. Scope

**In scope**
- Priority 1 (shared): reproduce the existing deployable hybrid through a new `lpcstudy/rq5/` path, and build the common evaluation-origin datasets.
- Priority 2: a partially observed NGRC, its tuning procedure and its credibility checks.
- T5a primary outcome: Q = NMSE(A) / NMSE(NGRC) at 1 LT and ρ = 1 %, with its upper one-sided 95 % bound per system.
- T5a supporting outcomes:
  - MSE against horizon to 4 LT;
  - realized valid prediction time;
  - noise sweep over 0.5, 1, 2 and 5 %;
  - library (training-data) sweep over 10³ to 10⁵;
  - training and prediction cost.

**Out of scope**
- T5b to T5f.
- A predicted-reliability-horizon comparison. T5a compares only realized horizons, so NGRC needs no empirical reliability estimator (PDF §4 last line).
- The Holm step across H5a and H5b. This plan only exports the H5a p-value.
- Higher-dimensional systems.
- Any confirmatory or sealed run.

**Systems and conventions (unchanged code, v3 §§4 and 5).**
- Systems: Lorenz-63, Rössler and Chua. Observable x, normalized by the statistics-orbit σ_x.
- D = 7, with the existing τ_d values (DEV-1 run log): Lorenz 5, Rössler 3, Chua 5. Chua's AMI minimum is 6, capped at LT/(D−1) = 5 by `build_context`.
- History window (D−1)τ_d: 30, 18 and 30 steps. 1 LT = 30 steps, H_max = 240.
- Errors are measured against the noise-free truth and clipped at `ensemble.ERROR_CLIP` = 10 σ_x (the clip is part of the v3 estimand), with every clip counted.

## 2. Design

### 2.1 Shared modules (proposed `lpcstudy/rq5/`)

| Module | Contents (new code only; nothing in existing modules changes) |
|---|---|
| `rq5/origins.py` | `EvalOrigins` (frozen dataclass): `seed_id, system, split, partition` (`"train"`, `"validation"` or `"heldout"`), `times` (n,), `windows` (n, E, W) noisy normalized observations ending at each origin with W = (D−1)τ_d + 1, `future_clean` (n, H_max), `verify_noise` (n, E, H_max), `noise`, `delay`, `embed_dim`. `build_origins(study, ctx, split, noise, n_draws) -> EvalOrigins`. `training_series(ctx, noise, size, horizon_max) -> np.ndarray` returns exactly `AnalogLibrary.build(...).noisy_series[: history + size + horizon_max]`, the data CP sees. |
| `rq5/baseline.py` | `HybridResult` holds `cell: Cell`, `rules: FittedRules`, `weights: dict[str, ndarray]` (from `pipeline.rule_weights`) and `errors(rule) -> (n, E, nH)` = w·`cp_err` + (1−w)·`plp_err`. `run_hybrid(study, system, noise, size) -> HybridResult` calls `Study.run_cell(system, noise, size, core=True, with_evals=True)`, then `fit_rules([cell], cfg)`, then `rule_weights` on the test split. A fresh `Study` per seed; the config is `seeds.with_seed(FULL, "DEV-n", value)`. |
| `rq5/ngrc.py` | `NgrcConfig` (k, s, degree, basis `"monomial"` or `"chebyshev"`, `odd_only`, α), `feature_map`, `fit_ridge` (all α from one SVD), `rollout(model, windows, n_steps)`. |
| `rq5/tuning.py` | `search_grid(system, history)`, `validate(config_family, series, origins) -> table`, `select(table) -> NgrcConfig` (rules in §2.3). |
| `rq5/t5a.py` | `ratio_q`, `q_bootstrap` (§2.4), `horizon_curves`, `vpt_summary` (wraps `oracle.realized_horizon` and `statistics.kaplan_meier`), `cost_harness`. |
| `rq5/store.py` | Per-origin records (PDF §14) under `runs/dev/rq5/<DEV-n>/<system>/<cell>/`. `deployable.npz` holds errors, weights, the deployable profile, NGRC errors, verification noise and counts. `oracle.npz` (oracle moments, w*, A*, oracle profile) is written to a **separate file** that analysis code reads only when named explicitly. `meta.json` holds the commit, device, timings and digests. |
| `rq5/__main__.py` | `python -m lpcstudy.rq5 t5a --seed-id DEV-n --stage {reproduce,develop,heldout,analyze} --systems ...`. It refuses `--confirmatory` and every CONF id (it reuses `seeds.load_registry` / `resolve_dev_seed`). |

**Origin and noise contract (the interface the other planners reuse).**
- Origins are the existing split indices `ctx.split_indices[split]`.
- Column j of the existing evaluation noise `Study.unit_noise(ctx, split, "eval", E, D)` sits at offset −jτ_d in `windows`. So `windows[..., W−1−j·τ_d] == EvaluationDraws.inputs[..., j]`, bitwise.
- The other W − D window positions take noise from `make_rng(cfg.seed, system, D, split, "rq5-window-fill")`.
- Verification noise is the existing `"verify"` stream.
- Library noise is `ctx.library_unit_noise`.
- The same unit noise is used at every ρ, so the sweeps use common random numbers, as in the existing sweeps.
- Result: both methods see the same noisy values at the shared positions, the same truth and the same verification noise.

**Seeds (shared by all RQ5 tests).**
- DEV-1 is the RQ5 development seed. It is also the reproduction reference.
- Five fresh seeds, DEV-10 to DEV-14, form the RQ5 held-out set. The main session appends them to `seeds/development_seeds.json` with `secrets.randbits(62)`, saying who drew them and how.
- Each test freezes before it first reads that set.
- Within a seed:
  - the library segment is the training data;
  - the construction and calibration splits are for fitting and validation;
  - the test split (n_test = 1000, E = 4 draws) is the evaluation set.
- The seeds' trajectories are independent: seed-drawn starts, then a 100 LT burn-in.

### 2.2 Method A: the deployable LPC-guided hybrid (as it exists)
- **Rule A5** (v3 §5). The regime tree on the deployable profile F̂ = (ln ε̂/ρ, ln δ̂/ρ, Λ̃̂, ln(N̂+0.01)) is fitted on construction. Regime weights and K come from calibration by the existing rule.
- The blended error is `w·cp_err + (1−w)·plp_err`, exactly as in `score_rules`. Nothing is retuned.
- A4 (the closed form) is reported as a sensitivity row. A0 and A1 are reported, and A* (the oracle) is reported from `oracle.npz` only.
- **Knowledge disclosure, written into every T5a output:**
  - PLP uses the true equations and parameters.
  - ψ is trained on 100 000 noise-free delay vectors paired with true whitened latent states, from a separate trajectory. This is latent-state supervision.
  - The A5 weights and the proxy coefficients use clean-truth oracle moments (M = 200 draws) on construction and calibration.
  - NGRC uses only the noisy library series plus the clean futures of the calibration split for validation. Method A uses those clean futures too.

### 2.3 Method B: NGRC
Feature, target and loop definitions follow ngrc-spec.md (§§1–3):
- delay taps R_t, R_{t−s}, …, R_{t−(k−1)s} on the series, rescaled to [−1, 1] with the training min and max (the [R] Eq. 2 convention; symmetric bounds when `odd_only`);
- a constant plus all unique monomials, or Chebyshev products, of total degree ≤ m;
- the increment target R_{t+1} − R_t;
- an autonomous one-step loop seeded from the noisy window.

The ridge solve minimizes mean squared residual + α‖W‖², so α is comparable across library sizes. The constant is not penalized (features and targets are centered). There is no clamp on the rollout state. Excursions beyond the training range are counted and reported.

**Matched information.** The lookback must satisfy (k−1)s ≤ (D−1)τ_d. That is the same decision-time window Method A uses, with NGRC getting every sample in it (CP and PLP use 7). Training data is `training_series`, the same noisy data CP has.

**Search space** (fixed now; it may grow before tuning starts only if ngrc-spec.md documents a family outside it):
- k ∈ {2, 3, 4, 5, 6, 7};
- s ∈ {1, 2, 3, 4, 5, 6, 8, 10}, subject to the lookback rule;
- m ∈ {2, 3, 4, 5, 6, 7, 9, 11, 14, 17, 21}, subject to C(k+m, m) ≤ 3000 features;
- basis ∈ {monomial, chebyshev};
- `odd_only` ∈ {False, True} for Lorenz-63 and Chua, whose observables are odd-symmetric, and False only for Rössler. Using the symmetry is a prior-knowledge disclosure, as in [R].
- α ∈ {10⁻¹², 10⁻¹¹, …, 10⁰} (13 values).

That gives about 700 structural configurations per system.

**Validation and selection (DEV-1 only).**
1. **Stage 1, core cell (ρ = 1 %, n_lib = 10⁴).**
   - Fit every structural configuration on the training series.
   - Roll out from all 1000 calibration origins on draw 0, to 120 steps.
   - Loss = NMSE at h = 30 against the clean future. This is the primary endpoint, a choice that favors NGRC and is therefore conservative for a noninferiority claim.
   - Exclude a configuration if more than 1 % of its rollouts are non-finite or exceed 10 σ_x within 120 steps. The exclusions are counted.
   - Select the argmin. Ties go to fewer features.
   - **Edge rule:** if the selected α, k or m is at a grid edge, extend that axis by one step outward, once, and record the extension.
2. **Stage 2, sweep cells** (the other ρ at 10⁴, and the other n_lib at 1 %). Search the top 10 structural configurations of that system's stage 1 with the full α grid. Use the same loss and the same rules.
3. **Held-out seeds.** The structural hyperparameters per (system, cell) are frozen from DEV-1. On each held-out seed, refit the ridge on that seed's library and re-select α on that seed's calibration split by the stage-1 loss. This is symmetric with A5 re-fitting its tree and K per seed.

### 2.4 Outcomes and statistics

**Primary.** Per system, on the held-out test origins (5 seeds × 1000 origins × 4 draws):
- a_i = mean over draws of e_A(i, e, 30)²;
- b_i = the same for NGRC;
- Q̂ = Σ a_i / Σ b_i, pooled over seeds.

Both use the same σ_x normalization, the same truth and the same 10 σ_x clip.

**Confidence bound.** A seed-stratified moving-block bootstrap:
- origins are resampled within each seed with `statistics.block_resample_indices`, block = `cfg.bootstrap_block` = 5 consecutive origins (origins are already ≥ 5 ACF times apart, so this is conservative);
- the draws stay paired with their origin;
- B = 10 000, generator `make_rng(DEV-10 value, "rq5", "t5a", "q-boot", system)`.

Outputs:
- **U95** = the 95th percentile of Q*;
- U97.5 as well, for a later Holm step;
- p = #{Q* ≥ 1.20}/B, so that U95 < 1.20 exactly when p < 0.05;
- for H5a across systems (intersection-union), p = the maximum of the three per-system values.

The development reading per system is "U95 < 1.20 (provisional margin)" or "not below". There is no verdict word. A reading with |U95 − 1.20| below twice its bootstrap Monte Carlo error (≈ 0.002) is reported as "at the margin". Supporting replication rows:
- Q̂_s for each seed;
- a t-interval on the log Q̂_s across seeds (4 df);
- disagreement with the pooled bound is reported, not resolved.

**Supporting outcomes** (estimates only):
- **S1.** NMSE(h) and Q(h) for h = 1…120, with pointwise bootstrap bands. Shown for A5, NGRC, A0, A1 and A4. A* comes from the oracle file and is labeled "oracle".
- **S2.** Realized valid prediction time, using `realized_horizon` on (error − verification noise) at θ = 0.2, plus the admissible θ in {0.1, 0.3, 0.5}. Report the Kaplan-Meier median and RMST to 8 LT, and the paired RMST difference with a bootstrap interval. A secondary row uses the clean-truth error > θ.
- **S3.** The noise sweep, ρ ∈ {0.5, 1, 2, 5} % at n_lib = 10⁴. Both methods are refit at each ρ: ψ is retrained, A5 is refit on a core cell at that ρ, and NGRC goes through stage 2. Report Q̂, U95 and NMSE at 1, 2, 3 and 4 LT.
- **S4.** The training-data sweep, n_lib ∈ {10³, 10^3.5, 10⁴, 10^4.5, 10⁵} at ρ = 1 %. Report the same quantities, plus the smallest n_lib at which each method is within 20 % of its own 10⁵ NMSE. ψ's 100 000 clean pairs stay fixed (disclosed).
- **S5.** Cost, both methods on CPU with 4 threads, on the first 200 test origins with E = 1, median of 3 timings:
  - training wall time for Method A: ψ, plus the core-cell construction and calibration moments, plus `fit_rules`;
  - training wall time for NGRC: the stage-1 search and the final fit;
  - prediction time per origin to 4 LT: Method A's `evaluation_draws` plus `rule_weights`, against NGRC's rollout;
  - data needs: noisy samples, clean pairs, oracle draws and calibration origins.

## 3. Acceptance criteria (fixed now; they may be tightened, never loosened)

**R: baseline reproduction.** The reference is the DEV-1 full-preset GPU run at commit f701a47:
- path: `lpcstudy-wt/run/phj-f701a47/runs/dev/phj-DEV-1/full/`, holding `results.json` and `states/*.npz` (schema /3);
- the numerics modules changed since then only by a docstring in `allocation.py`.

The criteria:
- **R1.** The `context.main_digest` of each system is equal.
- **R2.** `cp_err_full` is bitwise equal: the KD-tree and the arithmetic are deterministic, CPU-side NumPy.
- **R3.** `plp_err_full` has max |Δ| ≤ 1e-5 σ_x for h ≤ 30.
  - Justification: DEF-0033 measured GPU last-bit drifts in the LM state estimate of up to 1.5e-6, growth over 1 LT is a factor of e, and a 2.5× margin is added.
  - Beyond 30 steps, differences are reported, with no criterion.
- **R4.** At least 99.9 % of `a5_leaf` entries agree, and the A5 test MSE at H_ref is within 1e-3 relative of the stored score. K is identical.
- **R5.** On the smoke preset on CPU, `run_hybrid` reproduces bitwise the `Study.run_cell` + `fit_rules` + `rule_weights` path in the same process (an integration test).

If R1 to R4 fail, diagnose the cause. Never adjust them.

**O: origins and leakage**
- **O1.** The window–inputs identity of §2.1 holds bitwise on every split.
- **O2.** `training_series` equals the library slice, and its delay vectors equal `AnalogLibrary.tree.data`, bitwise.
- **O3.** Changing `future_clean`, the verification noise, or any series value after the origin leaves NGRC's prediction bitwise unchanged.

**N: NGRC verification** (unit tests, independent references)
- **N1.** The feature count equals C(k+m, m), and the monomial set equals the `itertools.combinations_with_replacement` enumeration, exactly. Chebyshev features match `numpy.polynomial.chebyshev.chebval` to 1e-13 (≈ m · machine ε on [−1, 1]).
- **N2.** The SVD multi-α ridge matches `np.linalg.lstsq` on the augmented system [F; √(nα) I] to 1e-7 relative.
  - The test asserts cond ≤ 1e8, so the expected error is κ·ε ≈ 2e-8.
- **N3. Linear exactness.** On a noise-free stable AR(2), y_{t+1} = 1.6 y_t − 0.8 y_{t−1} (roots of modulus 0.894), with k = 2, s = 1, m = 2 and α = 1e-14:
  - the recovered linear coefficients are within 1e-8;
  - the quadratic coefficients have magnitude ≤ 1e-8;
  - the 50-step rollout matches the recursion to 1e-8 (the recursion is contractive, so errors do not grow).
- **N4. Quadratic exactness.** For Hénon in delay form, y_{t+1} = 1 − 1.4 y_t² + 0.3 y_{t−1}:
  - the coefficients are recovered within 1e-8 (after undoing the rescaling);
  - a 10-step rollout matches to 1e-5. The bound is 1e-10 · e^{0.42·10} ≈ 7e-9 times the coefficient-error amplification, with margin.
- **N5.** On the dynamics, the increment target and the value target give the same predictions at α = 0, to 1e-10.

**B: benchmark credibility** (DEV-1, ρ = 1 %, 10⁴, calibration split, after tuning)
- **B1.** The tuned NGRC's NMSE at 30 steps is below 0.5 × that of persistence (ŷ = last observation) and below 0.5 × climatology (= 1).
- **B2.** The selected configuration is not at a grid edge after the single extension.
- **B3.** Divergent rollouts are ≤ 1 % within 120 steps.
- **B4.** A reproduction check against [G] on noise-free full-state Lorenz-63 (Δt = 0.025, k = 2, s = 1, p = 2 with a constant, α = 2.5e-6, 400 training points): the forecast stays within 0.2 σ_x for at least 2 LT on a single check trajectory. This is a qualitative bound; [G] Fig. 2 shows about 5 LT. The 2 LT bound is fixed now because exact published error values are unavailable (open question Q1).

If B1 to B3 fail, report T5a as "benchmark not credible". The search space must not be widened after any test-split number has been seen.

**S: statistics**
- **S-1.** Q̂ equals a hand computation exactly.
- **S-2.** The stratified resample indices never leave their seed, exactly.
- **S-3 (slow).** Coverage of the one-sided 95 % U95 on synthetic paired losses with known Q (true Q = 1.15):
  - setup: 5 strata × 1000 origins, AR(1) block-correlated lognormal losses with per-origin CV 2.5 and a cross-method correlation of 0.5, capped at 100 like the clipped errors; 1000 replications, B = 2000;
  - accept coverage ≥ 0.93;
  - the Monte Carlo SE is 0.0069, so 0.93 is the nominal value minus 3 SE.

**P: process**
- **P1.** The `rq5-t5a-freeze` commit holds `docs/agent/notes/rq5/t5a-frozen.json` (the structural hyperparameters per system and cell, plus the analysis commit). It precedes any held-out run.
- **P2.** `git diff rq5-t5a-freeze -- lpcstudy/rq5` is empty at the held-out run.
- **P3.** Each held-out seed is run once and the analysis is run once.
- **P4.** Every reported number is traced to a file and key, and carries the DEVELOPMENT label.
- **P5.** All clip, divergence and range-excursion counts are in `meta.json` and the report (PRIME.4).

## 4. Tests and blast radius

- **New tests:**
  - `tests/unit/test_rq5_origins.py` (O1, O2), `tests/unit/test_rq5_ngrc.py` (N1–N5, O3), `tests/unit/test_rq5_tuning.py` (grid constraints, edge rule, exclusion counting, ties), `tests/unit/test_rq5_t5a.py` (S-1, S-2, the VPT wrapper on a synthetic path crossing at step 17) and `tests/unit/test_rq5_store.py` (the oracle file kept separate);
  - `tests/integration/test_rq5_smoke.py`: R5, plus an end-to-end run on the smoke preset, Lorenz only, with a 4-configuration NGRC grid;
  - `tests/slow/test_rq5_q_coverage.py` (S-3);
  - R1 to R4 are a tool check, `tools/rq5_reproduce.py`, run on the GPU, not a pytest.
- **Blast radius.** The rq5 package is additive, so the radius is the new tests plus `tests/unit/test_seeds.py` and `tests/unit/test_seeds_conf_n.py` (the registry append), via `/test-impact`. `tools/test_impact.py` must map `lpcstudy/rq5/*.py` to `tests/unit/test_rq5_*.py`; add that mapping in WP1.
- **Owner checkpoints (LPC.PC.11):**
  - new statistics code (`q_bootstrap`);
  - the seed registry append (no change to seed-handling code);
  - no new dependencies (NumPy and SciPy only);
  - merges to `main` only with owner authorization.

## 5. Compute estimate (from the DEV-1 and DEV-8 run logs)

Measured GPU costs:
- context build: 80 s (Lorenz), 200 s (Rössler) and 275 s (Chua);
- core cell at full: about 64 s (Lorenz); about 100 s and 200 s at n_test = 4000 for Rössler and Chua;
- ψ per ρ: 5 to 18 s.

| Item | Device | Estimate |
|---|---|---|
| Reproduction (DEV-1, 3 core cells) | GPU, lock | ≈ 15 min |
| Method A, 8 core cells × 3 systems per seed (contexts ≈ 9 min, cells and `fit_rules` ≈ 45 min) | GPU | ≈ 55 min/seed; 6 seeds ≈ 5.5 GPU-h, ≈ 3 h wall on two slots |
| NGRC stage 1 (≈ 700 configurations × SVD of up to 10⁴ × 3000, ≈ 5 s each) | CPU | ≈ 1 h/system, ≈ 3 h |
| NGRC stage 2 (21 cells × 10 configurations) and the held-out refits (120 cells) | CPU | ≈ 1.5 h |
| Bootstrap (3 × 10⁴ ratio resamples per cell) and analysis | CPU | < 10 min |
| Storage | full horizons only for the core cell; sweep cells keep h ∈ {30, 60, 90, 120} plus per-draw VPT | ≈ 1 GB |

## 6. Work packages (in order, each one developer-agent unit; the main session assigns the WU ids)

1. **WP1. Origins and store.** `rq5/origins.py`, `rq5/store.py`, the `__main__` skeleton with seed refusal, and the test-impact mapping. Tests O1, O2 and store. (The main session first appends DEV-10 to DEV-14.)
2. **WP2. Baseline reproduction.** `rq5/baseline.py`, `tools/rq5_reproduce.py`, test R5. GPU run on DEV-1 against criteria R1 to R4, with a short reproduction note.
3. **WP3. The NGRC core.** `rq5/ngrc.py`. Tests N1 to N5 and O3. Check B4.
4. **WP4. Tuning.** `rq5/tuning.py`. Stage 1 and stage 2 on DEV-1 on CPU. Checks B1 to B3. Writes the draft `t5a-frozen.json`.
5. **WP5. Statistics and outcomes.** `rq5/t5a.py`: Q, the bootstrap, S1 to S5 and the cost harness. Tests S-1 and S-2; S-3 runs in the slow tier.
6. **WP6. The develop stage on DEV-1.** All 8 cells, with development readings on the DEV-1 test split. A pipeline check, not evidence; no retuning follows from it.
7. **WP7. Freeze and held-out run.** Owner sign-off on the provisional values (§7, items 2 and 5), the freeze commit and tag, DEV-10 to DEV-14 on the GPU (two slots), the analysis run once, and `docs/agent/notes/rq5/t5a-report.md` (DEVELOPMENT).

## 7. Modifications to the PDF

1. **Confirmatory becomes development.** The PDF's "confirmatory trajectories" are the held-out development seeds DEV-10 to DEV-14 (LPC.PC.7: agents never touch sealed seeds). Results are development readings with no verdict. A true confirmatory H5a needs an owner pre-registration and sealed seeds; that is outside this plan.
2. **Undecided approvals are provisional.** The 20 % margin, the NGRC tuning procedure and the statistical and multiplicity procedures (PDF §12, "Decisions required") are fixed here before any result as provisional values. The owner may revise them before WP7, never after. U95 is reported as a number, so any margin can be read against it.
3. **"Matched observation histories."** NGRC gets the same decision-time window, (D−1)τ_d + 1 samples, with identical noise at the 7 shared positions. It gets all samples in the window, which favors NGRC. A longer-lookback NGRC is not in the primary comparison.
4. **NMSE.** NMSE is pointwise at h = 30 (v3 H_ref), in σ_x² units of the clean observable, with the v3 10 σ_x error clip applied to both methods and counted. The mean over 1 to 30 steps is reported in S1.
5. **Method A is rule A5.** The PDF does not name a rule. A5 is the only deployable rule that uses all four LPCs. A4 is a sensitivity row.
6. **The CI method** is a seed-stratified moving-block bootstrap, one of the PDF §10 options, with a per-seed replication row.
7. **Training-data requirements** are the library-size sweep at ρ = 1 % only. ψ's clean latent-supervised training set is fixed and disclosed. The PDF's §3 list is used for the sizes.
8. **Noise sweep.** Deployable rules are refit at every ρ (new core cells). The existing sweep cells have no evaluation draws and reuse the core rules.
9. **Reproduction target.** The reference is the DEV-1 development run (f701a47), not the promoted CONF-1 results: development numbers are never placed beside sealed results.
10. **NGRC tuning split.** Structural tuning is on DEV-1 calibration only. α is re-selected per seed by the frozen rule. The PDF's "freeze the configuration" is read as freezing the procedure and structure.
11. **No reliability-horizon prediction comparison** in T5a, so there is no empirical reliability estimator (PDF §4, conditional clause).
12. **Holm.** T5a exports only its p-value (the IUT maximum over systems) and U97.5. The Holm step is applied in the H5b plan.
13. **Delays.** The existing capped AMI delays are kept, per PDF §3, "preserve reconstruction settings". Chua uses τ_d = 5, not its AMI value of 6.
14. **Oracle storage.** Oracle quantities go to a separate `oracle.npz` (PDF §14).

## 8. Open questions for the researcher
- **Q1.** Quantitative error values for [G] Fig. 2 (full-state Lorenz NRMSE or valid time), to replace B4's qualitative 2 LT bound with a tighter one before WP3 runs.
- **Q2.** Whether [R] tuned τ by AMI in units that map to our Δ. This is informational only: the grid already covers s up to 10.
