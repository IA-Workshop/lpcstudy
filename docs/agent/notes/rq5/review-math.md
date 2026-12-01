# RQ5 plans: mathematics and statistics review

Reviewer: applied-mathematician agent (claude-opus-5-5), 2026-11-15, branch `wu/rq5-central-fair`, at commit 7868ae9.
Reviewed: `plan-t5a.md`, `plan-t5bde.md`, `plan-t5cf.md` and `ngrc-spec.md`, against the owner's "Central Fair Experiments.pdf" (§§3–10, 12, 14). The plans themselves are not edited.

**Severity.**
- **Blocker:** must change before the affected work package starts, because the planned procedure does not measure what the PDF states, or because a criterion could become post hoc.
- **Fix:** a wrong derivation or justification, or a missing rule. Correct it before the freeze.
- **Note:** no change needed, or a tightening, a clarification or a reporting item.

**Numerical checks** were run on CPU in the project `.venv`. The scripts are in `docs/agent/notes/rq5/review-math-checks/`. Every number from the DEV-1 dump is labeled `DEVELOPMENT (DEV-1)`; it is not evidence for any hypothesis.

## A. Cross-plan: the formal family H5a and H5b

**1. Blocker. The Holm-adjusted reading is not the reading (T5a §2.4 and §7.12; T5bde §2.6 and §4.4).**
- PDF §10 requires a prespecified procedure that controls the family-wise error rate across H5a and H5b.
- The plans read each hypothesis at its unadjusted one-sided 5 % level ("U95 < 1.20"; "lower bound > 0"). Holm is only a side "development reading".
- With two hypotheses, Holm rejects the hypothesis with the smaller p only if p ≤ 0.025, and the other only if, in addition, its p ≤ 0.05.
- Example: p_H5a = 0.03 and p_H5b = 0.04 give two "meets" readings under the plans, but no rejection under Holm.

Correction:
1. The H5a and H5b readings are defined on the Holm-adjusted p-values (`statistics.holm_adjust`), adjusted p ≤ 0.05.
2. The equivalent bound statements are also reported:
   - H5a: U95, or U97.5 when H5a has the smaller p;
   - H5b: the 5 % lower bound, or the 2.5 % lower bound.
3. T5bde exports the 2.5 % lower bound of ΔF1_avg, symmetric with T5a's U97.5.
4. One owner (the T5bde plan, per T5a §7.12) applies the step, and states the precedence in its §4.4.
5. The practical criterion ΔF1_avg ≥ 0.05 stays as an extra conjunct. It can only make rejection rarer, so the error rate stays controlled.
6. The H5a intersection-union p (the maximum of the three per-system p-values) is a valid p-value for the union null. It needs no further adjustment inside H5a. This is correct as planned.

**2. Fix. The resolution of the p-values used by Holm (T5bde §2.2 and §2.6).**
- With H5b at B = 2000, the Monte Carlo SE of a bootstrap p near 0.025 is sqrt(0.025·0.975/2000) = 0.0035, which is 14 % of the threshold.
- Correction: use B = 10 000 for the H5b primary (system-averaged ΔF1), as T5a does for Q. Report `endpoint_mc_error` for the 5 % and 2.5 % bounds.
- Rule: if |bound − null| < 2 Monte Carlo SE, the reading is "at the margin", as in T5a.

**3. Note. The p conventions and the "exactly when" claim (T5a §2.4; T5bde §2.6).**
- T5a uses p = #{Q* ≥ 1.20}/B. T5bde uses (1 + #{ΔF1* ≤ 0})/(B + 1). At B = 2000 and B = 10 000 both give the same decision at 0.05 and 0.025, so the difference is harmless. Still, adopt one convention, (1 + #)/(B + 1), in both plans.
- "U95 < 1.20 exactly when p < 0.05" is not exact. `percentile_interval` uses linear interpolation, and at B = 10 000 the 0.95 quantile interpolates between order statistics 9499 and 9500 (0-based). If Q*(9499) < 1.20 ≤ Q*(9500), U95 can be below 1.20 while # = 500 (p = 0.05).
- Correction: the reading is defined by the adjusted p (finding 1). The bound is reported. Their one-order-statistic disagreement is counted if it occurs.

**4. Blocker. Margins and thresholds would be approved after development results are seen (T5a §6 WP6 to WP7 and §7.2; T5bde §3 owner checkpoint, §7 WP3 and WP5, §9).**
T5a:
- WP6 computes Q and U95 on the DEV-1 test split.
- The owner signs off the 20 % margin only in WP7. The plan also says that, because U95 is reported, "any margin can be read against it".

T5bde:
- The owner approves the 5 % gain threshold, the 0.05 practical margin, b, the 50-per-class minimum and the 40 % flag at the WP3 checkpoint, after the DEV-1 gain distributions are shown.
- WP5 also produces training-pool cross-validation macro-F1 readings.

PDF §§10 and 14 require all thresholds and criteria to be final before evaluation. A margin chosen after seeing a development Q from the same population is post hoc, even if it is chosen before the held-out run. Correction:
1. The owner approves the margin, the gain threshold, the practical criterion, b, the class minimum, the 40 % flag and the H5b system set (finding 15) **before WP6 (T5a) and before WP3 (T5bde)**. Values revised after that point are reported as post-hoc variants.
2. Delete "any margin can be read against it". The report reads U95 against the frozen margin only.
3. The V6 widening of b (T5bde §3) stays. It is a mechanical rule fixed now, and it is applied on DEV-1 only.

**5. Fix. The seed roles are inconsistent across the plans (T5a §2.1; T5bde §2.1 and §9; T5cf §3 and M9).**
- T5a holds out DEV-10 to DEV-14. T5bde holds out DEV-5 to DEV-9: those seeds were analyzed in phase J, and T5cf §6 already used DEV-5 for timing.
- T5cf estimates on DEV-3 to DEV-7, which overlaps T5bde's training seeds (DEV-3, DEV-4) and its held-out seeds (DEV-5 to DEV-7).
- DEV-10 to DEV-14 are now in the registry (commit 7868ae9).

Correction:
- Use DEV-10 to DEV-14 as the single held-out set for both formal hypotheses. Holm needs no independence between them, but the confirmatory-like set should be untouched by phase J.
- T5bde trains on DEV-1 to DEV-9 (or a stated subset).
- T5f must name its seeds per test.

**6. Fix. The estimand is conditional on the trained models (T5a §2.4; T5bde §8.13).**
- Both bootstraps resample origins within seeds, with the fitted ψ, A5 tree, NGRC ridge and diagnostic learners held fixed.
- So the intervals cover the origin-sampling variability of *these five trained instances*. They do not cover the training-to-training variability that the PDF's "independent trajectory replication" would include.

Correction:
- State the conditional estimand in the plans and the reports.
- T5a: fix now how the 4-df t-interval on log Q̂_s relates to the pooled bound. Proposal: if the seed-level t upper bound is ≥ 1.20 while U95 < 1.20, the reading carries the qualifier "not replicated across seeds". "Reported, not resolved" leaves the reading open to interpretation after the fact.
- T5bde (d): the same qualifier if the spread over the four leave-one-training-seed-out refits contains 0.

## B. T5a: Q, its bootstrap and the NGRC

**7. Fix. The block-length justification is false for Rössler and Chua; the block itself is supported empirically (T5a §2.4).**
- "Origins are already ≥ 5 ACF times apart" holds only for Lorenz-63.
- In `data.build_context`, spacing = max(⌈5·min(acf, LT)⌉, theiler). DEV-1 context values:

  | System | acf_time (steps) | spacing (steps) | Spacing in ACF times |
  |---|---|---|---|
  | Lorenz | 9 | 45 | 5 |
  | Chua | 78 | 150 | 1.9 |
  | Rössler | 1500 (non-decaying envelope) | 150 | 0.1 |

- The relevant dependence, however, is that of the per-origin losses. On the DEV-1 test split (A4 blend and CP at h = 30, 1000 states × 4 draws), DEVELOPMENT (DEV-1):
  - lag 1 to 10 autocorrelations of a_i are within ±0.06, except Rössler at lag 10 (+0.20);
  - log a_i for Rössler shows a quasi-periodic ±0.15 pattern;
  - the bootstrap SD of the ratio changes by < 5 % (Lorenz, Chua) and < 10 % (Rössler) over blocks 1, 5, 10, 20 and 40.

Correction:
- Replace the justification with this measured loss autocorrelation.
- Add fixed sensitivity rows with blocks 20 and 40. Disagreement is reported, not resolved.

**8. Fix. The stage-1 NGRC selection is noisy, and the noise favors H5a (T5a §2.3, stage 1 and held-out α).**
- The selection loss uses draw 0 only, of the 1000 calibration origins.
- With the heavy-tailed h = 30 losses (DEV-1 Lorenz: bootstrap SD of a loss ratio ≈ 0.105 at 4000 origins), the relative SE of a single-draw NMSE is about 10–15 %.
- Choosing among about 700 × 13 configurations at that noise picks a suboptimal NGRC more often. That *lowers* NGRC's test performance and favors noninferiority. It is not conservative.
- NGRC trains only on the library series, so every construction and calibration origin is free for validation.

Correction: use all E = 4 draws on construction ∪ calibration (3000 × 4 origins) for the stage-1 and stage-2 loss and for the per-seed α re-selection. The cost is NGRC rollouts only.

**9. Note. The divergence exclusion can remove the h = 30 optimum (T5a §2.3).**
- Excluding configurations that leave 10 σ_x between steps 30 and 120 serves credibility (B3), but it can only weaken NGRC on the primary endpoint.
- Report the unconstrained h = 30 optimum's validation NMSE. If it is a different configuration, carry it through the held-out run as a sensitivity row.

**10. Fix. odd_only conflicts with centering, and the symmetry center is not 0 (T5a §2.3; ngrc-spec §4).**
- The plan centers features and targets so that the constant is unpenalized. Centering fits an implicit intercept, which is an even term, so an odd_only model is no longer odd.
- Also, `obs_norm = (obs_raw − obs_mean)/obs_scale` subtracts the statistics-orbit sample mean. The x symmetry of Lorenz-63 and Chua is then about c = −obs_mean/obs_scale, which is close to 0 but not equal to it.

Correction:
- With odd_only, apply no centering and fit no intercept.
- Rescale symmetrically about c, using known pipeline constants and no data from the test split.
- Add test N6: an odd_only model satisfies f(2c − window) = 2c − f(window) to 1e-12.

**11. Fix. The B4 reproduction of [G] uses a different α normalization and a different feature scaling (T5a §3 B4).**
- [G] Eq. 3 penalizes the *sum* of squares with raw, unscaled features.
- The plan's solver minimizes the *mean* squared residual + α‖W‖² on taps rescaled to [−1, 1]. So α_G = 2.5e-6 corresponds to α = 2.5e-6/400 = 6.25e-9 only on unscaled features, and to something else after rescaling.

Correction: run B4 in a "[G] mode": no rescaling, sum normalization, α = 2.5e-6, increment target without Δt, and the 28 features of [G] Eq. 9. Otherwise B4 is not a reproduction.

**12. Fix. The N2 tolerance argument uses the wrong error bound (T5a §3 N2).**
- κε is the bound for consistent systems. For least squares with a non-zero residual, the forward error is O(κε + κ² ε tanθ). At κ = 1e8 the worst case is about 1, not 2e-8.
- The relevant κ is that of the augmented matrix [F; √(nα) I].
- Measured on synthetic F (n = 2000, p = 60, O(1) residual), the SVD and `lstsq` solutions agree to 4e-10 at κ_aug = 1e6 and to 6e-12 at κ_aug = 1e4. That is far inside the worst case.

Correction: assert κ(augmented) ≤ 1e4, so the worst-case bound is κ²ε ≈ 2e-8, within the planned 1e-7, or compare against a `np.longdouble` solve. Keep 1e-7.

**13. Note. N3, N4 and N5 details (T5a §3).**
- **N3:** feasible. On 40 to 1000 points of the AR(2), cond(F) is 63 to 280, and the coefficients are recovered to 5e-12 to 1e-10. The reference must be stated in rescaled, increment units:
  - linear 0.6 and −0.8 (not 1.6), constant 0.2·b_rescale, quadratic 0;
  - use ≤ 100 points, because the series decays as 0.894^t.
- **N4:** the planned tolerances are about 10⁷ looser than what is achieved: coefficients to 3e-15 and the 10-step rollout to 6e-13 (Hénon, 100 to 1000 points, cond 15). The written bound "1e-10 · e^{0.42·10}" is garbled.
  - Corrected derivation: coefficient error δ gives a one-step error ≤ δ·√6. That grows as e^{λ·10} with λ = 0.42, about 67, and up to about 10³ for unfavorable finite-time stretching.
  - Tighten: coefficients ≤ 1e-10, and the 10-step rollout ≤ 1e-9.
- **N5:** at α = 0 the two targets differ by a column of F, so predictions agree to O(κ(F) ε ‖y‖). Restrict N5 to one-step predictions and to a configuration with cond(F) ≤ 1e4, with tolerance 1e-10·max|y|.

**14. Fix. The R3 tolerance and its derivation disagree with the sibling plans (T5a §3 R3; T5bde §4.7; T5cf A4).**
- T5bde and T5cf require bitwise equality on the same GPU host (the phase J DC-4 precedent). T5a allows 1e-5 σ_x.
- T5a's derivation uses the *mean* growth factor e over 1 LT. A maximum over 4000 origins is governed by the upper tail of the 1-LT finite-time growth, which can exceed e by a large factor (for example near the Lorenz saddle). So 1.5e-6 · e · 2.5 does not bound the maximum.

Correction: require bitwise equality on the GPU host, as the siblings do. If it fails, report the maximum and q99 and find the cause before WP4. Drop the 1e-5 derivation.

**15. Note. S-3 (coverage of U95) is sound; define the true Q after the cap (T5a §3 S-3).**
- A reduced replica was run: 5 × 1000, AR(1) with φ = 0.3, lognormal with CV 2.5, cross-method correlation 0.5, cap 100, block 5, R = 300, B = 1000. Coverage was 0.950 ± 0.013.
- The cap moves the true Q from 1.150 to 1.148. Define the target as the ratio of capped means, computed by a stated ≥ 10⁶-sample Monte Carlo.
- Coverage at Q = 1.15 equals coverage at the margin, because the ratio bootstrap is scale-equivariant in a. So S-3 also checks the size of the noninferiority test.

**16. Note. The "at the margin" Monte Carlo error should be computed, not fixed at ≈ 0.002 (T5a §2.4).**
- Bahadur at B = 10 000 gives SE(U95) ≈ sqrt(0.0475/B)/f(U95), with f ≈ φ(1.645)/SD(Q*).
- From the DEV-1 SD(Q*) scaled to 5000 origins, SE(U95) ≈ 0.001 for Lorenz and ≈ 1e-4 for Rössler.
- Use `statistics.endpoint_mc_error` per system and apply the rule of finding 2.

## C. T5b, T5d and T5e

**17. Fix. The θ choices: valid, but the hypothesis change needs owner approval in advance (T5bde §0, §4.3 and §8.8; T5cf M13).**
- **Rössler at θ = 0.2.** 26 of 16 000 failed origins (DEV-1, A4 stand-in) cannot give 4 × 50 stable cases, so "not estimable" is the correct mechanical outcome.
  - H5b then becomes a **two-system** average (Lorenz-63 and Chua), which changes the PDF's three-system wording.
  - The owner must approve this before results (finding 4).
  - Write in the plan that the θ = 0.1 Rössler variant can never enter the primary average, and that no θ can be changed per system after a result.
- **5 % noise, θ = 0.3.** This is confirmed. `StudyConfig.admissible_thresholds` keeps θ ≥ 3√2ρ = 0.212 at ρ = 0.05. With residual SD √2ρ, the probability of a noise-only failure within 30 steps (union bound) is:

  | θ | Noise-only failure probability |
  |---|---|
  | 0.2 | ≤ 0.14 |
  | 0.3 | ≤ 6.6e-4 |

  At ρ = 1 %, both thresholds give < 1e-10. At 2 % with θ = 0.1, the bound is ≤ 0.012.
- **T5f confounding.** At 5 % noise, both θ and ρ change at once. The T5f persistence comparison for T5b and T5e at 5 % must also be run at base 1 % with θ = 0.3, so the noise effect is isolated.
- **T5a under T5f.** If the noise axis reaches the T5a S2 valid-prediction time, use θ ∈ admissible(0.05) there.

**18. Fix. The class-count rule counts origins and justifies the wrong standard error (T5bde §4.3).**
- The four draws of a state share the truth and nearly share the label, so the unit of independence is the state.
- The SE that matters for H5b is that of ΔF1, not F1. Simulated at 50 per class (4 classes, accuracy 0.5 to 0.7): SD(macro-F1) = 0.030–0.035, as the plan says, but SD(ΔF1) = 0.042–0.049 with independent predictions. Pairing lowers it; clustering raises it.

Correction:
- The minimum is ≥ 50 **distinct states** per class, with origins also reported.
- Restate the justification: at the minimum, a two-system average has SD(ΔF1_avg) ≈ 0.035. The lower bound is then positive only if ΔF1_avg ≳ 0.06.
- Report this power statement before the held-out run.

**19. Fix. The resampling unit is not specified for sparse failed origins (T5bde §2.2 paired_f1_bootstrap, §2.6; T5d).**
- Failed and stable origins are a sparse subset of the test states.
- Correction: draw moving blocks of 5 consecutive **test states in time order, over all test states**. Then keep the stable failed origins that fall in the drawn blocks, so the per-resample sample size varies.
- Do not form blocks over the list of failed origins: consecutive entries there can be far apart in time.
- Count the resamples in which any class has no true member, where F1 = 0 by convention. If they exceed 1 %, flag the reading.

**20. Fix. T12 does not test the null (T5bde §5 T12).**
- Flip rates of 0.2 against 0.4 test coverage at a large ΔF1. The H5b decision depends on calibration near ΔF1 = 0, where macro-F1 is non-smooth and bounded.
- Correction: add a null case with equal flip rates (ΔF1 = 0 by symmetry), paired correlated predictions, 50 states per class and 4 draws per state. Accept a rejection rate ≤ 0.05 + 3 Monte Carlo SE (R = 400: ≤ 0.083).
- Keep the existing case. Compute the population F1 analytically from the confusion model, not from the expectation at finite n.

**21. Fix. The PLP-intervention labels depend on the LM iteration count (T5bde §3).**
- Category B ("reconstruction-responsive") is a numerical object: g_PLP depends on the iteration budget.
- Correction: add check **V7, an iteration-count study** on DEV-1 failed origins, with F2 at 15, 30 and 60 iterations. Report the q99 of |g_PLP(60) − g_PLP(30)| and the share of categories that change between 30 and 60.
- If F2-30 is selected and that q99 exceeds 0.002, widen b to 5 × q99. This is the same widen-only rule as V6.
- V2 (cost monotonicity) is correct as written: LM accepts only c_cand < c_u (`estimation.py`), the damping schedule does not depend on `refine_steps`, and the network start is in `F2_STARTS`.

**22. Fix. Ties bias the T5d fidelity readings toward "faithful" (T5bde §2.4A and §4.5).**
- The A5 allocator is piecewise constant in F̂, so many |φ_j| and Δw_j are 0.
- The deletion rate counts "Δw(top) ≥ Δw(bottom)" as a success, so a tie at 0 counts as agreement. Under no fidelity, the rate then exceeds 0.5.
- Correction:
  - use the strict comparison, with ties scored 0.5 (or excluded and counted);
  - per-origin Spearman: use average ranks for ties, and exclude, counting them, origins where |φ| *or* Δw is constant;
  - the stability rule "≥ 0.8 allows at most one adjacent swap" is true for one pair (n = 4: ρ = 1 − Σd²/10). It is not true for a mean over pairs. Use the minimum pairwise Spearman ≥ 0.8, or reword.

**23. Fix. The T5e reference policies (T5bde §2.2 policy.py and §2.5).**
- **Cost-weighted bound.** A fractional knapsack that takes each origin's best-ratio action is **not** an upper bound. Counterexample: one origin, budget 10; CP gives gain 10 at cost 10, PLP gives gain 3 at cost 1. The best-ratio bound gives 3, while the optimum is 10.
  - Use the LP relaxation of the multiple-choice knapsack, or an item-level fractional knapsack over all (origin, action) pairs without the one-per-origin constraint. The second is a valid relaxation, but looser.
  - Add a brute-force test as in T15.
- **Random baseline.** The analytic expectation has no draw error, but it is a function of the sample. Recompute it inside every bootstrap resample, so the comparison "reduction − random" is paired.
- **Unit-cost oracle.** "Top K of max(ΔL_CP, ΔL_PLP, 0)" is exactly optimal. This is correct.

**24. Note. Other T5b and T5d items.**
- **V4:** with ~1.6–2 origins per state, the binomial SE is about 1.3 percentage points, not < 1. This does not change the ≥ 0.10 rule.
- **T5d B1 to B3:** these are 12+ unadjusted intervals. Label them so.
- **T5d SE:** the quoted SE 0.02 at n ≈ 2500 assumes independent origins. The bootstrap is the authority.
- **Stable-label rule (b = 0.01; windows 24 and 36):** this is coherent. g is deterministic per origin given its inputs. So the band guards numerical reproducibility (V6, V7), and the window rule guards definitional sensitivity. Both models are scored on the same population, so ΔF1 stays paired. Secondary analysis (a) covers the PDF population.

## D. T5c and T5f

**25. Fix. The jackknife of a clipped Δw* (T5cf §3 Monte Carlo error, A3, guard B1).**
- About 28–30 % of states have w*_base = 0 (DEV-1), so the clip is active for a large share of states.
- The group jackknife is not consistent for non-smooth statistics. Simulated with a bivariate Gaussian (M = 800, G = 8, R = 2000), the ratio RMS SE_J / SD of the clipped ŵ is:

  | u | RMS SE_J / SD | States with SE_J = 0 |
  |---|---|---|
  | 0.4 | 0.98 | — |
  | 0.1 | 1.02 | — |
  | 0.03 | 1.04 | — |
  | 0 | 1.15 | 30 % |
  | −0.03 | 1.64 | 78 % |

  So per-state SE_J is unreliable at the bound. It is zero for most such states and large for a few, and the RMS overstates the error.

Correction:
- Extend A3 to u ∈ {0, −0.03}: report, without accepting or rejecting.
- Run A3 on **Δw\*** with common random numbers across the two conditions, not on ŵ alone. Delete the same group g from both conditions (state the paired jackknife explicitly).
- Compute guard B1 and the label-noise floor on all states and on the II states. Note that the floor's √(2/π) factor assumes Gaussian label error, which fails for clipped states.
- Expected RMS SE_J at M = 800 is 0.024–0.041, inflated near the bound by up to 1.15. Guard B1 at 0.05 may therefore fire for one system: state this expectation now.

**26. Fix. Convergence in the oracle draw count M (T5cf §3 and C4).**
- The M = 800 Monte Carlo error is extrapolated from the M = 200 half-split as M^(−1/2).
- Correction: on each estimation seed, compute SE_J from groups 1–4 (M = 400) and from all 8 groups (M = 800), and report the ratio. The expected ratio is √2 for interior states.
- Report the median and RMS over II states as the stochastic-refinement table of the skill `convergence-study`. A ratio outside [1.2, 1.7] means the M^(−1/2) regime has not been reached, so the B1 reading is unreliable.

**27. Note. The ratio reading reused for MAE (T5cf §3 Readings).**
- `ablation.ratio_reading` has its 1.05 margin calibrated for MSE ratios. An MAE ratio of 1.05 corresponds to an MSE ratio of about 1.10.
- Label "LPC better, ≥ 5 %" as "≥ 5 % in MAE".
- The mapping itself is correct: "lowers" (upper < 1) means MAE(emp) < MAE(LPC), so "empirical better".

**28. Note. The training loss differs from the evaluation loss (T5cf §3 Predictors).**
- The learners minimize squared loss, which targets the conditional mean, while MAE rewards the conditional median.
- With a point mass at Δw* = 0 (the BB-same states), mean and median differ, and the two input sets need not be affected equally.
- Either train with absolute or Huber loss for both, or report MSE beside MAE as a secondary row.

**29. Fix. The T5f persistence table is incomplete and must not be read as a test (T5cf §5).**
- The case "base excludes the null; the variation has the opposite sign and includes the null" has no row. Add it, for example as "attenuated".
- A change from "excludes" to "includes" is not evidence of a difference. Report the paired difference (variation − base) with its interval beside each reading, and label the readings as descriptive.

**30. Note. Checks found correct.**
- **w\*:** w* = clip((E_P − C)/(E_C + E_P − 2C), 0, 1), with κ = E[(e_C − e_P)²] ≥ 0. The P1(a) excess is κ(w − w*)², so ignoring a 0.1 shift costs κ·0.01 for interior states. The δ = 0.10 ratios to SE (9× the median, 2.4× the RMS) check out.
- **A2:** 1e-13 is about 100× the pairwise-summation round-off (≈ 10ε) and above the naive worst case (800ε ≈ 9e-14).
- **A3 Monte Carlo error budget:** the SD has relative error 1.6 %, the RMS SE_J 0.6 %, and 10 % is about 6σ.
- **T5bde T12:** the arithmetic ([0.917, 0.983] at R = 400) is correct.

## E. Uncertainty budget for Q (T5a primary), as planned and after these fixes

| Source | Type | How estimated | Size (Q units) | In the reported interval? |
|---|---|---|---|---|
| Sampling of test origins within seeds | aleatory | seed-stratified moving-block bootstrap, block 5 (+ blocks 20 and 40, finding 7) | half-width ≈ 1.645 × SD(Q*). DEVELOPMENT (DEV-1) stand-in: SD ≈ 0.047 (Lorenz), 0.015 (Chua), 0.004 (Rössler) at 5000 origins | yes |
| Training-instance variability (ψ, A5, NGRC fit, library) | aleatory | 4-df t-interval on log Q̂_s (finding 6) | not yet estimated | no; reported as a qualifier |
| Bootstrap Monte Carlo | numerical | `endpoint_mc_error` at B = 10 000 | ≈ 0.001 (Lorenz) to 1e-4 (Rössler); ≤ 1/10 of the half-width | no |
| NGRC selection noise | estimator | all-draw validation (finding 8); the top-10 spread of validation loss | not yet estimated | no; reported |
| PLP device drift | numerical | R3 bitwise (finding 14) | 0 if bitwise | no |
| 10 σ_x error clip | estimand | counted per method | count | part of the estimand |
| Model form (exact physics for PLP, model-free NGRC, scalar observable) | epistemic | not estimated; disclosed (PDF §4) | — | no |

The interval is a one-sided 95 % upper bound (97.5 % for Holm). It assumes dependence within blocks of 5 test states and independent seeds and systems. All DEV-1 figures above are `DEVELOPMENT (DEV-1)`.

## Summary of severities

- **Blockers:** 1 (Holm is not the reading), 4 (approvals after results).
- **Fixes:** 2, 5, 6, 7, 8, 10, 11, 12, 14, 17, 18, 19, 20, 21, 22, 23, 25, 26, 29.
- **Notes:** 3, 9, 13, 15, 16, 24, 27, 28, 30.
