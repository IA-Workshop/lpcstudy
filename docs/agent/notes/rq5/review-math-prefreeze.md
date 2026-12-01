# RQ5 pre-freeze mathematics review

Reviewer: claude-opus-5-5 (math agent), 2026-11-17, branch `wu/rq5-central-fair` at 0955f03. Inputs: `rq5-frozen.json`, `plan-master.md` (AM-1 to AM-42), "Central Fair Experiments.pdf" §4, §5, §8, §10, and the code listed below. Checks: `review-math-checks/pf1_*.py` to `pf6_*.py`. They use synthetic data only and run on the CPU with `PYTHONPATH=. .venv/bin/python <file>`. No DEV-10 to DEV-14 store was read. The only development numbers quoted are from `rq5-12-label-report.json`, labelled DEVELOPMENT (DEV-1 to DEV-4). I fixed nothing.

**Summary.** The estimators are correct as implemented: Q and its seed-stratified moving-block bootstrap, the IU p-value, the paired macro-F1 bootstrap, `holm_adjust`, the paired jackknife and the MCKP LP bound all match independent references to round-off. There are three blocking findings, all about wiring:
- **B1:** the Holm step is never invoked, and the Holm-used level is not carried through.
- **B2:** the AM-10 qualifier for T5b is missing on held-out data.
- **B3:** the T5f T5e rows with R = 200 lose their pairing.

Each needs code before the `rq5-freeze` tag, because P2 forbids code changes after it.

## Blocking

### B1. There is no RQ5-19 entry point, and the "Holm-used level" is never computed
- `family.holm_family` (`lpcstudy/rq5/family.py:60-120`) is correct (pf1 (a): 0 mismatches against brute-force Holm with m = 2 on a 10×10 grid with ties and the inconclusive branch). But nothing calls it: there is no tool or `run()` for RQ5-19 (grep over `lpcstudy/`, `tools/`).
- AM-9 (at margin), AM-10, and the frozen key `t5a.seed_qualifier` ("4-df t-bound on log Q per seed **at the Holm level**") need the level at which Holm tested each hypothesis. For m = 2 that level is 1 − α/2 = 0.975 for the smaller p and 0.95 for the larger. In the likely case (H5b inconclusive, so p_b := 1, or p_b > p_a), H5a is tested at **0.975**.
- The code fixes every one of these at 0.95:
  - `t5a.HOLM_LEVEL = 0.95` (`t5a.py:46`) is the default of `q_bootstrap` (`t5a.py:228`). `analyze_cells` passes no level (`t5a.py:704-706`). So `reading`, `at_margin`, `seed_bound` and `not_replicated` (`t5a.py:287-303`) are all computed at 0.95.
  - `diagnosis.h5b_reading(level=0.95)` (`diagnosis.py:460`, called at `:685`) does the same for H5b.
- pf1 (b) gives a constructed example: p_a = 0.0317, U95 = 1.1969, U97.5 = 1.2012. The stored `reading` says "U95 < 1.20 (provisional margin)", yet the Holm-adjusted p_a = 0.0635 and `h5a_holds = False`.
- `analyze_cells` throws away `q_star` (`t5a.py:704`, `record, _ =`). The quantities at the other level therefore cannot be recomputed later without a second analysis, which P3 forbids.

**Fix (before freeze):**
1. Add `family.holm_levels(p_a, p_b) -> (level_a, level_b)`, giving 1 − α/(m − rank + 1). On a tie, H5a goes first, as with the stable `np.argsort` in `holm_adjust`. Adjusted values do not depend on the tie order.
2. In `q_bootstrap`, compute `upper_bound`, `mc_error`, `at_margin`, `seed_bound`, `not_replicated` and `reading` at both 0.95 and 0.975, and store both. Do the same in `h5b_reading` (lower bound, `mc_error`, `at_margin`). Alternatively, save `q_star` and `delta_avg*` as `.npz` beside the analysis JSON.
3. Add a `run()` or `tools/rq5_family.py` that reads `t5a_analysis.json["p_intersection_union"]`, `t5b_analysis.json["h5b"]["p_value"]`, `delta_hat` and `n_estimable = len(h5b.systems)`. It calls `holm_family` once, then selects each hypothesis's qualifiers at its Holm-used level. Its output must also carry the unadjusted readings, U95 and U97.5 per system, and the 5 % and 2.5 % lower bounds of ΔF1_avg (AM-8).
4. Add a unit test: p_a = 0.03, p_b = 1 gives level_a = 0.975, `h5a_holds = False`, and selects the U97.5 reading.

### B2. The AM-10 T5b qualifier is absent on held-out data and mis-defined in development
- AM-10: "T5b: the same qualifier if the range of ΔF1_avg over the four leave-one-training-seed-out refits contains 0".
- Held-out path: `diagnosis.run` calls `h5b_reading(deltas, hats, seed_id, empty_share=empties)` (`diagnosis.py:685`) without `refit_range`, so `not_replicated` is always False. No refit on three of the four training seeds exists in the held-out stage.
- Development path (`t5b_secondary.py:122, 131, 136-152`): `refit_range` is set to the min and max, over systems and folds, of each system's out-of-fold ΔF1 on the left-out training seed. That is a per-system, per-fold spread on training data. It is not ΔF1_avg on the evaluation data over the four refits. Taking the min and max across systems also widens the range, so the qualifier fires more often than AM-10 intends.

**Fix:**
- In the `heldout` stage, refit both families on each three-seed subset of DEV-1 to DEV-4. Keep the selected candidate and setting fixed; this choice must be stated in the frozen spec.
- Predict the held-out cells, compute the point ΔF1_avg over the estimable systems for each of the four refits, and pass `(min, max)` to `h5b_reading`.
- The cost is 4 × 2 fits per system (CPU, minutes).
- Either change the development secondary (d) to the same definition, or rename it to "per-fold spread" as a descriptive row.

### B3. T5f T5e rows with recalibration R = 200: the "paired" difference is not paired
- `variation._t5e_system` cuts the first R test states off the evaluated seed (`variation.py:495-498`). `policy.evaluate_system` then draws its moving blocks over 3800 states (`explain.state_resamples`, `policy.py:611-617`), so resampled state k of the variation is state k + 200 of the base.
- `persistence.read_pair` takes `var_star - base_star` elementwise (`persistence.py:98-99`) as if the two were paired.
- pf6 (per-state statistic with a near-copy in the variation):

  | Resampling | corr(var*, base*) | SD(var* − base*) |
  |---|---|---|
  | aligned (T5b pattern) | 1.000 | 0.0004 |
  | T5e R = 200 rows as coded | 0.006 | 0.0781 (unpaired value: 0.0796) |
  | 4000 states, first 200 masked (fix) | 0.915 | 0.0232 |

- T5b avoids this, because `_after` masks the states and keeps `n_states = 4000`. T5c is aligned too, since `transfer_data` keeps the target's test rows in order.

**Fix:** follow the T5b pattern. Keep all 4000 states in `state_resamples`, and give the recalibration origins weight 0 in the resampled means, the oracle and the random recomputation. Alternatively, return the per-state index map and resample over the base's 4000 states.

## Non-blocking

- **N1. AM-42 wording against code: category sets per system.**
  - AM-42 says that "this leaves A and D". The code applies the rule itself (`t5b_train.select_categories`, `t5b_train.py:274-280`), which matches the frozen key `t5b.primary`.
  - DEVELOPMENT (DEV-1 to DEV-4) counts:
    - lorenz63 keeps **A, B, C, D** (2452, 316, 75, 1377 distinct states);
    - chua keeps A and D;
    - rossler is not estimable.
  - So the H5b average mixes a four-class macro-F1 (whose B and C labels come from the not-validated G2) with a two-class one. RQ5-12 records this, but the plan prose does not.
  - Fix: one sentence in `rq5-17-frozen-spec-notes.md`, or in the frozen JSON, stating that the per-system category sets are those in `t5b_categories.json` from the train stage (lorenz63 {A,B,C,D}, chua {A,D}).
  - Held-out risk: lorenz63's C class needs at least 50 distinct states in the pooled held-out set. At 18.75 per seed it should reach about 94 over 5 seeds, so the risk is low.
- **N2. Zero denominators raise instead of being counted.** This affects Q (`t5a.py:110-111, 281-282`) and the baseline loss L0 (`interventions.relative_gain`, `interventions.py:121-128`). Nothing is silent: each raises with the counts. For continuous squared errors the probability is essentially 0, but a raise would abort a run-once analysis. Accept as is, or count and return a guarded record.
- **N3. Non-finite resamples in T5f.** `variation.contrast` (`variation.py:163-165`), `persistence.read_pair` (`:99`) and `_comparator_reading` (`:195`) call `np.quantile` directly. A non-finite resample, such as a T5c ratio with a zero LPC MAE sum, would give NaN bounds. The reading would then be "none in either" instead of "undetermined". Fix: use `statistics.percentile_interval`, which counts failed resamples, and set a guard when its bounds are infinite.
- **N4. T5b held-out bookkeeping.** `diagnosis.run` takes `n_states` from the last seed read (`diagnosis.py:643`); assert that every seed has 4000 states. It also does not count held-out classes that are never predicted (`:670-683`); add `unpredicted_classes` for both models (PRIME.4).
- **N5. RNG labels.** T5e resamples with the T5d labels (`"rq5","t5d","boot"`; `explain.py:486`, used at `policy.py:615`). T5d and T5e intervals therefore share resamples. This is not wrong, but the frozen `rng` section lists only t5a and t5b; add the t5c, t5d, t5e and t5f labels there.
- **N6. Costs.** T5f T5e uses the held-out seed's own measured costs (`variation.py:515`, `evaluated.costs`). `policy.run` falls back to the DEV-1 meta unless `costs` is passed. The frozen spec says the DEV-1 constants are passed explicitly. This matters only for the cost-weighted rows. Fix: read `t5e.costs_seconds_per_origin` from `rq5-frozen.json` in both places.
- **N7. Docstring wording.** The `binding_counts` docstring says "below the cost of every useful action". The code tests "below the total cost of all useful hull increments" (`policy.py:586, 766-772`). Fix the wording.
- **N8. T5f averages over different system sets.** `variation._average` (`variation.py:369-377`) averages over the systems without a guard. So the base and the variation can average different system sets, and their paired difference then compares two different estimands. Record the set, and set a guard when the sets differ.
- **N9. T5c macro-F1 classes.** `shift.macro_f1` leaves out absent classes (`shift.py:302-317`). Inside the bootstrap (`_delta_rows`, `:805`), the number of classes therefore changes between resamples without being counted. Count those resamples.
- **N10. Atoms in ΔF1\*.** With paired predictions that differ on 6 origins, 24 % of the resampled differences are exactly 0 (pf3 (d)). The p_b numerator counts ties at 0 against H5b, which is conservative and correct. `at_margin` uses `mc_error = 0` at an atom; the reading is unaffected because `lower_95 > 0` is a strict inequality.
- **N11. The AM-36 band is noisy per state.** In a clean Gaussian case, the ratio SE_J(G = 4)/SE_J(G = 8) has median 1.36, RMS 1.41, and a 10–90 % range of [0.78, 1.89] (pf4 (c)). The band [1.2, 1.7] did not fire in any of 50 sets of 200 interior states. With fewer than about 50 II states the check is unreliable; report the count of II states beside it (it already is: `n_states`).

## Verified correct (with evidence)

| Item | Code | Reference and result |
|---|---|---|
| Q = ΣA/ΣB pooled; Q* by seed-stratified moving blocks (block 5, ⌈n/5⌉ blocks cut to n, start ~ U{0..n−5}); A and B paired; seeds served in order from `make_rng(seed,"rq5","t5a","q-boot",system)` | `t5a.py:96-158, 271-286` | pf2 (a): an independent implementation written from the spec agrees to 2.2e-15 relative |
| Moving-block inclusion | `statistics.py:298-310` | pf2 (b): matches the analytic expected count (0.2008 at the edge, 1.0040 in the interior) within 3.6 MC SE over 1000 positions (the expected maximum is about 3.3). The edge under-weighting moves the bootstrap centre by about 0.4 %, which is negligible |
| Upper one-sided 95 % bound = 0.95 quantile of Q*; p_s = (1+#{Q* ≥ 1.20})/(B+1); p_a = max_s p_s (IU) | `t5a.py:286-289, 371-375` | Matches PDF §4 and AM-8. pf2 (c): 0 bound/p disagreements in 200 datasets at B = 10 000 (8 within 0.02 of the margin). Ties count against H5a |
| Bootstrap MC error of U95 | `endpoint_mc_error(q*, 0.90)[1]` | pf2 (d): SD of U95 over 30 streams = 7.1e-4; median estimate = 6.8e-4 |
| Seed t-bound on log Q (df = S − 1) | `t5a.py:325-331` | Definition correct; only its level is wrong (B1) |
| Paired macro-F1 bootstrap (AM-28: blocks of 5 states over all 4000 per seed, origin multiplicity by state, both models on the same resample, empty-class count) | `diagnosis.py:289-402` | pf3 (a, b): identical to `sklearn.metrics.f1_score(average="macro", zero_division=0)` on the expanded origins (difference 0.0); empty-class count 104 against 104 in the reference |
| ΔF1 lower paired 95 % bound = 5 % quantile of the averaged Δ*; 2.5 % bound exported; p_b = (1+#{Δ* ≤ 0})/(B+1); practical criterion ΔF1_avg ≥ 0.05; at least 2 systems | `diagnosis.py:526-535`, `family.py:104-118` | pf3 (c): equal to `np.quantile` and the reference p; matches PDF §5 and AM-8 |
| Categories: chosen on the training pool (≥ 50 distinct states), never merged; held-out estimability rechecked; origins of dropped categories excluded from scoring but counted (`origins_dropped`) | `t5b_train.py:274-320, 382-395`; `diagnosis.py:656-669` | Correct, and it matches the frozen key `t5b.categories_rule` |
| Holm m = 2 and the inconclusive branch p_b := 1 | `family.py:103-118`, `statistics.py:218-242` | pf1 (a): 0 mismatches. **Family size:** AM-42 changes the H5b categories, not the family; keeping H5b in the family with p_b := 1 when it is inconclusive keeps the prespecified m = 2 (conservative). Correct |
| Paired jackknife SE of Δw* (group g deleted from both conditions) | `shift.py:195-228` | pf4 (a): equal to a delete-a-group recomputation from raw draws (6.9e-16). pf4 (b): RMS SE_J / SD(Δw*) = 1.014 on interior states (R = 400) |
| MCKP LP bound (convex-hull greedy) and the greedy integral policy | `policy.py:186-279` | pf5: equal to `scipy.optimize.linprog` (HiGHS) to 2.4e-16 on 400 instances (negative values, ties, equal costs, frozen cost ratios); never below the 3^N brute-force optimum; the greedy is always feasible |
| Random expectation and oracle recomputed in every resample (AM-31) | `policy.py:494-520` | By inspection: K = ⌊β·4000·4⌋ per seed is constant across resamples |
| AM-40 persistence table, including "attenuated (sign change)" | `sweep.py:245-273` | By inspection; T5a, T5b and T5c base/variation resamples are aligned (same stream and same n_states); T5e with R = 200 is not (B3) |
| Degenerate T5c curvature | `shift.py:115-156, 640-649` | κ < 1e-300 or κ/(E_C+E_P) < 0.01 is flagged and counted (`flagged`, `kappa_floor`); a zero denominator is flagged |

## Uncertainty budget (synthetic-calibrated; for the held-out readings)

**Q (per system, pooled over 5 seeds × 1000 states).** The interval is a one-sided percentile bound at 95 % or 97.5 % (B1). Dependence: moving blocks of 5 within seeds; seeds are independent strata. The estimand is conditional on the trained instances (AM-10).

| Source | Type | How estimated | Size | In interval? |
|---|---|---|---|---|
| Test-state sampling | aleatory | stratified MBB, B = 10 000 | U95 − Q̂ ≈ 0.15 (from the DEV-1 Lorenz SD ≈ 0.105 at 4000 origins, review-math M-8) | yes |
| Bootstrap MC error of U95 | numerical | `endpoint_mc_error`; pf2 (d) | ≈ 7e-4 (< 1/100 of the half-width) | no |
| Block length (Rössler lag-10 ACF +0.20) | estimator | blocks 20/40 rows (AM-11) | < 10 % change in SD (review-math M-7) | reported beside |
| Clip at 10 σ_x | estimator | counted upstream (`ngrc_stage.clipped_errors`) | count | no |
| Training-to-training variability | epistemic | seed t-bound qualifier (AM-10) | — | no (qualifier) |

**ΔF1_avg.** The interval is a one-sided lower percentile bound. Dependence: as for Q, over 4000 states per seed.

| Source | Type | How estimated | Size | In interval? |
|---|---|---|---|---|
| Test-state sampling | aleatory | paired MBB, B = 10 000 | 1.645 × SD ≈ 0.058 (SD ≈ 0.035, AM-27) | yes |
| Bootstrap MC error of the 5 % bound | numerical | Bahadur: SD·√(0.05·0.95/B)/φ(1.645) ≈ 0.067·SD | ≈ 0.0023 (1/25 of the half-width) | no |
| Atoms (discrete F1) | estimator | ties at 0 counted against H5b | conservative | yes |
| Training-seed refit variability | epistemic | AM-10 refit range (missing, B2) | — | no (qualifier) |

The numerical rows are each at least 10 times smaller than the sampling half-width.
