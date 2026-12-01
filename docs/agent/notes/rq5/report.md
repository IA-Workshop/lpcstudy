# RQ5 held-out development report (RQ5-21, v3)

**Label on every number, table and figure: DEVELOPMENT (DEV-10 to DEV-14): exploratory, not a hypothesis test; provisional thresholds.** The stored readings are quoted in their stored words ("U95 not below 1.20 (provisional margin)", "does not meet", and so on). No threshold, margin, grid or rule was changed after a held-out result. Changes made at the development stage after a development result are listed in T22 and in deviations D4 and D5. The stored `label` field of the pooled held-out analyses (`t5a`, `t5b`, `t5d`, `t5e` and `family` analysis files) reads "DEVELOPMENT (DEV-10): exploratory, not a hypothesis test; provisional thresholds" although each pools DEV-10 to DEV-14; this report writes "DEV-10 to DEV-14". The stored files are not changed (the label code is outside this report's scope; see "Items not traced to a file and key"). No result here is placed beside a sealed result. No sealed seed, `--confirmatory` path or DEV-5 to DEV-9 output was read.

This draft follows `report-outline.md` (tables T0 to T22, figures F1 to F9) and the protocol in "Central Fair Experiments.pdf" as modified by `plan-master.md`. Tables marked `GEN` are filled by `tools/rq5_report_tables.py` from the stored files named under each table; figures come from `tools/rq5_report_figures.py`. Paths are relative to `runs/dev/rq5/` unless they start with `docs/` or `tools/`. `heldout/` means `runs/dev/rq5/heldout/`. The stores `heldout/DEV-n` are symbolic links to `DEV-n`.

**Status of the campaign.** Stages ngrc (five seeds), t5a, t5b, t5d, t5e, family and t5c finished. Stage t5f failed once and finished on one restart after a code fix (section 9). Every reading below is from a finished stage.

## Summary of results

All values are from the held-out development seeds DEV-10 to DEV-14 and carry the label DEVELOPMENT, provisional thresholds. Readings are quoted as stored. Each row points to the table that holds its source and file keys.

| Test | Question | Held-out values | Stored reading | Table |
|---|---|---|---|---|
| Family (H5a, H5b) | Do the two formal hypotheses hold after Holm? | adjusted p_a 1.0000; adjusted p_b 0.0400 | `h5a_holds` False; `h5b_holds` False | T6 |
| T5a | Is the A5 hybrid within 20% of NGRC's error at 1 LT? | Q 2.516 (Lorenz-63), 1.974 (Rössler), 1.126 (Chua); U95 3.648, 2.061, 2.101 | U95 not below 1.20 (provisional margin), all three | T7 |
| T5b | Do LPC inputs diagnose the response category better than raw history? | dF1 0.0190 (Lorenz-63), 0.0078 (Chua); Rössler not estimable; dF1_avg 0.0134, lower 95% 0.0027 | does not meet | T9 |
| T5d | Are the allocator's explanations faithful and stable? | fidelity 0.885, 0.642, 0.863; minimum pairwise stability 0.738, 0.632, -0.258 (need 0.8) | faithful True, stable False, all three | T12 |
| T5e | Does an LPC action policy reduce error more than an empirical policy? | mean reduction at budget 0.25: LPC 0.111, empirical 0.149 (average of 3 systems) | empirical better (average, Lorenz-63); LPC policy better (Rössler); not resolved (Chua) | T14 |
| T5c | Does the LPC model predict how the best blend weight shifts? | library change: direction accuracy LPC 0.685 to 0.725, empirical 0.541 to 0.567; noise change: 0.616 to 0.648 against 0.543 to 0.637 | library: LPC higher on 5 of 5 seeds, all three systems; noise: mostly no difference shown | T16, T17 |
| T5f | Do the T5a to T5e readings persist under 12 to 15 variations per test? | T5a: persists 81 of 165 entries; T5b: undetermined or none in either 236 of 280; T5c: 255 of 405; T5e: persists 48 of 220 | counts of stored readings | T18 |

In plain words:

- **The hybrid is less accurate than NGRC.** At 1 LT and 1 % noise it has the larger error in all three core systems, and every upper bound is above the 1.20 margin.
- **The LPC diagnostic gain is small.** It is positive in both estimable systems, but at 0.0134 it is well below the 0.05 practical criterion.
- **The explanations are faithful but not stable.** They track the measured response in each system, but the LPC rankings change from seed to seed.
- **The LPC action policy does not beat the empirical policy** on average.
- **The clearest LPC signal is in T5c.** When the library grows, the LPC model predicts the direction of the weight shift better than the empirical and constant models, on every seed and system. When the noise grows it does not.
- **Under the T5f variations,** most T5a readings persist. Most T5b and T5c readings are `undetermined` or `none in either`.

T5f was produced after one post-freeze code fix and one restart (AM-44). Section 10 lists every deviation.

## Terms used

- **LPC**: local predictability condition. Four deployable scores per state: recurrence (R), observability (O), instability (I) and noise sensitivity (N).
- **CP**: context parroting, the analog forecaster. **PLP**: physics-based latent propagation, the model-based forecaster. **A5**: the deployable hybrid that blends CP and PLP with a weight allocated from the four LPCs (the rule named A5 in the plan).
- **NGRC**: next-generation reservoir computing, a model-free forecaster built from delayed observations and polynomial features.
- **NMSE**: mean squared forecast error divided by the variance of the clean observable. 1 LT (Lyapunov time) is 30 steps. Noise is a fraction of the clean observable's standard deviation.
- **Q** = NMSE(A5) / NMSE(NGRC) at 1 LT, 1% noise, library 1e4. Q above 1 means A5 has the larger error. **U95** is the upper one-sided 95% bootstrap bound of Q. The margin is 1.20.
- **Origin**: a (test state, noise draw) pair. Each cell has 4000 test states and 4 draws.
- **Failed origin**: the baseline forecast leaves tolerance theta (0.2) within 1 LT. **Response categories** A (CP intervention helps), B (PLP intervention helps), C (both), D (neither), assigned from measured gains of at least 5%.
- **dF1**: macro-F1 of the LPC diagnostic model minus macro-F1 of the empirical model (raw-history inputs). dF1_avg averages the estimable systems.
- **Holm**: the step-down adjustment across the two formal hypotheses, H5a and H5b. With two hypotheses the smaller p is read at one-sided level 0.975 and the larger at 0.95.
- **Not estimable**: a system or reading that fails a stored guard (fewer than 50 distinct states in a class, no trained model, and so on). Such rows are shown, not omitted.
- **sigma_x**: standard deviation of the clean observable; noise levels and the 10 sigma_x clip are fractions or multiples of it.
- **p_s, p_a, p_b**: p_s is the one-sided bootstrap p value of Q < 1.20 for one system; p_a is the intersection-union p over the three core systems (H5a); p_b is the bootstrap p value of dF1_avg <= 0 (H5b). **U97.5** is the upper one-sided 97.5% bound. **Q_s** is Q on one seed. **Seed t-bound** is the upper bound from a t interval over the five Q_s. **MC error** is the Monte Carlo error of a bootstrap bound.
- **AM-n**: amendment n in `plan-master.md`. **P1 to P3**: the freeze checks (P1: the tag precedes the first held-out run; P2: no change to the frozen code paths since the tag; P3: each seed and each analysis runs once).
- **V1 to V7**: the intervention validation checks of T4 (V4: at least 10% of failed origins gain at least 5%). **F2-30, G1, G2, G3**: candidate PLP actions (G2: multi-start fit from the latent states of the 8 nearest library neighbors).
- **NGRC checks B1 to B4** (T3), the **T5c guard B1** (T15) and the **T5d checks B1 to B5** (T13) are unrelated; each is named with its table.
- **rossler_hyper**: the hyperchaotic Rössler system, reconstructed with embedding dimension D = 7 (chosen) or D = 10. "D" alone otherwise means response category D; D1 to D17 are deviations.
- **dw\***: change of the oracle blend weight between the two conditions of T5c; **SE_J**: jackknife standard error of dw\*.
- **phi**: interventional Shapley value of one LPC in the allocator; **fidelity**: per-origin Spearman correlation between |phi| and the measured response, averaged; **deletion rate**: share of origins where the measured response to replacing the top-ranked LPC exceeds that for the lowest-ranked (ties count 0.5); **Kendall W**: agreement of LPC rankings across seeds.
- **Reduction**: mean per-origin reduction of the 30-step window loss relative to its baseline mean, when the chosen origins are enhanced; **negative share**: share of enhanced origins made worse; **regret**: shortfall of the policy's gain relative to the oracle's gain; **beta**: cost-weighted budget; **LP bound**: the best gain any policy can reach under that budget.
- **Valid prediction time**: first step at which the error leaves theta; **RMST**: its restricted mean to 4 LT (Kaplan-Meier).
- **Macro-F1**: mean of the per-class F1 over the system's categories.

## 1. Setup

### T0. Seeds, thresholds and freeze

| Item | Value | Source |
|---|---|---|
| Design and tuning seeds | DEV-1 to DEV-4 | `docs/agent/notes/rq5/rq5-frozen.json` key `seeds` |
| Held-out development seeds | DEV-10 to DEV-14, each run once | same |
| Never used | DEV-5 to DEV-9 (not read) | same |
| Thresholds fixed | 2026-11-15, before any DEV gain, Q or dF1 existed | `rq5-frozen.json` key `fixed_on`; `plan-master.md` section 0 |
| H5a margin | U95 of Q below 1.20 | `thresholds.h5a_margin_q_upper` |
| Response threshold, stability band | gain at least 0.05; band 0.01 | `thresholds.response_gain`, `stability_band` |
| H5b practical criterion | observed dF1_avg at least 0.05, lower 95% bound above 0, at least 2 estimable systems | `thresholds.h5b_practical`, `min_systems_for_average`; `t5b.reading` |
| Class minimum | 50 distinct test states per class | `thresholds.class_minimum_distinct_states` |
| Label-instability flag | above 40% of failed training-pool origins excluded; no system flagged (Lorenz-63 0.10, Rössler 0.06, Chua 0.10) | `thresholds.label_instability_*` |
| theta | 0.2 primary; 0.3 at 5% noise; Rössler 0.1 supporting only | `theta` |
| Formal family | Holm across H5a and H5b; B = 10,000; block 5 | `holm`, `bootstrap` |
| T5c | delta 0.10 (0.05 and 0.20 as sensitivity), 800 draws in 8 groups, guard B1 at RMS SE_J above 0.05 | `t5c` |
| Freeze tag | `rq5-freeze` = commit `4ab22860c343ea9b89e861b4b92bce0639b532fa` (2026-11-17); `code_commit` `6b74acd61c92d775160ee38b5fb80c263bb3fd4a` | `git rev-parse rq5-freeze`; `rq5-frozen.json` key `code_commit` |
| Frozen file SHA-256 | `ccdd6607aefd27a9da33b28a5b3c9066bb05873245d5e16f5bc8db1d6188fd72` | `sha256sum docs/agent/notes/rq5/rq5-frozen.json` |
| Frozen model digests | t5b categories `0883b718...`, t5b models `240ecfab...`, t5d models `86193ed0...`, t5e models `2a71cc66...` | `rq5-frozen.json` key `heldout.model_digests` |
| Freeze checks after each stage | spec, P1 and P2 pass in every log, including after t5f. P3 passes after every finished stage and failed after the first t5f run ("stage t5f has a start and no end"); after the restart the check passes against `rq5-freeze-2` (spec, P1, P2, P3). P3 also fails in `freeze-recheck-after-ngrc-DEV-10-11.log` (ngrc:DEV-12 was running) and in the three logs of `logs/aborted-1/` (the attempts of D10; "stage ngrc:DEV-10 has a start and no end"). `freeze-after-ngrc-DEV-11.log` was rewritten on 2026-11-20 by the refused rerun of D12; the check written at that stage's end on 2026-11-19 was not kept. | `runs/dev/rq5/logs/freeze-after-*.log`, `freeze-recheck-after-ngrc-DEV-10-11.log`, `logs/aborted-1/freeze-after-*.log` |

DEV-10 to DEV-14 are registered in `seeds/development_seeds.json` as status "used", drawn 2026-11-15 (see deviation D6). Label: DEVELOPMENT (DEV-10 to DEV-14): exploratory, not a hypothesis test; provisional thresholds.

### T1. Knowledge disclosure

The comparison H5a is a comparison of complete systems. It does not isolate the effect of LPCs (PDF section 4).

| Item | Disclosure | Source |
|---|---|---|
| Physical knowledge | PLP uses the known equations of each system. NGRC is model-free. | PDF section 4 |
| Latent supervision | The PLP state estimator (psi) was trained with latent states of a separate trajectory. | `plan-master.md` AM-33, section 3 |
| Oracle moments | A5's allocation rule is trained with oracle CP-PLP error moments (evaluation labels in training). | `plan-master.md` section 3 ("Method A") |
| Start from training pairs | The `pair` start uses psi's training pairs (latent states from a separate trajectory, not test truth). | AM-33 |
| Library latents in the PLP action | The PLP action G2 starts the fit from the latent states of the 8 nearest CP library neighbors. The CP and PLP interventions are therefore not independent in their inputs. | AM-41b, G2 |
| Matched histories | NGRC receives all samples of the same history window; the plan calls this conservative toward NGRC. | `plan-master.md` section 3 |
| NGRC tuning | Structure tuned on DEV-1 only (construction and calibration origins), alpha re-selected per held-out seed on that seed's library. | `rq5-10-ngrc-tuning.md`; `rq5-frozen.json` key `ngrc` |
| PLP intervention | **Not validated** (AM-42). The PLP action reported in T5d and T5e is G2, labeled "G2, not validated". | `rq5-frozen.json` key `plp` |

Label: DEVELOPMENT (DEV-10 to DEV-14): exploratory, not a hypothesis test; provisional thresholds.

## 2. Validation (development seeds)

### T2. Baseline reproduction (DEV-1, `phasej` preset)

Source: `docs/agent/notes/rq5/rq5-02-reproduction.md`, `docs/agent/notes/rq5/data/reproduction_am6b.json`, `data/reproduction_moment_lorenz63.json`. Label: DEVELOPMENT (DEV-1).

| Leaf | Tier | Result (3 systems) |
|---|---|---|
| `main_digest` against the `phasej` reference | CP side, bitwise | equal |
| `main_digest` against the `full` reference | not comparable (different `n_test`); prefix leaves carry the check | skipped |
| `cp_err_full`, `eps_s`, `oracle_state` | CP side, bitwise | 0 differing, both references |
| `plp_err_full`, `E_P`, `E_C`, `C`, `a5_leaf`, `a5_mse_href`, `w_star_href` per origin | bitwise | 0 differing (4000 and 1000 states) |
| Tier T3 (PLP) | `t3_pass` | true (tier bitwise) |
| `E_C`, `E_P`, `C`, groups 1 against the reference | AM-6b bound 4.4e-14 | within (max 0.09 of the bound; per-state rerun on Lorenz-63: max 0.22) |
| `E_C`, `E_P`, groups 8 against 1 | AM-6b bound | within (max 0.016 of the bound) |
| `C`, groups 8 against 1 | AM-6b bound | Rössler, Chua within; Lorenz-63 offline check inconclusive, then per-state moment-only rerun within (max ratio 0.0061, 0 violations) |

The first offline verdict was `passed=false, not established`; the cause was the digest comparison against the `full` reference (n_test 1000 against 4000), and the moment rerun closed the Lorenz-63 item (note, "2026-11-16 close").

### T3. NGRC credibility (checks B1 to B4) and selected structure

Source: `docs/agent/notes/rq5/rq5-10-ngrc-tuning.md`; structures in `rq5-frozen.json` key `ngrc.systems.<system>.core`. Label: DEVELOPMENT (DEV-1); the tuning data are the construction and calibration splits.

| System | k | s | m | basis | odd_only | features | Selection loss | B1 | B2 | B3 (divergent within 120 steps) |
|---|---|---|---|---|---|---|---|---|---|---|
| Lorenz-63 | 7 | 5 | 5 | monomial | no | 791 | 0.0101 | pass | pass | 0.025% |
| Rössler | 7 | 3 | 6 | monomial | no | 1715 | 0.00038 | pass | pass | 0 |
| Chua | 4 | 8 | 11 | Chebyshev | yes | 784 | 0.0114 | pass | pass | 0 |
| rossler_hyper D = 7 | 5 | 5 | 9 | Chebyshev | no | 2001 | 0.0626 | pass | pass | 0 |
| rossler_hyper D = 10 | 6 | 4 | 7 | Chebyshev | no | 1715 | 0.0786 | pass | pass | 0.05% |

- **B4 does not pass as written.** In the literal AM-16 mode (no rescaling, alpha 2.5e-6) the error leaves the band at step 5 (start 0) and step 16 (start 40 time units). It passes only with a fixed divisor of the series (`unit_scale` 20 or 40), which was chosen after the failure was seen. B4 is a qualitative check against a 2 LT bound (no published error value was found) and does not feed any selection. This is deviation D5.
- The tuning used a screen (scoring to 30 steps on a subsample of origins, then full scoring of the best pairs), not the exhaustive scoring the plan describes. Search effort differed between systems (deviation D4).
- AM-18: the unconstrained h = 30 optimum is the selected configuration for all five systems, so there is no sensitivity row.
- The per-seed held-out alpha values are in T21.

### T4. Intervention validation (DEV-1, DEV-3), PLP variant

Sources: `docs/agent/notes/rq5/rq5-11-intervention-validation.md`, `rq5-11b-plp-redesign.md`; decision AM-42 in `plan-master.md`. Label: DEVELOPMENT.

| Check | Lorenz-63 | Rössler (theta 0.1) | Chua |
|---|---|---|---|
| Failed origins of 16,000 (DEV-1) | 2027 | 371 | 1195 |
| CP: V2, V3 violations | 0, 0 | 0, 0 | 0, 0 |
| CP: V4 share gain >= 0.05 (need 0.10) | 0.586 | 0.221 | 0.454 |
| CP: V5 upper 95% of mean log ratio (need < 0) | -1.72 | -0.94 | -0.79 |
| PLP F2-30 (V4 share) | 0.084, fail | 0.000, fail | 0.015, fail |
| PLP F2-30 V5 | -0.68, pass | +7.3e-9, fail | -0.051, pass |
| PLP G1 / G2 / G3 (V4 share) | 0.079 / 0.083 / 0.084, fail | 0.0027 each, fail | 0.0151 each, fail |
| Truth-start diagnostic: failed origins with a lower-cost basin | 8.6% | 0.0% | 1.7% |
| DEV-3 check (G1 / G2 / G3 V4 share) | 0.069 / 0.073 / 0.073, fail | 0.000, fail | 0.0127 / 0.0134 / 0.0134, fail |
| V6 bitwise CPU repeat | no (max abs dg 1.3e-6) | yes | no (4.8e-7) |
| V7 q99 abs g(60) - g(30), category changes | 6.4e-13, 0 | 1.1e-10, 0 | 4.6e-7, 0 |

V1 (no oracle information) is a code check covered by tests and was not rerun. **No PLP candidate passes V4 on any system** (V4 needs 10% of failed origins with gain at least 5%). By the fixed rule the PLP intervention is "not validated" (AM-42). The V4 bars were not changed. The consequence for T5b is a reduced design (deviation D2). The CP intervention passes V2 to V5 on all three systems. The oracle diagnostic bounds what any change of start can do: a fit started from the true state finds a lower-cost basin on at most 8.6% of failed origins.

### T5. Class counts, exclusions and estimable systems

<!-- GEN T5 -->
| System | Categories kept (fixed on DEV-1 to DEV-4) | Held-out distinct states per class (5 seeds) | Origins dropped (class not among the training-pool categories) | Estimable at held-out | T5d gate counts (distinct states) |
|---|---|---|---|---|---|
| Lorenz-63 | ABCD | A 3389, B 380, C 100, D 1727 | none | True | CP on 3462 / off 2101; PLP on 443 / off 4290 |
| Rössler | none | not stored (no trained model, not estimable) | n/a | False | not estimable |
| Chua | AD | A 1657, B 29, C 3, D 2320 | B 45, C 4 | True | CP on 1660 / off 2349; PLP on 31 / off 3341 |

Source: `heldout/t5b/t5b_analysis.json` keys `systems.<s>.{categories, distinct_states, origins_dropped, estimable}`; `heldout/t5d/t5d_analysis.json` keys `systems.<s>.failures.gates`. Minimum is 50 distinct states per class (AM-27). The pooled held-out Rössler class counts were never written (T5b stops at 'no trained model'). Label: DEVELOPMENT (DEV-10 to DEV-14): exploratory, not a hypothesis test; provisional thresholds.
<!-- /GEN T5 -->

Training pool (DEV-1 to DEV-4, `docs/agent/notes/rq5/rq5-12-design-seeds.md`, `rq5-12-label-report.json`), distinct states per class A / B / C / D: Lorenz-63 2452 / 316 / 75 / 1377; Chua 1329 / 28 / 10 / 1844 (B and C dropped, not merged); Rössler 23 / 0 / 0 / 42 (no class reaches 50). Excluded shares of failed origins (borderline plus unstable): Lorenz-63 10.2%, Rössler 5.6%, Chua 10.5%.

- Chua's held-out distinct states for B (29) and C (3) are below 50. The categories are fixed on the training pool (AM-43c), so Chua stays a two-class system and 45 B and 4 C origins are dropped (counted above).
- **Rössler is not estimable at theta 0.2** in T5b and T5d part B. This was expected from the training pool (AM-22). The H5b average therefore covers two systems, and mixes a four-class (Lorenz-63) and a two-class (Chua) macro-F1 (AM-43c; review finding R22).
- Rössler's pooled held-out class counts were not written to any output, so they are not reported here. The T5d part B supporting row at theta 0.1 is also "not estimable" (T13).

## 3. Formal family

### T6. H5a and H5b readings (Holm family)

<!-- GEN T6 -->
| Item | Estimate | U95 / lower 95% | U97.5 / lower 97.5% | p (unadjusted) | Holm level | Bound at Holm level | MC error | At margin | Not replicated / refit range | Seed t-bound | Stored reading |
|---|---|---|---|---|---|---|---|---|---|---|---|
| H5a Lorenz-63 | 2.516 | 3.648 | 3.937 | 1.0000 | 0.95 | 3.648 | 0.017 | False | False | 3.978 | U95 not below 1.20 (provisional margin) |
| H5a Rössler | 1.974 | 2.061 | 2.077 | 1.0000 | 0.95 | 2.061 | 0.0011 | False | False | 2.145 | U95 not below 1.20 (provisional margin) |
| H5a Chua | 1.126 | 2.101 | 2.223 | 0.4644 | 0.95 | 2.101 | 0.0079 | False | False | 2.447 | U95 not below 1.20 (provisional margin) |
| H5b (lorenz63, chua) | 0.0134 | lower 95%: 0.0027 | lower 97.5%: 0.0005 | 0.0200 | 0.975 | 0.0005 | 0.00017 | False | refit range [0.0184, 0.0255] | n/a | does not meet |

| p_a | p_b | adjusted p_a | adjusted p_b | h5a_holds | h5b_holds | h5a_unadjusted | h5b_unadjusted | h5b_inconclusive |
|---|---|---|---|---|---|---|---|---|
| 1.0000 | 0.0200 | 1.0000 | 0.0400 | False | False | False | False | False |

| dF1_avg block | lower 95% | lower 97.5% | p | disagrees | failed resamples |
|---|---|---|---|---|---|
| 5 (primary) | 0.0027 | 0.0005 | 0.0200 | False | not stored |
| 20 | 0.0028 | 0.0013 | 0.0200 | False | 0 |
| 40 | 0.0031 | 0.0013 | 0.0130 | False | 0 |

Source: `heldout/family/family_analysis.json`, keys `h5a_systems`, `h5b`, `holm`; primary-block `disagrees` is `heldout/t5b/t5b_analysis.json` key `h5b.bound_p_disagree` (failed resamples are stored for blocks 20 and 40 only). Label: DEVELOPMENT (DEV-10 to DEV-14): exploratory, not a hypothesis test; provisional thresholds.
<!-- /GEN T6 -->

Plain reading of the stored values:

- **H5a.** The upper 95% bound of Q is above 1.20 in all three systems: 3.65 (Lorenz-63), 2.06 (Rössler), 2.10 (Chua). The stored reading for each is "U95 not below 1.20 (provisional margin)". p_a = 1.0. The Holm-adjusted p_a is 1.0 and the stored `h5a_holds` is False. No system is at the margin by the AM-9 rule (the bounds are far above it), no bound and p disagree, and block 20 and 40 agree.
- **Chua's point estimate of Q is 1.13, below 1.20, but its U95 is 2.10.** The five seed values of Q range from 0.455 to 2.254 (T7).
- **H5b.** dF1_avg is 0.0134. The lower 95% bound is 0.0027 and the lower 97.5% bound is 0.0005, both above zero. The unadjusted p_b is 0.0200 and the Holm-adjusted p_b is 0.0400. The observed dF1_avg of 0.0134 is below the 0.05 practical criterion, so the stored reading is "does not meet" and `h5b_holds` is False. The Lorenz-63 system-level two-sided 90% interval [-0.0015, 0.0396] includes zero. The four leave-one-training-seed-out refits give dF1_avg between 0.0184 and 0.0255, none containing 0, so the "not replicated across training seeds" qualifier is not attached.
- AM-27 estimated SD(dF1_avg) at about 0.035 at the class minimum, so that the lower bound would be positive only if dF1_avg were about 0.06 or more. Here the lower bound is positive at dF1_avg = 0.0134. The held-out classes of Lorenz-63 and of Chua A and D are far above the minimum, which may explain the narrower interval; this was not checked.

## 4. T5a: external predictive competitiveness

### T7. Q per system, per-seed Q_s, block 20 and 40

<!-- GEN T7 -->
| System (1 LT, 1% noise, library 1e4) | Q | U95 | U97.5 | p_s | Seed t-bound | Not replicated | At margin | Stored reading |
|---|---|---|---|---|---|---|---|---|
| Lorenz-63 | 2.516 | 3.648 | 3.937 | 1.0000 | 3.978 | False | False | U95 not below 1.20 (provisional margin) |
| Rössler | 1.974 | 2.061 | 2.077 | 1.0000 | 2.145 | False | False | U95 not below 1.20 (provisional margin) |
| Chua | 1.126 | 2.101 | 2.223 | 0.4644 | 2.447 | False | False | U95 not below 1.20 (provisional margin) |
| rossler hyper | 1.207 | 1.825 | 1.965 | 0.4728 | 2.391 | False | False | U95 not below 1.20 (provisional margin) |
| rossler hyper D10 | 0.123 | 0.203 | 0.219 | 9.999e-05 | 0.280 | False | False | U95 < 1.20 (provisional margin) |

| System | Q_s DEV-10 | Q_s DEV-11 | Q_s DEV-12 | Q_s DEV-13 | Q_s DEV-14 | U95 block 20 | p block 20 | U95 block 40 | p block 40 |
|---|---|---|---|---|---|---|---|---|---|
| Lorenz-63 | 2.506 | 2.611 | 2.780 | 1.550 | 4.942 | 3.622 | 1.0000 | 3.503 | 1.0000 |
| Rössler | 2.001 | 1.863 | 2.167 | 2.108 | 1.746 | 2.055 | 1.0000 | 2.053 | 1.0000 |
| Chua | 1.639 | 1.897 | 2.254 | 1.353 | 0.455 | 2.036 | 0.4243 | 1.972 | 0.4108 |
| rossler hyper | 0.704 | 4.065 | 1.124 | 0.210 | 0.719 | 1.829 | 0.5032 | 1.943 | 0.5012 |
| rossler hyper D10 | 0.139 | 0.201 | 0.058 | 0.196 | 0.293 | 0.213 | 0.0005 | 0.212 | 0.0005 |

Source: `heldout/t5a/t5a_analysis.json`, keys `<system>.q` (`q_hat`, `u95`, `u975`, `p_value`, `seed_bound`, `not_replicated`, `at_margin`, `reading`, `q_seed`) and `<system>.sensitivity.blocks`. `p_intersection_union` = 1.0. Q is NMSE(A5) / NMSE(NGRC); the first three systems enter p_a, the last two rows are outside the family. Label: DEVELOPMENT (DEV-10 to DEV-14): exploratory, not a hypothesis test; provisional thresholds.
<!-- /GEN T7 -->

- Q is above 1.20 on every seed for Lorenz-63 and Rössler (Lorenz-63 1.55 to 4.94; Rössler 1.75 to 2.17). Chua's Q_s is 0.455 to 2.254: below 1 on DEV-14, and above 1.20 on DEV-10 to DEV-13.
- The rossler_hyper D = 7 row gives Q = 1.207 with U95 = 1.825 and seed values 0.21 to 4.07. The D = 10 row gives Q = 0.123 and U95 = 0.203, an order of magnitude lower. Both rows are sensitivity rows outside the family. The cause of the difference between D = 7 and D = 10 was not investigated here. The two rows differ in the NGRC structure (T3), in the PLP context and in the non-finite counts (T21), so no single reason is established. The driver counters for rossler_hyper (D = 7 and 10 together) include 794,660 non-finite error entries replaced by the clip and 167,334 condition-0 PLP entries that differ from the stored baseline (T21); the rows are read with that caveat.
- NGRC non-finite predictions are replaced by the 10 sigma_x clip and counted (T21: 1731 Lorenz-63 and 5182 Chua entries of 4.8 million per system). Compared with dropping these entries, replacing them by the clip raises NGRC's loss and so lowers Q. The size of this effect on Q was not computed. Rössler has none.

![F1](figures/F1_nmse_horizon.png)

**F1.** NMSE of A5 and NGRC against horizon to 4 LT; 1% noise, library 1e4, five seeds pooled. Bands: two-sided 95% pointwise.

![F2](figures/F2_q_horizon.png)

**F2.** Q(h) against horizon to 4 LT with the 1.20 margin (dashed) and Q = 1 (dotted). Bands: two-sided 95% pointwise.

![F3](figures/F3_valid_prediction_time.png)

**F3.** Restricted mean valid prediction time to 4 LT against noise (primary row, horizon against the noisy observation); library 1e4; theta 0.2 (0.3 at 5% noise).

![F4](figures/F4_nmse_noise.png)

**F4.** NMSE at 1 LT against noise, library 1e4.

![F5](figures/F5_nmse_library.png)

**F5.** NMSE at 1 LT against library size, 1% noise.

Plain reading of F1 to F5 (source `heldout/t5a/t5a_supporting.json`, keys `systems.<s>.{S1,sweep}`): in Lorenz-63 Q(h) is large at short horizons (Q at h = 1 is 25.8 and at 1 LT is 2.52) and falls toward 1.36 at 4 LT, always above 1.20. In Rössler Q(h) lies between 1.53 and 2.14 from 0.5 to 2 LT and first falls below 1 at step 95 (3.2 LT). In Chua the band at 1 LT is wide (0.61 to 2.21, two-sided 95%) and Q(h) is below 1 from step 67 (2.2 LT) on. At 1% noise and library 1e4 the median valid time of A5 is shorter than that of NGRC for all three systems (Lorenz-63 69 against 94 steps; Rössler 97 against 114; Chua 85 against 94; `realized` row, horizon against the noisy observation); the NGRC median at Rössler 0.5% noise is stored as `nan` (the Kaplan-Meier curve stays above 0.5 to the 120-step horizon, so the median exceeds 120 steps). The sweep rows exist for all 8 cells of each system (0 missing).

### T8. Cost and data needs

<!-- GEN T8 -->
| System | NGRC fit s per seed (core cell) | CP s per origin (driver) | PLP (G2) s per origin (driver) | Smallest library, A5 NMSE within 20% of 1e5 | Same, NGRC | Missing sweep cells |
|---|---|---|---|---|---|---|
| Lorenz-63 | 256 to 340 | 1.7e-06 to 7.5e-06 | 6.3e-04 to 1.1e-03 | 31623 | 3162 | 0 |
| Rössler | 577 to 769 | 1.8e-06 to 8.6e-06 | 9.9e-04 to 1.8e-03 | 1000 | 31623 | 0 |
| Chua | 177 to 216 | 1.7e-06 to 4.8e-06 | 2.6e-03 to 5.1e-03 | 1000 | 31623 | 0 |

Source: `heldout/t5a/t5a_supporting.json`, keys `S5.<system>.<seed>` and `systems.<system>.{smallest_library_nmse_a, smallest_library_nmse_b, missing}`. Library size of 1e5 is the reference; the rule is `t5a.smallest_within` at h = 30 and 1% noise. The repeated-timing harness was not run (`S5.note`); the numbers are single stored measurements, taken on different devices (NGRC fits on CPU, driver costs on the GPU run) and not comparable. Label: DEVELOPMENT (DEV-10 to DEV-14): exploratory, not a hypothesis test; provisional thresholds.
<!-- /GEN T8 -->

## 5. T5b: failure diagnosis

### T9. Macro-F1 per model and system, dF1

<!-- GEN T9 -->
| System | Categories | Macro-F1 LPC | Macro-F1 empirical | dF1 | dF1 5% and 95% bounds (two-sided 90%, system level) | Never-predicted classes (LPC / emp) |
|---|---|---|---|---|---|---|
| Lorenz-63 | ABCD | 0.785 | 0.766 | 0.0190 | [-0.0015, 0.0396] | 0 / 0 |
| Rössler | not estimable | no trained model | n/a | n/a | n/a | n/a |
| Chua | AD | 0.812 | 0.804 | 0.0078 | [0.0014, 0.0141] | 0 / 0 |
| Average (lorenz63, chua) |  |  |  | 0.0134 | lower 95% 0.0027; lower 97.5% 0.0005 |  |

p = 0.0200, resamples 10000, empty-class flag False, reading `does not meet`, not_replicated False. Per-system intervals are the stored `by_system` 5% lower and 95% upper bounds, a two-sided 90% interval.

Source: `heldout/t5b/t5b_analysis.json`, keys `systems.<system>` and `h5b`. Label: DEVELOPMENT (DEV-10 to DEV-14): exploratory, not a hypothesis test; provisional thresholds.
<!-- /GEN T9 -->

Rössler is shown as not estimable. T5b is the reduced design of deviation D2: Lorenz-63 uses classes A, B, C, D and Chua uses A and D. The per-system dF1 is positive for both systems (0.0190 and 0.0078); the Lorenz-63 two-sided 90% interval includes zero. Both observed values are well below 0.05.

![F6](figures/F6_confusion_matrices.png)

**F6.** Row-normalized confusion matrices (counts in parentheses) of the LPC and empirical models, five seeds pooled, origin level. Rössler: not estimable, no matrix.

### T10. Per-class F1, frequencies and calibration

<!-- GEN T10 -->
| System | Class | Distinct states (5 seeds) | Origins | Observed share | LPC predicted share | Empirical predicted share | F1 LPC | F1 empirical |
|---|---|---|---|---|---|---|---|---|
| Lorenz-63 | A | 3389 | 6838 | 0.652 | 0.622 | 0.636 | 0.892 | 0.882 |
| Lorenz-63 | B | 380 | 612 | 0.058 | 0.063 | 0.062 | 0.902 | 0.899 |
| Lorenz-63 | C | 100 | 175 | 0.017 | 0.013 | 0.012 | 0.581 | 0.549 |
| Lorenz-63 | D | 1727 | 2864 | 0.273 | 0.302 | 0.289 | 0.763 | 0.733 |
| Chua | A | 1657 | 2335 | 0.409 | 0.410 | 0.410 | 0.778 | 0.768 |
| Chua | D | 2320 | 3379 | 0.591 | 0.590 | 0.590 | 0.846 | 0.839 |

Source: per-class F1, shares and confusion counts are formed by `tools/rq5_report_figures.py` (`class_table`) from the stored labels and predictions `DEV-10..14/<system>/rho0.01_n10000/t5b_predictions.npz` (keys `t5b_label`, `t5b_pred_lpc`, `t5b_pred_emp`), restricted to the system's categories; the mean of the per-class F1 equals the stored `f1_lpc` and `f1_emp` (checked to 1e-9). Distinct states: `t5b_analysis.json` `systems.<s>.distinct_states`. **Calibration:** the stored predictions are hard labels without class probabilities, so a reliability diagram cannot be formed from stored outputs and none is reported. The predicted-share against observed-share columns are the only calibration-type reading available. Label: DEVELOPMENT (DEV-10 to DEV-14): exploratory, not a hypothesis test; provisional thresholds.
<!-- /GEN T10 -->

In Lorenz-63 the LPC model has the higher F1 in every class (largest gains in C, +0.032, and D, +0.030). Class C has the lowest F1 for both models (0.58 and 0.55) and only 100 distinct states. In Chua the gains are 0.010 (A) and 0.007 (D). Both models mislabel about 45% of the 175 class-C origins as B in Lorenz-63 (F6).

### T11. Secondaries, including Rössler theta = 0.1

<!-- GEN T11 -->
| Secondary (DESIGN seeds DEV-1 to DEV-4, out of fold) | dF1 lorenz63 | dF1 chua | dF1 average | Lower 95% | Reading / counts |
|---|---|---|---|---|---|
| primary (reference) | 0.0330 | 0.0062 | 0.0196 | 0.0065 | does not meet; not replicated across training seeds |
| a. all failed origins, point labels | 0.0327 | 0.0070 | 0.0199 | 0.0073 | does not meet; not replicated across training seeds |
| b. no residual block | -0.0255 | 0.0372 | 0.0059 | -0.0141 | does not meet; not replicated across training seeds |
| c. binary CP-responsive | 0.0124 | 0.0041 | 0.0083 | 0.0037 | does not meet; not replicated across training seeds |
| c. binary PLP-responsive | -0.0048 | not estimable | not estimable | n/a | inconclusive (fewer than 2 estimable systems) |
| e. Rössler theta 0.1 (supporting; never in the average) | n/a | n/a | 0.0242 (Rössler) | n/a | A 359, D 905, C 1; fold range [-0.0038, 0.0494] |

| Held-out item (DEV-10 to DEV-14) | Value |
|---|---|
| d. refit dF1_avg, four leave-one-training-seed-out refits | 0.0225, 0.0226, 0.0184, 0.0255 |
| d. per-system refit dF1 lorenz63 | 0.0271, 0.0387, 0.0237, 0.0365 |
| d. per-system refit dF1 chua | 0.0179, 0.0065, 0.0131, 0.0146 |
| a, b, c, e at held-out | not run: the frozen held-out stage list has no secondary stage |
| Rössler theta 0.1 at held-out, T5b | not run (see T5d row for the only held-out theta 0.1 row) |

Source: design-seed rows `runs/dev/rq5/analysis/t5b/t5b_secondary.json` keys `primary`, `a_all_failed_point_labels`, `b_no_residual_block`, `c_binary_cp`, `c_binary_plp`, `e_rossler_theta_0.1` (label `DEVELOPMENT (DEV-1)`, B = 2000). Held-out: `heldout/t5b/t5b_analysis.json` keys `refit_delta_avg`, `systems.<s>.refit_delta_hat`. The design-seed rows are out-of-fold readings on the pool the models were tuned on and are not held-out estimates. Label: DEVELOPMENT (DEV-1 to DEV-4) for the design-seed rows and DEVELOPMENT (DEV-10 to DEV-14) for the held-out rows: exploratory, not a hypothesis test; provisional thresholds.
<!-- /GEN T11 -->

The held-out stage list has no secondary stage, so the secondaries a, b, c and e were **not run on the held-out seeds**. The design-seed rows are shown only to give the secondaries' direction: without the residual block, macro-F1 falls from 0.77 to 0.80 to 0.54 to 0.58 for both models (stored `systems.<s>.f1_lpc` and `f1_emp` in `t5b_secondary.json`). dF1 turns negative in Lorenz-63 (-0.0255) and rises in Chua (+0.0372). The Rössler theta 0.1 supporting row exists only on the design seeds (A 359, D 905 distinct states; dF1 +0.024, fold range -0.004 to +0.049) and never enters the average. At held-out its only counterpart is the T5d part B row, which is not estimable (T13).

## 6. T5d: explanation fidelity

### T12. Fidelity and stability (part A, allocator explanations)

<!-- GEN T12 -->
| System | Origins | Fidelity (mean Spearman) | 95% interval (unadjusted) | Used / excluded | Deletion rate | 95% interval (unadjusted) | Ties (scored 0.5) | Faithful | Stability mean pairwise | Min pairwise (need >= 0.8) | Kendall W | Stable |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| Lorenz-63 | 2000 | 0.885 | [0.878, 0.892] | 2000 / 0 | 0.996 | [0.992, 0.998] | 0 | True | 0.884 | 0.738 | 0.838 | False |
| Rössler | 2000 | 0.642 | [0.627, 0.657] | 1999 / 1 | 0.885 | [0.875, 0.894] | 461 | True | 0.825 | 0.632 | 0.795 | False |
| Chua | 2000 | 0.863 | [0.850, 0.874] | 1892 / 108 | 0.932 | [0.924, 0.939] | 273 | True | 0.457 | -0.258 | 0.540 | False |

Source: `heldout/t5d/t5d_analysis.json`, keys `systems.<s>.allocation.{fidelity, deletion, faithful, stability}`. Fidelity exclusions (origins with constant |phi| or constant response) sum to 109 (Chua 108, Rössler 1, Lorenz-63 0). Label: DEVELOPMENT (DEV-10 to DEV-14): exploratory, not a hypothesis test; provisional thresholds.
<!-- /GEN T12 -->

Faithful (both fidelity and deletion at least 0.5) holds for all three systems. **Stability does not hold on any system**: the minimum pairwise Spearman between seeds is 0.738 (Lorenz-63), 0.632 (Rössler) and -0.258 (Chua), against the 0.8 requirement. Chua's stability is the weakest (mean pairwise 0.457). The 109 excluded fidelity origins are Chua 108 and Rössler 1.

![F7](figures/F7_substitute_t5d_fidelity.png)

**F7 (substitute).** Fidelity and deletion rate with unadjusted 95% intervals per system. Dotted line: 0.5.

### T13. Failure-explanation checks (part B)

<!-- GEN T13 -->
| System | B1 (CP: recurrence) | B2 (PLP: observability) | B4 (agreement) | B5 CP | B5 PLP | B3 (point [95%], stored modification reading) |
|---|---|---|---|---|---|---|
| Lorenz-63 | 0.171 [0.141, 0.199] consistent | 0.053 [0.031, 0.075] inconclusive | agreement 0.518 against majority 0.918 (n 7450) | 0.424 [0.401, 0.446] consistent | 0.185 [0.161, 0.209] consistent | b1_by_I: 0.099 [0.036, 0.164] present; b1_by_N: -0.040 [-0.104, 0.023] absent; b2_by_I: -0.195 [-0.246, -0.141] present; b2_by_N: 0.004 [-0.050, 0.057] absent |
| Rössler | not estimable | no trained model or class count |  |  |  |  |
| Rössler theta 0.1 (supporting) | not estimable | no trained model or class count |  |  |  |  |
| Chua | 0.147 [0.116, 0.181] consistent | not estimable (off 3341, on 31) | not estimable (A 1657, B 29) | 0.077 [0.045, 0.109] inconclusive | not estimable (off 3341, on 31) | b1_by_I: 0.005 [-0.067, 0.082] absent; b1_by_N: -0.043 [-0.118, 0.027] absent; b2_by_I: not estimable; b2_by_N: not estimable |

Source: `heldout/t5d/t5d_analysis.json`, keys `systems.<s>.failures.{b1,b2,b3,b4,b5_cp,b5_plp,gates}` and `systems.rossler.supporting`. Intervals are unadjusted 95% (AM-25). 'not estimable' rows give the distinct states on and off that gate. Label: DEVELOPMENT (DEV-10 to DEV-14): exploratory, not a hypothesis test; provisional thresholds.
<!-- /GEN T13 -->

- B1 (CP responds more where recurrence is poor) is "consistent" in Lorenz-63 and Chua (0.171 and 0.147). B5 for CP is "consistent" in Lorenz-63 (0.424) and "inconclusive" in Chua (0.077).
- **B2 (PLP, observability) is "inconclusive" in Lorenz-63 (0.053) and not estimable in Chua** (31 distinct states with the PLP gate on). B4 and B5 for PLP are not estimable in Chua for the same reason. B4 in Lorenz-63 reads agreement 0.518 against a majority rate of 0.918.
- **Rössler is not estimable at theta 0.2 and not estimable at the supporting theta 0.1** ("no trained model or class count"). Both rows are shown.
- The B1 to B5 intervals are unadjusted. The PLP action is G2, not validated, so all PLP rows describe an intervention that changes the estimate on few origins.

## 7. T5e: corrective decision utility

### T14. Reduction, NMSE, cost, negative share and regret

<!-- GEN T14 -->
| System (budget 0.25) | Reduction LPC | Reduction empirical | Reduction oracle | Random | Negative share LPC | Negative share emp | Regret LPC | Regret emp | Stored cost LPC (`cost`) | Stored cost emp | LPC minus emp, 95% interval | Stored reading |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| Lorenz-63 | 0.243 | 0.340 | 0.472 | 0.0509 | 0.347 | 0.342 | 0.485 | 0.279 | 10.572 | 10.137 | [-0.128, -0.0659] | empirical better |
| Rössler | 0.009 | 0.006 | 0.070 | 0.0015 | 0.384 | 0.343 | 0.876 | 0.918 | 0.035 | 0.414 | [0.000994, 0.00511] | LPC policy better |
| Chua | 0.083 | 0.101 | 0.224 | 0.0186 | 0.434 | 0.451 | 0.630 | 0.546 | 23.488 | 75.860 | [-0.0558, 0.0157] | not resolved |
| Average (3 systems) | 0.111 | 0.149 |  |  |  |  |  |  |  |  | [-0.0534, -0.022] | empirical better |

| System | Beta (cost-weighted) | Gain LPC | Gain emp | LP bound | Gap LPC | Gap emp | Binding seeds |
|---|---|---|---|---|---|---|---|
| Lorenz-63 | 0.1 | 0.007 | 0.009 | 0.012 | 0.396 | 0.238 | 5 / 5 |
| Lorenz-63 | 0.25 | 0.007 | 0.009 | 0.012 | 0.385 | 0.237 | 0 / 5 |
| Lorenz-63 | 0.5 | 0.007 | 0.009 | 0.012 | 0.385 | 0.237 | 0 / 5 |
| Rössler | 0.1 | 3.35e-06 | 2.46e-06 | 2.06e-05 | 0.837 | 0.880 | 5 / 5 |
| Rössler | 0.25 | 3.35e-06 | 2.46e-06 | 2.06e-05 | 0.837 | 0.880 | 5 / 5 |
| Rössler | 0.5 | 3.35e-06 | 2.46e-06 | 2.06e-05 | 0.837 | 0.880 | 0 / 5 |
| Chua | 0.1 | 4.23e-04 | 5.31e-04 | 0.001 | 0.617 | 0.520 | 5 / 5 |
| Chua | 0.25 | 4.23e-04 | 6.79e-04 | 0.001 | 0.617 | 0.386 | 3 / 5 |
| Chua | 0.5 | 4.23e-04 | 6.85e-04 | 0.001 | 0.617 | 0.380 | 0 / 5 |

Cost-weighted budget binds in 23 of 45 (system, beta, seed) cases. LPC-minus-random and empirical-minus-random (average): [0.066, 0.117] and [0.100, 0.155]. PLP action is G2, not validated.

Source: `heldout/t5e/t5e_analysis.json`, keys `systems.<s>.{budgets,cost_weighted,summary}`, `average`, `cost_weighted_binding`. Label: DEVELOPMENT (DEV-10 to DEV-14): exploratory, not a hypothesis test; provisional thresholds.
<!-- /GEN T14 -->

At the primary budget (0.25 of origins enhanced) the empirical policy has the larger mean relative reduction in Lorenz-63 (0.340 against 0.243) and Chua (0.101 against 0.083, interval of the difference includes 0); the LPC policy has the larger reduction in Rössler (0.0087 against 0.0057), where the LPC and empirical reductions are below 0.01 and the oracle reaches 0.070. Averaged over the three systems the stored reading is "empirical better" (LPC minus empirical [-0.053, -0.022]). Regret against the oracle is at least 0.279 for both policies in every system (LPC and empirical: Lorenz-63 0.485 and 0.279; Rössler 0.876 and 0.918; Chua 0.630 and 0.546). Both policies reduce loss relative to random action. Under the LPC and empirical policies, 34% to 45% of origins have a negative effect (stored `negative_share`); under the oracle, none. The cost-weighted budget binds in 23 of 45 (system, beta, seed) cases.

![F8](figures/F8_reduction_budget.png)

**F8.** Mean relative reduction of the 30-step window loss against the action budget (share of origins enhanced) for the LPC and empirical policies, the oracle and random action; five seeds pooled.

## 8. T5c: preference shifts

T5c is a per-seed development reading with no Holm adjustment. Seeds are counted, never pooled. Horizon 30 steps (1 LT); modifications `lib` (library 1e4 to 1e5) and `noise` (1% to 2%).

### T15. Clip categories and jackknife error

<!-- GEN T15 -->
| System | Modification | II | IB | BI | BB-same | BB-cross | RMS SE_J (all states), range over seeds | B1 fires (all) | B1 fires (interior) | SE ratio M=400 / 800, median range | SE ratio flagged unreliable (`b1_unreliable`) | Thin meaningful flag |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| Lorenz-63 | lib | 9492 | 4388 | 3490 | 2612 | 18 | 0.029 to 0.047 | 0 / 5 | 2 / 5 | 1.31 to 1.39 | 0 / 5 | 0 / 5 |
| Lorenz-63 | noise | 11401 | 2479 | 1726 | 4380 | 14 | 0.048 to 0.059 | 3 / 5 | 4 / 5 | 1.33 to 1.43 | 4 / 5 | 0 / 5 |
| Rössler | lib | 10382 | 3680 | 3421 | 2510 | 7 | 0.026 to 0.029 | 0 / 5 | 0 / 5 | 1.36 to 1.40 | 0 / 5 | 0 / 5 |
| Rössler | noise | 11963 | 2099 | 1944 | 3993 | 1 | 0.025 to 0.028 | 0 / 5 | 0 / 5 | 1.37 to 1.41 | 0 / 5 | 0 / 5 |
| Chua | lib | 10320 | 3567 | 3178 | 2914 | 21 | 0.041 to 0.060 | 1 / 5 | 4 / 5 | 1.32 to 1.40 | 0 / 5 | 0 / 5 |
| Chua | noise | 11851 | 2036 | 2240 | 3869 | 4 | 0.050 to 0.072 | 5 / 5 | 5 / 5 | 1.33 to 1.41 | 3 / 5 | 0 / 5 |

Categories are state counts summed over the 5 seeds (1000 test states each; II = interior at both conditions, B = boundary 0 or 1 weight). Source: `DEV-10..14/t5c_analysis.json`, keys `systems.<s>.<mod>.30.{handling.categories, guards}`. Horizon 30 steps (1 LT). The B1 guard fires at RMS SE_J above 0.05 and turns the MAE reading to 'undetermined'. Counters in the same files (clip entries, kappa floor, flagged, ties, learner fold failures) are summed in T21. Label: DEVELOPMENT (DEV-10 to DEV-14): exploratory, not a hypothesis test; provisional thresholds.
<!-- /GEN T15 -->

The label-noise guard B1 fires (RMS SE_J above 0.05 on all states) on 3 of 5 seeds for Lorenz-63 noise, 1 of 5 for Chua library and 5 of 5 for Chua noise. The AM-36 band check marks the SE ratio unreliable on 4 of 5 (Lorenz-63 noise) and 3 of 5 (Chua noise) seeds. AM-35 stated that B1 may fire for one system; at held-out it fires for two (Lorenz-63 and Chua). Guarded rows read "undetermined" (T21).

### T16. MAE and MSE ratios

<!-- GEN T16 -->
| System | Modification | MAE(emp) / MAE(LPC), range over seeds | MSE(emp) / MSE(LPC), range | Stored MAE wording counts (5 seeds) | Consistent (>= 4 of 5 seeds) | Modal wording |
|---|---|---|---|---|---|---|
| Lorenz-63 | lib | 0.987 to 1.006 | 1.101 to 1.133 | no practical difference x5 | True | no practical difference |
| Lorenz-63 | noise | 0.971 to 1.031 | 0.924 to 0.997 | LPC better, size undetermined x1; no practical difference x1; undetermined x3 | False | undetermined |
| Rössler | lib | 1.007 to 1.059 | 1.076 to 1.130 | LPC better, size undetermined x1; no practical difference x4 | True | no practical difference |
| Rössler | noise | 0.977 to 1.008 | 1.005 to 1.020 | empirical better x2; no practical difference x3 | False | no practical difference |
| Chua | lib | 0.982 to 1.052 | 1.069 to 1.116 | LPC better, small x1; no practical difference x3; undetermined x1 | False | no practical difference |
| Chua | noise | 1.000 to 1.035 | 0.980 to 1.021 | undetermined x5 | True | undetermined |

Source: `DEV-10..14/t5c_analysis.json` keys `systems.<s>.<mod>.30.readings.{mae,mse}_empirical_over_lpc` (`value`, `wording`) and `heldout/t5c/t5c_consistency.json` keys `rows.<s>|<mod>.{counts,consistent,modal}`. Ratios above 1 favor LPC. 'x n' means on n of the 5 seeds. 'Consistent' means the same wording on at least 4 of 5 seeds, including the wording 'undetermined'; a consistent 'undetermined' (Chua noise) is not a finding about LPC. Seeds are counted, not pooled. Label: DEVELOPMENT (DEV-10 to DEV-14): exploratory, not a hypothesis test; provisional thresholds.
<!-- /GEN T16 -->

The per-seed MAE ratio lies between 0.97 and 1.06. It is above 1.03 on four seed rows: Rössler library DEV-13 (1.059, "LPC better, size undetermined"), Chua library DEV-13 (1.052, "undetermined"), Chua noise DEV-13 (1.035, "undetermined") and Lorenz-63 noise DEV-11 (1.031, "LPC better, size undetermined"). The MSE ratio is 1.07 to 1.13 for library rows and 0.92 to 1.02 for noise rows. MAE and MSE therefore point differently for the library rows. A reading of "LPC better, >= 5% in MAE" never occurs. The wording "empirical better" occurs only in Rössler noise (2 of 5 seeds).

### T17. Direction accuracy and switch F1

<!-- GEN T17 -->
| System | Mod. | Meaningful states per seed | Switches per seed | Direction acc. LPC | emp | constant | oracle | Switch F1 LPC | emp | oracle | LPC minus emp direction, stored reading (delta 0.10) |
|---|---|---|---|---|---|---|---|---|---|---|---|
| Lorenz-63 | lib | 463-503 | 141-152 | 0.725 | 0.541 | 0.482 | 0.760 | 0.080 | 0.000 | 0.178 | LPC higher x5 |
| Lorenz-63 | noise | 374-390 | 114-131 | 0.616 | 0.637 | 0.631 | 0.694 | 0.015 | 0.043 | 0.082 | no difference shown x5 |
| Rössler | lib | 497-519 | 147-164 | 0.717 | 0.567 | 0.535 | 0.762 | 0.000 | 0.000 | 0.241 | LPC higher x5 |
| Rössler | noise | 411-436 | 118-133 | 0.616 | 0.543 | 0.552 | 0.682 | 0.000 | 0.000 | 0.137 | no difference shown x2; LPC higher x3 |
| Chua | lib | 466-511 | 142-157 | 0.685 | 0.547 | 0.531 | 0.722 | 0.003 | 0.000 | 0.139 | LPC higher x5 |
| Chua | noise | 411-423 | 133-151 | 0.648 | 0.624 | 0.620 | 0.704 | 0.000 | 0.003 | 0.094 | no difference shown x4; LPC higher x1 |

Seed means (5 seeds, horizon 30 steps). 'x n' means on n of the 5 seeds. Source: `DEV-10..14/t5c_analysis.json` keys `systems.<s>.<mod>.30.{rows.<model>.direction, rows.<model>.switch.f1, meaningful, switches, readings.delta_rows.0.1.direction_lpc_minus_empirical.reading}`. Direction accuracy is over states with |dw*| >= 0.10. The minimum switch count is 20 (`rq5-frozen.json` key `t5c.min_switches`); the lowest count on any row is 114. Label: DEVELOPMENT (DEV-10 to DEV-14): exploratory, not a hypothesis test; provisional thresholds.
<!-- /GEN T17 -->

For library rows the LPC model's direction accuracy (0.68 to 0.72) is above the empirical model's (0.54 to 0.57) and the constant model's (0.48 to 0.54), on all five seeds in every system. For noise rows the seed means lie between 0.54 and 0.65. The LPC model is below the empirical model in Lorenz-63 (0.616 against 0.637; "no difference shown" on 5 of 5 seeds), above it in Rössler (0.616 against 0.543; "LPC higher" on 3 of 5) and close to it in Chua (0.648 against 0.624; "LPC higher" on 1 of 5). Switch F1 is near zero for all non-oracle models (at most 0.08 on average); the oracle reaches 0.08 to 0.24.

![F9](figures/F9_substitute_direction_accuracy.png)

**F9 (substitute).** Direction accuracy at 1 LT over states with |dw*| >= 0.10, per model, for the library and noise modifications; one point per seed.

## 9. T5f: robustness

**T5f was produced on its second run, after one post-freeze code fix (AM-44).** The first run failed (stage log: start and error, no end; 886 s) with `ValueError: zero-size array to reduction operation maximum which has no identity` at `diagnosis.distinct_states` (Rössler at 0.5 % noise has no failed origins on the design seeds, so the pooled training states were empty). The fix returns zero counts for every class on empty input and leaves the body unchanged otherwise. The owner chose it in chat (ledger note seq 72). The unchanged non-T5f outputs were checked by hash before and after the restart.

- **Restart:** one, `rq5_heldout.py t5f --restart-aborted`, CPU, exit 0, 23,591 s (6.55 h), under tag `rq5-freeze-2` (commit 9ddfbc3). The aborted outputs are kept in `heldout/aborted/t5f-1` (188 files).
- **Unchanged outputs:** `manifest-before.sha256` and `manifest-after.sha256` (1,066 files: the DEV-10 to DEV-14 stores, t5a, t5b, t5c, t5d, t5e, family) are identical. All 61 `primary_stars.npz` files common to the aborted and the final run are byte-identical.
- **Rehearsal:** the full analysis ran on DEV-2 and DEV-3 with an empty cache before the restart (exit 0, 18,031 s). Four D10 rows were missing there because the design-seed stores have no D10 cells; the held-out run has none missing (`missing` is empty).
- **One partial output had been read:** one agent printed the aborted `t5b/DEV-10/base/primary.json` before the fix. Its values were not used, and the fix depends only on DEV-1 to DEV-4 (AM-44).
- **Disclosures (AM-44):** (a) the T5b and T5e model cache name omits the learner seed, so the models used for DEV-11 to DEV-14 are the ones trained with DEV-10's seed (accepted design, unchanged); (b) the base and variation T5b rows use different class sets per system (frozen design), so T5b readings compare rows with different classes. T18 does not show the class sets.

Output: `heldout/t5f/persistence_analysis.json` (keys `counts`, `rows`, `cache`, `missing`) and 260 `primary.json` files under `heldout/t5f/t5{a,b,c,e}/DEV-1x/<row>/`. Cache: 87 built, 258 hits. Missing: 0.

### T18. Persistence readings

Produced after a post-freeze code fix and one restart (AM-44); one partial output had been read. Counts of stored readings per row, summed over system pairs and the five seeds (`persistence_analysis.json`, key `counts`). Readings are descriptive: no interval or verdict is added. Label: DEVELOPMENT (DEV-10 to DEV-14): exploratory, not a hypothesis test; provisional thresholds.

<!-- GEN T18 -->
| Test | Variation | persists | attenuated | attenuated (sign change) | appears | reversed | none in either | undetermined | Total |
|---|---|---|---|---|---|---|---|---|---|
| t5a | higher_dim=rossler_hyper | 0 | 6 | 4 | 2 | 1 | 2 | 0 | 15 |
| t5a | higher_dim=rossler_hyper_D10 | 0 | 0 | 0 | 4 | 11 | 0 | 0 | 15 |
| t5a | horizon=2 | 9 | 2 | 0 | 2 | 0 | 2 | 0 | 15 |
| t5a | horizon=4 | 4 | 0 | 0 | 4 | 7 | 0 | 0 | 15 |
| t5a | library=1000 | 6 | 4 | 1 | 2 | 0 | 2 | 0 | 15 |
| t5a | library=100000 | 11 | 0 | 0 | 2 | 0 | 2 | 0 | 15 |
| t5a | library=3162 | 9 | 0 | 2 | 1 | 0 | 3 | 0 | 15 |
| t5a | library=31623 | 11 | 0 | 0 | 2 | 0 | 2 | 0 | 15 |
| t5a | noise=0.005 | 10 | 0 | 1 | 0 | 0 | 4 | 0 | 15 |
| t5a | noise=0.02 | 10 | 0 | 1 | 4 | 0 | 0 | 0 | 15 |
| t5a | noise=0.05 | 11 | 0 | 0 | 4 | 0 | 0 | 0 | 15 |
| t5b | changed=200 | 0 | 0 | 0 | 5 | 0 | 25 | 10 | 40 |
| t5b | cross_system=loso | 0 | 0 | 0 | 0 | 0 | 0 | 20 | 20 |
| t5b | cross_system=to_hyper | 0 | 0 | 0 | 0 | 0 | 0 | 20 | 20 |
| t5b | labeled=0.1 | 0 | 0 | 0 | 3 | 0 | 12 | 5 | 20 |
| t5b | labeled=0.3 | 0 | 0 | 0 | 9 | 0 | 6 | 5 | 20 |
| t5b | library=1000 | 0 | 0 | 0 | 5 | 0 | 10 | 5 | 20 |
| t5b | library=100000 | 0 | 0 | 0 | 0 | 0 | 0 | 20 | 20 |
| t5b | library=3162 | 0 | 0 | 0 | 3 | 0 | 12 | 5 | 20 |
| t5b | library=31623 | 0 | 0 | 0 | 13 | 0 | 2 | 5 | 20 |
| t5b | noise=0.005 | 0 | 0 | 0 | 0 | 0 | 15 | 5 | 20 |
| t5b | noise=0.02 | 0 | 0 | 0 | 2 | 0 | 8 | 10 | 20 |
| t5b | noise=0.05 | 0 | 1 | 1 | 2 | 0 | 21 | 15 | 40 |
| t5c | changed=200 | 0 | 2 | 2 | 19 | 2 | 9 | 26 | 60 |
| t5c | cross_system=loso | 1 | 1 | 1 | 5 | 2 | 11 | 9 | 30 |
| t5c | cross_system=to_hyper | 0 | 0 | 0 | 13 | 2 | 0 | 15 | 30 |
| t5c | higher_dim=rossler_hyper | 0 | 0 | 2 | 4 | 0 | 9 | 15 | 30 |
| t5c | higher_dim=rossler_hyper_D10 | 1 | 0 | 2 | 5 | 2 | 11 | 9 | 30 |
| t5c | horizon=2 | 1 | 1 | 2 | 1 | 0 | 9 | 16 | 30 |
| t5c | horizon=4 | 1 | 1 | 2 | 2 | 1 | 14 | 9 | 30 |
| t5c | labeled=0.1 | 2 | 3 | 0 | 9 | 0 | 7 | 9 | 30 |
| t5c | labeled=0.3 | 0 | 3 | 0 | 4 | 2 | 12 | 9 | 30 |
| t5c | library=1000 | 0 | 1 | 0 | 6 | 1 | 6 | 1 | 15 |
| t5c | library=100000 | 0 | 1 | 1 | 6 | 0 | 5 | 2 | 15 |
| t5c | library=3162 | 0 | 0 | 0 | 7 | 2 | 5 | 1 | 15 |
| t5c | library=31623 | 0 | 0 | 1 | 9 | 1 | 3 | 1 | 15 |
| t5c | noise=0.005 | 1 | 0 | 1 | 2 | 1 | 2 | 8 | 15 |
| t5c | noise=0.02 | 0 | 1 | 1 | 5 | 1 | 9 | 13 | 30 |
| t5e | changed=200 | 10 | 6 | 0 | 5 | 0 | 19 | 0 | 40 |
| t5e | labeled=0.1 | 6 | 1 | 1 | 5 | 0 | 7 | 0 | 20 |
| t5e | labeled=0.3 | 6 | 2 | 0 | 5 | 0 | 7 | 0 | 20 |
| t5e | library=1000 | 5 | 2 | 1 | 4 | 0 | 8 | 0 | 20 |
| t5e | library=100000 | 0 | 0 | 0 | 0 | 0 | 0 | 20 | 20 |
| t5e | library=3162 | 6 | 1 | 0 | 3 | 1 | 9 | 0 | 20 |
| t5e | library=31623 | 3 | 5 | 0 | 0 | 0 | 12 | 0 | 20 |
| t5e | noise=0.005 | 3 | 5 | 0 | 3 | 0 | 9 | 0 | 20 |
| t5e | noise=0.02 | 3 | 3 | 2 | 1 | 0 | 11 | 0 | 20 |
| t5e | noise=0.05 | 6 | 2 | 0 | 0 | 0 | 12 | 0 | 20 |
<!-- /GEN T18 -->

Totals by test (all rows): T5a persists 81, appears 27, reversed 19, none in either 17, attenuated 12, attenuated (sign change) 9. T5b undetermined 125, none in either 111, appears 42, attenuated 1, attenuated (sign change) 1. T5c undetermined 143, none in either 112, appears 97, reversed 17, attenuated (sign change) 15, attenuated 14, persists 7. T5e persists 48, none in either 94, attenuated 27, appears 26, undetermined 20, attenuated (sign change) 4, reversed 1.

Guarded entries stored in the `primary.json` files: 217 (T5b 95, T5c 102, T5e 20, T5a 0). By reason: label noise (B1) 102, not estimable (class count) 45, no CP enhancement 40, input width differs from the training systems 20, no estimable system 10. Most T5b readings are `undetermined` or `none in either`; the table gives no support for reading persistence from T5b or T5c.

### T19. rossler_hyper gate, embedding choice, T5a and T5c rows

Gate (`docs/agent/notes/rq5/rq5-09-hyperchaos-gate.md`, DEV-1, DEV-3, DEV-4, label DEVELOPMENT): V1, V2, V4, V5, V6, V7 pass at D = 7 and D = 10 on all three seeds (6 of 6 runs). Chosen D = 7 (the smallest D that passes on all three seeds, T5cf section 5.1); D = 10 is the sensitivity row. Code Lyapunov exponents (2e6 steps): lambda_1 about 0.11, lambda_2 about 0.022, lambda_3 about 0, lambda_4 about -25.0, D_KY about 3.0; no published value is confirmed and the comparison is not a validation. The GPU value of lambda_1 differs by 0.47%.

<!-- GEN T19 -->
| rossler_hyper T5a row | Q | U95 | p_s | Q_s DEV-10 to DEV-14 | Stored reading |
|---|---|---|---|---|---|
| D = 7 (chosen) | 1.207 | 1.825 | 0.4728 | 0.704, 4.065, 1.124, 0.210, 0.719 | U95 not below 1.20 (provisional margin) |
| D = 10 (sensitivity) | 0.123 | 0.203 | 9.999e-05 | 0.139, 0.201, 0.058, 0.196, 0.293 | U95 < 1.20 (provisional margin) |

Source: `heldout/t5a/t5a_analysis.json` keys `rossler_hyper.q`, `rossler_hyper_D10.q`. Neither row enters p_a. The T5c rows for rossler_hyper are not in the held-out T5c output (systems chua, lorenz63, rossler only); they belong to the T5f stage, which failed. Label: DEVELOPMENT (DEV-10 to DEV-14): exploratory, not a hypothesis test; provisional thresholds.
<!-- /GEN T19 -->

## 10. Deviations and counts

### T20. Modifications to the PDF

Source: `docs/agent/notes/rq5/plan-master.md` section 3 (condensed; the plan's table governs). Label: DEVELOPMENT (DEV-10 to DEV-14): exploratory, not a hypothesis test; provisional thresholds.

| PDF item | What changed | Why |
|---|---|---|
| Sections 1, 2, 10 "confirmatory" | Held-out development seeds DEV-10 to DEV-14; readings labeled DEVELOPMENT, provisional thresholds, no verdict words | Agents do not touch sealed seeds; the owner chose to run the campaign now |
| Sections 1, 12 "proposed values" | 20%, 5% (b = 0.01) and 0.05 fixed 2026-11-15 as provisional, never revised | Final before evaluation |
| Section 3 trajectories | Design DEV-1 to DEV-4; held-out DEV-10 to DEV-14; DEV-5 to DEV-9 unused | Phase J consumed DEV-5 to DEV-9 |
| Section 3 theta | 0.2 primary; 0.3 at 5% noise; Rössler 0.1 supporting | Admissibility; noise-only failure probability |
| Section 3 reconstruction, library sizes | Existing capped AMI delays (Chua tau = 5), D = 7; libraries up to 1e5 | Preserve settings; largest library the contexts hold |
| Section 4 Method A | Rule A5; A4 a sensitivity row | Only deployable rule using all four LPCs |
| Section 4 Method B | Delay-tap polynomial NGRC with increment target; DEV-1 tuning; alpha per seed; odd_only without centering | Matched information |
| Section 4 NMSE and H5a | Pointwise at h = 30, clip 10 sigma_x counted; first 1000 test states x 4 draws x 5 seeds; stratified block bootstrap (B = 10,000, block 5); intersection-union p; Holm | Section 10 options; family-wise error |
| Section 5 conditions 1 to 2 | CP: nested library; PLP: multi-start G2 (not validated) | PDF leaves PLP open |
| Section 5 step 4 | Stable-label rule; at least 50 distinct states per class; "not estimable" instead of merging | Rules fixed in development |
| Section 5 step 6 | Average over systems passing the class-count rule (two systems); Holm and 0.05; state-block resampling | Rössler expected out |
| Section 6 T5c | H_ref = 1 LT; 800 draws; paired jackknife; delta 0.10; per-seed readings, no Holm | PDF leaves these open |
| Section 7 T5d | Interventional Shapley as allocator behavior; conditional kNN response; B1 to B5 unadjusted | Correlated-LPC caveat |
| Section 8 T5e | Action-count budget 0.25 primary; cost-weighted secondary; regret against oracle | Pre-outcome rule |
| Section 9 T5f | Frozen variation manifest; persistence readings descriptive; rossler_hyper T5a and T5c only | See T18 |
| Sections 10, 14 | Holm applied, unadjusted beside; one `rq5-freeze`; tiered reproduction rule | Section 10; DEF-0033, DEF-0035 |

### Deviations table

Label: DEVELOPMENT (DEV-10 to DEV-14): exploratory, not a hypothesis test; provisional thresholds.

| # | Deviation | What happened | Source |
|---|---|---|---|
| D1 | Confirmatory to development framing | The PDF calls the DEV-10 to DEV-14 tests confirmatory. Here they are held-out development seeds, labeled DEVELOPMENT with provisional thresholds, and no sealed seed is used. | `plan-master.md` section 3, row 1 |
| D2 | T5b reduced (AM-42, AM-43c) | PLP is "not validated", so the four-category design is not available. Lorenz-63 uses A, B, C, D, Chua uses A and D, Rössler is not estimable; the average has two systems and mixes a four-class and a two-class macro-F1. B and C frequencies of Chua are counts only. | `plan-master.md` AM-42, AM-43c; T5, T9 |
| D3 | theta 0.3 at 5% noise | Valid prediction time at 5% noise uses theta 0.3; the 1% base is also read at 0.3 for T5f (T18). | AM-13, AM-39; `rq5-frozen.json` key `theta`; F3 |
| D4 | NGRC screening | The NGRC grid was not scored exhaustively: every pair was scored to 30 steps on a subsample of origins and only the best pairs on all origins. Search effort differed between systems. The screen can drop a pair the full data would have ranked first (not measured). | `rq5-10-ngrc-tuning.md`, "Screen" and "Deviations" |
| D5 | B4 unit_scale | B4 fails as written (AM-16); it passes with a fixed divisor (`unit_scale` 20 or 40) chosen after the failure. B4 is qualitative and feeds no selection. | `rq5-10-ngrc-tuning.md`, "B4" |
| D6 | DEV-10 to DEV-14 registered without a ledger entry | The seeds were drawn 2026-11-15 and entered in `seeds/development_seeds.json` as "used". No ledger entry records the registration; the ledger entries on the campaign are seq 70 (D10) and seq 71 (D11). | `seeds/development_seeds.json` (registry note: drawn 2026-11-15 with `secrets.randbits(62)`); `docs/agent/governance/ledger.jsonl` (seq 70 and 71; no registration entry) |
| D7 | Rössler theta 0.1 as supporting row | A supporting row only, never in the average. Held-out: T5d part B at 0.1 is not estimable; the T5b row exists on design seeds only. | `rq5-frozen.json` key `theta`; T11, T13 |
| D8 | Holm as the stated reading | The family reading is the Holm-adjusted one; the unadjusted readings are shown beside it. | AM-8, AM-43e; T6 |
| D9 | ROADMAP change (withdrawn) | Draft v1 stated that `ROADMAP.md` was changed for the RQ5 campaign. No committed `ROADMAP.md` on this branch or on any other branch mentions RQ5 (`git log --all -S RQ5 -- ROADMAP.md` is empty), so the claim is removed. | `git log --all -S RQ5 -- ROADMAP.md`; `ROADMAP.md` at HEAD |
| D10 | ngrc:DEV-10 restarted by hand | The first attempt ran on the CPU and stopped after about 5 s with "context digest differs from the store's" and wrote no outputs. The owner approved the restart in chat ("Yes, approve and proceed"; ledger note seq 70). It reran on the GPU under the lock. The old stage log is kept as `heldout/stages-aborted-1-ngrc-DEV-10.jsonl`; `heldout/RESTART-NOTE.md` states this. The chain then started t5b and t5c; the freeze gate refused both before any analysis ran ("stopped: freeze checks fail: ['P3']"), each within about 2 s. Their logs and markers are in `logs/aborted-1/`. | `heldout/RESTART-NOTE.md`; ledger seq 70; `logs/aborted-1/status.txt` |
| D11 | P3 deferral rule amended on owner approval | The operating rule for the held-out chains was amended: a chain may continue when the only freeze-check failure is P3 "start and no end" for an ngrc stage that is verifiably running. The owner approved in chat on 2026-11-20 ("proceed as recommended"). **No deferral was needed.** | `docs/agent/governance/ledger.jsonl` seq 71 |
| D12 | `logs/ngrc-DEV-11.log` lost | A script mistake removed the stdout log of ngrc:DEV-11 (a refused rerun is in `logs/aborted-1/ngrc-DEV-11-REFUSED-rerun-by-my-mistake.log`). The stage record (start and end in `stages.jsonl`) and all outputs (`ngrc_errors.npz`, `ngrc_meta.json`) are intact. The same refused rerun rewrote `logs/freeze-after-ngrc-DEV-11.log` (mtime 2026-11-20 19:27); the closest check written at the time is `freeze-recheck-after-ngrc-DEV-10-11.log` (2026-11-19 20:11; spec, P1, P2 pass). | `runs/dev/rq5/logs/aborted-1/` |
| D13 | t5f failed once, restarted | The first run failed on an empty array. After the owner chose the fix (ledger note seq 72), one restart under tag `rq5-freeze-2` produced the stage (section 9, AM-44). | `logs/t5f.log`, `aborted/t5f-1`, `plan-master.md` AM-44 |
| D14 | NGRC timings | ngrc stages took 6.25 h (DEV-11), 6.27 h (DEV-10, restarted run), 4.49 h (DEV-12), 4.49 h (DEV-14) and 4.48 h (DEV-13). The plan's estimate was about 2 h of CPU for the whole of RQ5-18. | T21 timing table; `plan-master.md` RQ5-18 |
| D15 | Overflow warnings | NGRC stdout logs contain `RuntimeWarning: overflow encountered in multiply` (ngrc.py:357): 6 (DEV-10), 3 (DEV-12), 5 (DEV-13), 5 (DEV-14); DEV-11 unknown (log lost). The non-finite entries that rollouts produce are counted in T21. | T21 |
| D16 | 109 excluded states in T5d | The fidelity analysis excluded 109 origins with constant |phi| or constant response (Chua 108, Rössler 1). They are counted, not hidden. | T12 |
| D17 | Report tools added after the tag | `tools/rq5_report_figures.py` and `tools/rq5_report_tables.py` were committed after the `rq5-freeze` tag (commit aafce41). The freeze check P2 therefore reports them as changed files. They read stored outputs, change none and run no analysis. AM-44 excludes them from P2 against `rq5-freeze-2`. | `git diff rq5-freeze HEAD -- tools/rq5_report_figures.py tools/rq5_report_tables.py` |
| D18 | T5f rehearsal record was incomplete | The DEV-2 dry run before the tag hit the same `ValueError` that later failed the held-out t5f stage (Rössler, 0.5 % noise, empty pooled training states). It was not recorded, and the pre-freeze notes listed T5f as exercised. The correction is appended to the notes file. | `rq5-17-frozen-spec-notes.md` (correction of 2026-11-21); `t5f-audit.md` F2 |

### T21. Clips, divergences, exclusions, failed folds and aborted runs

Driver counters and NGRC counts (all clipped or replaced entries are counted; none is handled silently):

<!-- GEN T21 -->
| Driver counter (summed over cells and splits, 5 seeds) | Core systems (3) | rossler_hyper (D 7 and 10) |
|---|---|---|
| clip_entries.error_clips_cp | 0 | 2,245 |
| clip_entries.error_clips_nonfinite | 0 | 794,660 |
| clip_entries.error_clips_plp | 0 | 19,249 |
| cond0_cp_differing | 0 | 0 |
| cond0_plp_differing | 0 | 167,334 |
| cond2_g2.error_clips_nonfinite | 0 | 0 |
| cond2_g2.error_clips_plp | 0 | 0 |
| cond2_g2.nonfinite_cost | 2,332 | 42,280 |
| cond2_g2.nonfinite_jacobian | 44 | 6,186 |
| cond2_g2.replaced | 0 | 0 |
| draw_counters.error_clips_nonfinite_href | 0 | 2,547 |
| draw_counters.error_clips_plp_href | 0 | 18 |
| draw_counters.gain_floor | 0 | 0 |
| draw_counters.gain_replacements | 0 | 3,816 |
| draw_counters.invariant_mean_replacements | 104 | 12,042 |
| draw_counters.lm_nonfinite_cost | 435 | 20,833 |
| draw_counters.lm_nonfinite_jacobian | 104 | 12,042 |
| draw_counters.nu_replacements | 104 | 12,042 |

Cells read: core 165, rossler_hyper 60 (45 per seed in all). Source: `DEV-10..14/<system>/<cell>/meta.json` key `counters` (`clip_entries.<split>`, `draw_counters.<split>`, `conditions.clips.cond2_g2`, `conditions.cond0_*_differing`).

| NGRC core cell | clipped / non-finite DEV-10 | clipped / non-finite DEV-11 | clipped / non-finite DEV-12 | clipped / non-finite DEV-13 | clipped / non-finite DEV-14 | Total | Per-seed alpha |
|---|---|---|---|---|---|---|---|
| lorenz63 | 65 / 1424 | 0 / 0 | 0 / 0 | 12 / 307 | 0 / 0 | 77 / 1731 | 1e-11, 1e-11, 1e-08, 1e-08, 1e-08 |
| rossler | 0 / 0 | 0 / 0 | 0 / 0 | 0 / 0 | 0 / 0 | 0 / 0 | 1e-11, 1e-09, 1e-09, 1e-11, 1e-10 |
| chua | 0 / 0 | 0 / 0 | 41 / 1600 | 0 / 0 | 78 / 3582 | 119 / 5182 | 1e-05, 0.001, 1e-06, 1e-05, 1e-07 |
| rossler_hyper | 69 / 2340 | 14 / 412 | 160 / 3793 | 0 / 0 | 128 / 3700 | 371 / 10245 | 0.0001, 0.0001, 0.0001, 0.001, 0.0001 |
| rossler_hyper D10 | 0 / 0 | 0 / 0 | 34 / 1946 | 0 / 0 | 13 / 784 | 47 / 2730 | 0.0001, 0.0001, 0.001, 0.0001, 0.0001 |

'clipped' counts entries beyond 10 sigma_x and 'nonfinite' counts non-finite predictions replaced by the clip, out of 960,000 entries per cell (1000 states x 4 draws x 240 steps). Source: `DEV-10..14/<system>/<cell>/ngrc_meta.json` keys `counts.{clipped, nonfinite}`, `alpha`; entries per cell from the shape of `ngrc_errors.npz` key `errors_ngrc`. Label: DEVELOPMENT (DEV-10 to DEV-14): exploratory, not a hypothesis test; provisional thresholds.
<!-- /GEN T21 -->

Reading the counters. On the three core systems the driver clipped no error entry. It replaced 104 invariant means and 104 nu values, all in Rössler. Levenberg-Marquardt non-finite costs (435 in the draw counters, 2,332 in the G2 condition) and non-finite Jacobians (104 and 44) are rejected by the algorithm and counted. Rössler has 430, 2,323, 104 and 44 of them; Lorenz-63 has 5, 9, 0 and 0; Chua has none. On rossler_hyper there are 794,660 non-finite error entries replaced by the clip, 19,249 PLP and 2245 CP clips, 3816 gain replacements and 167,334 entries where the condition-0 PLP error differs from the stored baseline (`cond0_plp_differing`; 0 on the core systems). These rossler_hyper counters are large; the T5a rows for rossler_hyper carry them and no cause was investigated here.

Further counts, run times, and not estimable, guarded and missing items:

<!-- GEN T21C -->
| T5c counter at 30 steps (sum over 30 rows: 3 systems x 2 modifications x 5 seeds) | Sum |
|---|---|
| error_clips_cp | 0 |
| error_clips_nonfinite | 0 |
| error_clips_nonfinite_href | 0 |
| error_clips_plp | 2 |
| error_clips_plp_href | 0 |
| flagged | 0 |
| gain_floor | 0 |
| gain_replacements | 0 |
| invariant_mean_replacements | 947 |
| kappa_floor | 0 |
| learner_base_clips | 59,912 |
| learner_folds_failed | 0 |
| lm_nonfinite_cost | 1,720 |
| lm_nonfinite_jacobian | 947 |
| nu_replacements | 947 |
| ties | 0 |

| Guarded T5c row (MAE reading 'undetermined') | Seeds |
|---|---|
| Chua lib: label noise | 1 |
| Chua noise: label noise | 5 |
| Lorenz-63 noise: label noise | 3 |

**Not estimable (stored `estimable: false`):** T5d 8 entries: chua.failures.b2; chua.failures.b3.b2_by_I; chua.failures.b3.b2_by_N; chua.failures.b4; chua.failures.b5_plp; chua.failures.gates.plp; rossler.failures; rossler.supporting.failures. T5b: rossler (1 system). Source: `heldout/t5d/t5d_analysis.json`, `heldout/t5b/t5b_analysis.json`.

| Stage | Final event | Wall s | Wall h |
|---|---|---|---|
| ngrc:DEV-11 | end | 22485 | 6.25 |
| ngrc:DEV-10 | end | 22560 | 6.27 |
| ngrc:DEV-12 | end | 16174 | 4.49 |
| ngrc:DEV-14 | end | 16161 | 4.49 |
| ngrc:DEV-13 | end | 16137 | 4.48 |
| t5a | end | 60 | 0.02 |
| t5b | end | 89 | 0.02 |
| t5d | end | 33 | 0.01 |
| t5e | end | 23 | 0.01 |
| family | end | 0 | 0.00 |
| t5c | end | 15425 | 4.28 |
| t5f | error | -35736 | -9.93 |
| t5f | end | 23590 | 6.55 |

Source: `heldout/stages.jsonl` (26 records, one start per stage; events `end` or `error`).

| NGRC stage | Overflow RuntimeWarnings (ngrc.py:357) in stdout log |
|---|---|
| DEV-10 | 6 |
| DEV-11 | log lost |
| DEV-12 | 3 |
| DEV-13 | 5 |
| DEV-14 | 5 |

Source: `runs/dev/rq5/logs/ngrc-DEV-n.log`; the DEV-11 log was lost (see deviations). Label: DEVELOPMENT (DEV-10 to DEV-14): exploratory, not a hypothesis test; provisional thresholds.
<!-- /GEN T21C -->

- **Guarded:** 9 T5c rows at 1 LT carry the stored "undetermined" wording (label noise, guard B1): Chua library 1, Chua noise 5, Lorenz-63 noise 3 (of 30). T5a has no guarded row.
- **Not estimable:** T5b Rössler (1 of 3 systems); 8 T5d entries (Chua B2, B2 by I, B2 by N, B4, B5 PLP and the PLP gate; Rössler primary and supporting).
- **Missing:** the T5b secondaries a, b, c and e at held-out; Rössler pooled class counts at held-out; F7 as specified (mean |phi| per LPC per seed is not stored); F9 as specified (per-state predictions of dw* are not stored); calibration in T10 because only hard labels are stored; the DEV-11 NGRC stdout log. T5a sweep cells missing: 0 per system.
- **Aborted attempts:** three (D10): ngrc:DEV-10, which started and stopped on the context-digest check, and t5b and t5c, which the freeze gate refused before they ran. The stage log of the ngrc:DEV-10 attempt is kept; `heldout/stages.jsonl` has no record of the t5b and t5c attempts.
- **Failed folds:** the T5c learner records 0 failed folds in every held-out row (sum above). T5b has 0 never-predicted classes for both models.
- **Clips counted outside the driver:** the T5c learner records 59,912 `learner_base_clips` over the 30 rows; this is the stored counter `learner.base_clips` and is reported as stored. The T5c rows also record 2 PLP error clips and 947 invariant-mean and 947 nu replacements (T21C table).

### T22. Post-hoc variants beside first readings

Label: DEVELOPMENT (DEV-10 to DEV-14): exploratory, not a hypothesis test; provisional thresholds. No post-hoc variant of a held-out reading was computed. No held-out reading was revised and no defect was found after a held-out reading. Development-stage items that were changed after a development result was seen are listed for completeness (`rq5-15-development-analyses.md`): (1) the T5e cost-weighted bound unit defect, fixed and the training outputs rerun (superseded outputs kept in `analysis/t5e/superseded/`); the held-out T5e stage ran with the fixed code; (2) the NGRC stage writing `errors_ngrc`; (3) B4's divisor (D5).

## Design-seed development readings (DEV-1 to DEV-4)

Source: `docs/agent/notes/rq5/rq5-15-development-analyses.md`. Label: DEVELOPMENT (DEV-1 to DEV-4); a pipeline check, not a held-out estimate; the models of T5b, T5d and T5e were tuned on these seeds.

| Reading | Design seeds | Held-out seeds (this report) |
|---|---|---|
| Q, Lorenz-63 / Rössler / Chua | 2.22 / 1.98 / 1.51 | 2.52 / 1.97 / 1.13 |
| U95, Lorenz-63 / Rössler / Chua | 3.16 / 2.07 / 1.91 | 3.65 / 2.06 / 2.10 |
| p_a | 1.0 | 1.0 |
| dF1_avg (two systems) and lower 95% bound | +0.0196 and +0.0065 | +0.0134 and +0.0027 |
| T5b stored reading | "does not meet; not replicated across training seeds" | "does not meet" |
| T5d allocator stability, min pairwise (Lorenz-63 / Rössler / Chua) | 0.600 / 0.632 / 0.632 | 0.738 / 0.632 / -0.258 |
| T5e LPC / empirical reduction at 0.25 (Lorenz-63 / Rössler / Chua) | 0.313 / 0.382; 0.012 / 0.007; 0.082 / 0.069 | 0.243 / 0.340; 0.009 / 0.006; 0.083 / 0.101 |
| T5e average reading | not resolved | "empirical better" |
| T5c B1 guard | fires for Chua (all rows) and Lorenz-63 noise (interior), DEV-2 | fires on 3 of 5, 1 of 5 and 5 of 5 seeds (T15) |

The design-seed and held-out values differ in size. The T5e average reading differs ("not resolved" on design seeds, "empirical better" held-out), and Chua's T5e pair flips from LPC higher (0.082 against 0.069) to empirical higher (0.083 against 0.101); the Chua interval includes 0 held-out. The Chua T5d stability minimum moves from 0.632 to -0.258. The design-seed numbers are not used in any reading above.

## Items not traced to a file and key

- **D6 and D11** now have file sources: D6 in `seeds/development_seeds.json` (registry note) and the ledger (no registration entry; seq 70 and 71 exist), D11 in `docs/agent/governance/ledger.jsonl` seq 71. D9 is withdrawn (no commit supports it). The absence of a ledger entry for D6 is read from the ledger itself.
- **B2 (stored label).** The stored `label` field of the pooled held-out analyses names only DEV-10 (see the top of this report). A code change would touch the label code in `lpcstudy/rq5/family.py`, `diagnosis.py` and `t5a.py` and needs owner review before freeze; it is not made here.
- The T1 disclosure rows for oracle moments in A5 and the `pair` start are taken from `plan-master.md` (AM-33, section 3), not from a run output.
- The pooled held-out Rössler class counts and the T5b secondaries at held-out do not exist in any output.
- The per-class F1, shares and confusion counts (T10, F6) are formed by this report's tools from stored predictions; their mean per-class F1 equals the stored macro-F1 to 1e-9, but the per-class values are not themselves stored in a held-out output.

Reproduce: `.venv/bin/python tools/rq5_report_figures.py` and `.venv/bin/python tools/rq5_report_tables.py`.
