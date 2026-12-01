# RQ5 master plan (binding)

Planner: claude-opus-5-5, 2026-11-15, branch `wu/rq5-central-fair` at 7868ae9. This file **overrides** `plan-t5a.md`, `plan-t5bde.md` and `plan-t5cf.md` wherever they conflict. Where it is silent, the sub-plan governs. Inputs: the three plans, `review-plans.md` (R-*), `review-math.md` (M-n), `review-math-checks/`, `ngrc-spec.md` (with its uncommitted addendum) and "Central Fair Experiments.pdf".

**Label.** Every number is a development reading: `contribution.LABEL` ("DEVELOPMENT (DEV-n): exploratory, not a hypothesis test") plus "provisional thresholds". The words "confirmed", "supported", "refuted" and "significant" never appear. No development number is placed beside a sealed result. No sealed seed, `--confirmatory`, CONF id or `phasej-CONF-*` dump is read.

## 0. Fixed now (2026-11-15, before any DEV gain, Q or ΔF1 has been computed)

The review checks read only DEV-1 dump quantities (loss autocorrelation of A4 against CP, failure counts, w* Monte Carlo error). No intervention gain, NGRC loss, Q or ΔF1 has been computed. These values are fixed as **provisional** values and are never revised after a DEV result is seen. A revision is reported only as a post-hoc variant beside the first reading.

| Item | Value |
|---|---|
| H5a margin | Q upper bound < 1.20 (20 %) |
| Response threshold; stability band | g ≥ 0.05; b = 0.01, widened only by V6/V7 (AM-24) |
| H5b practical criterion | ΔF1_avg ≥ 0.05 |
| Class minimum | ≥ 50 distinct test states per category, in the training pool and in the held-out pool |
| Label-instability flag | > 40 % of a system's failed training-pool origins excluded → system leaves the primary average |
| H5b system set | systems passing the class-count rule at θ = 0.2. Rössler at θ = 0.1 is a supporting row and never enters the average |
| θ | 0.2 primary; 0.3 at ρ = 5 %; general rule: the smallest admissible θ ≥ 0.2 |
| Formal family | Holm across H5a and H5b on adjusted p ≤ 0.05; B = 10 000; block 5 |
| T5c | δ = 0.10 (sensitivity 0.05, 0.20); M = 800 in G = 8 groups; guard B1 at RMS SE_J > 0.05 |
| Seeds | design and tuning: DEV-1 to DEV-4. Held-out: DEV-10 to DEV-14. DEV-5 to DEV-9: never used |

## 1. Work packages

Slots: CPU (4 threads), L1 = `/tmp/lpcstudy-gpu.lock`, L2 = `/tmp/lpcstudy-gpu-2.lock`. Every GPU tool takes its lock with `flock -n` and stops on exit 75 (R-N2). Wall time = agent build time + compute.

| WU | Content | Deps | Slot | Est. wall |
|---|---|---|---|---|
| RQ5-01 | Shared infra `lpcstudy/rq5/`: `origins.py` (`build_origins(..., length)`, one stream `"rq5-window-fill"`, lengths up to 2(D−1)τ+1); `store.py` (`deployable.npz`, `oracle.npz`, `meta.json`); `guard.py` (one refusal helper: `resolve_dev_seed` + the `lpc_contrib.py` pattern; refuses CONF ids, `--confirmatory`, DEV-5 to DEV-9); `spec.py` (`RQ5Spec`, the `run()` protocol, the manifest schema); `test_impact.py` mapping `lpcstudy/rq5/*` → `tests/unit/test_rq5_*`. Tests O1, O2, store, refusal. **Owner checkpoint: seed-refusal code (LPC.PC.11).** | — | CPU | 3 h |
| RQ5-02 | `rq5/baseline.py` (`run_hybrid`), `rq5/moments.py` (grouped `ensemble_moments`, the C2 core), `tools/rq5_reproduce.py` implementing the tiered rule (AM-6). Tests R5 (regression guard), A2 (smoke, groups 1 against 8). Then **one DEV-1 `phasej` GPU run**: 3 core cells + the A4 moment cells, compared against both references (AM-6). Writes a short reproduction note. | 01 | CPU → L1 (0.5 h) | 5 h |
| RQ5-03 | `rq5/ngrc.py`: feature map (scalar or vector taps), multi-α SVD ridge, rollout, odd_only per AM-15. Tests N1–N6, O3; B4 in "[G] mode" (AM-16). | 01 | CPU | 4 h |
| RQ5-04 | `rq5/interventions.py` (T5b data): `failed_origins`, `window_loss`, `relative_gain`, `cp_forecast`/`plp_forecast`, `enhanced_estimator(_fn=None)`, `response_category`, `stable_labels`; histories from `rq5.origins` (AM-4). Tests T1–T8 (T3 labelled a regression guard). | 01 | CPU | 4 h |
| RQ5-05 | `rq5/t5a.py`: Q, `q_bootstrap` (AM-8 to AM-11), S1–S5, cost harness, `run()`. Tests S-1, S-2; S-3 (slow, AM-14). **Owner checkpoint: statistics code.** | 01 | CPU | 4 h |
| RQ5-06 | `rq5/shift.py` (C1 + C3): `shift_targets`, clip categories, degeneracy flags, `combine_groups`, paired `jackknife_se`, metrics, `analyze_shift`, `run()`. Tests A1, A3 (AM-35), A5–A8. | 01 | CPU | 4 h |
| RQ5-07 | `rq5/sweep.py` (F1): the variation table (AM-39), the generator of the per-seed **manifest** of every cell the driver runs, the persistence reading (AM-40), adapters. Test `test_rq5_sweep.py`. | 01 | CPU | 3 h |
| RQ5-08 | **Shared GPU driver** `rq5/driver.py` + `tools/rq5_driver.py --seed-id DEV-n --manifest <file>` (AM-3). One process and one `Study` per seed, preset `phasej`. It runs the manifest's core cells, `fit_rules` and `rule_weights` (all rules), the T5b conditions 1 and 2, the T5c oracle moments, the origins and the training series. It writes the store, the ψ `weights_digest`s and every counter, and logs peak RSS and timings. Integration test T18 (smoke, CPU, < 2 min). | 02, 04, 06, 07 | CPU | 5 h |
| RQ5-09 | rossler_hyper gate at D = 7 and D = 10 on DEV-1, DEV-3, DEV-4 (additive preset `rq5hd`), the choice of D by the T5cf §5.1 rule, and the code's Lyapunov spectrum and D_KY computed and reported (ngrc-spec addendum: no published value is confirmed). Tests `test_config.py`, `test___main__.py`. | — | L2 (≈ 4.5 h) | 6 h |
| RQ5-10 | `rq5/tuning.py` + NGRC stages 1 and 2 on DEV-1 (AM-17, AM-18), from the RQ5-02 DEV-1 cache. Checks B1–B3. Also rossler_hyper at both D after RQ5-09 (AM-20). Memory guard (AM-19). Draft NGRC structure for the frozen spec. | 02, 03, (09) | CPU (≈ 8 h) | 10 h |
| RQ5-11 | **DEV-1 development pass** with both PLP candidates (F2-30, F2-60): intervention validation V1–V7 (AM-23 to AM-25), the variant and b fixed by the rule, costs measured on the CPU. This run also serves as DEV-1's T5b training data and T5a develop stage. | 08 | L1 (≈ 2.5 h) + CPU | 4 h |
| RQ5-12 | DEV-2 (full manifest, including the T5c dry run, R-B2), DEV-3 and DEV-4 (T5b/T5e cells) with the chosen variant. Training-pool label and class-count report (distinct states), the 40 % flag, and the power statement (AM-27). | 11 | L1 + L2 (≈ 6.4 GPU-h) | 4.5 h |
| RQ5-13 | `rq5/diagnosis.py` (`fit_matched`, macro-F1, `paired_f1_bootstrap` per AM-28, `h5b_reading`, `run()`) and `rq5/family.py` (the Holm step, AM-8). Tests T9–T11; T12 with a null case (slow, AM-29). **Owner checkpoint: statistics code.** | 04 | CPU | 5 h |
| RQ5-14 | `rq5/explain.py` (T5d; AM-30) and `rq5/policy.py` (T5e; AM-31, AM-32), with per-origin action records. Tests T13–T17 + an MCKP brute-force test. | 04 | CPU | 4 h |
| RQ5-15 | Development analyses on DEV-1 to DEV-4: T5a develop readings on DEV-1, T5b leave-one-seed-out tuning and training-pool secondaries, T5d/T5e on the training seeds, T5c dry-run analysis on DEV-2, T5f dry run on DEV-2. A pipeline check: no threshold changes. | 05, 06, 10, 12, 13, 14 | CPU | 4 h |
| RQ5-16 | **Joint freeze** (AM-2): `docs/agent/notes/rq5/rq5-frozen.json` + the held-out manifests, `tools/rq5_freeze_check.py` (P1–P3), and the commit. The main session tags `rq5-freeze`. | 15, 09, 10 | CPU | 2 h |
| RQ5-17 | Held-out driver runs DEV-10 to DEV-14, each once, from the frozen manifest (≈ 4 GPU-h/seed). Afterwards the main session sets DEV-10 to DEV-14 to `"used"` (R-F9). | 16 | L1 + L2 (≈ 20 GPU-h) | 12 h |
| RQ5-18 | T5a held-out: NGRC refits with per-seed α (CPU ≈ 2 h), Q, readings, S1–S5. Exports p_a, U95, U97.5. Run once. | 17 | CPU | 3 h |
| RQ5-19 | T5b/T5d/T5e held-out analysis, then the **Holm family reading** with p_a. Run once. | 17, 18 | CPU | 2 h |
| RQ5-20 | T5c held-out analysis, then T5f from the frozen manifest (reads the T5a/T5b/T5e outputs). Run once. | 17, 18, 19 | CPU | 3 h |
| RQ5-21 | Report `docs/agent/notes/rq5/report.md` per `report-outline.md`: every number traced to a file and key. | 18–20 | CPU | 3 h |

**Critical path:** 01 → 04 → 08 → 11 → 12 → 15 → 16 → 17 → 18 → 19 → 20 → 21, about 50 h of wall time. RQ5-10 (NGRC tuning, about 10 h) runs beside 11–12 and is nearly critical. Start RQ5-09 on L2 at once.

**GPU:** 0.5 (02) + 4.5 (09) + 2.5 (11) + 6.4 (12) + 20 (17) ≈ **34 GPU-h**, about 20 h of wall time on two slots. The R-N2 figure of 23 GPU-h omitted the T5f T5b/T5e variation cells and the training-seed passes; R-F1 removes the duplicated T5a/T5c cells. Per held-out seed: contexts 10 min, 24 core cells + `fit_rules` 75 min, T5b conditions at 7 cells 30 min, T5c oracle at 9 conditions 70 min, rossler_hyper (both D) 60 min.

## 2. Amendments

Each states the source finding, the section it overrides, the new rule and the reason.

### Seeds, freeze, labels
- **AM-1** (R-B1, R-B2, M-5; overrides T5a §2.1 "Seeds", T5bde §2.1 and §9, T5cf §3 "Seeds" and M9). Design and tuning use DEV-1 to DEV-4 only. **Every** held-out estimate (T5a–T5f, including T5c and rossler_hyper) uses DEV-10 to DEV-14. DEV-5 to DEV-9 are never read, and `guard.py` refuses them. T5c remains per seed, with consistency on ≥ 4 of 5 seeds. *Reason:* phase J consumed DEV-5 to DEV-9, and DEV-3/DEV-4 are design seeds. **M-5's "T5bde trains on DEV-1 to DEV-9" is rejected** (main-session decision 1); training is DEV-1 to DEV-4.
- **AM-2** (R-B3; overrides T5a P1–P2 and WP7, T5bde WP8, T5cf C4/F2–F4). There is one `rq5-freeze` tag on the analysis commit, made before any DEV-10+ run. `rq5-frozen.json` holds: §0; the NGRC structure per (system, cell) and the α rule; the PLP variant, b and the cost constants; the T5c constants; the learner grids and folds; the seed split; every statistical procedure, B, block and RNG label; the T5f manifest of every held-out cell; and the fixing date 2026-11-15. P1: the tag precedes the first held-out run. P2: `git diff rq5-freeze -- lpcstudy tools/rq5_* docs/agent/notes/rq5/rq5-frozen.json` is empty at every held-out run and analysis. P3: each seed runs once and each analysis once. A crash before any output is read is restarted from scratch, and the aborted outputs are moved to `aborted/` and counted. A defect found after a reading is fixed in a new commit; the corrected result is reported as a post-hoc variant beside the first. *Reason:* the tests share seeds, and PDF §10 requires everything final before evaluation.
- **AM-3** (R-F1, R-F2, decision 8; overrides T5a `baseline.py` per-plan Study, T5bde `tools/rq5_interventions.py`, T5cf C2 and the `full` preset). One driver process per seed at `phasej` feeds every test. Analyses assert `weights_digest` equality with the store. T5a's primary and the T5c test split use the **first 1000 test states**, which equal the `full` split (config docstring). T5b/T5d/T5e use all 4000. *Reason:* separate processes may train different ψ (DEF-0035), and this removes the duplicated work.
- **AM-4** (R-F3; overrides T5bde `noisy_history` and the module layout). All histories come from `rq5.origins.build_origins` with one stream. `interventions`, `diagnosis`, `explain` and `policy` live under `lpcstudy/rq5/`. T5c's "X-long" row is T5a's window. *Reason:* two streams filling the same positions break the matched-history claim.
- **AM-5** (R-N5, decision 3). Use `contribution.LABEL` + "provisional thresholds" everywhere.

### Reproduction
- **AM-6** (R-B4, M-14, decision 7; overrides T5a R3, T5bde §4.7, T5cf A4). One tiered rule:
  - **CP side, bitwise, mandatory:** `context.main_digest`, `cp_err_full`, `E_C`, `eps_s`, `oracle_state`.
  - **PLP side, bitwise** if `estimators/*/weights_digest` equals the reference's. A difference with equal digests is classed as DEF-0033: list the leaves, the count and the max.
  - Otherwise (digests differ, DEF-0035), **tier T3:** report the max difference and every differing leaf, and require the per-system A5 test MSE at H_ref and the mean `w_star_href` to lie inside the reference's block-bootstrap 95 % interval. A T3 failure stops the work for diagnosis; it is not accepted variability.
  - References (R-F12): `lpcstudy-wt/run/phj-8c4633b/runs/dev/phj-DEV-1/phasej/` (main_digest and all 4000 states) and `phj-f701a47/.../full/` (first 1000 test states and the `sweep/*/w_star_href` leaves). A leaf that is not prefix-comparable is compared only against `phasej`.

  **M-14's "bitwise on the GPU host" is rejected** as a mandatory criterion, because it contradicts the owner-accepted DEF-0033 and DEF-0035. Its point that the 1e-5 derivation does not bound a maximum is accepted: the derivation is dropped. R4 (A5 leaves ≥ 99.9 %) is reported under T3.
- **AM-6b** (2026-11-15, appended at RQ5-02 before any further data; AM-6 stays as written). AM-6 named `E_C` as bitwise on the CP side. For the per-origin leaves of the same run path that holds and was confirmed (0 of 4000 differing). For the **regrouped** moments (groups 1 against the reference, groups 8 against groups 1) it was a mis-derivation: changing the order of a float64 reduction changes the rounding, so bitwise equality cannot be required. Derived rule: a recursive sum of n terms has error at most gamma_{n-1} sum|x_i|, gamma_k = k u/(1 - k u), u = 2^-53; two orders differ by at most 2 gamma_n times mean|x_i| (n = 200 oracle draws, 2 gamma_n = 4.4e-14). Scale per state: E_C and E_P themselves (nonnegative terms); C uses sqrt(E_C E_P) (Cauchy-Schwarz bounds mean|e_C e_P|). `eps_s`, `cp_err_full`, `oracle_state` and all per-origin leaves stay bitwise. The bound is a worst case, not tuned to data, and is never widened. Second correction: `main_digest` hashes a trajectory whose length depends on `n_test`, so a reference with another `n_test` (the `full` run, 1000 against 4000) cannot match it. AM-6 already says a leaf that is not prefix-comparable is compared only against `phasej`; the tool did not apply that, and it produced cp_pass=False for all three systems. For `full` the prefix leaves (1000 states, bitwise) carry the check.
- **AM-7** (R-N4). T5a R5 and T5bde T3 are labelled regression guards (LPC.PC.21).

### Formal family (H5a, H5b)
- **AM-8** (M-1, M-2, M-3, R-N3, decision 4; overrides T5a §2.4 and §7.12, T5bde §2.6 and §4.4).
  - p_s = (1 + #{Q*_s ≥ 1.20})/(B+1), and p_a = max_s p_s (intersection-union).
  - p_b = (1 + #{ΔF1*_avg ≤ 0})/(B+1). B = 10 000 for both.
  - `statistics.holm_adjust([p_a, p_b])`, applied once in RQ5-19.
  - The H5a reading holds if adjusted p_a ≤ 0.05. The H5b reading holds if adjusted p_b ≤ 0.05 **and** ΔF1_avg ≥ 0.05 **and** ≥ 2 systems are estimable. If H5b is inconclusive, p_b := 1.
  - The unadjusted readings are shown beside. Reported: U95 and U97.5 per system; the 5 % and 2.5 % lower bounds of ΔF1_avg (the 2.5 % bound is exported).
  - A disagreement between bound and p of one order statistic is counted. "U95 < 1.20 exactly when p < 0.05" is deleted.

  *Reason:* PDF §10 requires FWER control. The practical conjunct only removes claims.
- **AM-9** (M-16, M-2). "At the margin": |bound − null| < 2 × `endpoint_mc_error` at the level the Holm step used. Computed per system, never a fixed 0.002. The label is attached; the reading is unchanged.
- **AM-10** (M-6). The estimand is stated as conditional on the five trained instances. T5a: if the seed-level 4-df t-bound on log Q̂_s (at the Holm-used level) is ≥ 1.20 while the pooled bound is < 1.20, the reading carries "not replicated across seeds". T5b: the same qualifier if the range of ΔF1_avg over the four leave-one-training-seed-out refits contains 0.
- **AM-11** (M-7). The T5a block justification is replaced by the measured DEV-1 loss autocorrelation (lags 1–10 within ±0.06; Rössler +0.20 at lag 10). Fixed sensitivity rows use blocks 20 and 40 for Q and ΔF1_avg. Disagreement is reported, not resolved.
- **AM-12** (M-4, decision 3; overrides T5a §6 WP6–7 and §7.2, T5bde §3 checkpoint and §9). Thresholds are fixed in §0 now. Owner sign-off steps before held-out runs are removed. Delete "any margin can be read against it".

### T5a
- **AM-13** (R-F6, M-17). VPT at 5 % uses θ = 0.3 (S2, S3, T5f).
- **AM-14** (M-15; overrides S-3). The true Q is the ratio of capped means, computed by ≥ 10⁶-sample Monte Carlo. The acceptance stays at coverage ≥ 0.93.
- **AM-15** (M-10; overrides T5a §2.3 centering). With `odd_only`: no centering and no intercept. Taps are rescaled symmetrically about c = −obs_mean/obs_scale, a pipeline constant, with half-width max|R − c| on the training series. New test **N6**: f(2c − window) = 2c − f(window) to 1e-12.
- **AM-16** (M-11; overrides B4). B4 runs in "[G] mode": no rescaling, sum normalization, α = 2.5e-6, increment target without Δt, and the 28 features of [G] Eq. 9. The 2 LT qualitative bound stays: the ngrc-spec addendum found no [G] NMSE value.
- **AM-17** (M-8; overrides stage 1 and the per-seed α). The selection loss uses all E = 4 draws on construction ∪ calibration (3000 × 4 origins) for stage 1, stage 2 and the per-seed α. *Reason:* single-draw noise picks worse NGRCs and favours H5a.
- **AM-18** (M-9). The unconstrained h = 30 optimum's validation NMSE is reported. If it is a different configuration, it is carried through the held-out run as a sensitivity row.
- **AM-19** (R-N2). NGRC at n_lib = 1e5 (2.4 GB feature matrix plus SVD) refuses to start if less than 12 GB of RAM is available, and logs peak RSS.
- **AM-20** (R-F4; overrides T5a §1 scope). T5a gets `RQ5Spec`/`run()`. NGRC is tuned on rossler_hyper (DEV-1, both D, CPU) before the freeze. **Choice made:** run T5a on rossler_hyper, not drop it. T5f reads T5a's S1/S3/S4 outputs and does not rerun them.
- **AM-21** (M-12, M-13; overrides N2–N5).
  - N2 asserts κ([F; √(nα) I]) ≤ 1e4 and keeps 1e-7.
  - N3 states its reference in rescaled increment units (linear 0.6, −0.8; constant 0.2·b_rescale; quadratic 0) on ≤ 100 points.
  - N4 tightens to coefficients ≤ 1e-10 and the 10-step rollout ≤ 1e-9, with the derivation δ·√6·e^{0.42·10} and margin to 1e3.
  - N5 is one-step only, with cond(F) ≤ 1e4 and tolerance 1e-10·max|y|.

### T5b / T5d / T5e
- **AM-22** (R-F7, M-17, decision 5; overrides T5bde §4.4 and §2.4B). Rössler at θ = 0.2 is expected to be "not estimable". H5b is then the average over the systems that pass the rule, stated now (two-system wording). The θ = 0.1 Rössler result never enters the primary average. No θ changes per system after a result. Rössler T5d-B reads "not estimable" under the 50-state guard at θ = 0.2; θ = 0.1 is a supporting row. The same guard applies to Rössler at 0.5 % in T5f.
- **AM-23** (R-F10, M-21; overrides V2 as a gate). V2 is a diagnostic. On a violation, trace the origin; it counts against the variant only if it is not an LM accept flip, which is checked by a CPU rerun. The variant is selected on V4, V5 and V7. M-21's "V2 correct as written" holds in exact arithmetic; R-F10's GPU fragility governs.
- **AM-24** (M-21). New **V7:** F2 at 15, 30 and 60 iterations on DEV-1 failed origins. Report q99 |g(60) − g(30)| and the share of category changes. If F2-30 is selected and q99 > 0.002, b = max(b, 5·q99). The rule only widens.
- **AM-25** (M-24). V4's binomial SE is ≈ 1.3 points; the rule is unchanged. The T5d B1–B3 intervals are labelled unadjusted. The bootstrap, not the SE 0.02 quote, is the authority.
- **AM-26** (R-F11). T5d is developed on DEV-1 to DEV-4 and reported on DEV-10 to DEV-14 after the freeze.
- **AM-27** (M-18; overrides §4.3). The minimum is 50 **distinct states** per class; origins are also reported. Justification: SD(ΔF1_avg) ≈ 0.035 for two systems at the minimum, so the lower bound is positive only if ΔF1_avg ≳ 0.06. This power statement goes in the RQ5-12 report.
- **AM-28** (M-19; overrides `paired_f1_bootstrap`). Draw moving blocks of 5 consecutive **test states in time order over all test states**, within seeds, and keep the stable failed origins inside them. Count the resamples in which a class has no true member; flag the reading if they exceed 1 %. B = 10 000 for the primary, 2000 elsewhere.
- **AM-29** (M-20). T12 adds a null case: equal flip rates, paired correlated predictions, 50 states per class, 4 draws, R = 400; accept a rejection rate ≤ 0.083. The population F1 is computed analytically from the confusion model.
- **AM-30** (M-22). Deletion rate: strict comparison, ties scored 0.5. Spearman: average ranks; origins with constant |φ| or Δw are excluded and counted. Stability: the **minimum** pairwise Spearman ≥ 0.8.
- **AM-31 (T5e)** (M-23; overrides §2.5 bound and random). The cost-weighted reference is the LP relaxation of the multiple-choice knapsack (convex-hull greedy), checked against brute force. The random expectation is recomputed inside every bootstrap resample (paired). The unit-cost oracle is unchanged.
- **AM-32** (R-N6). T5e stores each origin's selected action per policy. T5b stores each origin's LPC and empirical predictions. The §11 trade-off is not built.
- **AM-33** (R-N7). The disclosure adds that the `pair` start uses ψ's training pairs (latent states from a separate trajectory; not test truth).

### T5c
- **AM-34** (R-F8; overrides C2 output). Oracle quantities (group moments, w*, `profile_oracle`, A*, A4o) go to `oracle.npz`. Deployable inputs go to `deployable.npz`.
- **AM-35** (M-25; overrides A3 and guard B1). A3 runs on **Δw\*** with common random numbers and a paired jackknife (group g deleted from both conditions). It is extended to u ∈ {0, −0.03}, reported without acceptance. B1 and the label-noise floor are computed on all states and on the II states. The √(2/π) caveat is stated. Stated expectation: B1 may fire for one system.
- **AM-36** (M-26). Per seed, report SE_J at M = 400 (groups 1–4) against M = 800, with the median and RMS ratio over II states. A ratio outside [1.2, 1.7] marks B1 unreliable.
- **AM-37** (M-27, M-28). "LPC better, ≥ 5 %" reads "≥ 5 % in MAE". An MSE ratio row is reported beside MAE (chosen over retraining with Huber loss: cheaper).
- **AM-38** (R-F9). `tools/rq5_shift.py` uses `guard.py`.

### T5f
- **AM-39** (R-F5, R-F6, M-17; overrides the T5cf §5 matrix).
  - T5b/T5e library axis: the CP enhancement is ×10 capped at 1e5 (×3.16 at 31623; "n/a" at 1e5, reported).
  - Cross-system: T5b gets a leave-one-system-out over the estimable systems (offline, cheap). T5e cross-system is not run, because its costs and budgets are per system.
  - At 5 %, the T5b/T5e persistence comparator is the 1 % base re-read at θ = 0.3, shown beside the θ = 0.2 base.
  - rossler_hyper runs T5a and T5c only (T5b/T5e would need four more training passes and have an unknown class count).
- **AM-40** (M-29). The persistence table adds "base excludes; variation opposite sign, includes" → "attenuated (sign change)". Every reading shows the paired difference (variation − base) with its interval, and readings are labelled descriptive.
- **AM-41** (R-B3). T5cf C4 and F2–F4 adopt P1–P3 (AM-2).

## 3. Modifications to the PDF

| PDF item | What changed | Why |
|---|---|---|
| §§1, 2, 10 "confirmatory" | Held-out development seeds DEV-10 to DEV-14. Readings are labelled DEVELOPMENT, provisional thresholds, with no verdict words | LPC.PC.7: agents never touch sealed seeds; the owner chose to run the campaign now |
| §1, §12 "proposed values requiring approval" | 20 %, 5 % (with b = 0.01) and 0.05 fixed 2026-11-15 as provisional, before any DEV gain or Q; never revised after | §10: final before evaluation (M-4) |
| §3 Evaluation, trajectories | Design: DEV-1 to DEV-4; held-out: DEV-10 to DEV-14; DEV-5 to DEV-9 unused. Within a seed: library = training, construction + calibration = fit and validation, test = evaluation | Phase J consumed DEV-5 to DEV-9 |
| §3 θ | θ = 0.2 primary; 0.3 at 5 % noise; Rössler θ = 0.1 supporting | Admissibility 3√2ρ; noise-only failure probability ≤ 0.14 at 0.2 |
| §3 reconstruction | Existing capped AMI delays (Chua τ = 5, not 6), D = 7 | "Preserve reconstruction settings" |
| §3 library sizes | ≤ 1e5 | Largest library the contexts hold |
| §4 Method A | Rule A5; A4 a sensitivity row | Only deployable rule using all four LPCs |
| §4 Method B, steps 2–3 | [G]/[R] delay-tap polynomial NGRC with increment target, inside the decision-time window; DEV-1 tuning on all draws of construction ∪ calibration; α re-selected per seed; odd_only without centering | Matched information, low-noise selection |
| §4 step 4 "freeze" | Freezes structure and procedure in the joint `rq5-freeze` | α refit per seed mirrors A5's refit |
| §4 step 5 matched histories | Same (D−1)τ+1 window with identical noise at the 7 shared positions; NGRC gets all samples | Favours NGRC (conservative) |
| §4 NMSE, H5a criterion | Pointwise at h = 30, σ_x² of clean x, 10 σ_x clip on both, counted. First 1000 test states × 4 draws × 5 seeds. Stratified block bootstrap (B = 10 000, block 5; 20/40 rows); intersection-union p; Holm-adjusted reading; conditional estimand with seed qualifier | §10 options; FWER |
| §4 supporting outcomes | S1–S5 as T5a plan. Training data = library sweep at 1 % with ψ fixed; the noise sweep refits rules | Concretization |
| §4 interpretation | No predicted-horizon comparison, so no NGRC reliability estimator. Disclosure of PLP physics, ψ latent supervision, oracle moments in A5, and ψ pairs in the `pair` start | §4 conditional clause; R-N7 |
| §5 step 1 | Failure against the noisy observation, loss against clean truth; origin = (test state, draw), `phasej` 4000 × 4 | Run convention; population size |
| §5 conditions 1–2 | CP: the same noise realization, nested by prefix. PLP: multi-start F2 with 30 LM iterations (fallback 60), chosen on V4, V5, V7; V2 diagnostic | Paired, no leakage; PDF leaves PLP open |
| §5 step 4 ambiguous labels | Stable-label rule (band ± b, windows 24/36); ≥ 50 distinct states per class; "not estimable" instead of merging; 40 % flag | Rules fixed in development |
| §5 step 5 inputs | Residual block (4 features, secondary without); conditions constant in primary; empirical = raw history, 3 tuned lengths; per-system models; matched learner, grid, folds and budget | Fairness, conservative toward empirical |
| §5 step 6, H5b criterion | Average over systems passing the class-count rule (Rössler expected out → two systems). Holm-adjusted p ≤ 0.05 and ΔF1_avg ≥ 0.05; B = 10 000; state-block resampling; 2.5 % bound exported | DEV-1: 24 failed Rössler states; FWER |
| §6 T5c | H_ref = 1 LT (2, 4 LT in T5f). M = 800 draws at a fixed state with library and ψ fixed; paired jackknife; M convergence check. Clipped Δw* primary with categories. δ = 0.10; switch = crossing 0.5 with \|Δw*\| ≥ δ. Profile vs noisy delay vector (+ X-long); MAE ratio with MSE beside. Per-seed development readings on DEV-10 to DEV-14, no Holm | PDF leaves these open; only H5a/H5b are formal |
| §7 T5d | Interventional Shapley = allocator behaviour; conditional kNN response is primary; tie rules; B1–B5 directional and unadjusted | Correlated-LPC caveat |
| §8 T5e | β = 0.25 action-count budget primary; cost-weighted secondary with the MCKP LP bound; random expectation recomputed per resample; no residuals; regret vs the oracle | Pre-outcome rule; valid bound |
| §9 T5f | Frozen variation manifest; T5a rows from S1/S3/S4; T5b LOSO; T5e cross-system not run; 5 % compared with base at θ = 0.3; persistence readings descriptive with paired differences; labelled data 100/30/10 %; changed conditions with R = 200 and R = 0 | Isolates the noise effect (M-17, M-29) |
| §9 higher-dimensional | rossler_hyper only, D ∈ {7, 10} by the gate rule, T5a and T5c only, "validated by gate, not admitted"; hyper_jha and lorenz96_4 excluded | No published λ_max; cost |
| §10 multiplicity, finalization | Holm applied, unadjusted beside; one `rq5-freeze` before any held-out run; each seed run once | §10 |
| §11 trade-off | Not built | Optional |
| §14 records, validation | Separate `oracle.npz`; per-origin predictions and selected actions; tiered reproduction rule (`weights_digest`-keyed) instead of bitwise | §14; DEF-0033/0035 |
| §14 benchmark validation | B1–B3 credibility; B4 in [G] mode with a qualitative 2 LT bound | No [G] NMSE value found (ngrc-spec addendum) |

## 4. Findings rejected or modified

- **M-5** (train on DEV-1 to DEV-9): rejected. DEV-5 to DEV-9 are never reused (AM-1).
- **M-14** (mandatory GPU bitwise): rejected as mandatory and replaced by the tiered rule (AM-6). Its maximum-growth argument is accepted.
- **M-21 vs R-F10** on V2: reconciled. V2 is correct in exact arithmetic but is a diagnostic, not a gate (AM-23).
- **R-N1 step 2** (separate `full` and `phasej` reproduction runs): replaced by one `phasej` DEV-1 run compared against both references on the shared prefix (AM-6). Infeasible as two runs only in the sense of being redundant after R-F2.
- **R-N2** compute (23 GPU-h): revised to ≈ 34 GPU-h (§1).
- **M-28:** the MSE row is chosen over a loss change.

## Amendment AM-41b (2026-11-16, RQ5-11b; written before any run of the candidates below)

The requested label was AM-41, but AM-41 is already taken (R-B3, above); this one is AM-41b. Earlier text is unchanged.

**Source.** RQ5-11 (`rq5-11-intervention-validation.md`): F2-30 and F2-60 fail V4 on all three systems (share of failed origins with gain >= 5%: 8.4% Lorenz-63, 0% Rössler, 1.5% Chua; need 10%), because extra LM iterations barely move a converged estimate. The PDF (T5b Condition 2) requires an intervention "validated during development testing to establish that it produces meaningful changes". This amendment overrides the PLP candidate list of §3 "§5 conditions 1-2" and nothing else.

**Unchanged.** V4 thresholds (share g >= 0.05 at least 0.10; share |g| >= 0.05 at least 0.15), V5 (median change of the squared state error <= 0 and upper 97.5% bound of the mean log ratio < 0), V2 (diagnostic, AM-23), V3, V7 (AM-24), the 5% response threshold, b = 0.01, the failed-origin definition, the window 30, and the CP intervention. The oracle (true latent state of a test origin) is used only to score V5, never by a candidate.

**Candidates (at most 4; deployable: each uses only the noisy window, the training data, the library and the trained network).** Every candidate keeps the unperturbed network start as one of its starts and keeps the start with the lowest final window residual (ties to the network, as in `estimation.py`), so the final cost never exceeds the baseline's for equal iterations.
- **G1.** Multi-start LM: the network start plus N = 16 starts drawn around the network estimate, `u_net + s_val z`, z standard normal in the whitened latent space, `s_val = sqrt(val_loss / m)` (the trained network's validation error per whitened coordinate, from `TrainedNetwork.val_loss`). 30 LM iterations per start. RNG: `make_rng(seed, system, "rq5-11b-starts")`.
- **G2.** Starts from the latent states of the analog library neighbours: the network start plus the whitened window-start latent states `library_states[i - history]` of the K = 8 nearest library neighbours `i` (library at the study's n_lib = 10 000, noisy window as the query). 30 iterations per start. Disclosure: library latents are the historical training trajectory's state (not test truth); this makes PLP depend on the CP library, which F1 of the V7 diagnosis avoided; the T5b conditions-1 (CP library x10) and 2 (PLP) interventions are therefore no longer independent in inputs, and this goes into the disclosure of AM-33.
- **G3.** G1 and G2 starts pooled (1 + 16 + 8 = 25 starts), 60 iterations per start.
- **G4.** A longer fit window. Determined by reading `StateEstimator` before any run: the network maps a D-vector to the start state of a window of (D-1)tau steps and the delay map generates D samples from that state; a longer fit needs either a network retrained for the longer window or a backward integration, which changes psi. The estimator does not support it, so **G4 is dropped and not evaluated** (reported as such).

**Selection rule (fixed now).** Evaluate on the DEV-1 failed origins of Lorenz-63, Rössler (theta 0.1) and Chua. A candidate passes if V2 shows no violation not explained by an LM accept flip (AM-23), V4 passes (both shares) and V5 passes on **each** of the three systems. Select the cheapest passing candidate, cost = measured CPU seconds per origin (4 threads). If none passes on all three, the intervention is "not validated" per system as before: a system passes with a candidate only if that system's V2, V4, V5 pass; the per-system result is reported for every candidate, and no candidate is chosen across a failing system. A candidate is never tuned (N, K, s_val, iterations, thresholds) after its result is seen. DEV-3 is then used once as a check of V4 for the selected candidate (or all candidates, if none is selected), reported either way and never used to select.

## AM-42 (2026-11-16, main session; before any DEV-10 to DEV-14 run): PLP intervention not validated

**Finding.** RQ5-11 and RQ5-11b (`rq5-11b-plp-redesign.md`): no PLP intervention candidate (F2-30, F2-60, G1, G2, G3) passes V4 on any system, on DEV-1 or on the DEV-3 confirmation. On the failed origins the window fit already sits at the noise floor; even a fit started from the true state (oracle diagnostic only) finds a lower-cost basin on at most 8.6% of origins. The CP intervention passes V2 to V5 on all three systems.

**Decision.** The V4 bars, the 5% response threshold and the stability band are not changed (a change would follow the data). The selection rule's own consequence applies: PLP is "not validated", and T5b is reported with the categories that meet the AM-27 class-count rule, never merged. With PLP responses near zero this leaves A (analog-responsive) and D (neither), so the primary H5b statistic is the macro-F1 over those two categories, and the H5b criterion is unchanged (lower paired 95% bound of the system-averaged ΔF1 positive, observed gain at least 0.05, Holm). This is a reduction of the PDF's four-category design, listed in the modifications table. B and C frequencies are reported as counts.

**PLP action elsewhere.** G2 (cheapest candidate, 3e-3 to 8e-3 s per origin) is the PLP-enhance action in T5e and in T5d part B, labelled "not validated"; the measured near-zero benefit is itself the result. T5b's PLP gains are still stored for every origin.

**Not done, and why.** A longer observation window was not tried: the trained estimator does not support it without retraining, and the true-state diagnostic bounds what a better reconstruction can give.

## AM-43 (2026-11-17, pre-freeze fixes; before any DEV-10 to DEV-14 run)

Written in answer to `review-prefreeze.md` (R1 to R27) and `review-math-prefreeze.md` (B1 to B3, N1 to N11). **None of this is post hoc.** No store, run or reading of DEV-10 to DEV-14 exists (the stores are absent, no `rq5*` tag exists), and no DEV-1 to DEV-4 number was used to choose any rule below. Where a finding exposed an ambiguity, the reading that follows the PDF and this plan most literally was taken, and the stricter option where both fit. No threshold, grid, level, B or block of section 0 changed. Earlier text is unchanged. Each item is mirrored in `rq5-frozen.json`.

- **(a) Library pairs of the T5c library rows (R5).** A row below the base reads the adjacent pair that starts at the row's size; a row above the base reads the pair that ends there: 1e3 reads (1e3, 3162); 3162 reads (3162, 1e4); 31623 reads (1e4, 31623); 1e5 reads (31623, 1e5). *Reason:* the T5cf matrix lists "adjacent pairs at 1 %: 1e3 to 3162 to 1e4 to 31623 to 1e5". The old table read (31623, 1e5) twice and never (1e4, 31623).
- **(b) Noise rows of T5c (R5).** The 0.5 % row reads (0.5 %, 1 %). The 2 % row reads two keys: `|noise` = (2 %, 5 %) and `|lib` = the library pair at 2 % (1e4, 1e5). The 5 % row is **not run for T5c**, because no pair starts at 5 % and (2 %, 5 %) is the 2 % row's pair. The T5cf matrix lists exactly these three pairs for three rows. The 5 % row stays in T5a, T5b and T5e, so the (5 %, 1e4) cell is still in the manifest.
- **(c) Category rule at held-out (R7).** Categories are fixed on the DEV-1 to DEV-4 pool. If a held-out category has fewer than 50 distinct states in the pooled held-out set, the system is **not estimable**; no category is dropped at held-out. *Reason:* the §0 table says the minimum applies "in the training pool and in the held-out pool", and the stricter reading avoids choosing categories after the held-out labels exist. AM-42's "A and D" is a simplification: the per-system sets are those of `t5b_categories.json` (DEV-1 to DEV-4: lorenz63 A, B, C, D; chua A and D; rossler not estimable at theta 0.2), so the H5b average mixes a four-class and a two-class macro-F1 (N1, R22).
- **(d) T5c cross-seed rule (R8).** A (system, modification) reading is "consistent" if the same wording of `mae_empirical_over_lpc` at the reference horizon (30 steps) stands on at least 4 of the 5 held-out seeds. Seeds are counted, never pooled (AM-1). Implemented in `tools/rq5_heldout.py` (`t5c_consistency`).
- **(e) Holm-used level and the AM-9 and AM-10 qualifiers (R1, B1, R9, B2).** With two hypotheses the smaller p is tested at alpha/2 (one-sided level 0.975) and the larger at alpha (0.95): `family.holm_levels`. The estimators store the level-dependent fields (bound, Monte Carlo error, at-margin label, seed t-bound, not-replicated, reading) at **both** levels (`by_level`), and the family stage selects each hypothesis's fields at its Holm-used level. H5b with p_b := 1 (inconclusive) is read at 0.95 and H5a at 0.975. Both unadjusted bounds stay in the record (AM-8).
- **(f) AM-10 for T5b (B2).** At the held-out stage both families are refit on each of the four three-seed subsets of DEV-1 to DEV-4, with the selected candidate and setting of the final fit kept fixed. The held-out dF1_avg is computed for each refit; (min, max) is the `refit_range`. The qualifier "not replicated across training seeds" fires if the range contains 0.
- **(g) AM-11 for dF1_avg (R9).** Blocks 20 and 40, 2000 resamples each, are stored beside the primary for dF1_avg (lower 5 % and 2.5 % bounds, p-value, disagreement flag).
- **(h) Held-out entry point (R1) and write-once (R3).** `tools/rq5_heldout.py` is the single entry point of RQ5-17 to RQ5-20. It fixes the stream seed id (DEV-10), the roots, the model files and their SHA-256 digests (R4), the Holm levels, and the stage order; it runs the freeze checks first, refuses to start a stage twice, and every writer (`t5a.run`, `diagnosis.run`, `shift.run`, `variation.write_summary`, `persistence.run_row`, T5d, T5e) refuses to overwrite. P3 reads the stage log. A model file that differs from its frozen digest stops the run. The T5f cache must be empty at a held-out run and its hits are counted in every summary. S1 to S4 are computed from the stored errors; S5 stores the measured costs and NGRC fit seconds, and the repeated-timing harness is not run (reported).
- **(i) Guard (R2, R16, R26).** The guard opens DEV-10 to DEV-14 only if the tag exists, its commit holds the frozen file, `code_commit` is filled in, is an ancestor of the tag and the tag adds no code change after it, and no file of `lpcstudy`, `tools/rq5_*`, the frozen file or the NGRC structure draft differs from the tag (P2). The `frozen=` argument of `resolve_seed` is removed. `python -m lpcstudy --seed-id DEV-1x` is refused until the freeze holds (R17, the trivial part; `tools/lm_doubling.py` and a registry `reserved` status are left to the owner). `code_commit` is the code commit the frozen file was built from and committed on top of.
- **(j) Missing models (R6).** At stage `heldout` a missing models or categories file raises; "no trained model" remains only for a system absent from an existing file.
- **(k) D = 10 (R10).** The D = 10 sensitivity of rossler_hyper is the variant `D10` of the T5a core cell and of the base T5c pair cells ((1 %, 1e4), (1 %, 1e5), (2 %, 1e4)), run by the driver at preset `rq5hd` (a second study per seed), with the `hyper10` NGRC structure. They are in the held-out manifests and the variation table (row `higher_dim=rossler_hyper_D10`, T5a and T5c).
- **(l) Pairing of the recalibration rows (R11, B3).** In T5b and T5e the R = 200 and the R = 0 runs both evaluate the test states after the first 200 and resample over all 4000 states, so that those 200 states have zero weight and the resamples align with the base. *Reason:* the earlier rows resampled 3800 states, and the paired difference compared resampled state k with state k + 200. The recalibration states are the evaluated seed's earliest 200 **test** states (R15): intervention labels exist only on test states.
- **(m) Costs (R13, N6).** The T5e costs are the DEV-1 meta values measured on the GPU driver, stored as `policy.COSTS` per system and used by `policy.run` at held-out and by the T5f T5e rows. A CPU re-measurement is not made; only the cost-weighted secondary depends on them.
- **(n) T5f T5a rows (R25).** T5a variation rows recompute Q per held-out seed from the stored errors (`t5a_variation`); T5a's S1, S3 and S4 outputs are not reread. AM-20's wording "reads S1/S3/S4 outputs" is replaced by this.
- **(o) RNG labels (R12, N5).** T5e resamples with its own labels (`"rq5", "t5e", "boot"`) instead of T5d's. All labels and the pooled stream seed id are listed in `rng`.
- **(p) Small fixes.** T5f intervals use `statistics.percentile_interval` and a guard on non-finite resamples (N3); the T5f averages record their system sets and a differing set reads "undetermined" (N8, R24 in part); the persistence analysis catches only missing-input errors (R23); held-out seeds must have equal numbers of test states and never-predicted classes are counted per model (N4); the label-instability result on DEV-1 to DEV-4 (no system flagged) is recorded in the frozen thresholds (R21).
- **Deferred (reported to the owner, not done here):** R14 (T5b cross-system rows against AM-39), R19 (spec check partly against its own literals), R22 (disclosure wording), R24 (per-seed class minimum in T5f T5b rows), N2, N9 to N11.

## AM-44 (2026-11-21): T5f fix, second code reference, one restart

Originals of AM-2 and AM-22 are kept unchanged; AM-44 adds to them.

- **Exception to AM-2.** The first t5f attempt (2026-11-21, start and error in `heldout/stages.jsonl`, commit 563b877) ended with `ValueError` in `diagnosis.distinct_states` for the T5b row `noise=0.005`, Rössler. One agent printed `heldout/t5f/t5b/DEV-10/base/primary.json` during the investigation, so the AM-2 clause "a crash before any output is read is restarted from scratch" does not apply as written. The owner accepts an explicit exception (ledger note seq 72). The values in that file were not used, compared or recorded. The fix and its expected outcome were fixed before that print and depend only on DEV-1 to DEV-4 data: AM-22 states "the same guard applies to Rössler at 0.5 % in T5f", and the pooled DEV-1 to DEV-4 training pool of Rössler at noise 0.005, theta 0.2 has 0 failed origins (0, 0, 0, 0 per seed; `t5f-failure-cause.md`, reproduced in `t5f-audit.md`). The fresh agent that does the restart printed no held-out T5f content. Every T5f table carries "produced after a post-freeze code fix and one restart (AM-44); one partial output had been read".
- **The fix.** `diagnosis.distinct_states` returns zero counts for every class when `state_index` is empty; the old body is unchanged for non-empty input (unit test: identical to the frozen body on non-empty input; empty input gives zeros and `train_system` reports not estimable, which `variation._t5b_system` maps to "not estimable (class count)"). `tools/rq5_label_report.py` calls the same function and needs no edit.
- **Allowed files** (everything else in `CODE_PATHS` stays identical to `rq5-freeze`): `lpcstudy/rq5/diagnosis.py` (`distinct_states`), `lpcstudy/rq5/guard.py` (second tag, allowed-diff check), `tools/rq5_freeze_check.py` (P2 and P3), `tools/rq5_heldout.py` (`execute` and `begin_stage` only: aborted outputs move before the empty-cache check), and the new `docs/agent/notes/rq5/rq5-frozen-2.json`. `rq5-frozen.json` stays byte-identical. The two report tools (`tools/rq5_report_*.py`, D17) are non-analysis and are excluded from P2 against the second tag.
- **One tag amended (AM-2 "one `rq5-freeze` tag").** Tag `rq5-freeze-2` is the code reference for new work only (the t5f restart). P2 compares the working tree with `rq5-freeze-2`, and requires that `git diff rq5-freeze rq5-freeze-2` over `CODE_PATHS` (report tools excluded) lists only the allowed files above (a pinned textual diff, no AST hash). `code_commit` of `rq5-frozen-2.json` is the fix commit; the tag adds no code after it. The finished stages stay as stored under `rq5-freeze` (their records carry 563b877, whose code equals `rq5-freeze`).
- **P3 "once" amended.** P3 accepts exactly one authorized restart of t5f (start, error, start, end). The authorization is `runs/dev/rq5/heldout/restart-authorization-t5f.json`, naming ledger note seq 72. The attempt count is the number of start records, so a refusal before the start record does not consume the attempt. `stages.jsonl` is written only by the tool.
- **Assurance.** SHA-256 manifest of every file of the finished held-out outputs (`heldout/{t5a,t5b,t5c,t5d,t5e,family}` and the five seed stores `DEV-10` to `DEV-14`, which hold the NGRC outputs and the per-seed `t5c_analysis.json`) written before the restart (`heldout/manifest-before.sha256`) and checked after; `pip freeze` equivalent and thread settings in `heldout/environment-before.txt`. Rehearsal: the full T5f stage logic (`persistence.analyze`) on DEV-2 then DEV-3 as evaluated seeds in a scratch copy with an empty cache, CPU, 4 threads. It exercises plumbing only (design seeds are in the training pool). It cannot exercise paths that depend on held-out data, for example the recalibration rows that add the evaluated seed's first 200 states to the Rössler pool (estimability needs 50 per class; very unlikely, not provable).
- **Outcomes declared before the restart.**
  1. If, after the restart, the hash manifest differs for any finished output: stop and report; the results of the finished stages stand as originally stored and T5f is closed.
  2. If t5f fails again: T5f is closed as not produced. No third freeze and no partial-row fallback.
  3. A refusal before the start record does not consume the single attempt; anything after the second start record does.
  4. If the E3-style comparison of the recomputed T5a rows with the aborted copies differs, the result is reported with the difference disclosed; no rerun.
  5. A rehearsal failure of a different shape than the known empty-pool error is reported to the owner; at most two same-shape fixes, and nothing outside an empty-or-missing-input guard.
- **Disclosures.** (a) The T5b and T5e model cache name omits the learner seed, so the models used for DEV-11 to DEV-14 are the ones trained with DEV-10's seed; this is accepted design, unchanged, and the results depend on the frozen seed order and the empty cache. (b) Base and variation T5b rows use different class sets per system (frozen design; R24 deferred); the T5f T5b table reports the class set of each row beside its reading.
- **Rehearsal result (2026-11-21, code commit 39e5383).** `persistence.analyze` on DEV-2 then DEV-3 in a scratch root with an empty cache, CPU, 4 threads: exit 0, 18031 s, cache 69 built and 69 hits, the Rössler noise 0.005 T5b row read "not estimable (class count)" (`undetermined` reading) on both seeds. Four rows were missing, as the existing missing-input path reports them: the `higher_dim=rossler_hyper_D10` rows of T5a and T5c on both seeds, because the design-seed stores hold no D10 cells (the held-out manifests do). No code change followed the rehearsal. Details: `rq5-frozen-2.json`.
