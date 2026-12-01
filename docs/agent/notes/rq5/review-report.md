# Review of `report.md` (RQ5-21, draft v1, commit 47f81e9)

Reviewer: `reviewer`, model `claude-opus-5-5`. Date 2026-11-21. Read only: no analysis was rerun, no test was run (no code change to test), and no file other than this one was written. Line numbers refer to `docs/agent/notes/rq5/report.md` at 47f81e9 unless another file is named. `tables.py` = `tools/rq5_report_tables.py` and `figures.py` = `tools/rq5_report_figures.py`.

**Verdict: changes required.** I found 8 accuracy errors (A1 to A8), 10 problems with completeness or labels (B1 to B10), 9 style problems (S1 to S9) and 6 code problems (C1 to C6): 33 findings in total. Every requested deviation is present (D1 to D17), and the T5f section fills nothing in. Before freeze, the owner should look at A1 (a mislabeled interval level), A6 (D9 is contradicted by the repository), A7 (freeze-log provenance) and B2 (the stored label names only DEV-10). B2 involves the label code in `family.py`, `t5a.py` and `diagnosis.py`. If that code is changed, the owner must review it before freeze. The report itself can only disclose B2.

## Spot-check record (read from stored files, no recomputation beyond lookup and rounding)

The following 64 values match the store. Each entry gives the reading and the file and key it was read from.

- **H5a** (`heldout/family/family_analysis.json` `h5a_systems`, and `heldout/t5a/t5a_analysis.json` `<s>.q`)
  - Q: Lorenz-63 2.516, Rössler 1.974, Chua 1.126.
  - U95: 3.648, 2.061, 2.101.
  - U97.5: 3.937, 2.077, 2.223.
  - p_s: 1.0, 1.0, 0.4644.
  - Seed t-bounds: 3.978, 2.145, 2.447.
  - Readings: "U95 not below 1.20 (provisional margin)" for all three systems.
  - MC errors: 0.0169, 1.1e-3, 7.9e-3.
  - `p_intersection_union`: 1.0.
- **Holm** (`family_analysis.json` `holm`)
  - p_a 1.0, p_b 0.019998, adjusted p_a 1.0, adjusted p_b 0.039996.
  - Levels 0.95 and 0.975.
  - `h5a_holds`, `h5b_holds`, `h5a_unadjusted`, `h5b_unadjusted` and `h5b_inconclusive` are all False.
- **H5b** (`family_analysis.json` `h5b`, `heldout/t5b/t5b_analysis.json`)
  - dF1_avg 0.01339, lower 95% 0.002736, lower 97.5% 0.000540, reading "does not meet".
  - Refit range 0.01837 to 0.02554 (four values match T11).
  - Block 20 and 40 lower bounds and p values match; `disagrees` False; failed resamples 0.
  - Per-system dF1: 0.01899 (Lorenz-63) and 0.00779 (Chua). Macro-F1: 0.785 and 0.766, 0.812 and 0.804.
  - Distinct states: A 3389, B 380, C 100, D 1727; A 1657, B 29, C 3, D 2320. Dropped: B 45, C 4.
- **Q_s per seed:** all 25 values in T7 match `q_seed`. The block-20 and block-40 U95 and p match `sensitivity.blocks`.
- **T5d** (`heldout/t5d/t5d_analysis.json`)
  - Fidelity: 0.885, 0.642, 0.863. Deletion rate: 0.9955, 0.88475, 0.93175.
  - Exclusions: 0, 1, 108. Ties: 0, 461, 273.
  - Stability min pairwise: 0.738, 0.632, -0.258. Mean pairwise: 0.884, 0.825, 0.457.
  - Kendall W: 0.838, 0.795, 0.540. `stable` False for all three systems.
  - B1: 0.171, 0.147 "consistent". B2 Lorenz-63: 0.053 "inconclusive".
  - B4 agreement 0.518, majority 0.918, n 7450. B5 CP: 0.424, 0.077.
  - Gates: CP on 3462 / off 2101 and on 1660 / off 2349; PLP on 31 / off 3341 for Chua.
- **T5e** (`heldout/t5e/t5e_analysis.json`)
  - Reductions at budget 0.25: 0.243 / 0.340 / 0.472 / 0.0509; 0.0087 / 0.0057 / 0.070 / 0.0015; 0.083 / 0.101 / 0.224 / 0.0186.
  - Readings: "empirical better", "LPC policy better", "not resolved"; average "empirical better".
  - LPC minus empirical intervals: [-0.128, -0.066], [0.00099, 0.0051], [-0.056, 0.016]; average [-0.053, -0.022].
  - Cost-weighted budget binds in 23 of 45 cases. Chua beta 0.25: empirical gain 6.79e-4, binding on 3 of 5 seeds.
- **T5c** (`DEV-1n/t5c_analysis.json`, `heldout/t5c/t5c_consistency.json`)
  - All six consistency rows (counts, `consistent`, modal wording) match.
  - B1 fires (all states): 3 of 5 (Lorenz-63 noise), 1 of 5 (Chua library), 5 of 5 (Chua noise). `b1_unreliable`: 4 of 5 and 3 of 5.
  - Direction-accuracy seed means: all 18 match. Switch F1 oracle range 0.082 to 0.241. Switches 114 to 164.
  - MAE and MSE ranges: all 12 match.
- **Counters**
  - NGRC clipped / non-finite totals: Lorenz-63 77 / 1731, Chua 119 / 5182, and the per-seed alphas for Lorenz-63 and Chua.
  - Stage wall times: all 12 match (`heldout/stages.jsonl`, 24 records).
  - Overflow warnings: 6, 3, 5, 5.
  - Guarded T5c rows: 1, 5 and 3.
- **T0**
  - Tag commit 4ab22860...: dated 2026-11-17.
  - SHA-256 of the frozen file: ccdd6607...
  - Frozen file: `code_commit` and `fixed_on` 2026-11-15 match, as do the four model-digest prefixes and the thresholds (1.2, 0.05, 0.01, 50, 0.4, 2).
  - Freeze checks: spec, P1 and P2 pass in every `freeze-after-*.log`.
- **T3 and T4**
  - T3 structures, feature counts and selection losses match `rq5-10-ngrc-tuning.md`.
  - T4 values (2027 / 371 / 1195, 8.6%, 0.586, 6.4e-13) match the RQ5-11 notes.
  - Design-seed table: Q 2.22 / 1.98 / 1.51, U95 3.16 / 2.07 / 1.91, stability minima and T5e pairs match `rq5-15`.
- **Figures:** F2 Q(30) and F6 counts (C row: 78 of 175 as B) match the stores. The F1 and F2 band level is two-sided 95% (`t5a.horizon_curves` default `level=0.95`).

The following values do **not** match the store or are mislabeled: A1 to A5 and A8 below.

Labels and verdict words: no verdict word is used beyond the stored readings ("meets", "does not meet", "U95 not below 1.20 (provisional margin)" and the T5c and T5e wordings). However, the per-table and per-figure label that the outline requires is missing (B1). The stored label text also differs from the one the report quotes (B2).

## A. Accuracy (rank order)

### A1. T9 interval level is mislabeled: the stored per-system interval is two-sided 90%, not 95% (lines 165, 235, 242; `tables.py:163`, `tables.py:165-166`)

`h5b.by_system.<s>.lower_95/upper_95` are computed as `percentile_interval(delta_by_system[n], 0.90)` (`lpcstudy/rq5/diagnosis.py:515-516`). The docstring says "5 % lower bound and 95 % upper bound" (`diagnosis.py:432`). Together these form a two-sided 90% interval. The report calls it "two-sided 95%". Chua's interval excludes zero at 90%. Whether it does so at 95% is not stored.

- Line 235, the header (via `tables.py:163`): replace `dF1 two-sided 95% interval (system level)` with `dF1 5% and 95% bounds (two-sided 90%, system level)`.
- Line 242 (via `tables.py:165-166`): replace `Per-system intervals are the stored \`by_system\` lower and upper 95% values.` with `Per-system intervals are the stored \`by_system\` 5% lower and 95% upper bounds, a two-sided 90% interval.`
- Line 165: replace `The Lorenz-63 system-level interval [-0.0015, 0.0396] includes zero.` with `The Lorenz-63 system-level two-sided 90% interval [-0.0015, 0.0396] includes zero.`

### A2. The Chua Q band at 1 LT is wrong (line 216)

The stored `t5a_supporting.json` `systems.chua.S1.q_lower[29]` = 0.612 and `q_upper[29]` = 2.213. The value 3.92 is Lorenz-63's upper bound (3.917).

Replace `In Chua the band at 1 LT is wide (0.61 to 3.92 two-sided)` with `In Chua the band at 1 LT is wide (0.61 to 2.21, two-sided 95%)`.

### A3. Regret sentence contradicts its own numbers (line 362)

The sentence says "above 0.28 for both policies in every system", but the empirical policy's regret in Lorenz-63 is 0.279.

Replace `Regret against the oracle is above 0.28 for both policies in every system (0.485 LPC and 0.279 empirical in Lorenz-63; above 0.87 in Rössler).` with `Regret against the oracle is at least 0.27 for both policies in every system (LPC and empirical: Lorenz-63 0.485 and 0.279; Rössler 0.876 and 0.918; Chua 0.630 and 0.546).`

### A4. MAE and MSE ratio summary is wrong (line 404)

The per-seed MAE ratios above 1.03 are:
- Rössler library DEV-13: 1.059;
- Chua library DEV-13: 1.052;
- Chua noise DEV-13: 1.035;
- Lorenz-63 noise DEV-11: 1.031.

That is four rows, not one. The library-row MSE ratios are 1.069 to 1.133, not "about 1.10 to 1.13" (Rössler 1.076, Chua 1.069).

Replace the first two sentences of line 404 with: `The per-seed MAE ratio lies between 0.97 and 1.06. It is above 1.03 on four seed rows: Rössler library DEV-13 (1.059, "LPC better, size undetermined"), Chua library DEV-13 (1.052, "undetermined"), Chua noise DEV-13 (1.035, "undetermined") and Lorenz-63 noise DEV-11 (1.031, "LPC better, size undetermined"). The MSE ratio is 1.07 to 1.13 for library rows and 0.92 to 1.02 for noise rows.`

### A5. Line 3 claims no rule changed after a result, which contradicts D4, D5 and T22

D5 (the B4 divisor was chosen after the failure), T22 item (1) (the T5e defect was fixed after a development result) and `rq5-10-ngrc-tuning.md` line 12 (screen settings were changed during the run) all record changes made after a development result.

Replace `No threshold, margin, grid or rule was changed after a result.` with `No threshold, margin, grid or rule was changed after a held-out result. Changes made at the development stage after a development result are listed in T22 and in deviations D4 and D5.`

### A6. D9 is contradicted by the repository (line 501; line 641)

`ROADMAP.md` at HEAD (47f81e9) and on `develop` (cef0176) contains no "RQ5" or "Central Fair" text. The last commit that touches it is b1544e0 (phase J). No branch has an RQ5 change to it.

Replace the D9 "What happened" cell with `The session record says ROADMAP.md was changed for the RQ5 campaign. No committed ROADMAP.md on this branch (47f81e9) or on develop (cef0176) mentions RQ5; the change is not traced. Owner to confirm or withdraw.` Change line 641 to match.

### A7. Freeze-log provenance is incomplete (line 43; D12 at line 504)

`logs/freeze-after-ngrc-DEV-11.log` has mtime 2026-11-20 19:27, the same minute as `logs/aborted-1/ngrc-DEV-11-REFUSED-rerun-by-my-mistake.log`. The stage ended 2026-11-19 20:06 (`stages.jsonl`), so the check written at the end of the stage was overwritten by the refused rerun. In addition, the following logs record P3 failing and are not mentioned:
- `logs/freeze-recheck-after-ngrc-DEV-10-11.log` (2026-11-19 20:11): "stage ngrc:DEV-12 has a start and no end", while ngrc:DEV-12 was running;
- the three logs in `logs/aborted-1/`.

Replace the T0 line 43 value with: `spec, P1 and P2 pass in every log, including after t5f. P3 passes after every finished stage and fails after t5f ("stage t5f has a start and no end"). P3 also fails in \`freeze-recheck-after-ngrc-DEV-10-11.log\` (ngrc:DEV-12 was running) and in the three logs of \`logs/aborted-1/\` (the attempts of D10). \`freeze-after-ngrc-DEV-11.log\` was rewritten on 2026-11-20 by the refused rerun of D12; the check written at that stage's end on 2026-11-19 was not kept.`

Append to D12: ` The same refused rerun rewrote \`logs/freeze-after-ngrc-DEV-11.log\` (mtime 2026-11-20 19:27); the closest check written at the time is \`freeze-recheck-after-ngrc-DEV-10-11.log\` (2026-11-19 20:11; spec, P1, P2 pass).`

### A8. D10 duration and cause, and the count of aborted attempts (line 502; line 613)

`logs/aborted-1/status.txt` shows ngrc:DEV-10 running from 11:12:39 to 11:12:44, which is 5 s. `RESTART-NOTE.md` also says "after 5 s". The t5b and t5c attempts did not run: both logs read `stopped: freeze checks fail: ['P3']`.

- Line 502: replace `stopped after about 2 s` with `stopped after about 5 s`. Replace `The chain also made t5b and t5c attempts that exited 1 within about 2 s; their logs are in \`logs/aborted-1/\`.` with `The chain then started t5b and t5c; the freeze gate refused both before any analysis ran ("stopped: freeze checks fail: ['P3']"), each within about 2 s. Their logs and markers are in \`logs/aborted-1/\`.`
- Line 613: replace `**Aborted runs:** one (ngrc:DEV-10, D10); the stage log of the aborted attempt is kept.` with `**Aborted attempts:** three (D10): ngrc:DEV-10, which started and stopped on the context-digest check, and t5b and t5c, which the freeze gate refused before they ran. The stage log of the ngrc:DEV-10 attempt is kept.`

## B. Completeness, labels and unsupported interpretation

### B1. The per-table and per-figure label required by the outline is missing (outline line 3; GEN blocks; `figures.py:55`)

`report-outline.md` requires that "Every table and figure carries `contribution.LABEL` and 'provisional thresholds'". Only line 3 and the T2, T3, T4 and design-seed sections carry a label. T0, T1, T5 to T22 and all captions carry none. The figure stamp reads "DEVELOPMENT, provisional thresholds (...)" and leaves out the `contribution.LABEL` text "exploratory, not a hypothesis test".

Fixes:
- In `tables.py`, append to every block's source paragraph: `Label: DEVELOPMENT (DEV-10 to DEV-14): exploratory, not a hypothesis test; provisional thresholds.` For the T11 design-seed table, use `DEVELOPMENT (DEV-1 to DEV-4)`.
- Add the same line under the hand tables T0, T1, T18 (empty), T20 and T22.
- In `figures.py:55`, set `LABEL = contribution.LABEL.format(seed_id="DEV-10 to DEV-14") + "; provisional thresholds"`, importing `from lpcstudy import contribution`.

### B2. The stored label names only DEV-10 for pooled analyses (line 3)

The `label` field of `t5a_analysis.json`, `t5b_analysis.json`, `t5d_analysis.json` and `t5e_analysis.json` reads `DEVELOPMENT (DEV-10): exploratory, not a hypothesis test; provisional thresholds`, although each analysis pools DEV-10 to DEV-14. The report says stored readings are quoted in stored words, but it uses "DEV-10 to DEV-14" without saying so.

Add to line 3: `The stored \`label\` field of the pooled held-out analyses reads "DEVELOPMENT (DEV-10): ..." although each pools DEV-10 to DEV-14; this report writes "DEV-10 to DEV-14". The stored files are not changed.` List the same item under "Items not traced to a file and key". A code fix would touch the label code in `family.py:141`, `diagnosis.py:60` and `t5a.py:62`, so it needs owner review before freeze.

### B3. Line 166 states an untested cause as fact, and it favors the result

Replace line 166 with: `AM-27 estimated SD(dF1_avg) at about 0.035 at the class minimum, so that the lower bound would be positive only if dF1_avg were about 0.06 or more. Here the lower bound is positive at dF1_avg = 0.0134. The held-out classes of Lorenz-63 and of Chua A and D are far above the minimum, which may explain the narrower interval; this was not checked.`

### B4. Line 293 leaves out the Lorenz-63 sign change and makes an interpretive claim

The macro-F1 values quoted (0.80 and 0.55 to 0.58) are not in T11. Without the residual block, dF1 is negative in Lorenz-63 (-0.0255) and larger in Chua (+0.0372). The phrase "carry most of the signal" is an interpretation.

Replace the second sentence with: `Without the residual block, macro-F1 falls from 0.77 to 0.80 to 0.54 to 0.58 for both models (stored \`systems.<s>.f1_lpc\` and \`f1_emp\` in \`t5b_secondary.json\`). dF1 turns negative in Lorenz-63 (-0.0255) and rises in Chua (+0.0372).`

### B5. Core replacements and their per-system attribution are missing from the counter reading (line 550; line 615)

On the core systems, the driver counters include 104 `invariant_mean_replacements` and 104 `nu_replacements`, all in Rössler. Of the Levenberg-Marquardt events, Rössler has 430 of 435 non-finite costs in the draw counters, 2323 of 2332 in the G2 condition, and all 104 and 44 non-finite Jacobians. Lorenz-63 has 5 and 9 non-finite costs. Chua has none.

- Replace the second and third sentences of line 550 with: `On the three core systems the driver clipped no error entry. It replaced 104 invariant means and 104 nu values, all in Rössler. Levenberg-Marquardt non-finite costs (435 in the draw counters, 2332 in the G2 condition) and non-finite Jacobians (104 and 44) are rejected by the algorithm and counted. Rössler has 430, 2323, 104 and 44 of them; Lorenz-63 has 5, 9, 0 and 0; Chua has none.`
- At line 615 add: `The T5c rows also record 2 PLP error clips and 947 invariant-mean and 947 nu replacements (T21C table).`

### B6. Statements about Q(h) do not match S1 (line 216)

The stored Rössler Q(h) between steps 15 and 60 (0.5 to 2 LT) ranges from 1.53 to 2.14, not "near 1.8 to 2.0". It first falls below 1 at step 95 (3.2 LT). For Chua, the last Q(h) ≥ 1 is at step 66 (2.2 LT).

Replace `In Rössler Q(h) lies near 1.8 to 2.0 between 0.5 and 2 LT and drops below 1 after about 3 LT.` with `In Rössler Q(h) lies between 1.53 and 2.14 from 0.5 to 2 LT and first falls below 1 at step 95 (3.2 LT).` Replace `Q(h) falls below 1 after about 2 LT` with `Q(h) is below 1 from step 67 (2.2 LT) on`.

The NGRC median at Rössler 0.5% noise is stored as `nan`. `SurvivalCurve.median` returns that value when the Kaplan-Meier curve does not fall to 0.5 within the 120-step horizon (`lpcstudy/statistics.py:60-66`). Replace `is stored as \`nan\`` with `is stored as \`nan\` (the Kaplan-Meier curve stays above 0.5 to the 120-step horizon, so the median exceeds 120 steps)`.

### B7. F3 and the median readings use the secondary row (line 206; line 216; `figures.py:126`)

`t5a.vpt_summary` names the `realized` row (horizon against the noisy observation) as primary and `clean` as secondary (`lpcstudy/rq5/t5a.py:472-474`). This matches the CLAUDE.md convention: "horizons against the noisy observation". F3 and the medians use `clean` and do not say that it is the secondary row. The values differ only slightly (Rössler A5 median 97 realized against 98 clean).

Either:
- (preferred) change `["S2"]["clean"]` to `["S2"]["realized"]` at `figures.py:126` and quote realized medians (Lorenz-63 69 against 94; Rössler 97 against 114; Chua 85 against 94); or
- keep `clean` and change the F3 caption to `Restricted mean valid prediction time to 4 LT against noise (secondary row, scored against the noise-free truth); library 1e4; theta 0.2 (0.3 at 5% noise).`

### B8. T13 omits the stored B3 readings (line 320, line 323; `tables.py:279-280`)

Each `b3.<item>` stores `modification` ("present" or "absent"). The values are:
- Lorenz-63: b1_by_I present, b1_by_N absent, b2_by_I present, b2_by_N absent;
- Chua: b1_by_I absent, b1_by_N absent.

The table shows only point values. Change `tables.py:279` so that it renders `f"{k}: {g(f['b3'][k]['point'])} [{g(f['b3'][k]['ci_95'][0])}, {g(f['b3'][k]['ci_95'][1])}] {f['b3'][k]['modification']}"`, and change the header to `B3 (point [95%], stored modification reading)`.

### B9. Readings that weigh against LPC are left out of the T16 and T17 narrative (line 404, line 421)

- The only "empirical better" MAE wording (Rössler noise, 2 of 5 seeds) is not mentioned. Append to line 404: `The wording "empirical better" occurs only in Rössler noise (2 of 5 seeds).`
- Line 421, noise rows: the seed means span 0.543 to 0.648, not 0.55 to 0.64. Replace the second sentence with: `For noise rows the seed means lie between 0.54 and 0.65. The LPC model is below the empirical model in Lorenz-63 (0.616 against 0.637; "no difference shown" on 5 of 5 seeds), above it in Rössler (0.616 against 0.543; "LPC higher" on 3 of 5) and close to it in Chua (0.648 against 0.624; "LPC higher" on 1 of 5).`

### B10. Smaller completeness and precision items

- **Line 362:** replace `About 34% to 45% of origins have a negative effect under every policy except the oracle (0).` with `Under the LPC and empirical policies, 34% to 45% of origins have a negative effect (stored \`negative_share\`); under the oracle, none.` Replace `where all reductions are below 0.01` with `where the LPC and empirical reductions are below 0.01`.
- **Line 268:** replace `(largest gain in D, +0.030, and C, +0.032)` with `(largest gains in C, +0.032, and D, +0.030)`.
- **Line 387:** AM-35 says "B1 may fire for one system". Replace `The plan expected B1 to fire for one system; it fires for two.` with `AM-35 stated that B1 may fire for one system; at held-out it fires for two (Lorenz-63 and Chua).`
- **Line 194:** the comparison is missing. Replace `Replacing them raises NGRC's loss and so lowers Q.` with `Compared with dropping these entries, replacing them by the clip raises NGRC's loss and so lowers Q.`
- **Line 193, rossler_hyper:** add at the reading itself: `The driver counters for rossler_hyper (D = 7 and 10 together) include 794,660 non-finite error entries replaced by the clip and 167,334 condition-0 PLP entries that differ from the stored baseline (T21); the rows are read with that caveat.`
- **Line 453, T19:** `rq5-09-hyperchaos-gate.md:45` says "do not quote lambda_1 beyond two digits". Replace `lambda_1 0.112205, lambda_2 0.021676, lambda_3 -1.3e-5, lambda_4 -25.0445, D_KY 3.0053` with `lambda_1 about 0.11, lambda_2 about 0.022, lambda_3 about 0, lambda_4 about -25.0, D_KY about 3.0`.
- **D6, line 498, source cell:** the drawing is recorded in a file. Replace with: `\`seeds/development_seeds.json\` (registry note: drawn 2026-11-15 with \`secrets.randbits(62)\`); \`docs/agent/governance/ledger.jsonl\` has no registration entry (its only DEV-10 to DEV-14 entry is seq 70).` Change line 641 to match.
- **D11, line 503:** append `No ledger entry records this approval.` (CLAUDE.md: the main session records approved statements in the ledger.)
- **T11 row "c. binary PLP-responsive" (line 279):** replace `nan | nan` with `not estimable | n/a`. The fix is in `tables.py:208-210`, which should map a `nan` average to "not estimable".
- **T5 header (`tables.py:549`, line 121):** replace `Origins dropped (class below the minimum)` with `Origins dropped (class not among the training-pool categories)`. Chua B and C were excluded on DEV-1 to DEV-4 (AM-43c), not at held-out.
- **Line 75, T2:** the moment rerun (`rq5-02-reproduction.md:20`) gives E_C groups 1 against the reference at 0.22 of the bound. Add `(per-state rerun on Lorenz-63: max 0.22)` after `max 0.09 of the bound`.

## S. Writing style, terms and captions

### S1. British spelling (line 57)

Replace `neighbours` with `neighbors`.

### S2. Digit grouping is not American (lines 38, 104, 479, 550, 615; `tables.py:466`)

Replace `10 000` with `10,000`, `16 000` with `16,000`, `794 660` with `794,660`, `19 249` with `19,249`, `167 334` with `167,334` and `59 912` with `59,912`. In `tables.py:466`, replace `960000 entries` with `960,000 entries`.

### S3. Terms used before they are defined, and symbols with more than one meaning

The term list covers LPC, CP, PLP, A5, NGRC, NMSE, Q, U95, origin, theta, dF1 and Holm. It does not cover terms used later.

Add to "Terms used" after line 20:

```
- **sigma_x**: standard deviation of the clean observable; noise levels and the 10 sigma_x clip are fractions or multiples of it.
- **p_s, p_a, p_b**: p_s is the one-sided bootstrap p value of Q < 1.20 for one system; p_a is the intersection-union p over the three core systems (H5a); p_b is the bootstrap p value of dF1_avg <= 0 (H5b). **U97.5** is the upper one-sided 97.5% bound. **Q_s** is Q on one seed. **Seed t-bound** is the upper bound from a t interval over the five Q_s. **MC error** is the Monte Carlo error of a bootstrap bound.
- **AM-n**: amendment n in `plan-master.md`. **P1 to P3**: the freeze checks (P1 tag precedes outputs; P2 no code change since the tag; P3 each stage runs once).
- **V1 to V7**: the intervention validation checks of T4 (V4: at least 10% of failed origins gain at least 5%). **F2-30, G1, G2, G3**: candidate PLP actions (G2: multi-start fit from the latent states of the 8 nearest library neighbors).
- **NGRC checks B1 to B4** (T3), the **T5c guard B1** (T15) and the **T5d checks B1 to B5** (T13) are unrelated; each is named with its table.
- **rossler_hyper**: the hyperchaotic Rössler system, reconstructed with embedding dimension D = 7 (chosen) or D = 10. "D" alone otherwise means response category D; D1 to D17 are deviations.
- **dw\***: change of the oracle blend weight between the two conditions of T5c; **SE_J**: jackknife standard error of w*.
- **phi**: interventional Shapley value of one LPC in the allocator; **fidelity**: mean Spearman correlation between |phi| and the measured response; **deletion rate**: share of origins where deleting the top-ranked LPC changes the allocation more than deleting the lowest; **Kendall W**: agreement of LPC rankings across seeds.
- **Reduction**: mean relative reduction of the 30-step window loss when the chosen origins are enhanced; **negative share**: share of enhanced origins made worse; **regret**: shortfall relative to the oracle; **beta**: cost-weighted budget; **LP bound**: the best gain any policy can reach under that budget.
- **Valid prediction time**: first step at which the error leaves theta; **RMST**: its restricted mean to 4 LT (Kaplan-Meier).
- **Macro-F1**: mean of the per-class F1 over the system's categories.
```

The author must check each definition against the code before keeping it. I took the wording from the module docstrings and the plan, not from a separate source.

### S4. Count notation

The tables write `x5` and `x1` (T16, T17). Add to the T16 note (`tables.py:381`): `"x n" means on n of the 5 seeds.`

### S5. F3 caption (line 206)

It uses the jargon "clean-truth row" and omits the library size and the restriction. See B7 for the replacement text. Also fix the overprinted tick labels (C5).

### S6. F8 caption (line 366)

The loss is not named. Replace it with: `**F8.** Mean relative reduction of the 30-step window loss against the action budget (share of origins enhanced) for the LPC and empirical policies, the oracle and random action; five seeds pooled.`

### S7. F9 caption (line 425)

The state set and the modifications are not named. Replace it with: `**F9 (substitute).** Direction accuracy at 1 LT over states with |dw*| >= 0.10, per model, for the library and noise modifications; one point per seed.`

### S8. Figure legends and labels (`figures.py`)

- Lines 99 and 100: replace `label="1.20"` with `label="margin 1.20"` and `label="1"` with `label="Q = 1"`.
- Line 271: map model keys to display names, `{"constant": "constant model", "empirical": "empirical model", "lpc": "LPC model", "oracle": "oracle"}`.
- Line 272: replace `"noise 1 to 2 %"` with `"noise 1% to 2%"`.

All other captions (F1, F2, F4, F5, F6, F7) are short and descriptive, and none is narrative.

### S9. Order of systems in the design-seed table (lines 632, 633)

These two rows use Lorenz-63 / Chua / Rössler, while every other row uses Lorenz-63 / Rössler / Chua.

- Line 632: replace with `| T5d allocator stability, min pairwise (Lorenz-63 / Rössler / Chua) | 0.600 / 0.632 / 0.632 | 0.738 / 0.632 / -0.258 |`.
- Line 633: replace with `| T5e LPC / empirical reduction at 0.25 (Lorenz-63 / Rössler / Chua) | 0.313 / 0.382; 0.012 / 0.007; 0.082 / 0.069 | 0.243 / 0.340; 0.009 / 0.006; 0.083 / 0.101 |`.

No other AI-writing patterns of note: the prose is plain. Bold is used heavily, and fragments such as "Seed means (5 seeds, horizon 30 steps)." could be full sentences, but neither changes the meaning.

## C. Code style of the report tools (CLAUDE.md conventions)

### C1. Generated text that is hard-coded rather than read from the store

Several strings in the generated tables are typed in rather than read from the store:
- `tables.py:88`: the block-5 row has `"False", "0"` for disagrees and failed resamples.
- `tables.py:255`: `"(Chua 108, Rössler 1, Lorenz-63 0)"`.
- `tables.py:412`: "The minimum switch count of 20 is met on every row" is asserted, never checked.
- `tables.py:451`: `"(45 per seed)"`.
- `tables.py:466`: `960000`.
- `tables.py:508`: `"(1 system)"`.
- `tables.py:518`: `"24 records"`.
- `tables.py:348`, `tables.py:403-404`: a literal `5` and `/ 5`.

Fix:
- Compute each value. For line 412, use `assert`/`raise` on `min(sw) >= frozen["t5c"]["min_switches"]` and print the computed minimum.
- Replace `5` with `len(SEEDS)`.
- For the block-5 row, use `b["bound_p_disagree"]` and write "not stored" for failed resamples.

### C2. A missing block is skipped with exit 0 (`tables.py:567-569`)

This is silent handling (PRIME.4). Collect the missing names and `return 1` after printing them.

### C3. Names are not descriptive

The rule is descriptive names of at most three words. These names break it:
- `g`, `table`, `one`, `walk` and `load` (a duplicate of `figs._load`);
- the table builders `t5` ... `t21c`;
- many one- or two-letter locals: `a`, `b`, `d`, `e`, `f`, `h`, `ho`, `hb`, `sm`, `av`, `cw`, `tb`, `gd`, `rd`, `sw`, `mn`, `dirr`, `swf`, `allp`, `ctr`, `notest`, `z`, `s1`.

Suggested renames:
- `g` to `format_number`, `table` to `markdown_table`, `one` to `format_check`, `walk` to `collect_not_estimable`;
- `t6` to `family_table`, and similarly for the other builders, keeping the key in `BUILDERS`;
- `allp` to `t5c_by_seed`, `ctr` to `t5c_counters`, `notest` to `not_estimable`.

### C4. Docstrings are missing or not NumPy-style

- No docstring: `load`, `table`, `t5` to `t21`, `main` (tables); `_load`, `_stamp`, `_save`, `_style`, `main` (figures).
- One-line, not NumPy-style: `g`, `t21c`, `fig_horizon`, `fig_sweeps`, `stored_predictions`, `class_table`, `fig_confusion`, `fig_t5d`, `fig_budget`, `fig_direction`.

Add Parameters and Returns sections. Each builder's docstring should name its source file and keys.

### C5. Type annotations, and two figure defects

- **Annotations:**
  - `g(x: float, ...)` accepts `None`; annotate it `float | None`.
  - `one(k)` should be `one(key: str) -> str`.
  - `walk(o, path)` should be `walk(node: object, path: str) -> None`.
  - Bare `-> dict` (`_load`, `load`, `class_table`) should be `dict[str, Any]`.
- **Overprinted tick labels:** F3 and F4 show overprinted minor tick labels on the log noise axis (for example "6 × 10^-1" over "0.5", and "3 × 10^0" and "4 × 10^0" near 5). After `set_xscale("log")` at `figures.py:129` and `figures.py:149`, add `ax.xaxis.set_minor_formatter(matplotlib.ticker.NullFormatter())`. For F4, also set the major ticks to `[0.5, 1, 2, 5]` with plain labels.
- **Import:** move the function-level import `from matplotlib.ticker import ScalarFormatter` (`figures.py:109`) to the top of the file.
- **Division by zero:** `fig_confusion` divides by row sums without a guard (`figures.py:199`). A class with no origins would give nan without notice. Raise if any row sum is 0.

### C6. Precision of formatted numbers

These choices are inconsistent:
- `tables.py:64` formats the MC error with 2 digits, so Lorenz-63 0.0169 prints as "0.02" while Chua prints as "7.9e-03".
- `tables.py:298` prints the Rössler upper bound 0.00511 as "0.005".

Use significant-digit formatting, for example `f"{x:.2g}"` for MC errors and `f"{x:.3g}"` for interval ends.

float64 is kept throughout: `dtype=float`, and the JSON floats are Python floats. Neither tool draws random numbers.

## Owner checkpoint

- B2: changing the stored label touches verdict and statistics code (`family.py`, `diagnosis.py`, `t5a.py`). That change needs owner review before freeze. A disclosure in the report text alone does not.
- A6 and D11 involve owner approvals and the ledger. Only the owner can confirm them.
- D17 interacts with the pending T5f decision. Because `tools/rq5_*` is inside the P2 glob (`lpcstudy/rq5/guard.py:27`), any further held-out stage under `rq5-freeze` would fail P2 while these tools exist. Add this to the pending decision at line 435: `A rerun under a new tag would include the report tools in that tag; under \`rq5-freeze\` P2 now fails because of D17.`
