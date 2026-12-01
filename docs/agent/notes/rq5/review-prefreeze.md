# RQ5 pre-freeze review

## Review

- **Reviewer:** `reviewer`, claude-opus-5-5, 2026-11-17.
- **Scope:** branch `wu/rq5-central-fair` at 0955f03 (HEAD d1b7da7 adds only the network log). Read: `rq5-frozen.json`, `plan-master.md` (AM-1 to AM-42, AM-41b), `plan-t5cf.md` §3 and §5, `plan-t5bde.md` §§4 and 8, `rq5-17-frozen-spec-notes.md`, `rq5-12-label-report.json`, `lpcstudy/rq5/{guard,spec,sweep,variation,persistence,t5a,diagnosis,family,policy,explain,shift,ngrc_stage,driver,t5b_train,t5b_secondary}.py`, `tools/rq5_{freeze_check,driver,dev_analysis,label_report}.py`, `tests/unit/test_rq5_{guard,variation}.py`, and the PDF (read only, not committed).
- **Not done:** no run on DEV-10 to DEV-14, no tag, no code edits. Nothing exists under `runs/` for DEV-10 to DEV-14, and no `rq5*` tag exists.
- **Tests:** none run. Nothing in `lpcstudy/` or `tools/` changed after the developer's blast-radius run at 0955f03 (`rq5-17-frozen-spec-notes.md`: "13 files, 126 passed"). A rerun without a code change is barred by `test-discipline.md`. Every finding below comes from reading the code.
- **Owner checkpoint:** this change **needs owner review before freeze**. 0955f03 touches statistics code (`t5a.py`, `diagnosis.py`, `policy.py`, and the new bootstrap contrasts in `variation.py` and `persistence.py`). Several fixes below touch seed and freeze code (`guard.py`, `tools/rq5_freeze_check.py`; LPC.PC.11).

### Check 1: frozen values against the PDF and the plan

Every threshold, grid and bootstrap value matches the PDF or a documented amendment. They are: 1.20; 0.05 response; b = 0.01; 0.05 ΔF1; 50 distinct states; 40 %; ≥ 2 systems; θ 0.2, 0.3 at 5 %, Rössler 0.1 supporting; Holm 0.05; B = 10 000 and 2000; block 5 with sensitivity 20 and 40; δ 0.10 (0.05, 0.20); M = 800 in G = 8; B1 0.05; SE band [1.2, 1.7]; T5e β 0.25 (0.1, 0.5); library 1e4 → 1e5; noise 1 → 2 %; PLP G2 with 30 iterations and K = 8 (AM-41b, AM-42).

`git log -G` shows each threshold constant introduced on 2026-11-15 and never changed. The plan-master §0 table is unchanged since 2a037bf. The 0955f03 diff of `rq5-frozen.json` is additions only (122 lines, no removals). **Nothing was loosened.** Gaps in completeness are listed below (R5, R8, R9, R12, R13).

### Check 2: the guard

Every RQ5 entry point and tool resolves its seed through `guard.resolve_seed`: `driver.build_study`, `ngrc_stage.run_cell`, `spec.check`, `variation`, `persistence`, `t5a`, `diagnosis`, `policy`, `explain`, `sweep`, and `tools/rq5_*`. No RQ5 file reads `seeds/development_seeds.json` directly. Every `make_rng` key is the resolved master seed. The weaknesses are R2, R16 and R17.

---

## Blocking findings (fix before the tag)

**R1. No held-out analysis entry point for RQ5-18 to RQ5-20, so every analysis is a hand-written call after the runs.**
- `tools/rq5_dev_analysis.py:26-27,103` is hard-wired to DEV-1 to DEV-4, `runs/dev/rq5/analysis` and stage `train`. No tool calls `t5a.run`, `diagnosis.run`, `explain.run` or `policy.run` at `heldout`, `shift.run` per held-out seed, `persistence.analyze`, or `family.holm_family`.
- `t5a.horizon_curves`, `vpt_summary`, `sweep_row`, `smallest_within` and `cost_harness` (S1 to S5, `t5a.py:378-653`) have no caller anywhere. `t5a.run` (`t5a.py:739-775`) produces only Q.
- What is left open for the person running it:
  - the seed id that keys every pooled bootstrap stream (`seed_id` "keys the bootstrap stream": `t5a.py:744`, `diagnosis.py:590`, `explain.py:878`, `policy.run`);
  - the output and store roots;
  - whether trained models are reused or retrained (R4);
  - the transcription of p_a, p_b, ΔF1_avg and the number of estimable systems into `holm_family`;
  - the Holm-used level for AM-9 and AM-10. `q_bootstrap` and `h5b_reading` default to 0.95 (`t5a.py:228`, `diagnosis.py:460`). Under Holm the smaller p is tested at 0.025, so the at-margin label and the seed qualifier must be recomputed at 0.975 for that hypothesis.
- **Why it matters:** AM-2 and PDF §10 require every procedure to be final before evaluation. With no entry point, each of these choices is made after the driver outputs exist.
- **Fix:** add a committed `tools/rq5_heldout.py` with stages `ngrc`, `t5a` (Q and S1 to S5), `t5b`, `t5d`, `t5e`, `family`, `t5c`, `t5f`. It should:
  - fix the stream seed id (for example DEV-10) and the roots as constants mirrored in `rq5-frozen.json`;
  - call `rq5_freeze_check.run_checks("run")` first and stop on failure;
  - read p_a from `t5a_analysis.json` and p_b from `t5b_analysis.json`, apply `holm_family`, then recompute AM-9 and AM-10 at the level Holm used for each hypothesis;
  - refuse to overwrite any output.

**R2. The guard does not enforce P2. It opens DEV-10 to DEV-14 once any `rq5-freeze` tag exists, whatever the working tree holds.**
- `guard.py:38-46` checks only that the file exists and that `refs/tags/rq5-freeze` resolves. It does not check:
  - that the tag commit holds `rq5-frozen.json`;
  - that `code_commit` is filled in;
  - that `git diff rq5-freeze -- lpcstudy tools/rq5_* rq5-frozen.json` is empty with no untracked files.
- Nothing in the driver or the analyses calls `tools/rq5_freeze_check.py`, so P1 to P3 depend on someone remembering to run it.
- **Fix:** in `freeze_exists()`, or in a new `require_frozen_tree()` called when `seed_id in FROZEN_IDS`, also require:
  - `git cat-file -e rq5-freeze:<frozen file>`;
  - `git diff --quiet rq5-freeze -- <CODE_PATHS> <structure draft>`;
  - an empty `git ls-files --others --exclude-standard` over the same paths.

  Raise `RQ5Refusal` on any failure. This is seed-handling code and needs owner review.

**R3. The P3 "each analysis once" check counts the wrong things and misses most outputs.**
- `tools/rq5_freeze_check.py:348-353` counts `*_analysis.json` by **file name** across the tree, which has two effects:
  - the five legitimate per-seed T5c files (`shift.py:985`, `<root>/DEV-1x/t5c_analysis.json`) make P3 fail with "written 5 times";
  - everything under `<root>/analysis/` is skipped, and that is where the development analyses were written.
- T5f outputs (`t5f/<test>/<seed>/<row>/primary.json`) are not checked at all.
- `t5a.run`, `diagnosis.run`, `shift.run` and `variation.write_summary` overwrite silently: `t5a.py:772`, `diagnosis.py:688`, `shift.py:987`, `variation.py:190-194`. Only T5d and T5e raise `FileExistsError` (`explain.py:895`, `policy.py:833`).
- **Fix:**
  - key P3 on the relative path and include the `analysis/` and `t5f/` trees;
  - add write-once guards (`FileExistsError`) to `t5a.run`, `diagnosis.run`, `shift.run` and `variation.write_summary`;
  - have `persistence.run_row` refuse an existing row directory that already holds `primary.json`.

**R4. The provenance of the trained models (T5b, T5d, T5e) is not frozen, and the T5f model cache is keyed without the code version.**
- The held-out stages load models from `out_dir`: `t5b_train.predict_heldout` → `load_models(out_dir)`, `explain.py:897-900`, `policy.py:835`. The only such models on disk were trained before the freeze, under `runs/dev/rq5/analysis/` (RQ5-15). `rq5-frozen.json` records no digest for them and does not say whether they are retrained at the tag.
- `variation._cached` (`variation.py:204-211`) reuses any `<root>/t5f/cache/*.joblib` by name. `runs/dev/rq5/analysis/t5f/cache/` already holds about 30 models fitted during the DEV-2 pipeline check, before the commit. If the held-out T5f uses that root, those models are reused silently.
- **Fix:** choose one rule now and state it in `rq5-frozen.json`:
  1. retrain every training stage once, at the tag, into a fresh held-out root, with an empty cache; or
  2. record the SHA-256 of each model file in the frozen spec and check it at load.

  In either case, include the tag commit in the cache key (or refuse a non-empty cache at a held-out run), and count cache hits in the output.

**R5. The T5c library and noise pairs disagree with the fixed T5cf §5 matrix. One driver pair is never analysed and two rows are duplicates.**
- In `variation.py:51-62` the row-to-pair mapping is:

  | Row | Pair read |
  | --- | --- |
  | noise 2 % | 2 → 5 % |
  | noise 5 % | 2 → 5 % (same as the 2 % row) |
  | library 31623 | 31623 → 1e5 |
  | library 1e5 | 31623 → 1e5 (same as the 31623 row) |

- The adjacent pair (1 %, 1e4 → 31623) is in `sweep.CHANGED_PAIRS` (`sweep.py:40`), so the driver pays to compute its oracle moments, but no row reads it.
- The T5cf §5 matrix also lists "lib pair at 2 %" under the noise axis. `_t5c_plan` (`variation.py:632-633`) returns only `|noise` for a noise row; (2 %, 1e4 → 1e5) is read only as the C1 transfer target.
- The duplicate rows are counted twice in `persistence` counts.
- **Fix:**
  - map library rows below the base to the pair that starts at the row's size, and rows above the base to the pair that ends there: 31623 → (1e4, 31623) and 1e5 → (31623, 1e5);
  - let the 2 % noise row read both 2 → 5 % (`|noise`) and (2 %, 1e4 → 1e5) natively (`|lib`), and mark the 5 % row as not applicable for T5c (or the reverse);
  - record the choice as an amendment, update `rq5-frozen.json` `t5f.variation_rules`, and add a unit test of `_t5c_plan` against the matrix written out by hand.

**R6. A missing models file turns into a formal reading ("not estimable", then H5b inconclusive and p_b := 1) instead of an error.**
- `t5b_train.predict_heldout` returns 0 when `models.joblib` is absent (`t5b_train.py:483-484`). `diagnosis.run` then marks every system "no trained model" (`diagnosis.py:631-637`), which makes H5b inconclusive in `holm_family`.
- `explain.run` silently substitutes `{}` for missing models (`explain.py:897-900`).
- With a wrong `out_dir` this produces a held-out reading that P3 forbids rerunning.
- **Fix:** at stage `heldout`, raise `FileNotFoundError` when the models or categories file is absent. Keep "no trained model" only for a system absent from an existing file, as Rössler is.

**R7. Rule ambiguity: what happens when a category chosen on the training pool falls below 50 distinct states in the held-out pool.**
- The code makes the whole system not estimable (`diagnosis.py:660`).
- `rq5-frozen.json:1822` ("below-minimum categories dropped") and AM-42 ("reported with the categories that meet the class-count rule") can also be read as dropping only that category at held-out.
- This matters for Lorenz-63: training categories A, B, C, D with C = 75 distinct states over 4 seeds (`rq5-12-label-report.json`).
- **Fix:** state the rule explicitly in `rq5-frozen.json` `t5b` (for example: "categories are fixed on the training pool; a held-out category below 50 makes the system not estimable; no category is dropped at held-out"), so that it matches the code.

**R8. The T5c cross-seed rule ("consistent on ≥ 4 of 5 seeds", AM-1 and T5cf §3) is neither in the frozen spec nor in the code.**
- `shift.run` writes one file per seed (`shift.py:985`), and no function aggregates the readings across seeds.
- **Fix:** add the rule to `rq5-frozen.json` `t5c` (`"consistency": "same reading on >= 4 of 5 held-out seeds"`) and implement it in the R1 entry point.

**R9. The AM-10 T5b qualifier and the AM-11 ΔF1 block-sensitivity rows are missing from the held-out T5b analysis.**
- AM-10: `diagnosis.run` calls `h5b_reading(..., empty_share=empties)` without `refit_range` (`diagnosis.py:685`), so "not replicated across training seeds" can never fire at held-out. The training-pool version (`t5b_secondary.py:141-151`) uses the min and max of per-system out-of-fold deltas. AM-10 asks for the range of **ΔF1_avg over the four leave-one-training-seed-out refits** read on the held-out seeds.
- AM-11: blocks 20 and 40 exist only for Q (`t5a.py:334-368`). Nothing computes them for ΔF1_avg.
- **Fix:**
  - refit both models four times, each with one training seed left out;
  - predict the held-out cells, compute ΔF1_avg for each refit, and pass `(min, max)` as `refit_range`;
  - add the block 20 and 40 rows of ΔF1_avg (2000 resamples) beside the primary.

**R10. The frozen spec declares a D = 10 sensitivity row for rossler_hyper that no manifest cell or code path can produce.**
- `rq5-frozen.json:2049` says "D = 10 sensitivity".
- The held-out manifests have rossler_hyper only at D = 7 and preset `phasej`, with no `rq5hd` variant. The only D = 10 code is in the tuning tools.
- **Fix:** either add the D = 10 cells (preset `rq5hd`, as a variant) to the manifests with a T5a and T5c path, or record in an amendment and in the frozen file that D = 10 is not run on held-out seeds.

---

## Non-blocking findings (ranked)

**R11 (high). The T5b and T5e changed-condition rows compare R = 200 and R = 0 on different evaluation populations.**
- With recalibration, the first 200 states are moved to training and dropped from evaluation (`variation.py:349-351`, `495-498`).
- The `|R0` run (`variation.py:428-430`, `550-552`) evaluates all states, so R0 and R200 differ in their population as well as in the recalibration.
- T5c does this correctly: its test rows are the same for both (`shift.transfer_data`, `shift.py:446-450`).
- **Fix:** exclude the same first 200 states from evaluation in the `|R0` run.

**R12 (high). The seed id that keys each stream, and most of the RNG labels, are missing from the frozen spec.**
- `rq5-frozen.json:1762-1770` lists only the T5a and T5b labels.
- AM-2 requires every RNG label. Missing are:
  - T5c: `"bootstrap", "rq5-t5c"`, `shift.py:977`, `variation.py:601`;
  - T5d: `"rq5", "t5d", "boot"`, `"t5d-sample"`, `"t5d-resample"`;
  - T5e streams;
  - T5f: `("t5f",)`, which in fact keys T5a only; T5b, T5c and T5e reuse their primary streams;
  - driver streams: `rq5-window-fill`, `rq5-11b-starts`, `rq5-t5d-background`, the T5c oracle stream.
- The pooled stream's seed id is a runtime argument (see R1).
- **Fix:** list every label and the fixed stream seed id in `rng`, and correct the `t5f.variation_rules.stream` description.

**R13 (medium). The T5e cost constants do not follow the plan, and the way they are passed is wrong.**
- `rq5-frozen.json:1950` takes the costs from the DEV-1 meta measured on the **GPU** driver. `plan-t5bde.md` §8 asks for CPU, 4 threads, the median of 5 batches of 2000 origins after a warm-up, with JIT time reported separately. AM-42 quotes CPU costs of 3e-3 to 8e-3 s.
- The frozen text says the costs are "passed as the costs argument at held-out runs", but `policy.run(costs=...)` takes **one** `(cp, plp)` tuple for every system (`policy.py:792,868`, `_system_costs` at `747-753`). Passing the frozen per-system values that way would be wrong. The default reads the DEV-1 meta, which equals the frozen constants, but nothing checks that.
- `variation._t5e_system` uses the held-out seed's own costs (`evaluated.costs`, `variation.py:515`).
- Only the cost-weighted secondary is affected, and its budget does not bind.
- **Fix:**
  - record an amendment for the GPU-measured costs, or re-measure on the CPU before the tag;
  - make `costs` a per-system mapping read from `rq5-frozen.json`;
  - use the same costs in `variation`;
  - change the frozen text to "default, read from the frozen file".

**R14 (medium). The T5b cross-system rows contradict AM-39 and cannot produce an estimate.**
- `sweep.py:104` gives T5b a `to_hyper` row. AM-39 limits rossler_hyper to T5a and T5c.
- `loso` trains on every other core system, including Rössler, which has no categories (`variation.py:323`). AM-39 says "over the estimable systems".
- `rq5-17-frozen-spec-notes.md` reports that both rows always return the guard "input width differs". The rows are therefore fixed as "undetermined" before any data.
- **Fix:** an amendment that either drops the T5b cross-system rows or limits them to the estimable systems with the LPC side alone. Record it in the frozen file.

**R15 (medium). The recalibration states for T5b and T5e are the evaluated seed's earliest 200 **test** states.** T5cf §5 says "the first 200 calibration states". The reason (intervention labels exist only on test states) is written only in the notes. **Fix:** add a one-line amendment to plan-master.

**R16 (medium). `resolve_seed(..., frozen=True)` lets a caller skip the freeze check (`guard.py:70,105`).** Only `tests/unit/test_rq5_guard.py:41` uses it, and that test resolves the DEV-10 to DEV-14 values before the freeze. **Fix:** remove the parameter and test through `monkeypatch.setattr(guard, "freeze_exists", ...)`, as `test_rq5_diagnosis.py:228` already does. This is seed code and needs owner review.

**R17 (medium). Paths outside RQ5 can still resolve DEV-10 to DEV-14 before the freeze.**
- `python -m lpcstudy --seed-id DEV-10` resolves through `seeds.resolve_dev_seed` (`__main__.py:399`) without the guard.
- `tools/lm_doubling.py:2278` accepts any `DEV-n` at the smoke and pilot presets.
- No RQ5 code takes these paths, but they can generate held-out data.
- **Fix (owner decision, LPC.PC.11):** add a `reserved` status in the registry that `resolve_dev_seed` refuses unless it is called from `rq5.guard` after the freeze, or record that the owner accepts this risk.

**R18 (medium). The driver accepts any `--manifest` and `--preset`, and it resumes by skipping stored cells.**
- `tools/rq5_driver.py:43-45`; `driver.py:557-559`.
- AM-2 asks for a crash to be restarted from scratch, with the aborted outputs moved to `aborted/`.
- The run-once log check relies on an `echo "exit $?"` line in an ad hoc shell script (`runs/dev/rq5/chain-a.sh`) that is not committed.
- **Fix:** for held-out ids, have the driver:
  - load the manifest from `rq5-frozen.json` and refuse `--manifest` and `--preset`;
  - refuse to start if `<out>/<seed>/` exists and is not empty;
  - write its own start and exit markers.

**R19 (low). `check_spec` partly compares the frozen file with the tool's own literals rather than with code constants.** Examples: `label_instability_flag: 0.40`, `draws_per_state: 800`, the whole `bootstrap` section, `theta.primary` and `at_noise_0.05`, `COSTS` (`tools/rq5_freeze_check.py:41-45,102,162,237`). A change to `diagnosis.run(n_resamples=...)` or `driver.MOMENT_DRAWS` would pass. **Fix:** read these from the code: `driver.MOMENT_DRAWS`, `run` defaults through `inspect.signature`, `t5a.theta_primary`, and the meta costs.

**R20 (low). The NGRC structure file is read at runtime but lies outside P2.**
- `ngrc_stage.py:36,92` reads `rq5-10-ngrc-frozen-draft.json`, which is not in `CODE_PATHS` (`tools/rq5_freeze_check.py:31`). A change to it is caught only if `check_spec` is also run.
- The file still says `"status": "draft, not frozen"`.
- **Fix:** add it to `CODE_PATHS` (and to the R2 guard diff), or read the structures from `rq5-frozen.json`.

**R21 (low). The 40 % label-instability flag is computed only in an uncommitted-style report script (`tools/rq5_label_report.py:32`).** The training pool shows no system flagged (Lorenz-63 0.10, Rössler 0.06, Chua 0.10), so the outcome is already settled. **Fix:** write "evaluated on DEV-1 to DEV-4: no system flagged (`rq5-12-label-report.json`)" into `rq5-frozen.json` `thresholds`.

**R22 (low). The AM-42 wording does not match the data.** AM-42 says the categories left are A and D, but the rule keeps A, B, C, D for Lorenz-63 (B = 316, C = 75) and A, D for Chua. The H5b average therefore mixes a 4-class and a 2-class macro-F1. The frozen rule governs. **Fix:** say this in the report outline and the disclosure. No code change.

**R23 (low). `persistence.analyze` catches every `ValueError` as "missing" (`persistence.py:141,150`).** Defects in the code, such as a horizon mismatch or an unknown override, become counted "missing" rows instead of stopping the run. **Fix:** catch only the store's missing-input errors and let other errors propagate.

**R24 (low). The per-seed T5f T5b rows do not apply the 50-state minimum to the held-out data.** For Lorenz-63 category C (about 19 states per seed) the empty-class guard will probably make the row "undetermined". The T5b `average` can also average different sets of systems in the base and in a variation (`variation.py:369-377`). **Fix:** document both, or apply the minimum per seed and fix the system set to the base's.

**R25 (low). The T5f T5a rows now recompute a per-seed Q** (`variation.t5a_variation`). AM-20 says T5f "reads T5a's S1/S3/S4 outputs and does not rerun them". The change is described in the notes but not as an amendment. **Fix:** add a one-line amendment.

**R26 (low). `code_commit` is empty, and its intended value is undefined.** A file cannot name the commit that contains it. **Fix:** define it as the commit the tag's parent analysis code was checked at (or drop the field and rely on the tag), and have P1 check it.

**R27 (low). Test gaps in 0955f03.** There are no tests of the `_t5c_plan` pair mapping (it would have caught R5), of an end-to-end `persistence.analyze` on synthetic rows, or of the R0 population (R11). The existing tests in `test_rq5_variation.py` name hand-derived references and justify their tolerances.

---

## Verdict

**changes required.** 27 findings: 10 blocking (R1 to R10) and 17 non-blocking (R11 to R27). Needs owner review before freeze (statistics, seed and freeze code).
