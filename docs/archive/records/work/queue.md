# Work queue

Units in priority order. Each unit's plan, log, review and audit live in its own file, `WU-nnnn-<slug>.md`, copied from `WU-template.md` (LPC.PC.9).

| Unit | Title | Depends on | Owner checkpoint | Status |
| --- | --- | --- | --- | --- |
| WU-0001 | Seed registry, confirmatory-seed guard, run provenance | — | review of seed code before freeze | planned |
| WU-0002 | Code changes for Methods v2 §M15 and v3 identifiers | WU-0001 | review of verdict code before freeze | planned |
| WU-0003 | Development rehearsal on DEV-1 (pilot preset) and precision report | WU-0002 | sample-size decision; sets reproducibility tolerance | planned |
| WU-0004 | Freeze package (owner act) | WU-0003 | freeze transaction | planned |

The plans for WU-0001 to WU-0003 are in their unit files. WU-0004 is the owner's act; an agent prepares the checklist when WU-0003 closes.

## Added 2026-10-10: NVVUQ gaps (`docs/agent/governance/NVVUQ-instantiation-LPC.md`)

| Unit | Title | Depends on | Owner checkpoint | Status |
| --- | --- | --- | --- | --- |
| WU-0005 | Code-verification gaps: RK4 observed order, k-d tree against brute force, Levina–Bickel on sets of known dimension, Levenberg–Marquardt residual reporting, N against the Theorem P2 bound | — | none | planned |
| WU-0006 | Statistical-procedure verification: coverage and size simulations for the bootstrap intervals, log-rank with Holm, null ΔR², and the verdict rules, at pilot sample sizes | WU-0002 | review before the freeze | planned |
| WU-0007 | Reference-value validation: published λ_max and parameters for Lorenz-63, Rössler and Chua, retrieved and confirmed by the researcher agent (VV.2) | — | none | planned |
| WU-0008 | Uncertainty budget, numerical-error estimates and interval labels in the report | WU-0002, WU-0005 | review before the freeze | planned |

Before the freeze, WU-0005 to WU-0008 close or are recorded as known limitations. WU-0005 and WU-0007 can run in parallel with WU-0001.

## Added 2026-10-10: roadmap reconciliation (WU-0009.4; claude-opus-5-5, planner)

WU-0001 to WU-0008 are executed as the sub-tasks `WU-nnnn.k` of `ROADMAP.md` §2. Each unit file tracks status per sub-task. Where the dependencies in the tables above differ from the sub-task dependencies below, the sub-task dependencies are the plan (ROADMAP.md §0). The tables above are kept unedited (append-only).

| Unit | Title | Depends on | Owner checkpoint | Status |
| --- | --- | --- | --- | --- |
| WU-0009 | Foundations: baseline commit, environment, baseline smoke reference, queue reconciliation | — | environment set up (WU-0009.2) | in progress (.1, .2 done; .3 in progress; .4 this block) |
| WU-0010 | Test tiers: markers and conftest, split of `tests/test_core.py`, smoke integration test | WU-0009.1 | none | planned |
| WU-0011 | `tools/test_impact.py` and its hand-derived reference graph | WU-0010.2 | none | planned |
| WU-0012 | Run wrappers: `tools/run_tests.sh`, `tools/run_preset.sh`, `tools/gpu_hours.py` | WU-0010.1 | none | planned |
| WU-0013 | DEF-0007 audit of the 14 v1 tests and fixes | WU-0010.2 | none | planned |
| WU-0014 | v3 export, concordance with Methods v2 and code, discrepancy resolution | — | v3 export (WU-0014.1); referrals (WU-0014.3) | in progress (.1 done 2026-10-10, see WU-0009 log) |
| WU-0015 | Confirmatory run (CONF-1, full preset) | WU-0004.7 | per-action authorization; manifest entry; release of outputs | planned |
| WU-0016 | Regeneration by another actor and run comparison | WU-0015.3, WU-0003.6 | per-action authorization; manifest entry | planned |
| WU-0017 | v3 report and figures | WU-0015.4, WU-0016.4 | owner and student read the report | planned |
| WU-0018 | Pre-promotion audit and promotion | WU-0017.2 | promotion transaction | planned |
| WU-0019 | Close-out: retention and governance review | WU-0018.3 | retention; governance review | planned |

Sub-task dependency index (from ROADMAP.md §2; "—" means none):

| Unit | Sub-tasks and their dependencies |
| --- | --- |
| WU-0009 | WU-0009.1 ← —; WU-0009.2 ← WU-0009.1; WU-0009.3 ← WU-0009.1, WU-0009.2; WU-0009.4 ← — |
| WU-0010 | WU-0010.1 ← WU-0009.1; WU-0010.2 ← WU-0010.1; WU-0010.3 ← WU-0010.1 |
| WU-0011 | WU-0011.1 ← WU-0010.2; WU-0011.2 ← WU-0011.1 |
| WU-0012 | WU-0012.1 ← WU-0010.1; WU-0012.2 ← WU-0012.1; WU-0012.3 ← WU-0012.2 |
| WU-0013 | WU-0013.1 ← WU-0010.2; WU-0013.2 ← WU-0013.1 |
| WU-0014 | WU-0014.1 ← —; WU-0014.2 ← WU-0014.1; WU-0014.3 ← WU-0014.2 |
| WU-0001 | WU-0001.1 ← WU-0010.2; WU-0001.2 ← WU-0001.1; WU-0001.3 ← WU-0001.2; WU-0001.4 ← WU-0001.1; WU-0001.5 ← WU-0001.4 (compares against WU-0009.3); WU-0001.6 ← WU-0001.5 |
| WU-0002 | WU-0002.1 ← WU-0010.2; WU-0002.2 ← WU-0002.1; WU-0002.3 ← WU-0002.2; WU-0002.4 ← WU-0002.2; WU-0002.5 ← WU-0002.2; WU-0002.6 ← WU-0002.2; WU-0002.7 ← WU-0002.2; WU-0002.8 ← WU-0002.1; WU-0002.9 ← WU-0002.2; WU-0002.10 ← WU-0002.2; WU-0002.11 ← WU-0002.1; WU-0002.12 ← WU-0002.1 to WU-0002.11, WU-0012.2; WU-0002.13 ← each sub-task |
| WU-0005 | WU-0005.1 ← WU-0010.2; WU-0005.2 ← WU-0010.2; WU-0005.3 ← WU-0010.2; WU-0005.4 ← WU-0002.11; WU-0005.5 ← WU-0002.2; WU-0005.6 ← WU-0005.1 to WU-0005.5 |
| WU-0006 | WU-0006.1 ← WU-0002.5, WU-0002.7, WU-0002.8; WU-0006.2 ← WU-0006.1; WU-0006.3 ← WU-0006.1; WU-0006.4 ← WU-0006.2, WU-0006.3 |
| WU-0007 | WU-0007.1 ← —; WU-0007.2 ← WU-0007.1; WU-0007.3 ← WU-0007.2 |
| WU-0008 | WU-0008.1 ← WU-0002.9, WU-0005.4; WU-0008.2 ← WU-0008.1; WU-0008.3 ← WU-0002.2; WU-0008.4 ← WU-0002.2; WU-0008.5 ← WU-0008.1 to WU-0008.4 |
| WU-0003 | WU-0003.1 ← WU-0009.2, WU-0012.2; WU-0003.2 ← WU-0002.13, WU-0003.1, WU-0005.4, WU-0008.3; WU-0003.3 ← WU-0003.2; WU-0003.4 ← WU-0003.1; WU-0003.5 ← WU-0003.2; WU-0003.6 ← WU-0003.3, WU-0003.4 |
| WU-0004 | WU-0004.1 ← WU-0003.6, WU-0005.6, WU-0006.4, WU-0007.3, WU-0008.5, WU-0013.2, WU-0014.3; WU-0004.2 ← WU-0004.1; WU-0004.3 ← WU-0004.1; WU-0004.4 ← WU-0004.2; WU-0004.5 ← WU-0004.4; WU-0004.6 ← WU-0004.5; WU-0004.7 ← WU-0004.6; WU-0004.8 ← WU-0004.7 |
| WU-0015 | WU-0015.1 ← WU-0004.7; WU-0015.2 ← WU-0015.1; WU-0015.3 ← WU-0015.2; WU-0015.4 ← WU-0015.3 |
| WU-0016 | WU-0016.1 ← WU-0015.3; WU-0016.2 ← WU-0016.1; WU-0016.3 ← WU-0003.6; WU-0016.4 ← WU-0016.3 |
| WU-0017 | WU-0017.1 ← WU-0015.4, WU-0016.4; WU-0017.2 ← WU-0017.1; WU-0017.3 ← WU-0017.1 |
| WU-0018 | WU-0018.1 ← WU-0017.2; WU-0018.2 ← WU-0018.1; WU-0018.3 ← WU-0018.2 |
| WU-0019 | WU-0019.1 ← WU-0018.3; WU-0019.2 ← WU-0018.3 |

- 2026-10-10, claude-sonnet-5-5 (main session): WU-0010 (.1 to .3) **done** on branch `wu/0010-test-tiers`: independent review approved, merge gate `20 passed in 75.57s`, DEC-0002 confirmed by the owner; merge to `main` follows. Dependent sub-tasks (WU-0011, WU-0012, WU-0013, WU-0001, WU-0002, WU-0005) are unblocked once the merge lands.
- 2026-10-10, claude-opus-5-5 (planner): WU-0011 **plan written** on branch `wu/0011-test-impact` (`.1` tool, `.2` fixture and comparison test). The reference graph is derived by hand in the plan (53 edges, at `d6abaa7`), to be committed verbatim before any tool code. Owner questions Q1–Q6 are in the unit file; none blocks `.1` or `.2`.

- 2026-10-10, claude-sonnet-5-5 (main session): WU-0011 (.1 and .2) **done** on branch `wu/0011-test-impact`: independent review approved, merge gate `63 passed in 75.04s`; DEC-0003 (proposed) and the Q2 selection gap are with the owner; merge to `main` follows. WU-0012.1 (wrappers) and the other tool units can now use `tools/test_impact.py`.

- 2026-10-10, claude-sonnet-5-5 (main session): WU-0014.1 and .2 **done** and merged (concordance reviewed, approve after one fix round; 28 discrepancies: 18 code, 4 gap, 6 document, 1 resolved). WU-0014.3 **waits for the owner's rulings** on the referral (five items).
- 2026-10-10, claude-sonnet-5-5 (main session): in progress in worktrees under `../lpcstudy-wt/wu/`: WU-0001.1-.5 (`wu/0001-seeds-provenance`), WU-0012.1-.3 (`wu/0012-wrappers`), WU-0013.2 (`wu/0013-def0007-audit`; WU-0013.1 audit done: 13 reference, 1 defective). New defects: DEF-0010 (seeds of 2**32 or more crash scikit-learn; blocks WU-0003), DEF-0011 (fixed literal seed in oracle.py). New proposed decisions awaiting the owner: DEC-0003 to DEC-0005.

- 2026-10-10, claude-sonnet-5-5 (main session): WU-0013 (.1 and .2) **done** and merged (audit: 13 reference, 1 defective; gate 78 passed; DEF-0007 resolved). WU-0001.1-.5 and WU-0012.1-.3 are implemented and in review (fix rounds in progress). New proposed decisions awaiting the owner: DEC-0004 (WU-0001), DEC-0005 (WU-0012), DEC-0006 (RSS test bound).

- 2026-10-11, claude-opus-5-5 (planner): WU-0006 **plan written** on branch `wu/0006-simstudies` (`docs/agent/records/work/WU-0006-simstudies.md`): harness, coverage and verdict error rates C1–C9, log-rank size L1–L2, null ΔR² N1–N3, with criteria fixed in advance. It awaits the applied-mathematician (M1–M6) and the owner (O1–O5: process pool, file names, ΔR² sizes, residual autocorrelation, ΔR² estimand). Failures are predicted at lag-1 0.3 for mean-type statistics (blocks of 5) and for N1.

- 2026-10-11, claude-opus-5-5 (planner): WU-0005.5 **plan written** on branch `wu/0005-5-p2c-bound` (`docs/agent/records/work/WU-0005.5-p2c-bound.md`): split into .5a (applied-mathematician fixes the empirical form of P2(c), decisions M1-M9) and .5b (developer). Owner questions O1 (DEV-0 vs DEV-1 rehearsal; add WU-0005.5 to WU-0003.2's dependencies) and O2 (P2(c) outside the validation gate) are in the unit file; neither blocks .5a.

- 2026-10-11, claude-opus-5-5 (planner): WU-0002.11 **plan written** on branch `wu/0002-11-counters` (`WU-0002.11-counters.md`). The plan inventories every silent site and fixes the `handling` schema. It splits the work into four lanes:
  - .11a, pipeline counters: now, in parallel with WU-0002.9;
  - .11b, statistics and analysis counters: after WU-0002.9 merges;
  - .11c, the DEF-0015 guard: after the owner's ruling Q1;
  - .11d, the DEF-0011 audit: a table now, conversions after WU-0002.12.

  DEF-0012 is proposed as a separate small unit. The LM-internal sites go to WU-0005.4. Owner questions Q1 to Q7; Q1 blocks .11c only. The applied-mathematician checks M1 to M8 before execution.

- 2026-10-11, claude-opus-5-5 (planner): WU-0002.12 **plan written** on branch `wu/0002-12-pilot-regression` (`WU-0002.12-pilot-regression.md`). Step 1, the tool `tools/compare_pilot.py` and its tests T1 to T10, can start now. Steps 2 and 3, the CPU pilot run on DEV-0 and the comparison, are **BLOCKED** until the owner records the fallback criterion (risk R1; referral in the unit file; proposed text F1 to F5 with tightenings (a) to (c)). The applied-mathematician's tasks AM1 to AM5 come before the owner's ruling. Further owner decisions: O2 (`LPC_THREADS`), O3 (order: WU-0002.9b before the run, DEF-0017 and .11d after it), O4, O5.

- 2026-10-11, claude-opus-5-5 (planner): WU-0008 **plan written** on branch `wu/0008-report-budget` (`WU-0008-report-budget.md`). Order: .3 labels and .4 QoI table first (no WU-0005.4 dependency), then .2a (endpoint Monte Carlo error at the five primary sites), then .1/.2b budget tables. The LM row waits for WU-0005.4's keys and prints `not estimated` until they exist. Design tasks M1 to M9 go to the applied-mathematician before .1/.2. Owner questions O1 to O6; none blocks .3 or .4.
- 2026-10-11, claude-opus-5-5 (planner): WU-0001.6 (platform record, DEC-0022 item 4, DEF-0024) **plan written** on branch `wu/0001-6-platform-record` (`WU-0001.6-platform-record.md`). The plan has two steps: .6a in `lpcstudy/` (`provenance.array_digest`; W and U digests as new `context` leaves via `experiments.context_record`, with `data.py` untouched; `cpu`, `blas` and `numpy_simd` in the provenance block via stdlib probes; `OPENBLAS_CORETYPE` and `NPY_DISABLE_CPU_FEATURES` in `ENV_NAMES`; a `Platform:` header line) and .6b, the `compare_pilot` rule for the new leaves and a platform section. .6b is required, because without it the tool exits 2 on new output. Acceptance criteria A1 to A10 are exact. The mathematician checks M1 to M5. Owner questions: O1 (schema `/2`, recommended), O2 (the identifier clashes with the ROADMAP's WU-0001.6 review sub-task) and O3 (the platform record of the local v1 baseline). Needs owner review before freeze (provenance code).

- 2026-10-11, claude-sonnet-5-5 (developer): WU-0001.6 (platform record) **in progress** on branch `wu/0001-6-platform-record`: .6a and .6b implemented, independent review rounds 1 and 2 answered (R1 to R3, R5, R6 fixed), unit radius green. **Needs owner review before freeze** (provenance code, LPC.PC.11). Pending before merge: R4 (A3 base-against-final smoke, the integration pair), then A9 (forced Sandybridge) before closure; they wait for the v1-baseline pilot run to end.

- 2026-10-11, claude-opus-5-5 (planner): WU-0005.4 **plan written** on branch `wu/0005-4-lm-diagnostics` (`WU-0005.4-lm-diagnostics.md`): residual, accepted-step count and the S3/S4 counters returned from the same compiled LM loop (no separate pass), summarized per cell under `handling.cells[<id>].lm`, with a RESULTS.md row. Criteria L1-L7 and V1-V3 (V1: every pre-existing smoke leaf bitwise equal, `handling` included). The applied-mathematician answers M1-M7 before execution; owner questions O1-O4 (schema id, placement, wrong-basin rate, other solvers) block nothing before M1-M7.

## Added 2026-10-12: DEC-0026 items 3 and 4 (claude-opus-5-5, planner)

| Unit | Title | Depends on | Owner checkpoint | Status |
| --- | --- | --- | --- | --- |
| WU-0002.11c | DEF-0015 guard: a diverging Lyapunov or `build_context` orbit refuses the run (bounds on \|x\| 40, 25, 3, plus finiteness); orbit maxima as `context` leaves; cache recomputed once and asserted bitwise | WU-0002.11 (lanes .11a, .11b merged) | owner ruling given (DEC-0026 item 3); needs owner review before freeze | planned |
| WU-0002.14 | Seed-dependent start states (`make_rng(seed, "start", system)`) plus the remaining `default_rng` conversions (DEF-0011, R1 table), as one numbers-changing step; DEV-0 pilot regenerated and adopted as the new reference | WU-0002.11c merged | seed and statistics code: needs owner review before freeze; O1 to O8 (O4 before the P1 run) | planned |

- 2026-10-12, claude-opus-5-5 (planner): WU-0002.11c and WU-0002.14 **plans written** on branch `wu/0002-11c-start-states` (`WU-0002.11c-orbit-guard.md`, `WU-0002.14-seeded-states.md`).
  - **.11c.** Criteria G1 to G8 (analytic RK4 references; λ bitwise against a verbatim copy of the pre-change Benettin loop) and V1 to V4 (smoke neutrality: exactly 4 new `context` leaves at smoke). The applied-mathematician checks M1 to M5. Owner questions Q1 and Q2.
  - **.14.** It starts after .11c merges, on a fresh branch. Split .14a (conversions), .14b (start states), .14c (`compare_pilot --redrawn-states`), .14d (runs).
  - **.14 verification.** Property tests P1 to P7 and slow distributional checks S-D1 and S-D2. Staged smokes S1 and S2 with predicted divergence loci. A P0 pilot at the base (branch B against the local baseline), then P1 under D3 plus exact invariants I1 and R-c to R-h. P1 becomes the new reference.
  - **.14 questions.** The applied-mathematician checks M1 to M7. Owner questions O1 to O8; O4 (the regression reading and the DEC-0020 SE_new arm) is needed before P1.
- 2026-10-14, claude-sonnet-5-5 (main session): **WU-0002.14 merged to develop** (4aa16a5) after plan, mathematics check, implementation, review, two fix rounds plus a text/rule round, the P0 (branch B) and P1 (branch D) pilots, the independent P1 review (accept; R2 to R4 closed) and the integration tier (12 passed) at the branch tip; needs owner review before freeze (seed, provenance, statistics code). New reference `docs/study/pilot_results_v3_dev0_reference.json`. DEF-0011 and DEF-0017 resolved; DEF-0026 opened (V6/V4 gate risk, owner decision). Next: WU-0005.6 merge (review round 2 accepted, tip 0896d1a; R9 post-merge radius and smoke redo), then a merge gate on develop.
- 2026-10-12, claude-opus-5-5 (planner): WU-0005.6 (LM iteration-doubling study, DEC-0026 item 9) **plan written** on branch `wu/0005-6-lm-doubling` (`WU-0005.6-lm-doubling.md`). The plan has three steps:
  - .6a: a CLI flag `--estimator-refine-steps N` (refused with `--confirmatory`) with a `run_preset.sh` pass-through. The production default stays 15.
  - .6b: `tools/lm_doubling.py`, with `compare` (QoI level) and `probe` (per estimate, core cell, 15/30/60).
  - .6c: DEV-0 smoke runs at 15, 30 and 60, then pilots at 15 and 30 (60 only under rule D2), all on CPU, one at a time.

  The decision rule (d1 = max relative change of point and endpoints over the half-width) is fixed in advance:
  - negligible if d1 < 0.05 with a credible 30-iteration reference;
  - not negligible if d1 ≥ 0.1 or a verdict changes;
  - undetermined in between, which triggers the 60 arm.

  The applied-mathematician answers M1 to M8 before execution. Owner questions O1 to O6; O3 is an identifier clash with the ROADMAP's WU-0005.6 review sub-task. Recommendation: run now, before the seed step. Needs owner review before freeze (the seed-guard parser and the wrapper).
- 2026-10-14, claude-sonnet-5-5 (main session): **WU-0003 lanes.** .7a implemented and reviewed on `wu/0003-rehearsal` (f51e204; fix round 1 done; the a1 smoke pair, `compare_pilot` on the real pair and the integration tier wait for a free CPU slot, held by the WU-0005.6 k15/k30 pilots). Plan amendments 2 and 3 written (dcc4ff2, 19a07ee). .9 (`tools/compare_runs.py`, `wu/0003-9-compare-runs`, tip ed0cc05) **referred** after two fix rounds (blocker R14, owner note section 18); needs owner review before freeze. Owner flags OF-1 to OF-7 and the rulings listed in sections 16 to 18 of `docs/agent/notes/2026-10-11-amendments-for-owner.md`.
- 2026-10-12, claude-opus-5-5 (planner): WU-0003 **plan amendment 1 written** on branch `wu/0003-rehearsal` (`WU-0003-dev-rehearsal.md`; DEC-0026 item 10). Procedure: R0 smoke and device probe; R1 pilot on DEV-1 on the GPU with a per-state dump; R2 and R3 reproducibility (GPU against GPU, GPU against CPU); R4 optional forced-BLAS CPU run; R5 full on DEV-2 (owner authorizes); R6 optional full on CPU. New sub-tasks .7 (dump, split-half moments, V4 by horizon, weight digests), .8 (diagnostics) and .9 (`compare_runs`, WU-0016.3 pulled forward). Reproducibility tiers T0 to TD are fixed by digests before the runs. **Blocked until** DEF-0025, the WU-0002.11e implementation, WU-0002.11c, the seed step (DEF-0017 with .11d and the regenerated DEV-0 reference), the WU-0005.6 report, .7 to .9 and a gate at `C_R`. The applied-mathematician answers M1 to M8 before execution; owner questions O1 to O8.
- 2026-10-14, claude-opus-5-5 (planner): WU-0003 **plan amendment 2 written** on branch `wu/0003-rehearsal` (`WU-0003-dev-rehearsal.md`, B1 to B5; basis: the mathematics check `2026-10-14-math-wu0003.md`; develop b982806 merged first). There are 12 amended items. Every threshold is at least as strict as in amendment 1. Where the draft was looser, the stricter reading applies and the point is flagged (PF-1 to PF-5).
  - **Sub-tasks:** .7 is split into .7a (results leaves: trajectory, proxy-fit and A5 digests, weight digests) and .7b (opt-in dump); .8 (diagnostics D1 to D6); .9 (`compare_runs`). All four need owner review before freeze.
  - **Order:** .7a, .9, .7b, .8.
  - **Owner:** questions OF-1 to OF-6 and PF-1 to PF-5, and the pre-registration items P-1 (R0 on three systems) and P-2 (the C1 gate-failure probabilities). OF-6/P-2 must be settled before R1.
- 2026-10-14, claude-sonnet-5-5 (developer): WU-0003.7a **implemented** on branch `wu/0003-rehearsal` (unit radius run once, see `WU-0003-dev-rehearsal.md` `## Log`). New bitwise-neutral `results.json` leaves, no new random draw: `context/main_digest` and `estimator_digest`; `fitted/<proxy>/nfev` and `status` for both proxy fits; `fitted/a5_leaf_digest` and `fitted/allocator_digest`; `weights_digest` in every `estimators` entry. A `new` rule in `tools/compare_pilot.py` for them. **Needs owner review before freeze** (provenance digests and the verdict-chain leaves, B2 row .7a). **Pending:** the a1 DEV-0 smokes (base and tip) and the integration tier, which start smoke presets and wait for a free slot (a pilot arm of another lane was running).
- 2026-10-14, claude-opus-5-5 (planner): WU-0003 **plan amendment 3 written** (`WU-0003-dev-rehearsal.md`, C1 to C6; from the WU-0003.9 review, note `2026-10-14-math-wu0003-9-q1.md` and the amendments note §17). Contents:
  - C1: d3 figure corrected to 2.94e-7;
  - C2: d1 fixture change recorded (Q6);
  - C3: the R1-against-R2/R3 scope rule; working default (A), R2 and R3 without `--skip-robustness`;
  - C4: every float leaf tagged or overridden, with a pinning test, before R1 (Q9);
  - C6: owner questions R5/O3, OF-7, Q7, Q8, `handling` scope, R6, Q6, Q9.

  No threshold is loosened.
- 2026-10-14, claude-sonnet-5-5 (developer): WU-0003.7b **implemented** on branch `wu/0003-rehearsal` (unit radius run once, see `WU-0003-dev-rehearsal.md` `## Log`). Opt-in `--states-dump` writes `states/<system>.npz` (schema `lpcstudy.states/1`, documented in `lpcstudy/dump.py`); refused with the sealed flag before the seed is read and with `--report-only`; dump on adds one provenance leaf. **Needs owner review before freeze** (validation and LM data; the CLI guard). Nine open questions in the Log, each answered with the stricter option (notably: LM arrays for all three splits, so that b3 can reproduce the pooled LM block). **Pending:** the integration tier (including the new `tests/integration/test_states_dump.py`), the b1 and a1 smokes, `compare_pilot` and the b7 size, all of which start presets and wait for the slot.

- 2026-10-14, claude-sonnet-5-5 (developer): WU-0003.8 **implemented** on branch `wu/0003-8-diagnostics` (`tools/rehearsal_diagnostics.py`, D1 to D6; unit file `47 passed` after fix round 1, see `WU-0003-dev-rehearsal.md` `## Log` and `WU-0003.8-review.md`). Tool only: nothing in `lpcstudy/` changed. **Needs owner review before freeze** (statistics feeding the block-length and M decisions; the tool seed constant and options, review R9). **Pending:** the slow tier `tests/slow/test_rehearsal_diagnostics_mc.py` (waits for a free CPU slot) and the real-data run on the R1 dump. Planner questions Q1, Q2, Q7, Q8, Q11, Q12, Q13 are in the Log.
- 2026-10-14, claude-sonnet-5-5 (developer): WU-0003.7c **implemented** on `wu/0003-rehearsal` (461d171): dump schema `lpcstudy.states/2` (per-state H1c ratios with eligibility, H1a squared seed errors with sizes, levels and inverse dimension), bitwise-neutral. Evidence: dump-off smoke against the .7b tip 0 different, 0 removed, 0 added; unit radius 379 passed; integration tier 19 passed (H1c and H1a reproduced bitwise from the dump). **Needs owner review before freeze** (verdict-chain data; schema consumed by the diagnostics).
- 2026-10-14, claude-sonnet-5-5 (developer): correction to the WU-0003.7c line above (append-only): the unit radius run was `1 failed, 379 passed in 43.94s` and, after fixing my own round-trip assertion, `--lf` `1 passed` (the line said only "379 passed"). Fix round 1 for the review findings R1 to R4 is in the Log (docstrings, a `record_extra` guard, test labels and corrections); no result changes.
- 2026-10-17, claude-sonnet-5-5 (developer): WU-0003.8 **fix round 2** on `wu/0003-8-diagnostics` (re-review R12 to R16; amendment 5 E1 to E8 implemented; `wu/0003-rehearsal` merged in, unit file and queue.md as a union). Unit file `54 passed`. Slow tier unchanged (not rerun). **Needs owner review before freeze** (statistics; the tool seed and options, OQ-R9). Later rows: .8b (C4), .8c (H1a, H1c).
- 2026-10-14, claude-sonnet-5-5 (developer): WU-0003.3a **implemented** on branch `wu/0003-3a-report` (from `wu/0003-rehearsal` 7456737): `tools/rehearsal_report.py`, the C7 projection of the precision report (readings (i) and (ii), kappa_E from the dump, v3 comparison, false-trigger rates, R5 against R1 with `--observed`). Unit radius `1 failed, 35 passed` (my own assertion), `--lf` `1 passed`; slow f2 `4 passed` (one case at 3.85 SE, estimator bias +7e-4, see the Log). f3 reproduces `m3_projection.log` for P0 and P1 to the printed digits. Needs owner review before freeze (sample-size decision); open questions 1 to 9 in the Log. No `lpcstudy/` change, no preset.

- 2026-10-15, claude-sonnet-5-5 (developer): WU-0003.3a **fix round 2** (amendment 7 G1 to G3 and the R2 note): H3a projected from `logrank_p_raw` (chi2.isf, doubled, Holm, bar read from `analysis.H3A_ALPHA`), exit rule G2, H2a(ii) margin reading governing, range governing kappa_E (point kappa information only). Unit radius `55 passed`. Exit 0 is unreachable under working default (a) (G2 counts the FALLBACK): planner/owner question in the Log. f2 untouched.
- 2026-10-17, claude-sonnet-5-5 (developer): WU-0003.3a **fix round 3** (review round 2, R7 to R9): an unknown `KAPPA_POLICY` is refused (exit 2) and the policy is recorded in `--json`; the `None` H3a pair names both causes; a lower-bound pair prints `p_full < 1e-300`. Unit radius `63 passed`. R10 (exit-0 rule under (a)) stays with the planner and owner.
- 2026-10-17, claude-sonnet-5-5 (developer): WU-0003.3a **final round** (plan amendment 8 H1 to H3): range-governed H2c, H2d and H3c rows count as computed (exit 0 reachable); the `"point"` branch is removed and the point kappa is information only (mutation test: no projected number changes); documentation of H2. Unit radius `63 passed`. **.3a is finished pending the independent read** and the owner's OF-H1.
- 2026-10-17, claude-sonnet-5-5 (developer): WU-0003.3a **fix round 5** (independent read of rounds 3 and 4, R11 to R13): a core system absent from `results.json` is a counted item (exit 2); a dump with any defect is unusable on its first defect (no information values); the summary range follows the run (`kappa_range`). Unit radius `69 passed` (once; the session paused after the run, nothing rerun). Pending the owner rulings OF-H1 and OF-R2.
- 2026-10-17, claude-sonnet-5-5 (developer): WU-0003.3a **fix round 6** (read of 559f2fd, R14 to R16): malformed `core_systems` is one counted item; an unexpected dump exception is counted and the dump unused with the report complete; docstrings corrected. Unit radius `77 passed` (once). Pending the owner rulings OF-H1 and OF-R2.
- 2026-10-17, claude-sonnet-5-5 (developer): WU-0003.8b (C4 LM readings) and WU-0003.8c (H1a and H1c influence series) **implemented** on `wu/0003-8-diagnostics`, with fix round 3 (R17 to R20) and amendment 9 (I1 min anchor, I2 C7 for the H2a(ii) "one" part, N up to 27). Unit file `77 passed`. **Needs owner review before freeze** (statistics; seed code OQ-R9; OF-I1, OF-I2). Slow tier unchanged. Pending: the real-data run on the R1 dump; WU-0003.10 (shared module) after .3a.
- 2026-10-17, claude-sonnet-5-5 (developer): WU-0003.8 **fix round 4** (R22 to R27) and amendment 10 (J1 acf figures, J2 stack-dependent reproduction of `fitted_inverse_dim`) on `wu/0003-8-diagnostics`; unit file `85 passed`. Needs owner review before freeze (statistics; seed code OQ-R9). Slow tier unchanged.
- 2026-10-17, claude-sonnet-5-5 (main session): WU-0003 rehearsal runs **R0, R1, R2, R3, R5, R6 done** (records `WU-0003-R0.md`, `WU-0003-R1R2.md`, `WU-0003-R3R6.md`, merged f694569 and 4258306; results in sections 25, 27, 28, 29 of the amendments note). All DEV runs. R1 vs R2 bitwise (T0); R3 vs R1 and R5 vs R6 TD pass; R5 Chua V6 gate failure (GPU context), R6 passes; first full-size V4 passes. R4 (Sandybridge BLAS emulation) not run. Owner answers recorded (section 29): O5 report-and-flag only, DEF-0028 amend tool to plan (developer on `wu/0005-6-rule-r-order`), OF-R2 keep range, block length decided after R6. Open: sections 16 to 29 rulings, WU-0003.3 (covered by `rehearsal_report.py`; regenerated report pending), .4 (draft in section 29), .5 (done as R5/R6, 0.76 h GPU, 4.73 h CPU), .6 (owner), freeze WU-0004.
- 2026-10-17, claude-sonnet-5-5 (developer): WU-0005.6 / DEF-0028 **implemented on branch `wu/0005-6-rule-r-order`** (owner ruling: structural switch gives U before the X bullets); unit test file 132 passed; DEV-0 offline re-run: Chua H3c X -> U, N 5 / X 6 / U 7, LM-row flag 5 of 18; report v3 in `docs/agent/notes/`. **Pending independent review; not merged.**
- 2026-10-18, claude-sonnet-5-5 (developer): WU-0003.8d **implemented on branch `wu/0003-8d-block`** (from develop 2c73b5a; not merged): owner ruling OF-3 (the pooled permutation reading governs the D2 headline; A5 rule and beta5 stay as information; block length stays 5) and the report-only block-sensitive label (informational, no effect on the exit code) in `tools/rehearsal_diagnostics.py`; unit radius `127 passed` (diagnostics and common test files, once, after a `--lf` fix of 4 of my own failures). Offline on R1 and R5: pooled permutation 0 of 3 systems in both (smallest p 0.1838 and 0.0250); block-sensitive R1 1 of 24 (rossler H1a rho=0.02), R5 0 of 24. Also commit 6b04e49: four stale golden texts refreshed (the golden test already failed on develop). Needs independent review and the owner's review before freeze.
- 2026-10-18, claude-sonnet-5-5 (developer): WU-0003.8d **fix round 1** (review R1 to R4) on `wu/0003-8d-block`: a point outside its interval is a counted "block sensitivity not computable" (not a label), widened-verdict invariant checked, tests for it and for infinite bounds; log correction; README Regenerations; exit-code clause. Unit radius `131 passed`. Offline R1/R5 outputs unchanged (byte-identical). Process-slip record (R3, main session) still to be written.
- 2026-10-18, claude-sonnet-5-5 (developer): WU-0003.9c **implemented on branch `wu/0003-9c-ruled`** (from develop b554041; not merged): owner rulings OF-7 (re-tag `fitted_inverse_dim`, `ci_inverse_dim[0|1]` under the A6 QoI rule, `floor_rms` class (g); `ratio`/`ratio_ci` not named, still cp 1e-12, flagged) and OF-5 (TD fails on `z_away > 3.4` alone, `z_sym` information) in `tools/compare_runs.py`. Unit radius `449 passed` (once). Offline R1/R3 and R5/R6 still TD PASS (z values unchanged). Needs owner review before freeze.
- 2026-10-18, claude-sonnet-5-5 (developer): WU-0004b **implemented on branch `wu/0004b-budget-text`** (from develop 7b6f6e6; not merged): report text only in `lpcstudy/budget.py`. OF-4: the H2a(i) cell and the `oracle_range_bound` docstring no longer say "indicative worst case ≤ F1" (now "indicative F1 = <v> (bias of a zero-range state, ...; not a bound on the median; ...)", the value unchanged). B7: every budget table carries a note that points to `docs/study/lm_doubling_dev0_report_v3.md` as development evidence (5 of 18 parts, projection ×1.41 / ×1.83), the LM row stays "not estimated". Unit radius (9 files) `1 failed, 446 passed` then the one failure (a wrong-case assertion of my new test) fixed, `--lf` passed. Pending: independent review; DEV-0 smoke neutrality check (main session, C16).
- 2026-10-18, claude-sonnet-5-5 (developer): WU-0004b **fix round 1** (review R1 to R6) on `wu/0004b-budget-text`: the B7 note now uses the report's wording for the 13 parts (X not negligible 6, U not certified 7), says "pilot preset to full preset" with sizes cross-checked to PILOT/FULL in the test, names the 30/60 twin, states the 18 parts span five QoIs and three systems with each QoI's own count, exact sentence pinned; docstring cites the draft addendum A3. Unit radius (9 files) `447 passed`. Pending re-review and the DEV-0 smoke neutrality check (C16).
- 2026-10-18, claude-sonnet-5-5 (developer): WU-0004d **implemented on branch `wu/0004d-h3a-events`** (from develop dfd656f; not merged): owner ruling B6b / DEF-0018 (keep as is; report event counts per regime; state the exposure as a limitation). `h3a_logrank` adds the additive lists `n_events_per_regime` and `n_censored_per_regime` (ints, one per regime, beside `n_per_regime`); RESULTS.md has a new section "H3a: events/censored per regime" with the exposure sentence (results without the lists print "not recorded"); `tools/compare_pilot.py` gets a `new` rule for the two lists (otherwise exit 2); `compare_runs` needs no TAGS row (int leaves are never untagged), pinned by a test. No verdict, p-value or pre-existing leaf changes. Unit radius (16 files) `1073 passed` (one failure of my own on the first run, fixed, `--lf` passed, radius rerun after the code change). DEV-0 smoke neutrality result in the unit Log. **Needs owner review before freeze** (statistics code; the printed limitation sentence). Pending: independent review.
- 2026-10-18, claude-sonnet-5-5 (developer): WU-0004d **fix round 1** (review R1 to R3) on `wu/0004d-h3a-events`: RESULTS.md section now also prints the tested pairs with raw and Holm p beside the events/censored of the two regimes; one-of-two lists raise; exposure sentence reworded to match. **Routing note for the planner of the next comparison against `docs/study/pilot_results_v3_dev0_reference.json`** (WU-0016, next pilot regeneration, any rehearsal leg): the reference lacks `systems/<s>/H3a/{n_events_per_regime,n_censored_per_regime}/[k]`, so a run from this branch has 2 x K_real one-sided leaves per system (compare_runs exit 1 at T0 and at T1 to T3 unless chosen_K differs; compare_pilot classes them `new`, exit 0; leafdiff lists them added). List them as predicted additions by pattern and count in that unit's criteria before the run, or the owner regenerates the reference. R-a of WU-0002.14 is closed and is not amended (this corrects the earlier WU-0004d line of the developer that asked to extend it).
- 2026-10-18, claude-sonnet-5-5 (developer): WU-0004d **fix round 2** (review round 2, R4 and R5): results without the counts end the H3a section with a sentence saying the counts are not recorded (no pointer to a pair table); out-of-range pair indices are tested. Clarification of the fix-round-1 routing line above: compare_runs exits 1 in every case against the v3 DEV-0 reference (at T1 to T3 the leaves are only "listed" if chosen_K differs, and the run still exits 1); do not read it as exit 0.
- 2026-10-18, claude-sonnet-5-5 (developer): WU-0004a **implemented on branch `wu/0004a-dirty-guard`** (from develop 7b6f6e6; not merged): owner ruling B8, a sealed run is refused (exit 64, one line, before the sealed seed is read and before `provenance.collect`) unless `git_state` says the tree is clean and the commit is a full object name (`choose_clean_tree` in `lpcstudy/__main__.py`). VmHWM not added (Q2 in the unit file). Unit radius `184 passed` (once). Integration tier and the DEV-0 smoke check (C16) are for the main session. **Needs owner review before freeze** (seed and provenance code); independent review pending.
- 2026-10-18, claude-sonnet-5-5 (developer): WU-0004a **fix round 1** on `wu/0004a-dirty-guard` (review R1 to R3): R1 the sealed run compares the block's git read with the guard's and is refused (64) before any output if they differ; R2 `provenance.git_state` hardened (explicit untracked mode, no redirecting GIT_* variables, skip-worktree and assume-unchanged count as dirty; key set unchanged); R3 follow-up **U1** registered: compare the sealed block's `commit` with `freeze-1^{commit}` once the tag exists (CLI check or WU-0015.2/WU-0016 acceptance item; owner decision before freeze); WU-0015.1's manual `git describe --tags` check covers it meanwhile. Needs owner review before freeze (seed and provenance code).
- 2026-10-18, claude-sonnet-5-5 (developer): WU-0004a **fix round 2** (the last allowed; review R4 to R6) on `wu/0004a-dirty-guard`: R4 `git_state` passes `-c core.excludesFile=/dev/null` and strips every `GIT_CONFIG*` variable (real-git tests for config and environment routes); R5 `tools/lm_doubling.py` `current_commit`/`git_dirty` delegate to `provenance.git_state`; R6 dirty refusal reworded (no `git status --porcelain is not empty` claim; `DIRTY_LINE` updated, logged as a deliberate message change); test helpers strip `GIT_DIR`/`GIT_INDEX_FILE`. Unit radius (ten files) `439 passed`. **Accepted limitations for the owner (referral material):** L1 `.git/info/exclude` can hide an untracked file from `dirty` (closing it with `ls-files --others --exclude-per-directory=.gitignore` makes every worktree with a `.venv` symlink read dirty, so it was not done); L2 files excluded by an in-tree `.gitignore` are not counted; L3 sparse/`core.ignoreStat` checkouts read dirty. WU-0015.1 pre-run checks cover L1 and L2 (see the unit Log). Needs owner review before freeze (seed and provenance code).
- 2026-10-18, claude-sonnet-5-5 (developer): WU-0004c (owner ruling B10) **implemented on branch `wu/0004c-gpu-test`** (from develop 7b6f6e6; not merged): `tests/gpu/test_reproducibility.py`, smoke DEV-0 twice on the GPU, declared tolerance bitwise (tier T0), compare_runs classification; run once under the lock: `1 passed in 414.83s`, 4695 leaves, 0 different, max abs and rel difference 0.0, tier T0. About 0.115 GPU-hours (not in the tally). Pending independent review; the ROADMAP WU-0003.4 row edit is the owner's.
- 2026-10-18, claude-sonnet-5-5 (developer): WU-0004c fix round 1 (review R1 to R7) in `wu/0004c-gpu-test`: skip only with no CUDA (a broken CUDA stack fails), compilation cache off, more settings compared, wrapper context required; one rerun under the lock pending/see unit Log. **Note for the main session and owner (R7):** the GPU hours of `gpu`-tier test runs (this unit: 0.115 h for the first run) are not seen by `tools/gpu_hours.py`, which reads only `run.meta.json`; the main session adds them to the LPC.AUTH.3 tally by hand; a tier-wide gap for the owner's note.
- 2026-10-18, claude-sonnet-5-5 (developer): WU-0004c fix round 1 **done, rerun passed** (`1 passed in 443.39s`, 4695 leaves, 0 different, max abs and rel 0.0, tier T0). **GPU hours of this unit for the LPC.AUTH.3 tally (main session to add by hand): first run 413 s, rerun 442 s, total 855 s = 0.238 h**; `tools/gpu_hours.py` cannot see gpu-tier test runs. Pending a second independent read; the ROADMAP row edit is the owner's.
- 2026-10-18, claude-sonnet-5-5 (developer): WU-0004c fix round 2 (review R8, R9) **done, rerun passed** (`1 passed in 473.63s`, 4695 leaves, 0 different, max abs and rel 0.0, tier T0); new `tests/unit/test_gpu_probe.py` (22 passed). **GPU hours of this unit for the LPC.AUTH.3 tally (main session to add by hand): 413 s + 442 s + 472 s = 1,327 s = 0.369 h in total (supersedes the 0.238 h line above, which covered two runs).** Not merged; the ROADMAP row edit is the owner's.
- 2026-10-18, claude-sonnet-5-5 (developer): WU-0004e **implemented on branch `wu/0004e-citation-seeds`** (from develop e10f65e; not merged): C8 the docstring of `test_regression_ami_delay_lorenz_band` cites Deshmukh et al., arXiv:2003.06509 (Sec. IV.B, Fig. 5) per the researcher's note, docstring only (AST equal); C9 `seeds/development_seeds.json` DEV-1 to DEV-4 `status` unused -> used plus a `note` key (ids, values, schema and DEV-0 untouched; the loader reads only `id` and `value`, no test or hash pins the status). Radius: unit 8 files `406 passed`, integration `test_cli_seeds.py` `8 passed`. **C9 needs owner review before freeze** (seed registry). Note: `seeds/README.md` says "never edit or remove" an entry; only status text was changed, under the owner's ratification of 2026-10-18 (amendments section 36, B9). Pending: independent review.
- 2026-10-18, claude-sonnet-5-5 (developer): WU-0004e **fix round 1** (review R1 to R4) on `wu/0004e-citation-seeds`: registry notes corrected (V6 context checks only for DEV-3/DEV-4; DEV-1/DEV-2 cite the offline-check note; no V4 claim), docstring attribution of 'shallow' to the researcher's reading, Log records that the first registry edit was a script that bypassed the `ask` rule (owner approval of the exact diff pending; not to be merged until then; this round's seed edits by the Edit tool) and the README conflict (owner item). Unit radius `406 passed`, integration `8 passed`.
- 2026-10-19, claude-opus-5-5 (planner): WU-0020 **plan written** on branch `wu/prelim-findings-plan` (from develop 044dae2; not merged): preliminary findings document and data presentation for CONF-1 (internal to owner and student until promotion, QA.11). Unit file `WU-0020-preliminary-findings.md`; detail and owner decisions D1 to D10 in `docs/agent/notes/2026-10-19-preliminary-findings-plan.md`. Sub-tasks .1 to .6 (template, `tools/findings_build.py` with test, DEV-2 dry run, review, poster outline, merge) need no sealed output; .7 to .9 wait for the release (WU-0015.4). Depends on WU-0015.4 for .7; feeds WU-0017. No `lpcstudy/` change. Owner checkpoint: release, D1 to D10, reading (WU-0017.3). Status: planned.

## Added 2026-10-20: extension program, phase H (DEC-0037; claude-opus-5-5, planner)

Exploratory development work: DEV seeds only, labeled, never beside the sealed result, never merged to `main`; the freeze and the sealed track (WU-0016 to WU-0018) are untouched and keep priority. Plans in the unit files; schedule, drop order, risks and owner decisions O1 to O9 in `docs/agent/notes/2026-10-20-extension-schedule.md`; ROADMAP.md §8 (takes effect with the owner's ledger entries listed there).

| Unit | Title | Depends on | Owner checkpoint | Status |
| --- | --- | --- | --- | --- |
| WU-0021 | Two additional attractors: S1 hyperchaotic Rössler, S2 Lorenz-63 at r = 166.1 (S3 Rössler observed through z optional); bitwise regression of the frozen pipeline | DEC-0037 ledger entries (merge and runs only) | scope ruling O1; O3, O8 | planned (.1, .2 running); **due 2026-10-22** |
| WU-0022 | Dysts cross-check of Lorenz-63, Rössler, Chua; attribution of the Chua exponent difference | — | DEC-0010 wording proposal | planned |
| WU-0023 | CP / PLP / A4 comparison on further Dysts systems (first set, pilots) | WU-0021.7 | O9 (cap) | planned; target 2026-10-26 |
| WU-0024 | Descriptive comparison with the Dysts forecasting benchmark (no ranking) | WU-0026.2 for values | none | planned; target 2026-10-24 |
| WU-0025 | Extension and ensemble in the 10/28 materials: `findings_build.py` appendix A, research statement, poster outline | WU-0026.2, WU-0021.9, WU-0023.5, WU-0024.3 (each if ready by 10-26 18:00) | O5, O7; poster wording | planned |
| WU-0026 | Development ensemble records (full, GPU, DEV-1, DEV-3, DEV-4 at develop 3dec086) | runs end | none | in progress (runs launched 05:31) |

Sub-task dependency index:

| Unit | Sub-tasks and their dependencies |
| --- | --- |
| WU-0021 | .1 ← —; .2 ← .1; .3 ← —; .4 ← .2, .3; .5 ← .4; .6 ← .5; .7 ← .5; .8 ← .6, .7; .9 ← .8; .4b (S3, optional) ← .5 passed and .6 passed by 10-21 noon |
| WU-0022 | .1 ← —; .2 ← .1 |
| WU-0023 | .1 ← WU-0021.1; .2 ← .1, O9; .3 ← WU-0021.7, .2; .4 ← .3; .5 ← .4 |
| WU-0024 | .1 ← —; .2 ← .1; .3 ← .2, WU-0026.2; .4 ← .3 |
| WU-0025 | .1 ← —; .2 ← .1; .3 ← WU-0021.2, WU-0022.1; .4 ← .1; .5 ← .2, WU-0026.2 (and WU-0021.9, WU-0023.5, WU-0024.3 if ready); .6 ← .5 |
| WU-0026 | .1 ← runs end; .2 ← .1 |

- 2026-10-20, claude-opus-5-5 (planner): phase H **planned** on branch `wu/ext-plan` (from develop 22483b4; not merged). Unit files `WU-0021-extension-attractors.md` to `WU-0026-dev-ensemble.md`. Critical path WU-0021.2 → .4 → .5 → .6 → .7 → .8 → .9 (10-22), then WU-0023 (10-26), then WU-0025.5 → .6 (10-27). Acceptance criteria fixed in advance, including R1 (smoke DEV-0 of the three frozen systems, CPU, `LPC_THREADS=1`, bitwise equal to a reference made from code equal to `freeze-1`, outside `provenance/` and `seconds`). Can start now without the ledger entries: WU-0021.3, WU-0021.4 on a branch, WU-0022.1, WU-0024.1, WU-0025.1, WU-0026. Needs the owner's ledger entries before a merge or an extension pilot: scope ruling (LPC.PC.1 lists new systems as out of scope) and the ROADMAP §8 amendment.

## Added 2026-10-21: status of phases F and G (claude-sonnet-5-5, developer; closes audit B1 for the records; append-only, the 2026-10-10 rows above stay as written)

The rows below supersede the "planned" status of the WU-0015 to WU-0018 rows of the 2026-10-10 block. Unit files `WU-0015-confirmatory-run.md`, `WU-0016-regeneration.md`, `WU-0017-v3-report.md` and `WU-0018-promotion.md` were written on 2026-10-21 from existing evidence only (ledger seqs, manifest rows, hashes, run logs).

| Unit | Title | Depends on | Owner checkpoint | Status (2026-10-21) |
| --- | --- | --- | --- | --- |
| WU-0015 | Confirmatory run (CONF-1, full preset) | WU-0004.7 | per-action authorization; manifest entry; release of outputs | .2, .2b, .3, .4 done as events (official CPU run 2026-10-19, GPU cross-check 2026-10-20, manifest entry e754601, release seq 20). .1: authorization entered retroactively (seq 15); pre-run checklist not recorded; owner ruling on seq 15 pending (audit M2) |
| WU-0016 | Regeneration by another actor (by ruling, the owner: DEC-0035) and run comparison | WU-0015.3, WU-0003.6 | per-action authorization; manifest entry | .1 to .4 done as events (authorization seq 21, run-2 2026-10-20 by the owner per DEC-0035, T0 compare 20766 of 20766 equal, 0 different, manifest and outputs 15c9eef, release seq 22). Same actor and host: the promoted report must say so (audit M3) |
| WU-0017 | v3 report and figures | WU-0015.4, WU-0016.4 | owner and student read the report | in progress. .1 not executed: two `--report-only` runs on a copy of the sealed `results.json` from the `freeze-1` worktree were refused by the GPU-lock hook (lock held by extension runs); command for the owner in the unit file; ten-number pre-sample on the stored files 10 of 10. .2 not started. .3 pending; owner and student read |
| WU-0018 | Pre-promotion audit and promotion | WU-0017.2 | promotion transaction | planned. .1 pending: audit by 2026-10-21 reused, see audit note `docs/agent/notes/2026-10-21-audit-pre-promotion-conf1.md` (it audits the findings document, not the v3 report). .2 and .3 not started. Open before .3: audit M1 to M4 (owner rulings) |

- 2026-10-21 (later), claude-sonnet-5-5: WU-0017.1 executed (hardened block, CPU, scratch copies, freeze-1 worktree): `RESULTS.md` sha256 `2a4c1d06...4577` on both runs, equal to the stored file; rewritten `results.json` `ae4b0fe5...cebe` equal to the stored one; ten-number sample 10 of 10; H2a(ii) 2 fail, 4 inconclusive. WU-0017.2: figures byte-identical; captions name no experiment or v3 identifier (gap, owner decision). WU-0017.3 pending; owner and student read. WU-0018.1 pending.
- 2026-10-22, claude-sonnet-5-5: status after the promotion audit (`docs/agent/notes/2026-10-22-audit-promotion-conf1.md`: zero blockers, GO for the proposal). WU-0015 and WU-0016: done as events, records as of 2026-10-21 (M2 ruled seq 30; M3 waiver seq 31 and ruling seq 34). WU-0017: .1 and .2 done with the ruled exceptions of seq 36; .3 pending; owner and student read. WU-0018: .1 audit by 2026-10-22 (zero blockers); .2 proposal drafted in `docs/agent/notes/2026-10-22-promotion-proposal.md` (not a ledger entry); .3 not started, premature until WU-0017.3, the waiver note (seq 31 and 33) and the ledger sync are done.

## Added 2026-10-23: close-out of the CONF-1 promotion (claude-sonnet-5-5, developer; append-only, earlier rows stay as written; ROADMAP.md not edited)

| Unit | Status (2026-10-23) |
| --- | --- |
| WU-0015 | done as events; promoted result (ledger seq 40) |
| WU-0016 | done; T0 20766 of 20766 equal; same actor and host by waiver seq 31 |
| WU-0017 | .1, .2 done with the exceptions of seq 36; .3 done (commit 03edc09) |
| WU-0018 | done: .1 audit 2026-10-22, .2 proposal seq 39, .3 promotion seq 40 |

Decision DEC-0044; note `docs/agent/notes/2026-10-23-promotion-closeout.md`. Remaining and owner-held: WU-0019 (retention, governance review), DEF-0001 open, DEC-0043 (WU-0034 re-rendered figures in use), m8, open items listed in the note.

## 2026-10-23 (records-h): phase H records

| Unit | Status (2026-10-23) |
| --- | --- |
| WU-0021 | S1 to S3 implemented (`lpcstudy/systems.py`), reviewed (WU-0021.7, approve), run on DEV-3 at `974519a`; not closed: owner review of the verdict code pending (DEC-0038 A1/A2); extension code is development-only, never to main |
| WU-0023 | S4 to S6 implemented, reviewed (R1/R2 answered by DEC-0039), run on DEV-3 at `392a069`; not closed for the same owner review |
| WU-0026 | done: .1 manifest lines and GPU tally (`week=2026-W43 gpu_hours=6.8125 runs=9`), .2 gate and completeness table in the unit file |

Frozen-pipeline regression reference `lpcstudy-wt/run/ext-ref-fc49d5f` (leafdiff 0 different). Results summary `docs/agent/notes/2026-10-23-extension-ensemble-summary.md`. Gate: ensemble all pass; extension S1 passes, S2 to S6 fail V7 (provisional).

## Added 2026-10-26: phase J, LPC contribution study (claude-opus-5-5, main session; ROADMAP.md §10; ledger seq 47)

Phase I P3 to P6 (WU-0040 to WU-0043) are paused behind phase J (DV-1). Plan and acceptance criteria: `docs/agent/notes/2026-10-26-phase-j-lpc-contribution-plan.md` §5.

| Unit | Title | Depends on | Status (2026-10-26) |
| --- | --- | --- | --- |
| WU-0045 | Analysis specification M-1 to M-8 (applied-mathematician) | — | in progress |
| WU-0046 | Dump schema /3 (developer) | — | in progress |
| WU-0047 | Register DEV-5 to DEV-9; exploration runs DEV-1, DEV-3, DEV-4 (GPU) | WU-0046 | planned |
| WU-0048a | Quick look on the DEV-2 dumps (prototype, old code) | — | in progress |
| WU-0048 | Analysis library: experiments A, B, D | WU-0045, WU-0046 | planned |
| WU-0049 | Experiments C, E | WU-0048 | planned |
| WU-0050 | Exploration report | WU-0047, WU-0049 | planned |
| WU-0051 | Freeze analysis and replication rule; replication runs DEV-5 to DEV-9 | WU-0050 | done |
| WU-0052 | Replication analysis and phase J report | WU-0051 | done |

- 2026-10-26 (later), claude-opus-5-5 (main session): phase J status.
  - Done: WU-0045 (with addenda R1–R3 and S1–S4), WU-0046 and WU-0046b (dump /3), WU-0047 (DEV-5 to DEV-9 registered; exploration runs DEV-1, DEV-3, DEV-4), WU-0048a, WU-0048, WU-0049, WU-0049b, WU-0050 (exploration report), WU-0051a (`phasej` preset; hook amendment seq 50 on develop, active once on main), WU-0051b and WU-0051c (replication tool, r measurement).
  - WU-0051: analysis frozen at tag `phasej-freeze` (0929a9a, `docs/agent/notes/2026-10-26-phase-j-freeze.md`); DEV-5 to DEV-9 running at `phasej` from `lpcstudy-wt/run/phj-freeze`.
  - Next: WU-0052, the replication analysis (run once) and the phase J report.

- 2026-10-26 (end of day), claude-opus-5-5 (main session): phase J complete on development seeds.
  - WU-0051 done: DEV-5 to DEV-9 at `phasej`, all exit 0; Chua fails V1 on DEV-7 and DEV-8 (provisional, not redrawn).
  - WU-0052 done: frozen analysis once per seed, replication rule once (1421 replicated, 3 point, 56 contradicted, 1805 not replicated of 3285). One departure, an `--abd` path in the freeze note's command, recorded there. Report `docs/agent/notes/2026-10-26-phase-j-report.md`. DEV-5 to DEV-9 marked used.
  - Owner decisions: confirmatory round (which claims); optional Chua V1 diagnosis; `pooled_floor_count` docstring. The lock-hook fix (seq 50) goes to main with the next merge (owner, 2026-10-26).

- 2026-10-27, claude-opus-5-5 (main session): phase J confirmatory round (plan `docs/agent/notes/2026-10-27-phase-j-confirmatory-plan.md`, ROADMAP §10.1).
  - Done: Chua V1 diagnosis (DEF-0031, DEF-0032); WU-0053 pre-registration draft `docs/study/preregistration_phase_j.md` (P-1 to P-3, P-6, P-7 pending); WU-0054 merged (54975c7).
  - WU-0055 rehearsal: chain runs end to end (all exit 0, evaluator 48 rows), but the bitwise GPU regeneration criterion fails on DEV-5 (DEF-0033; DEV-6 bitwise). Note `docs/agent/notes/2026-10-27-phase-j-rehearsal.md`. Needs the owner's regeneration ruling.
  - Freeze gate `freeze-j` on develop: unit 2234 passed, integration 31 passed; slow and gpu tiers next.
- 2026-10-27 (later), claude-opus-5-5 (main session): phase J confirmatory round, ready for the owner.
  - Owner ruling seq 54 ("choose recommendation A"): GPU regeneration not expected bitwise; differing leaves and claim rows reported (pre-registration §5, §8 item 7). DEF-0033 accepted. WU-0055 closed; P-1 and P-2 closed.
  - Freeze gate `freeze-j` on develop 632c332, all tiers once with `LPC_GATE=freeze-j`: unit `2234 passed in 160.22s`; integration `31 passed in 557.32s`; slow `210 passed, 14 warnings in 2286.98s` (the Option C ROADMAP-bound records, not asserted by design); gpu `1 passed in 311.25s` (smoke DEV-0 twice, T0 bitwise, 0 differing leaves). After the gate, only documents and the ledger changed (merge of `wu/0055-regen`).
  - Owner acts pending: P-6, P-7; approval of the pre-registration (sha256 of the three files); merge develop → main with the lock-hook amendment (seq 50) and tag `freeze-j` (P-3, WU-0056); seal CONF-5 to CONF-9; official and regeneration runs (WU-0057).
- 2026-10-27 (later), claude-opus-5-5 (main session): owner ruling seq 55 lifts the provisional label on Chua DEV-7 and DEV-8 (phase J report §10; DEF-0031 note). No reading changes.
- 2026-10-28, claude-opus-5-5 (main session): phase J confirmatory round run and analyzed.
  - Owner ran the ten sealed runs (all exit 0, gate passed on every system and seed) and the sealed analysis (ledger seq 65 release, seq 66 DEF-0034 workaround; all steps exit 0).
  - Verdicts (official runs): 48 rows, confirmed 47, not confirmed 1 (J-A4 Lorenz-63, 3 of 5 seeds; two seeds undetermined by the n_eff guard). Report `docs/agent/notes/2026-10-28-phase-j-confirmatory-report.md`.
  - Regeneration (§5): 0 of 48 claim rows differ; v3 words identical. Leaves: CONF-7 bitwise; CONF-5, 6, 8 the DEF-0033 pattern; CONF-9 network weights differ (DEF-0035, opened).
  - Remaining for WU-0058: auditor pass; owner rulings on DEF-0034 and DEF-0035; promotion.
- 2026-10-28 (later), claude-opus-5-5 (main session): owner rulings seq 67 (DEF-0034 accepted, command form only) and seq 68 (DEF-0035 accepted as a limitation). WU-0058 remaining: audit of the report (owner runs `/audit`), then promotion.
- 2026-10-28 (later), claude-opus-5-5 (main session): audit of the phase J confirmatory report (owner's command): zero blockers, 1 major, 9 minor (`docs/agent/records/audits/2026-10-28-phase-j-confirmatory.md`). M1 fixed (every differing leaf now listed, `docs/agent/records/phase-j-regen/`); minors addressed in the report. Next: promotion (owner).
- 2026-10-28 (later), claude-opus-5-5 (main session): promotion package `promoted/phase-J/` (byte-equal copies, manifest `promoted/phase-J.sha256`). Owner acts pending: the promotion ledger entry; merge develop → main.
- 2026-10-28 (later), claude-opus-5-5 (main session): phase J promoted and merged to main by the owner (a160924). Presentation figures at the owner's request: `tools/phasej_figures.py` → `docs/agent/notes/2026-10-28-phase-j-figures/` (F1 to F5, made after the freeze, no new statistic, `promoted/phase-J` unchanged).
- 2026-10-29, claude-opus-5-5 (main session): figures merged to main (c68b462, owner). Interpretation guide for the owner and the student: `docs/agent/notes/2026-10-29-phase-j-interpretation-guide.md`, values printed from `promoted/phase-J` by its `.values.py` (no statistic, no development or CONF-1 numbers).
- 2026-10-29, claude-opus-5-5 (main session): unified results guide `docs/results_guide.md` (CONF-1 and phase J, words and stored values only, no comparison across the two) and judges' README updated with both results, at the owner's request for a new release (tag `phase-j-promoted`). CONF-1 words checked against `promoted/CONF-1/results.json` and phase J verdicts against `promoted/phase-J/confirm/confirm.json`: 0 mismatches.

## 2026-12-22: RQ5 Central Fair campaign (done) and December cleanup

- RQ5 (T5a to T5f) ran on design seeds DEV-1 to DEV-4 and held-out development seeds DEV-10 to DEV-14 under plan `docs/agent/notes/rq5/plan-master.md` (RQ5-01 to RQ5-21). Report `docs/agent/notes/rq5/report.md` (v3); release `docs/release/rq5-central-fair/`. Merged to main 2026-12-01 (ledger seq 73).
- Headline readings (report, "Summary of results"; all DEVELOPMENT, provisional thresholds): H5a, H5b `h5a_holds` False, `h5b_holds` False; T5a "U95 not below 1.20 (provisional margin), all three"; T5b "does not meet"; T5d "faithful True, stable False, all three"; T5e "empirical better (average, Lorenz-63); LPC policy better (Rössler); not resolved (Chua)"; T5c "library: LPC higher on 5 of 5 seeds, all three systems; noise: mostly no difference shown".
- Cleanup, 2026-12-22:
  - B2 label fix: pooled analyses now label all pooled seeds. Stored outputs are unchanged.
  - Worktrees under `lpcstudy-wt/` and `.claude/worktrees/` removed, after their ignored files were archived to `../worktree-archive-2026-12-22/runs.tar.zst` (paths relative to the `chaos/` folder; list in `archived-paths.txt`).
  - `ROADMAP.md` is no longer hash-tracked by the ledger (owner, 2026-12-22: "if git can track it, that's sufficient").
  - Runs and tests go through `jobpool` when it is installed.
- Still open: phase I P3 to P6 paused (resume or retire is the owner's call); WU-0019 owner-held.

## 2026-12-24: queue closed

- 2026-12-24, claude-opus-5-6: this queue is closed and stays as a record. The status and the open decisions are in `ROADMAP.md`.
