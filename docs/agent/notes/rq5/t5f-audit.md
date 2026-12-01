# T5f recovery: adversarial audit

Auditor: claude-fable-5-2, 2026-11-21, branch `wu/rq5-central-fair` at c2ddc63. Read-only apart from this file. No held-out stage was run, nothing was written under `runs/dev/rq5/heldout/`, and no held-out result value was opened. Held-out material I read: `heldout/stages.jsonl` (stage names, events, times, commits) and directory listings. One CPU computation was run, on design seeds DEV-1 to DEV-4 only (script `count_pool.py` in the session scratch directory, not committed). Every count below is DEVELOPMENT (DEV-1 to DEV-4), not a held-out result.

## Verdict

- **Root cause: correct and complete** for T5b. I reproduced the pool counts independently.
- **Recommendation: B, but not as written.** Two blockers and five major findings must be closed first. If the owner does not want to carry them, A is the clean choice. C1 is not recommended.
- **The finished stages are not put at risk by the fix itself.** The risk in B lies in the wording of the record, the new freeze machinery, and outcomes that are not yet pre-declared.

## What I checked myself

| Check | Result |
|---|---|
| Pooled DEV-1 to DEV-4 primary origins for every T5b row of `sweep.VARIATIONS`, counted with my own distinct-state count (not `distinct_states`) | Matches the cause note's table in every cell. The only empty pool is Rössler, noise 0.005, theta 0.2 (0, 0, 0, 0 per seed). Smallest non-empty pools: Rössler labeled=0.1 (4) and the 5 % comparator, 1 % at theta 0.3 (7). |
| `git diff rq5-freeze 563b877 -- <CODE_PATHS>` | Empty. Every stage record carries 563b877. |
| `git diff --stat rq5-freeze HEAD -- <CODE_PATHS>` | Only the two report tools (D17). `lpcstudy/` is unchanged. |
| Exception handlers in `lpcstudy/rq5/*.py`, `tools/rq5_heldout.py`, `tools/rq5_freeze_check.py` | None catches `ValueError` or a broad class without re-raising. M3 holds today. |
| `_cached` call sites | `variation.py:386` and `variation.py:537` only, reachable only with `overrides.json`, so only from t5f. |
| AM-22 sentence "The same guard applies to Rössler at 0.5 % in T5f" | Present at the tag; introduced in 2a037bf (2026-11-15), before any held-out run. |
| DEV-2 dry-run artifacts (`runs/dev/rq5/analysis/t5f/`, logs) | Confirm the cause note's section (b). See F2. |
| Note file times | The plan (05:08) fixed the one-branch fix before the cause note (05:51) and before `primary.json` was printed. |

## Findings

### Blockers (for option B as written)

**F1. The plan asks the owner to record a statement that is false.** `t5f-recovery-plan.md:90` (decision 2) and `:52` (B6, "the confirmation that no partial T5f content was read") ask for a ledger entry that no content of `heldout/t5f/` was read. `t5f-failure-cause.md:10` states that `heldout/t5f/t5b/DEV-10/base/primary.json` was printed. That file holds held-out estimates and intervals.
- Provision: AM-2 (`plan-master.md:62`), "A crash before any output is read is restarted from scratch". After a read, AM-2's only path is "fixed in a new commit; the corrected result is reported as a post-hoc variant beside the first". Also PRIME.5 (a false ledger record).
- Consequence: the AM-2 crash-restart clause is not available. A restart is possible only as an explicit owner exception to AM-2.
- How much leaked: one seed's T5b base row for two systems and their average. The pooled held-out T5b result was already in the report drafts. The fix was specified before the print, its outcome depends only on DEV-1 to DEV-4, and AM-22 names it. I judge the practical leak small, but it is the owner's judgement, not an agent's.
- Fix: AM-44 states the read exactly as the cause note does, names it an exception to AM-2, and drops the "nothing was read" confirmation. The agent that printed the file takes no part in the choice of option or in later T5f work. Every T5f table carries "produced after a post-freeze code fix and one restart (AM-44); one partial output had been read". The values are not copied anywhere.

**F2. The pre-freeze rehearsal record is incomplete and partly wrong, and it was an input to the freeze.** `rq5-17-frozen-spec-notes.md:50-52`. This must be corrected under every option, A included.
- Provision: PRIME.4 (count and report, never skip silently), PRIME.2 (a check claimed more broadly than it ran).
- Evidence: `analysis/t5f/t5b/DEV-2/noise=0.005/` and `noise=0.02/` hold `overrides.json` only; `analysis/t5f-t5b.log` is empty; `analysis/t5b-rows.log` shows the later rows ran for lorenz63 and chua only, through a driver that printed `ERR ValueError` and went on.
- Fix: append a dated correction to the notes file (do not edit line 50), and add the disclosure of section "Disclosure" below to the report.

### Major

**F3. The four mechanical checks do not cover everything that "the finished stages remain valid" needs.** `t5f-recovery-plan.md:28-34`. M2 to M4 are logically sound for `distinct_states`: the old code raises on every empty input, nothing swallows the error, and every finished stage ended normally. What is missing:
1. **Finished outputs are not protected from the new restart code.** `begin_stage` moves directories (`tools/rq5_heldout.py:200-205`) and will be edited. Nothing proves `heldout/{t5a,t5b,t5d,t5e,family,t5c}`, the per-seed `t5c_analysis.json` files and the DEV-10 to DEV-14 stores are untouched. Fix: a SHA-256 manifest of those files (hashes only), written before any change, stored in `rq5-frozen-2.json`, and verified after the restart.
2. **`guard.py` is a changed unit that every finished stage executed** (`resolve_seed` -> `freeze_exists`, `guard.py:177`). M1 files it under "infrastructure" with no equivalence argument. Fix: state it (the guard returns the registry seed or raises; it computes nothing else) and check that the seed values in `seeds/development_seeds.json` are unchanged. That file is outside `CODE_PATHS` (`guard.py:27`) and did change after the tag: status "unused" to "used" for DEV-10 to DEV-14, values untouched.
3. **`tools/rq5_heldout.py` holds the finished stages' own logic** (`_run`, `supporting`, `family_record`, `t5c_consistency`, `stage_models`, `verify_models`). The plan says changes are "within the functions listed in `rq5-frozen-2.json`" but does not list them. Fix: name them in AM-44 before any code is written: `execute`, `begin_stage`, and nothing else in that file.
4. **M1 hashes `.py` files only.** No non-Python file is tracked under `lpcstudy/` today, so this is a wording gap. Fix: require the plain `git diff --stat` between the tags to list exactly the expected files.
5. **The checker certifies itself.** `rq5_freeze_diff.py` lives in tag 2 and decides whether tag 2 is acceptable (the deferred R19 has the same shape). Fix: the owner reads `git diff rq5-freeze rq5-freeze-2 -- lpcstudy`, and AM-44 records the SHA-256 of that diff.
6. **Environment.** Nothing compares package versions or thread settings between the first run and the restart. E3 depends on it. Fix: record `pip freeze` and the thread variables in `rq5-frozen-2.json`.
7. **M4 cites one stage log.** `stages.jsonl` was replaced by hand once (D10, `report.md:517`; the older log is `heldout/stages-aborted-1-ngrc-DEV-10.jsonl`). It does not affect the argument, because ngrc does not call `distinct_states`, but M4 should name both files.

**F4. The rehearsal B5 cannot catch two classes of failure.** `t5f-recovery-plan.md:50`.
- A single evaluated seed never exercises a cache hit from another seed's model, nor the seed loop of `persistence.analyze` (`persistence.py:149`). Fix: rehearse with two design seeds in the frozen order for T5b and T5e (for example DEV-1 then DEV-2); T5c can stay at one seed.
- Paths that depend on the held-out seed's own data cannot be rehearsed at all: the recalibration row adds the evaluated seed's first 200 states to the pool (`variation.py:374`), and `_score_t5b` and the T5c guards act on evaluated data. For Rössler `changed=200`, the pool is A 23, D 42 (DEV-1 to DEV-4); estimability needs both at 50, which is very unlikely but not provable. The stop rule covers this. Say so in AM-44 instead of presenting the rehearsal as complete.
- DEV-2 is in the training pool, so the rehearsal is in-sample. It tests plumbing only.

**F5. Outcomes that can still move after the restart are not pre-declared** (QA.12, LPC.PC.7). Fix each in AM-44 before the tag:
- **E3 mismatch.** The plan says "stops the work for diagnosis" (`:39`), but by then the full T5f result exists. My suggestion: the result is reported with the mismatch disclosed, no rerun.
- **A refusal before the start record.** A restart that the new freeze check refuses before `begin_stage` writes anything should not consume the single attempt. Anything after the second start record does.
- **C1 as a fallback.** If the restart fails, the T5a rows would again exist. State now that the stop rule means A, with no C1.
- **"Same-shape" fixes found in rehearsal** (`:50`). Each one must be listed in AM-44 with its design-seed evidence. Cap it: any change outside an empty-or-missing-input guard ends B.

**F6. The cache omits the learner seed: accepted design with an undisclosed consequence, not a defect to fix.** `variation.py:378-380`, `:534-536`, `:447`.
- Sharing models across held-out seeds is frozen (`rq5-17-frozen-spec-notes.md:9`; frozen spec `t5f.variation_rules.cache`). No frozen rule says the learner seed follows the evaluated seed.
- Consequences: the shared models carry DEV-10's learner seed for all five seeds; results depend on the frozen seed order; and for DEV-11 to DEV-14 the R = 200 model uses the evaluated seed's learner seed while its R0 partner uses DEV-10's.
- **It does not affect any finished stage.** Those use the frozen model files under digest check, never `_cached`.
- Fix: do not change it (a change now would be a post hoc analysis choice and would break M1). Disclose it in one sentence under the T5f tables, and keep the seed order and the empty cache.

**F7. Variation rows and the base use different class sets, so some T5b persistence differences compare different statistics.** New, from my counts (DEV-1 to DEV-4, minimum 50 distinct states, `t5b_train.py:274-280`):

| Row | lorenz63 classes | chua classes |
|---|---|---|
| base | A, B, C, D | A, D |
| noise=0.02 | A, B, C, D | A, B, D (B = 54) |
| noise=0.05 | A, B, C, D | A, B, D (B = 92) |
| library=31623 | A, B, D (C = 40) | A, D |
| labeled=0.3 | A, B, D (C = 24) | A, D |
| labeled=0.1 | A, D (B = 27, C = 8) | A, D |

`persistence.read_pair` guards only differing system sets of the averages (`persistence.py:97-104`), not differing class sets. This is frozen design (R24 was deferred), so it is not to be changed. Under B, the T5f T5b table must state the class set of each row beside its reading.

### Minor

- **F8.** `rq5-17-frozen-spec-notes.md:50` says "T5e: all 15 rows run". The dry run holds 11 (base and 10 variations), which is the full T5e set. The count is wrong, not the coverage.
- **F9.** Same line: "the lorenz63 noise 0.02 cell was fitted (NGRC, 257 s) and read". The fit is in `analysis/ngrc-sweep-DEV-2.log`. `analysis/t5f/t5a/DEV-2/noise=0.02/` holds `overrides.json` only, so no stored artifact supports "read".
- **F10. Scope (SIMPL).** The AST-hash tool, per-stage tags, P1b and `authorized_restarts` are a second freeze system written after results were seen. A pinned textual diff (F3.5) gives the same assurance with less new code inside tag 2. Keep the guard and restart changes to the minimum that lets one restart run.
- **F11.** AM-2 says "There is one `rq5-freeze` tag". AM-44 must amend that sentence and P3's "once" explicitly.
- **F12.** `tools/rq5_label_report.py:22` raises on a seed with zero primaries (the cause note says so). It is a development tool; the fix in `distinct_states` also removes that failure.

## Answers to the five questions

**1. Root cause.** Correct and complete. Every other T5b training pool is non-empty, cross rows return before training on mixed history widths (61, 37, 61), and library 1e5 returns before training. I found no other unguarded empty reduction on the T5f path beyond those the cause note lists. T5c and T5e do not condition on failed origins. What stays unproven is behaviour on held-out data (F4).

**2. Post hoc and leakage.** The fix itself is not post hoc in outcome: AM-22 fixed the reading on 2026-11-15, and the trigger depends on training data only. What looks post hoc is the process: the fix follows the held-out readings of H5a, H5b and T5b to T5e, one partial T5f file was read (F1), and the rules for what happens next are not all written (F5). The cache seed is covered in F6.

**3. Equivalence checks.** Sufficient for the narrow claim "`distinct_states` computes the same on every input a finished stage gave it". Not sufficient for "the finished stages remain valid under `rq5-freeze-2`": add the items of F3.

**4. The unrecorded dry-run failure.** See the next two sections.

**5. Recommendation.** See the last two sections.

## Claims in `rq5-17-frozen-spec-notes.md` that rest on the 2026-11-17 rehearsal

The rehearsal ran on uncommitted code before 0955f03 and 6b74acd, through ad hoc row loops, not through `persistence.analyze`. **No row was rehearsed on the frozen code, and the frozen entry path was never run end to end on design seeds.**

| Claim (line) | Status |
|---|---|
| "T5e: all 15 rows run (library 1e5 guarded)" (50) | Coverage true, count wrong (11). Pre-freeze code. |
| "T5b: noise 0.05 with comparator, library 1000, labeled 0.1, changed 200 (with R0) and library 1e5 run" (50) | True only for lorenz63 and chua. Omits: noise 0.005 raised; noise 0.02 produced nothing; library 3162, 31623 and labeled 0.3 were not run; Rössler ran in the base row only. |
| "the cross-system rows return the guard" (50) | The first run raised a concatenation `ValueError` (`t5b-rows.log`); the guard came from a later fix and rerun (`t5b-cross.log`, 17:01). Outputs exist. |
| "T5c: base, labeled, changed, loso, to_hyper, higher_dim, horizon 2 and library 1000 run on lorenz63" (50) | True as worded: lorenz63 only, 8 of 16 rows. Not stated: noise 0.005 has no output. |
| "T5a: the horizon rows run ..., lorenz63 noise 0.02 cell was fitted and read" (50) | Horizon rows true. "Read" has no artifact (F9). |
| "The other T5a sweep cells ... are reported as missing, with the guard" (50) | Those directories hold `overrides.json` only, so the guard output was not produced in this run. |
| "Aggregation (`_pairs`, `read_pair`, comparator) was run over the stored T5b, T5c and T5e rows" (50) | Only over the rows that existed: no Rössler key, no 0.5 % or 2 % T5b row. |
| "Defects found and fixed on the way" (52) | Incomplete: the 0.5 % `ValueError` is absent. |
| Timing table: "T5b about 5 min per (system, condition) training", "15 conditions x 2 estimable systems" (38, 46) | Built from the restricted rows; assumes Rössler is never trained. |
| "126 passed" and the freeze-check line (54) | Not from the rehearsal; not checked here. |

The other held-out stages do not lean on this rehearsal: they finished on the frozen code, and their models are digest-checked. The damage is to the pre-freeze review, which was told T5f had been exercised.

## Disclosure (required under A, B or C1)

1. T5b `noise=0.005` raised on DEV-2 on 2026-11-17, before the tag. It was not recorded, and the row was then run without Rössler.
2. The pre-freeze review did not know. The notes file gets an appended, dated correction.
3. No T5f row was rehearsed on the frozen code.
4. One partial held-out T5f file was printed during the investigation; its values were not used, compared or recorded.
5. The cause, with the design-seed count (0 failed origins on each of DEV-1 to DEV-4).
6. The cache learner seed (F6) and the class sets (F7), if T5f is produced.

## Recommendation for the owner

**B, amended.** Reasons:
- The outcome of the fix was written down six days before the first held-out run, and it depends only on the training seeds.
- The change to analysis code is one branch that the finished stages provably never reached.
- T5f is the only robustness evidence of the study. Its readings are descriptive and enter no hypothesis test.
- There is no deadline, and the cost is about a day of CPU.

Conditions: F1 and F2 closed first; F3 items 1 to 3 and 5 added; the two-seed rehearsal (F4); the pre-declared outcomes (F5); the disclosures of F6 and F7; the machinery kept small (F10).

**Choose A instead** if the owner prefers not to state an exception to AM-2 in the report. A is fully defensible and costs only the robustness section. **Not C1:** it reads outputs of a failed stage under a rule written after the crash, needs new code anyway, and gives a strict subset of what B gives.

## Owner-only acts

1. Choose A, B or C1.
2. Decide whether the printed `primary.json` is acceptable, and approve the wording that discloses it. Do not sign "no content was read".
3. Append AM-44 to `plan-master.md`: the exception to AM-2 (second tag, second start of t5f), the fix, the allowed function list, the stop rule and the F5 outcomes.
4. Append the ledger note with the approving words.
5. Read the diff between the tags and create `rq5-freeze-2`, or authorize it explicitly.
6. Authorize the single t5f restart.
7. Approve the appended correction to `rq5-17-frozen-spec-notes.md` and the report disclosures (D13, new D18).
8. Under A: declare T5f closed as not produced.
9. Any later merge to `main`.
