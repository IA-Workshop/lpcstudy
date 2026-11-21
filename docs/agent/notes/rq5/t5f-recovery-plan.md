# T5f recovery plan (proposal for the owner; nothing run)

Planner: claude-opus-5-5, 2026-11-21, branch `wu/rq5-central-fair` at cf24b07. Read-only: no stage, analysis or held-out output was run or opened; only file names, sizes and modification times under `runs/dev/rq5/heldout/t5f/` were listed. Inputs: `plan-master.md` (AM-2, AM-3, AM-22, AM-39 to AM-43), `rq5-frozen.json`, `lpcstudy/rq5/guard.py`, `tools/rq5_freeze_check.py`, `tools/rq5_heldout.py`, `lpcstudy/rq5/{persistence,variation,diagnosis,t5b_train,explain}.py`, `report.md` (section 9, D13, D17), `runs/dev/rq5/logs/{t5f.log,status.txt,freeze-after-t5f.log}`, `heldout/stages.jsonl`. The cause itself is the subject of `t5f-failure-cause.md` (sibling, not yet present); this plan is conditional on it (section 5).

## 1. Facts that constrain every option

1. **Stage log.** ngrc x5, t5a, t5b, t5d, t5e, family and t5c each have one start and one end; every record carries commit 563b877, whose `CODE_PATHS` equal the tag 4ab2286 (code_commit 6b74acd). Every `freeze-after-<stage>.log` up to t5c passes spec, P1, P2, P3. t5f has start + error (886 s); its freeze log passes P1 and P2 and fails P3.
2. **Where it failed.** `persistence.analyze` -> T5b rows -> `_t5b_system` -> `t5b_train.train_system(train, ...)` -> `diagnosis.distinct_states`, with `np.max` of an empty `state_index`. `train` holds the **DEV-1 to DEV-4 training tables** at the row's condition, so the cause is decidable from design-seed data alone. From file times only: T5a rows of all five seeds were written 04:19:00 to 04:19:21; T5b DEV-10 base at 04:29:43 (training of 3 systems about 10 min); `cache/t5b-lorenz63-0.005-...` at 04:33:45; the crash at 04:33:46 is the next system in the order lorenz63, rossler, chua, i.e. very likely the Rössler training pool at rho = 0.5 %. AM-22 already states: "The same guard applies to Rössler at 0.5 % in T5f", i.e. the expected reading is "not estimable (class count)".
3. **The defect was probably visible before the tag.** In the RQ5-15 DEV-2 dry run (2026-11-17), `analysis/t5f/t5b/DEV-2/noise=0.005` and `noise=0.02` hold only `overrides.json`, and the dry-run cache has no `t5b-rossler-0.005` entry; `analysis/t5f-t5b.log` is empty, so the error is unconfirmed. `noise=0.02` also failing points to a possible **second defect** (no `*-0.02-*` T5b cache entry at all). The cause note should settle both.
4. **No held-out stage can start today.** P2 fails because of the report tools (D17), and P3 fails because t5f has no end. Also, `execute()` runs the freeze checks *before* `begin_stage`, so `--restart-aborted` can never be reached while P3 reports t5f, and `require_empty_cache` runs before the aborted outputs are moved. AM-2's crash-restart clause therefore cannot be used with the frozen tool: **any rerun of t5f needs a code change and so a new freeze.**

## 2. Options at a glance

| | A: close | B: fix + `rq5-freeze-2` | C1: partial rows | C2: restricted rerun |
|---|---|---|---|---|
| Code changed | none | `distinct_states` (one guard branch) + freeze infrastructure | new read-only assembler | `rq5_heldout.py` (`spec_for`) + freeze infrastructure |
| Stages rerun | none | t5f only, once, from scratch | none | t5f only |
| Compute | 0 | rehearsal 3 to 5 h + t5f 8 to 18 h CPU (est.) | seconds | as B |
| T5f coverage | none | full matrix | T5a rows only (11 x 5 seeds) | full minus Rössler T5b rows |
| Post-hoc risk | none | low (outcome fixed by AM-22) | low to moderate | moderate (drops rows the design keeps) |

Not considered further: rerunning everything under a new tag (ngrc 25.98 h measured + t5c 4.3 h + minutes) would create second readings of H5a/H5b and T5c and is worse on both cost and post-hoc grounds.

## 3. Option B in detail (the fix and a second freeze)

**B1. The fix.** In `diagnosis.distinct_states`, prepend one branch: if `np.size(state_index) == 0`, return `{name: 0 for name in labels}`; the old body follows unchanged. A count of an empty set is 0 by definition; `train_system` then reports `estimable: False` and `_t5b_system` returns the existing guard "not estimable (class count)", the path the Rössler base already takes (its 52-byte cache entry). No threshold, theta, grid, B or reading rule changes. The training-pool count (DEV-1 to DEV-4, design data) is recorded in `rq5-frozen-2.json` so the zero is counted, not silent (PRIME.4).

**B2. Why the earlier stages stay valid (rule and mechanical checks).** Rule: *a stage that finished under `rq5-freeze` stays valid under `rq5-freeze-2` if every code unit that differs between the tags either is unreachable from it or computes, on every input that stage gave it, exactly what the old unit computed.* Checked by a new `tools/rq5_freeze_diff.py` (frozen in tag 2), run before the tag and inside P2:
- **M1, changed-unit set.** For each `.py` in `CODE_PATHS`, hash the normalized AST (no line numbers) of every function, method, class and module-level statement at both tags. Pass iff the numerical changes are exactly `lpcstudy/rq5/diagnosis.py::distinct_states`, the infrastructure changes are within the functions listed in `rq5-frozen-2.json` (guard, freeze check, held-out tool, the new diff tool), the new files are `tools/rq5_report_{figures,tables}.py` and `rq5-frozen-2.json`, and `rq5-frozen.json` and the NGRC draft are byte-identical. Old and new hashes are listed in `rq5-frozen-2.json`.
- **M2, shape.** The new body (docstring removed) equals `[If(size test, [Return])] + old body` by AST equality. So the new function equals the old on every input with a non-empty `state_index`, and the old raises `ValueError` on every empty one.
- **M3, no swallowed error.** An AST scan of the modules on the call chains (`diagnosis`, `t5b_train`, `explain`, `persistence`, `variation`, `tools/rq5_heldout.py`) finds no handler that catches `ValueError`, `Exception` or `BaseException` without re-raising. Today there are only `KeyError` (diagnosis.py:68), `FileNotFoundError` (persistence.py:152, 161) and the re-raising `BaseException` in `execute`.
- **M4, stage records.** Each finished stage has one start and one end, and its record commit equals `rq5-freeze` on `CODE_PATHS`. With M3, an empty call would have ended that stage with an error record, so no finished stage reached the new branch.

Conclusion: t5b and t5d (the finished stages that call `distinct_states`, through `diagnosis.run` and the AM-43(f) refits, and through `explain.response_gates`) and every other stage compute identically under tag 2. ngrc, t5a, family, t5c and t5e do not reference the function at all (static check: no name `distinct_states`, `t5b_train.train_system` or `explain` in `t5a`, `shift`, `family`, `ngrc_stage` or `policy`). Coverage tracing was rejected: it would re-execute held-out analyses, including 26 h of ngrc, to show what M2 to M4 already prove.

**B3. Bit-identity checks that write no held-out output.** By M2 to M4 the earlier outputs are bit-identical by construction. Empirical confirmation:
- **E1** (unit, exact): the old function (from `git show rq5-freeze:...`) against the new one on random non-empty inputs and edge cases (one element, repeated states, labels absent): exact equality. Empty input: all zeros. Reference: the definition and the old code. Tolerance: 0 (integer counts).
- **E2** (design seeds, scratch copy): under the candidate code, recompute `tools/rq5_label_report.py` and the DEV-1 to DEV-4 `train_system` category counts, and compare them bitwise with `rq5-12-label-report.json` and `analysis/t5b/t5b_categories.json`.
- **E3** (inside the one restart, no extra run): the restarted t5f recomputes the 60 T5a rows and the DEV-10 T5b base. Their `primary_stars.npz` (and `primary.json`, unless it holds times) must be SHA-256 equal to the copies moved to `aborted/t5f-1/`. Only "equal / differs" is printed; a mismatch stops the work for diagnosis and is reported.
- **E4** (optional, not recommended): a hash-only rerun of the held-out t5b and t5d stages on a scratch copy. `t5b_train.predict_heldout` writes `t5b_predictions.npz` into the seed cells and skips cells that already have it, so this would need full copies of the held-out stores. It is a second execution against P3's "once", and it adds nothing to M2 to M4.

**B4. Guard and freeze-check changes** (infrastructure, each with tests):
- `guard.py`: `FREEZE_TAGS = ("rq5-freeze", "rq5-freeze-2")`; add `rq5-frozen-2.json` to `CODE_PATHS`. `freeze_problem` keeps the tag-1 checks, and adds: tag 2 holds the frozen-2 file, its `code_commit` is an ancestor of tag 2 and is followed by no code change, P2 holds against tag 2, and M1 holds between the tags.
- `rq5_freeze_check.py`: **P1a** as now, against `rq5-freeze` (seed stores). **P1b**: tag 2 is later than the t5f error record and earlier than every file under `heldout/t5f/`. **P2** per stage: stage s against `stage_tags[s]` from frozen-2 (all finished stages to tag 1, t5f to tag 2), plus **P2-0** = M1 to M3. **P3**: driver `meta.json` commits still against `rq5-freeze`; stage records against their tag (M4); a second start is accepted only for a stage listed in `authorized_restarts` whose first attempt ended in "error" and whose outputs sit in `aborted/t5f-1`.
- `rq5_heldout.py`: for an authorized restart, accept the start + error state, call `begin_stage` (which moves the outputs) before `require_empty_cache`, and allow it once. `heldout_spec()` is unchanged, so `rq5-frozen.json` still equals `spec_from_code`.
- New `docs/agent/notes/rq5/rq5-frozen-2.json`: base tag, `code_commit`, the allowed units with hashes, `stage_tags`, `authorized_restarts`, the training-pool count behind the fix, the rehearsal record (commit, seed, exit, wall time, missing list) and the stop rule.

Blast radius (unit): `test_rq5_diagnosis.py`, `test_rq5_t5b_train.py`, `test_rq5_explain.py`, `test_rq5_variation.py`, `test_rq5_guard.py`, `test_rq5_freeze_check.py`, `test_rq5_prefreeze.py`, plus a new `test_rq5_freeze_diff.py`. Integration: `tests/integration/test_rq5_stages.py`, because the stage runner changes.

**B5. Rehearsal before the tag.** Run the whole T5f matrix (all tests, all 16 variations) on DEV-2 through `persistence.analyze` in a scratch copy with a fresh root and the candidate code. It must finish with 0 exceptions. This replaces the incomplete 2026-11-17 dry run (fact 3). Estimated 3 to 5 h of CPU; it also measures the per-seed time. A further defect found here may be fixed before the tag only if it has the same shape (a missing or empty input mapped to a reading the frozen rules already state) and passes M1 to M4. Otherwise stop and take option A.

**B6. Amendment and ledger (owner-only).** **AM-44** is appended to `plan-master.md` by the owner. It covers: the defect, its cause (training data only), the fix and the AM-22 rule it implements, tag 2 and the stage-tag map, the validity rule with M1 to M4 and E1 to E3, the one authorized t5f restart (outputs moved unread to `aborted/t5f-1` and counted), the rehearsal and the **stop rule**: if t5f fails under tag 2, it is closed as not produced, and there is no third freeze. The **ledger note**, also appended by the owner, records the approving words for: choosing B, AM-44, tag 2, the restart, the stop rule, and the confirmation that no partial T5f content was read. No agent appends either; an agent can supply draft wording if the owner asks. The owner creates `rq5-freeze-2`, or authorizes it explicitly as for `rq5-freeze`.

**B7. Compute.** Measured: T5a rows 21 s for all five seeds; T5b DEV-10 base 10.4 min, mostly training that is reused across seeds. Estimated from the DEV-2 dry-run file times: T5b about 12 seed-independent trainings plus 5 per-seed recalibration trainings, 2.5 to 3.5 h; T5e about 1 min per row-seed x 55, about 1 h; T5c 3 to 10 min per row-seed x 80, 4 to 13 h. Total t5f 8 to 18 h on CPU (4 threads, background), plus the rehearsal of 3 to 5 h and about 5 h of agent build. Not rerun: ngrc (25.98 h), t5c (4.3 h), t5a to t5e and family (minutes).

**B8. Disclosure.** D13 becomes "failed at first attempt; restarted once under `rq5-freeze-2` (AM-44)". A new D18 states the defect, the cause, the timing (the fix was written after the held-out H5a/H5b, T5b to T5e and T5c readings were in draft v1), the change set, M1 to M4 and E1 to E3 results, the pre-freeze dry-run evidence (fact 3, if the cause note confirms it), the stop rule and the compute. T21 adds one aborted attempt (188 files, including the 4 cache files). Every T5f table and figure carries "produced under rq5-freeze-2 (AM-44)". D17: the report tools are inside tag 2 and still listed against tag 1.

**B9. Post-hoc risk: low.** The only reading the change can alter is crash -> "not estimable (class count)" for a (system, condition) with an empty training pool. The frozen rules (AM-22, AM-43(c)) already fix that outcome, and it depends only on DEV-1 to DEV-4. M1 shows mechanically that nothing else changed. What remains: (i) the fix was made after other held-out readings were seen, which is disclosed; (ii) "restart until it runs", addressed by the single authorized restart and the stop rule; (iii) a second latent defect, addressed by the rehearsal.

## 4. Options A and C

**A, close T5f as not produced.** Files: `report.md` (section 9, D13 final, T21) and the owner's ledger note. The partial outputs stay where they are, unread and counted (188 files); P3 keeps reporting t5f, which is disclosed; D17 stands. Compute 0. Disclosure: PDF section 9 robustness was not evaluated; the rossler_hyper and D10 T5c rows were not produced; the defect and the pre-freeze dry-run evidence are stated. The owner decides closure. Post-hoc risk: none. Cost: the study has no robustness evidence.

**C1, use only the rows that did not fail (partial-result rule).** Rule: *a T5f row is used if and only if its `primary.json` and `primary_stars.npz` were written in the single t5f attempt and its seed's base for the same test exists; it is read with the frozen `persistence._pairs`, `read_pair` and `sweep.count_readings`; nothing is recomputed.* That yields T5a: 11 variations x 5 seeds (all present). T5b yields nothing: DEV-10 base only, `noise=0.005` has no primary. No stage is rerun. Files: a read-only assembler, an amendment and the report. Compute: seconds. Disclosure: T5f covers T5a only; the T5b, T5c and T5e rows and the rossler_hyper T5c rows were not produced. The owner decides an amendment that reads outputs of a failed stage, which AM-2 (aborted outputs moved and counted) and AM-43(h) (single entry point) do not foresee. Risk: low to moderate. The subset is fixed by execution order, not by content, but the rule is made after the crash.

**C2, rerun with Rössler excluded from T5b.** This needs `spec_for` in `rq5_heldout.py`, so it needs the whole freeze-2 machinery of B. It drops rows the design keeps as "not estimable", and it still fails on any other empty pool. B dominates it.

## 5. Recommendation

**B with the rehearsal, E3 and the stop rule (B5, B3, B6).** Conditions:
- (a) The cause note confirms, from DEV-1 to DEV-4 data only, that the empty array is a true property of the training pool (no primary failed origins at that condition).
- (b) The DEV-2 rehearsal finishes with no change outside the allowed shape.

If (a) fails, the fix sits upstream and its outcome is no longer fixed by AM-22; redo M2 to M4 for the changed unit. If finished stages t5b or t5d could have executed it, prefer A. Prefer C1 over A only if the owner values the T5a robustness rows enough to accept a rule written after the crash.

Order of work:
1. Cause note (sibling).
2. Owner chooses an option and confirms no partial T5f content was read.
3. On a branch: B1, B4, the diff tool and tests (E1).
4. Rehearsal (B5) and E2.
5. The owner appends AM-44 and the ledger note, and tags `rq5-freeze-2`.
6. `rq5_freeze_check.py --phase run`: all pass.
7. `python tools/rq5_heldout.py t5f --restart-aborted` once (CPU, background), then the freeze check.
8. E3.
9. Report update.

## 6. Owner decisions

1. A, B or C1.
2. Confirm that no content of `heldout/t5f/` was read (the AM-2 crash-restart condition).
3. AM-44 and the ledger note (owner appends).
4. Create or authorize `rq5-freeze-2`.
5. The single t5f restart.
6. The stop rule.
7. E4: recommended no.

## 7. Open questions

- Sibling: does the DEV-2 dry-run `noise=0.005` row fail with the same error, and why did `noise=0.02` produce no primary on DEV-2? A second defect enlarges the allowed set.
- Does `primary.json` hold wall times or other run-dependent fields? If so, E3 compares the `.npz` files only.
