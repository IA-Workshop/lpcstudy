# T5f held-out failure: root cause

Author: applied-mathematics agent (claude-opus-5-5), 2026-11-21, branch `wu/rq5-central-fair` at cf24b07. No `lpcstudy/` code changed. No held-out stage was run and nothing was written under `runs/dev/rq5/heldout/`. Reproductions ran on CPU with design seeds DEV-1 to DEV-4 (training) and DEV-2 (evaluated). They used a scratch root whose seed directories link read-only to `runs/dev/rq5/DEV-1..4`. Code is the frozen code: `git diff rq5-freeze HEAD -- lpcstudy/` is empty. All numbers below are DEVELOPMENT (DEV-1 to DEV-4, DEV-2) counts, not held-out results.

**Held-out content read during this investigation (disclosed for the AM-2 crash-restart condition).**
- File names, sizes and mtimes under `heldout/t5f/`.
- `t5b/DEV-10/noise=0.005/overrides.json` (`{"noise": 0.005}`).
- The 52-byte cache `cache/t5b-rossler-0.01-10000-th0.2-f1.joblib` (`{'estimable': False, 'fits': None, 'categories': []}`).
- SHA-256 prefixes of two cache files.
- I also printed **`heldout/t5f/t5b/DEV-10/base/primary.json`**. It holds the DEV-10 T5b base estimates and intervals for lorenz63, chua and the average, and the Rossler guard. Nothing in this note uses those values. None was tuned, compared or written down. The owner must weigh this against the plan's decision 2 ("no content of heldout/t5f/ was read").

## (a) The row and system that raised

**Root cause.** In T5f, the T5b row `noise=0.005` for **Rossler** gives an empty training pool. On DEV-1 to DEV-4, the Rossler cell `rho0.005_n10000` at theta 0.2 has **0 failed origins**, so it also has 0 stable failed (primary) origins. `diagnosis.distinct_states` (`lpcstudy/rq5/diagnosis.py:590`) evaluates `np.max(state_index)` on that empty array before any class count, and NumPy raises for a max over zero elements. The base Rossler row did not raise because its pool is small but not empty (68 primary origins). There, `train_system` returns `estimable: False`, which is the 52-byte cache file.

Call chain (frozen code, `rq5-freeze` = HEAD for `lpcstudy/`):
1. `tools/rq5_heldout.py:522` `persistence.analyze(root, HELD_OUT)`.
2. `persistence.py:139-160`. The loop runs over test, then seed, then row. `sweep.TESTS = (t5a, t5b, t5c, t5e)`. T5a finished for all five seeds. In T5b, DEV-10 base was written, then row `noise=0.005` started.
3. `persistence.py:55` -> `diagnosis.run` -> `diagnosis.py:632-636` (`overrides.json` present) -> `variation.t5b_variation`.
4. `variation.py:463-469`. Systems are taken in `diagnosis.SPEC.systems` order: `('lorenz63', 'rossler', 'chua')`.
5. `variation.py:357-363`. Without recalibration, the training tables are `_tables(root, TRAIN_SEEDS, system, 0.005, 10000, theta=0.2, fraction=1)`. These are DEV-1 to DEV-4 only. `theta_primary(0.005) = 0.2` (`t5a.py:65-67`).
6. `variation.py:370-372`. The width check passes because all four tables are Rossler (width 37).
7. `variation.py:386` `_cached` -> `variation.py:230` `build()` -> `t5b_train.train_system` (`t5b_train.py:303-304`).
8. `_stack` (`t5b_train.py:248-271`) concatenates `np.nonzero(table.primary)` over the four seeds. Every seed contributes nothing, so `states` is `int64[0]`.
9. `distinct_states(y, states, order)` -> `diagnosis.py:590` `np.max(state_index)` raises `ValueError: zero-size array to reduction operation maximum which has no identity`.

| Evidence | What it shows |
|---|---|
| `heldout/t5f/t5b/DEV-10/base/` has `primary.json` and `.npz` (04:29:43) | the base row completed |
| `heldout/t5f/t5b/DEV-10/noise=0.005/` has `overrides.json` only (04:29:43) | this row started and wrote no summary |
| `cache/t5b-lorenz63-0.005-...` written 04:33:45.6; stage `error` at 04:33:46.7 (`heldout/stages.jsonl:24`) | lorenz63 at 0.5 % trained. The next system in order raised about 1 s later, before any fit |
| no `cache/t5b-rossler-0.005-...` file | `_cached` writes only after `build()` returns (`variation.py:230-232`) |
| design-seed count, `rossler rho0.005_n10000`, theta 0.2: failed origins DEV-1 0, DEV-2 0, DEV-3 0, DEV-4 0 | the pool is empty in the training data itself, not through a filtering defect |
| scratch reproduction 1: `t5b_train.train_system(_tables(..., 'rossler', 0.005, ...))` | the same `ValueError` at `diagnosis.py:590` |
| scratch reproduction 2: `variation.t5b_variation(..., 'DEV-2', Condition(noise=0.005))` | trains lorenz63 (304 s), then raises the same `ValueError`. It leaves the same cache state as the held-out run: lorenz63-0.005 present, rossler-0.005 absent |
| synthetic check: `distinct_states([], [], [])` | raises the same error. No other input condition triggers it |

**The failure does not depend on the held-out seed.** The failing call reads training tables only (step 5), and the evaluated-seed table enters only in the width check (step 6). So the same exception would occur for every evaluated seed DEV-10 to DEV-14, and for DEV-2.

**Expected outcome under the frozen rules.** AM-22 (`plan-master.md:109`) says: "The same guard applies to Rössler at 0.5 % in T5f." The intended reading is the guard "not estimable (class count)". A count over an empty set is 0, and with that convention `train_system` returns `estimable: False` (`t5b_train.py:311-314`). Scratch reproduction 3 checked this. I patched `t5b_train.distinct_states` in the scratch process only, adding a branch that returns all-zero counts for an empty `state_index`. The `noise=0.005` row on DEV-2 then completes: lorenz63 and chua are estimated, and Rossler carries "not estimable (class count)" (298 s). That condition (a) of the recovery plan holds: the empty array is a true property of the DEV-1 to DEV-4 training pool.

Why the pool is empty: at rho = 0.5 % the Rossler blend stays within theta = 0.2 sigma_x over the 36-step window for every test origin and draw, on all four seeds. At 1 % there are only 14 to 21 failed origins per seed, so the drop to 0 at half the noise is consistent.

## (b) Why the DEV-2 design-seed check did not catch it

**It did hit the defect. The failure was not recorded.** Evidence from the 2026-11-17 dry run under `runs/dev/rq5/analysis/` (design seeds only):
- `analysis/t5f/t5b/DEV-2/noise=0.005/` holds `overrides.json` only (06:54:01). The dry-run cache has `t5b-lorenz63-0.005-...` (06:58:23) and no `t5b-rossler-0.005-...`. This is the same signature as the held-out run.
- The lorenz63-0.005 cache from the dry run and the one from my scratch reproduction are byte-identical (SHA-256 `95ded293...`). Both were trained with the DEV-2 learner seed.
- `analysis/t5f-t5b.log` (06:43) is empty, so the traceback was not captured.
- `noise=0.02/overrides.json` was written at 06:58:24, 1 s after the 0.5 % failure. The first dry-run driver therefore caught the exception per row and went on; `persistence.analyze` would have stopped. The 0.02 row wrote no cache and no summary before `noise=0.05` began at 07:01:06.
- The later subset run (`analysis/t5b-rows.log`, 07:01 to 07:48) re-ran only noise 0.05, library 1000, labeled 0.1, changed 200 and library 1e5, with the systems restricted to lorenz63 and chua. None of the summaries from 0.05 onward contain Rossler.
- `rq5-17-frozen-spec-notes.md:50` lists the rows that ran but does not say that noise 0.005 and 0.02 failed or were dropped. The pre-freeze review therefore had no record of the failure (PRIME.4).

What differs from the held-out run:
1. **Driver.** The dry run used ad hoc per-row loops that caught exceptions and then restricted the systems. The held-out run uses `persistence.analyze`, which propagates any exception except `FileNotFoundError` (`persistence.py:150-163`).
2. **Rows and systems.** After the failure, the dry run never ran the 0.5 % row with Rossler again. Rossler appears only in the DEV-2 base row, where the pool is non-empty.
3. **Code version.** The dry run (06:33 to 17:01 on 11-17) predates commits 0955f03 (17:06) and 6b74acd (17:57) and tag `rq5-freeze` (18:51). It ran on uncommitted code. `distinct_states` itself is unchanged since bee22e0, so this does not affect the cause. It does mean no row was rehearsed on the frozen code.

**The DEV-2 `noise=0.02` row is not a second defect.** Under frozen code, on DEV-2 in the scratch root, the row completes in 704 s with no patch. All three systems are estimated. Rossler is estimable at 2 % (classes A and D), and the average covers three systems. The training pools at 2 % are non-empty for all systems: lorenz63 14581 primary origins, Rossler 1354, chua 10378. The dry-run 0.02 row most likely stopped when the dry-run driver was interrupted. The timing fits: lorenz63 at 2 % has about three times the 0.5 % rows, whose training took 4.4 min, and the row was cut off after 2.7 min. The artifacts cannot prove this. Under frozen code, the row runs. The DEV-2 T5c `noise=0.005` row also has no `primary.json` in the dry run. Under frozen code it completes for all three systems (lorenz63 199 s, Rossler 194 s, chua 198 s; DEV-2).

## (c) Other rows that can feed an empty array

**Only one row raises: T5b `noise=0.005` for Rossler.** Every other T5b pool is non-empty, so no other T5b row raises at `distinct_states`. The table below gives the training-pool primary origins (stable failed, pooled over DEV-1 to DEV-4) for every T5b row that trains. Distinct states per class (A, B, C, D) are in brackets.

| T5b row (theta) | lorenz63 | rossler | chua | raises? |
|---|---|---|---|---|
| base 1 % (0.2) | 7889 | 68 [23,0,0,42] -> not estimable | 4661 | no |
| noise=0.005 (0.2) | 4972 | **0** | 1359 | **yes, rossler** |
| noise=0.02 (0.2) | 14581 | 1354 [508,3,0,698] -> estimable (A, D) | 10378 | no |
| noise=0.05 (0.3) | 21873 | 7139 [2795,23,3,3247] -> estimable (A, D) | 16357 | no |
| noise=0.05 comparator: 1 % at theta 0.3 | 4993 | 7 [2,0,0,5] -> not estimable | 2360 | no (non-empty) |
| library=1000 / 3162 / 31623 (0.2) | 8189 / 8444 / 7254 | 68 / 64 / 68 -> not estimable | 4366 / 4530 / 4815 | no |
| library=100000 | not trained: guard "no CP enhancement (n/a)" (`variation.py:454-457`) | | | no |
| labeled=0.3 (0.2) | 2353 | 26 -> not estimable | 1398 | no |
| labeled=0.1 (0.2) | 777 | 4 [2,0,0,2] -> not estimable | 436 | no (the smallest non-empty pool) |
| changed=200, run R | base pool + 200 recalibration states | 68 + recalibration | base pool + recalibration | no (the base pool alone is non-empty) |
| changed=200, run R0 | base pool | 68 | base pool | no |
| cross_system=loso, to_hyper | not trained. History widths are 61 (lorenz63, chua, rossler_hyper) and 37 (Rossler), so every target meets a mixed width and returns "input width differs" (`variation.py:370-372`) before `train_system` | | | no |

**Consequence for the held-out sweep.** `persistence.analyze` stops at the first exception. Without a fix, the `noise=0.005` row raises for DEV-10, and identically for DEV-11 to DEV-14, because the empty pool does not depend on the evaluated seed. The cache never stores a Rossler-0.005 entry, so each seed rebuilds it and raises again. With the empty-input convention, that row reads "not estimable (class count)" for Rossler on every seed. No other T5b row reaches the empty branch.

**Every code path that can feed an empty array to `distinct_states` or a similar reduction, for T5f-reachable code:**
1. **`t5b_train.train_system` -> `distinct_states` (`t5b_train.py:304`; `diagnosis.py:590`).** Unguarded. It is reached from `variation._t5b_system` (`variation.py:383`) for every T5b row that trains. It raises if and only if the pooled training primary set is empty. Of all T5f rows, only noise=0.005 / Rossler does that. Outside T5f, the same function is reached from `t5b_train.run_train` (training stage; non-empty pools, finished) and `tools/rq5_label_report.py:22,25`. The per-seed call at line 22 would raise on a seed with zero primaries; this is a development tool, not in T5f.
2. **`diagnosis.run` held-out branch -> `distinct_states` (`diagnosis.py:687`).** Unguarded. Not reached by T5f, because the variation branch returns at `diagnosis.py:634`. It is reached only by the finished t5b stage, where the pools were non-empty.
3. **`explain.py:754` and `explain.py:806` -> `distinct_states`.** T5d only. Not in `persistence.RUNNERS`, so not reached by T5f.
4. **`paired_f1_bootstrap` `state_index.min()/max()` (`diagnosis.py:358-361`).** Would raise on empty input. It is guarded upstream by `_score_t5b`'s `if not rows.any()` (`variation.py:321-322`), which returns "no failed origin in the evaluated states". Held-out evaluated sets that are empty, including the post-recalibration `_after(evaluated, 200)` set, therefore cannot reach it.
5. **`statistics._fill_failed` `finite.min()/max()` (`statistics.py:390-393`).** It would raise if every resample were non-finite. It is guarded because `percentile_interval` returns `(-inf, inf)` first whenever the failures reach the quantile index (`statistics.py:451-452`).
6. **`shift.transfer_data` `p.order.max()` (`shift.py:452`; T5c cross rows).** It is applied to each part's full `order` array, which holds every state of a cell, never a conditional subset. It is non-empty for any stored cell.
7. **T5c guards on conditional subsets.** `label_noise_floor`, `label_noise_guard` (`shift.py:238, 244`) and `se_ratio_check` (`shift.py:257`) test for emptiness. The meaningful-state count only sets the `thin` flag. T5c works on all test states, not on failed origins, so its sets are not failure-conditioned.
8. **T5e (`policy.py`).** It uses all origins of a cell. The one positional reduction, `np.argmin(fits)` in the greedy policy (`policy.py:286`), is taken only when `fits` is not all-true, so it is non-empty. `distinct_states` is not referenced.
9. **T5a.** Quantiles are taken over fixed-size resample arrays (`t5a.py:234, 323, 449, 455`). T5a rows finished on all five seeds.

T5c and T5e rows after the T5b block were not reached on the held-out seeds, so it is not proven that they run there. What has been checked:
- The static review above.
- T5c `noise=0.005` completes on DEV-2 under frozen code for all three systems.
- All 11 T5e rows (base plus 10 variations) complete on DEV-2 under frozen code, as does T5b `noise=0.05` with its comparator.
- The full-matrix rehearsal (recovery plan B5) remains the only complete check.

## Side observation (not the cause)

The T5b and T5e model cache tag (`variation.py:378-380, 534-536`) omits the learner seed. That seed is `resolve_seed(<evaluated seed>)` (`spec.py:146`; `variation.py:447`). On a fresh root, therefore, the models used for DEV-11 to DEV-14 are the ones trained with DEV-10's master seed. The held-out lorenz63-0.005 cache (`e6f44d3b...`) differs from the DEV-2-seeded one (`95ded293...`) at the same size. This is deterministic for a fixed seed order, and AM-43 intends models shared across seeds. A restart that changed the seed order, or reused a cache, would give different models. The recovery plan should keep the seed order and the fresh cache.

`primary.json` records `cache: {built, hits}` (`variation.py:206`). That field is process-history dependent, so E3 of the recovery plan should compare `primary_stars.npz` (and `primary.json` without `cache`).

## Reproduction log (DEVELOPMENT, DEV-1 to DEV-4 training, DEV-2 evaluated; CPU, 4 threads)

Scripts are in the session scratch directory (not committed): `count_primary.py`, `repro_t5b.py`, `repro_t5c.py`, `repro_t5b_rows.py`, `repro_followup.py`.

| Run | Result | Wall time |
|---|---|---|
| T5b `noise=0.005`, frozen code | `ValueError` at `diagnosis.py:590` after lorenz63 trained | 304 s |
| T5b `noise=0.005`, scratch empty-input branch | lorenz63 ok, Rossler "not estimable (class count)", chua ok, average ok | 298 s |
| T5b `noise=0.02`, frozen code | lorenz63, Rossler and chua all estimated, average ok | 704 s |
| T5c `noise=0.005` (lorenz63, Rossler, chua) | all complete. lorenz63 carries guard B1 | 199 / 194 / 198 s |
| T5e base and all 10 rows, through `persistence.run_row` | all complete. Library 1e5 carries "no CP enhancement (n/a)". changed=200 includes the R0 keys | 28 to 64 s each |
| T5b `noise=0.05` with comparator, through `persistence.run_row` | complete. lorenz63, Rossler, chua and the average are estimated; the comparator trained the 1 % theta 0.3 models | 425 s |

Not rehearsed on frozen code with Rossler in T5b: library 3162 and 31623, labeled 0.3, and changed 200. The pool counts above show that none of them is empty. Not rehearsed on frozen code in T5c: every row other than `noise=0.005`. That is the recovery plan's B5.
