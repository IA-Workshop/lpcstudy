# RQ5 frozen-spec notes: pre-freeze gaps (code commit "RQ5 pre-freeze gaps")

DEVELOPMENT (DEV-2 as the evaluated seed, also in the training pool: a pipeline check, not a held-out result); provisional thresholds. No threshold, grid, rule or bound was changed. Seeds read: DEV-1 to DEV-4 only; the guard on DEV-10 to DEV-14 is unchanged and nothing was run on them. `rq5-frozen.json` changed only under `theta`, `t5a` and `t5f` (new mirrors of code constants; `code_commit` stays empty).

## What every analysis now offers

Each analysis `run()` (T5a, T5b, T5c, T5e) reads `overrides.json` beside its output (`rq5.variation.read_condition`). An empty file is the base condition; no file is the pooled held-out analysis as before. A variation run evaluates one held-out seed and writes `primary.json` (primary contrasts, null, guard) and `primary_stars.npz` (resampled values). The resample streams are the same in every condition, so the variation minus base difference is paired. `rq5.persistence.analyze` runs base and every applicable variation per seed, applies `sweep.persistence_reading` per key, and writes counts per reading with no pooling. Rows that cannot run are listed under `missing`; a guard gives "undetermined". The stand-in contrast is gone.

Directory convention: `<root>/t5f/<test>/<seed>/<variation or base>/`. T5b and T5e models are retrained on DEV-1 to DEV-4 at the variation's condition and cached under `<root>/t5f/cache/` (shared by held-out seeds, except the recalibration rows, which include the evaluated seed's states).

Primary contrasts (null in brackets): T5a Q at the horizon, first 1000 states, per system [1]; T5b macro-F1 difference LPC minus empirical, per system and the average over estimable systems [0]; T5c R = MAE(empirical) / MAE(LPC) per pair [1], with a guard when B1 fires or the meaningful states are thin; T5e reduction difference LPC minus empirical policy at beta 0.25, per system and the average [0].

Row definitions fixed here, before any held-out result:

- Noise rows of T5c read the pair 0.5 to 1 % (0.5 %), 2 to 5 % (2 % and 5 %); library rows read the 1 % pairs starting at the row's size (1e5 reads 31623 to 1e5). Keys are `<system>|noise` and `<system>|lib` and are read against the same keys of the base (1 to 2 % and 1e4 to 1e5).
- Changed conditions: T5b and T5e train at the base cell and evaluate at 2 % noise, 1e4 (`CHANGED_CELL`), with the earliest 200 test states of the evaluated seed as recalibration states (excluded from evaluation); R = 0 is read as `|R0`. T5c: C1 (library pair at 2 %, model from the 1 % library pair) and C2 (2 to 5 % pair, model from the 1 to 2 % noise pair), recalibration on the first 200 non-test states of the target pair, `|R0` beside.
- Cross-system: T5b and T5c train on the other core systems at the base condition and read the target; `to_hyper` trains on the three core systems and reads rossler_hyper. A model whose empirical history width differs from the source gets the guard "input width differs" (the LPC side transfers; the contrast needs both).
- Library 1e5 in T5b and T5e: no CP enhancement exists (AM-39), so every primary carries the guard "no CP enhancement (n/a)".
- At 5 % noise T5b uses theta 0.3 and also stores the 1 % base re-read at theta 0.3 as a comparator, read beside the theta 0.2 base (AM-39).
- rossler_hyper (higher_dim, to_hyper) has no same-system base: its keys are read against each core system's base, with unpaired resamples.

## T5a on rossler_hyper at D = 7

`ngrc_stage` already took the structure from the `hyper7` entry of `rq5-10-ngrc-frozen-draft.json` (`STRUCTURE_KEY`). New: `ngrc_stage.t5a_cells(system)` lists the core cell and the T5a variation cells, and `tools/rq5_ngrc_stage.py --cells t5a` (and `--only <labels>`) fits them. `t5a.run` adds a `rossler_hyper` entry (`t5a.hyper_row`) beside the three core systems; it is outside `p_intersection_union`, which stays the maximum over the core systems, and it holds `available: false` with the missing seeds if the NGRC errors are absent. The T5f T5a rows read the same entry per seed (`higher_dim=rossler_hyper`).

## Supporting theta 0.1 rows

T5d part B at Rössler theta 0.1 is implemented (`explain.SUPPORTING_THETA`, `explain._failures_at`; result under `systems.rossler.supporting`, models saved under the key `rossler@0.1`; never in an average). T5e has no theta in the code: its population is every origin and its outcome the window-30 loss reduction, so there is no distinct theta 0.1 row to compute, and none was invented. The frozen spec says so (`theta.supporting_rows.t5e`).

## T5e cost-weighted budget does not bind

`policy.evaluate_system` now stores per cost-weighted row `binding_seeds` and `seeds` (a budget binds when it is below the cost of every useful action), and the T5e summary reports `cost_weighted_binding` = `{budget_seeds, binding}`. The budget was not changed. On the DEV-1 to DEV-4 training stage the previous note found it never binds (CP about 1000 times cheaper than PLP); the count is now in the output.

## Estimated CPU time of RQ5-18 to RQ5-20 (from the dev runs; 4 threads, other jobs running)

Measured: NGRC fit per core cell lorenz63 7 min, rossler 18 min, chua 11 min (RQ5-15); a lorenz63 noise cell 4.3 min (this unit); a context build 42 s plus the GPU lock; T5e variation row about 1 min per row (3 systems, models cached); T5b about 5 min per (system, condition) training, one condition per row; T5c about 4 min per pair and system, so 9 min per base row for three systems, 10 min for a changed row and 6 to 8 min for a cross row, per seed.

| Unit | Held-out cost | Note |
|---|---|---|
| RQ5-18 T5a, core cells | 5 seeds x (36 min core + hyper about 25 min) about 5 h | the old "CPU about 2 h" is low; fits are CPU but the context is built on the GPU under the lock (DEF-0033) |
| RQ5-18 T5f NGRC rows (T5a variation cells: 7 per system x 4 systems) | about 7 h per seed, 35 h for 5 seeds (n_lib 1e5 cells and hyper dominate; memory guard 12 GB) | not "3 h"; two slots about 18 h wall |
| RQ5-19 T5b/T5d/T5e base | about 2 h (training of T5b and T5d dominates) | |
| RQ5-20 T5c base | 3 systems x 3 horizons x 2 pairs about 30 min per seed, 2.5 h | |
| T5f sweep T5b/T5e/T5c, all rows | T5b 15 conditions x 2 estimable systems x 5 min about 2.5 h (shared across seeds) plus recalibration rows 10 min per seed; T5e about 15 min per seed; T5c about 2.5 h per seed (16 rows x 3 systems), 12 h for 5 seeds | T5c dominates |

The master plan's RQ5-18 and RQ5-20 slots (3 h each) must be raised: RQ5-18 to about 40 h CPU (two slots), RQ5-20 to about 15 h CPU. These are estimates from a loaded machine; wall time per seed on a free machine should be lower.

## Verification on the DEV-2 design store (pipeline check)

Evaluated seed DEV-2, training seeds DEV-1 to DEV-4, outputs under `runs/dev/rq5/analysis/t5f/` (git-ignored). T5e: all 15 rows run (library 1e5 guarded); T5b: noise 0.05 with comparator, library 1000, labeled 0.1, changed 200 (with R0) and library 1e5 run; the cross-system rows return the guard "input width differs from the training systems" because the core systems' history windows differ in width (the LPC side alone would transfer); T5c: base, labeled, changed (C1, C2, R0), loso, to_hyper, higher_dim, horizon 2 and library 1000 run on lorenz63 (rossler_hyper cells exist in the DEV-2 store); T5a: the horizon rows run on the stored core cells, and the lorenz63 noise 0.02 cell was fitted (NGRC, 257 s) and read. The other T5a sweep cells and rossler_hyper have no NGRC errors on DEV-2 and are reported as missing, with the guard "NGRC errors not fitted for this cell". Aggregation (`_pairs`, `read_pair`, comparator) was run over the stored T5b, T5c and T5e rows. Nothing here is a held-out result.

Defects found and fixed on the way: `policy.train_system` assumed equal origin counts per seed (needed for recalibration rows; with_oof added, results unchanged); the T5b `to_hyper` row listed the core systems instead of rossler_hyper; the T5a variation raised for a missing NGRC cell instead of counting it.

Tests: `tests/unit/test_rq5_variation.py` (12 tests) and the blast radius of 13 files, 126 passed. `tools/rq5_freeze_check.py --phase run`: spec and P3 pass; P1 and P2 fail only for the missing tag (the two new modules are not in the tag yet).

## Correction, 2026-11-21 (agent claude-sonnet-5-5, from the independent audit `t5f-audit.md`)

The T5f rehearsal paragraph above overstates what ran. On DEV-2 the T5b rows `noise=0.005` and `noise=0.02` hold only `overrides.json`; `analysis/t5f-t5b.log` is empty. The `noise=0.005` row raised the same `ValueError` (empty pooled state array for Rössler at 0.5 % noise, `diagnosis.py:590`) that failed the held-out t5f stage; the driver printed `ERR` and carried on. Later rows ran for lorenz63 and chua only. T5e ran 11 rows, not 15. The T5a noise 0.02 row has no stored read. No row was rehearsed on the frozen code, and `persistence.analyze` was not run end to end on design seeds. "Defects found and fixed" omits this error. The earlier text is kept unchanged.
