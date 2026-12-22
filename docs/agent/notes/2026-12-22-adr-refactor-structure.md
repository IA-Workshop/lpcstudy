# ADR-R1: Structure and API surface of the lpcstudy refactor

**Status:** Proposed
**Date:** 2026-12-22
**Deciders:** the owner
**Branch:** `wu/refactor`, from `wu/dec-cleanup` at 33f2c8a. The plan assumes that `wu/dec-cleanup` merges to `main` without change.

This record decides how to restructure the code of `lpcstudy/` and `tools/` after the words-only cleanup of December 2026. Terms are defined at first use and in the [Glossary of terms](#glossary-of-terms).

## Context

The package has 27 top-level modules (31,000 lines), the `rq5/` subpackage (22 modules, 12,000 lines), and 37 tools. Two read-only surveys of 2026-12-22 found these problems:

- **Large modules.** `analysis.py` has 3,860 lines. `contribution.py`, `report.py`, `pipeline.py`, `clip_sensitivity.py`, `budget.py` and `joint_decisions.py` each have 1,600 to 2,800 lines.
- **Long signatures.** About 400 functions take more than three main arguments. The same groups of parameters travel together through many functions. Examples are the bootstrap settings (13 functions in the core, 28 signatures with `n_resamples` in `rq5`) and the six arrays of a profile fit (12 positional arguments).
- **Copied helpers.**
  - In the core package: the NaN-to-None helper has 5 copies, and the interval-record builder has 4 versions.
  - In `rq5`: `label_text` and `HELD_OUT_SEEDS` have 2 copies each.
  - In `tools/`: `flatten` has 4 copies, and the seed list DEV-10 to DEV-14 has 7 copies.
- **Scattered constants.**
  - About 40 pre-registered criteria are spread over 6 core modules and 8 `rq5` modules.
  - The literal 0.95 occurs about 20 times beside the named `H1_LEVEL`.
  - `budget.py` keeps a hand copy of `PRIMARY_LEVEL`.
- **Import cycles.** `analysis` and `dump` import each other. In `rq5`, four test modules and `variation` import each other. Imports inside functions hide all five cycles.
- **Names with two or more meanings.** These names are gain, condition, horizon, origin and digest ([Decision 6](#decision-6-names)).

The refactor shall not change a result. Three facts make this hard:

1. **Random streams.** `data.make_rng` seeds each random stream from the CRC32 of its label tuple. If a label changes in text, order or type, the stream changes.
2. **Config record.** `provenance.config_record` writes `dataclasses.asdict(StudyConfig)` into each `results.json`. A new, removed, reordered or nested field changes the file, even if no number changes.
3. **Order of operations.** Chunk sizes under JAX, the reduction order, the consumption order of a generator, and dict insertion order can all change the bits.

A fourth fact limits what the refactor can prove. The RQ5 freeze guard (`lpcstudy/rq5/guard.py`, `freeze_problem`) compares the bytes of the whole `lpcstudy` package and `tools/rq5_*` with the tag `rq5-freeze-2`. If any file differs, the guard refuses the held-out seeds DEV-10 to DEV-14. The words-only cleanup on `wu/dec-cleanup` already changes about 60 package files. So after that merge, the held-out RQ5 analyses refuse at `main`, with or without this refactor ([Decision 8](#decision-8-rq5-held-out-reproducibility-owner)).

## Decisions

### Decision 1: Bit-identity contract

Each refactor commit shall give identical outputs. *Identical* means that `tools/leafdiff.py` reports 0 different, 0 removed and 0 added leaves, which includes the keys and the config block.

The references are made once at 33f2c8a, before the first code change:

| Reference | Command or source |
|---|---|
| Smoke run, DEV-1 | `tools/run_preset.sh smoke DEV-1 runs/dev/refactor-base/smoke` |
| Pilot run, DEV-1 | `tools/run_preset.sh pilot DEV-1 runs/dev/refactor-base/pilot` |
| States dump, smoke | the dump that the smoke run writes |
| RQ5 development outputs, DEV-1 to DEV-4 | the train stages, `t5a.analyze_cells` through `tools/rq5_dev_analysis.py`, `shift.run` on DEV-1, and the digests of the driver cells |
| Phase J development outputs | `tools/lpc_contrib.py` on DEV-1, smoke size |

`StudyConfig` stays flat, with its fields in the present order. Random-stream label tuples keep their text, order and types, including the inconsistent orders. A shared label string becomes a named constant with the same value.

### Decision 2: Package layout

Split the large modules into subpackages. The `__init__.py` of each subpackage re-exports the present public names, so that `from lpcstudy import analysis` and `analysis.h1a_block` stay valid.

| Present module | New subpackage |
|---|---|
| `analysis` | `analysis/` with `_common`, `h1`, `qn`, `h2`, `h3`, `summary` |
| `contribution` | `contribution/` with `learners`, `scores`, `metrics`, `resampling`, `inputs`, `blocks` |
| `pipeline` | `pipeline/` with `cells`, `study`, `handling`, `rules` |
| `report` | `report/` with `verdicts`, `header`, `sections`, `figures` |
| `clip_sensitivity` | `clip_sensitivity/` with `perturb`, `entries`, `parts`, `driver` |
| `budget`, `joint_decisions` | split the same way, after the others |

Each split commit moves code only. It changes no expression, and it keeps each function's definition order.

Tests patch some names with `monkeypatch`, such as `analysis._fit_seed_law` and `ensemble.forecast_draws`. A re-export does not keep such a patch working. So each caller of a patched name shall look it up through the module that the test patches (`_common._fit_seed_law(...)`), or the test shall patch the new module. Every patch target moves in the same commit as its function.

Two tools read source text, and they move with the code:

- `tools/rehearsal_report.py` (`production_constant`) reads the `H3A_ALPHA =` line of `analysis.py`.
- `tests/unit/test_budget.py` searches `experiments.py` for `(200, m_draws)`.

### Decision 3: Constants and configuration

Classify each constant by its source, and give each class one home:

| Class | Examples | Home |
|---|---|---|
| Pre-registered criteria | `H*_BAND`, `PRIMARY_LEVEL`, `H3A_ALPHA`, the V1 to V7 thresholds, RQ5 `MARGIN` = 1.20, `PRACTICAL_MARGIN` | `lpcstudy/criteria.py` and `lpcstudy/rq5/criteria.py`: named constants with the governance citation in a comment |
| Study design | noise levels, library sizes, draws, horizons | `StudyConfig` and its presets, as now |
| System definitions | `SYSTEMS` parameters, orbit bounds, `START_PERTURBATION` | `systems.py` and `data.py`, as now |
| Tuning defaults | the MLP batch size and learning rate, the HGB settings, the RQ5 tuning grids | keyword defaults of the function that uses them, or one named constant if two functions use them |
| Execution sizes | chunk sizes 6000, 2000 and 200, the 20,000-state pool | keyword defaults with the same values. They can change the bits under JAX, so they never become config |
| Shared vocabulary | seed lists, system tuples, file names, label strings, RNG label strings | `lpcstudy/rq5/constants.py` and a small `lpcstudy/vocabulary.py` |
| Numerical guards | the 1e-300 floor (15 sites) | one named constant `TINY`. Each site keeps its own `<` or `<=` |

The bare 0.95 literals become the named level that they mean. The hand copy in `budget.py` becomes an import.

**Configuration files are not used for frozen values.** The options were:

| Option | For | Against |
|---|---|---|
| A. Python constants in `criteria` modules (chosen) | Keeps the governance citation beside each value. `tools/rq5_freeze_check.spec_from_code` reads the constants by attribute name and keeps working. No loader or second source of truth | A change needs a code edit, which is correct for a frozen value |
| B. TOML files loaded into frozen dataclasses | Values are editable without code | Adds a loader and a second source beside `docs/agent/notes/rq5/rq5-frozen.json`. TOML returns lists, not tuples. Comments with citations drift from use |
| C. Leave the constants where they are | No work | Keeps the copies and the bare literals |

A TOML file for the RQ5 tuning grids is possible later. It is not part of this refactor.

### Decision 4: Data records for parameter groups

Bundle each real parameter group into a frozen dataclass with `slots=True`. The random generator stays a separate argument, because a frozen record cannot own a stream that changes.

| Record | Fields | First users |
|---|---|---|
| `BootstrapSpec` | `n_resamples`, `block`, `level` | `statistics.block_bootstrap*`, `analysis` H2A and Q-N blocks, `ablation`, `contribution`, `mechanisms`, RQ5 `t5a`, `diagnosis`, `explain`, `policy` |
| `Split` | `x`, `w`, `log_t` | `analysis.qn_profile_block` and `ablation.profile_ablation_block`, which take a train `Split` and a test `Split` |
| `ErrorMoments` | `e_c`, `e_p`, `cross` | `contribution`, `joint_decisions`, `mechanisms`. Check the overlap with `ensemble.EnsembleMoments` first |
| `ClipCase`, `CoreRun`, `SweepCells` | case: `original`, `config`, `system`, `n_clipped`. Core run: `cell`, `rules`, `weights`, `scores`. Sweep cells: `noise`, `library` | `clip_sensitivity`, `dump.collect`, `analysis.h2b_knob_response` |
| `StageContext` | `spec`, `seed_id`, `stage`, `out_dir`, `rng_seed`, `root`, `seeds`, `learner` | the five RQ5 `run()` functions and `variation` |
| `WindowLosses`, `FailureInputs` | losses: `base`, `cp`, `plp`. Failure inputs: `weight`, `cp_err`, `plp_err`, `verify_noise`, `theta`, `window` | RQ5 `policy`, `interventions`, `t5b_train` |

Each commit changes the callers and the tests in the same commit. It does not keep the old signatures as wrappers.

### Decision 5: Shared skeletons and helpers

- **RQ5 stage skeleton.** The five `run()` functions of `t5a`, `diagnosis`, `explain`, `policy` and `shift` repeat ten steps. They become `open_stage(...) -> StageContext`, `stage_target(ctx)`, `load_stage_models(ctx, name)`, `write_record(target, record, encode=...)`, and a pure `analyze_system(ctx, system, models)` in each test module. The JSON encoder is a parameter, because `shift` and `store` use other encoders than `default=float`.
- **RQ5 variation dispatch.** `rq5.runner.run(test, ...)` reads `overrides.json` and calls a handler from a registry in `variation`. This removes the four import cycles.
- **Core helpers.** `finite_or_none`, `masked_logit` and one interval-record builder go to `statistics` (or `lpcstudy/_numeric.py`). A copy merges only where the old and new expressions are the same operations in the same order. The two `spearman` functions give different bits, so both stay, with names that say how they compute.
- **Core layering.** `_oracle_profile` moves from `analysis` to `allocation`. This removes the `analysis`/`dump` cycle. `worker_count` moves from `ensemble` to a low module. The clip vocabulary strings move out of `clip_sensitivity`, so that `report` no longer pulls in `analysis`.
- **Tools.**
  - `tools/_common.py` gives the path setup, an argparse base that refuses `--confirmatory`, the SHA-256 and git helpers, and one `save_figure`. It replaces 20 `sys.path.insert` lines and 4 inline refusals.
  - JSON leaf identity goes to `lpcstudy/leaves.py`, as one `flatten(tree, keep=...)` and one `leaf_key`. The four `flatten` copies differ in their rules for empty containers and for `provenance` and `seconds`. So golden tests come first, one for each present rule.
  - The owner-only tools `tools/seal_confirmatory_seed.py` and `tools/owner_freeze_run.sh` are not changed.

### Decision 6: Names

| Present name | Meaning | New name |
|---|---|---|
| `policy.load_origins`, `SeedOrigins` | read the per-cell window losses | `read_cell_losses`, `CellLosses` |
| `policy._gains` | returns losses | `stack_losses` |
| `policy.realized_gain`, `predict_gains` | absolute loss reduction (σx²) | `loss_reduction`, `predict_loss_reduction` |
| `interventions` "condition 0/1/2" | intervention arm | `arm` |
| `variation.Condition` | one variation setting | `VariationSetting` |
| `shift.load_condition` | a (noise, library) cell pair | `load_cell_pair` |
| `H_REF`, `HORIZON_REFERENCE`, `REFERENCE_HORIZON`, `STEPS_PER_LT` (all 30) | reference horizon in steps | `REFERENCE_STEPS` in `rq5/constants.py` |
| `PRIMARY_ORIGINS` | number of states | `PRIMARY_STATES` |
| `main_digest`, `weights_digest` | digest of a driver cell | `context_digest`, `estimator_digest` |
| two `CATEGORIES`, two `macro_f1`, two `train_system`, two `_stack` | different things | one name for each, with the module meaning in the name |

"Condition" keeps one meaning: the four local predictability conditions (LPC).

The frozen `t5b`, `t5d` and `t5e` model files are joblib pickles. A pickle stores the module and class name of each object. So a moved or renamed class keeps an alias at its old path, such as `lpcstudy.rq5.diagnosis.MatchedFit`. `spec_from_code` reads constants by name, so a renamed frozen constant keeps its old name as an alias, or `spec_from_code` changes in the same commit and `check_spec` still gives an equal dict.

### Decision 7: Dead code

Delete the items that no code or test uses, after one grep each:

- `interventions.PLP_CANDIDATES`
- `interventions.ConditionRecord`
- `guard.FROZEN_FILE`
- `t5b_secondary.RESPONSIVE`
- the single-use `t5a.HOLM_LEVEL` default

Code that only tests use (`sweep.adapt_run`, `ngrc.predict_origins`, `explain.allocator_function`) stays, with a note. `identifiers.GAIN_BOUND_PENDING` says "ROADMAP row not yet opened". Check that text against ROADMAP.md before any change.

### Decision 8: RQ5 held-out reproducibility (owner)

This decision is the owner's. The choices were:

| Option | Effect |
|---|---|
| (a) Accept that the held-out stages refuse at `main` | The RQ5 release stays reproducible from the tag `rq5-freeze-2`, with that commit checked out. No new tag |
| (b) A new reference tag after the refactor | The owner tags a commit whose RQ5 development outputs equal the `rq5-freeze-2` outputs bit for bit, and records the tag in the ledger |

**Decided 2026-12-22: option (a).** The owner accepted it in chat ("I accept"; ledger seq 75). Option (b) stays open if a later RQ5 round needs held-out runs on new code. A held-out run is an owner act, so the refactor shall not run DEV-10 to DEV-14 under any option.

## Consequences

- **Easier:**
  - A reader finds each criterion in one file, with its citation.
  - Each analysis block is in a module of 300 to 700 lines.
  - Most signatures have three or fewer main arguments.
  - The import graph has no cycles.
- **Harder:**
  - The blast-radius tool `tools/test_impact.py` maps tests to modules by their imports. After each split, its test sets change, and its own tests can need new expected sets.
  - The pickle and `spec_from_code` aliases are a permanent cost.
- **To revisit:**
  - TOML for the RQ5 tuning grids.
  - The `rq5-freeze-2` reference, if a held-out round returns.

## Work order

Each step is one commit, or a few, on `wu/refactor`. Each step runs the blast-radius tests and compares its outputs with the [Decision 1](#decision-1-bit-identity-contract) references. A step that changes one leaf is reverted with a new commit, not patched forward.

| Step | Content | Parallel with |
|---|---|---|
| 0 | Make the references at 33f2c8a | none |
| 1 | `criteria`, `constants` and `vocabulary` modules. Named levels replace the bare 0.95. Dead code goes | 2 |
| 2 | Golden tests for the four `flatten` rules, then `lpcstudy/leaves.py` and `tools/_common.py` | 1 |
| 3 | The core helpers and the layering fixes. These remove the `analysis`/`dump` cycle | none |
| 4 | Module splits: `analysis`, then `contribution`, `pipeline`, `report`, `clip_sensitivity` | each split is a separate agent. They work on separate files |
| 5 | Data records, one record for each commit | after step 4 for that module |
| 6 | The RQ5 stage skeleton, the runner dispatch and the renames, with pickle aliases | 4 and 5 for the core |
| 7 | `budget`, `joint_decisions`, and the remaining functions with four or more main arguments | after step 5 |
| 7a | Share the smoke runs of the integration tier through session fixtures in `tests/conftest.py` (one run with the states dump on, one with it off). The tier takes about 790 s of its 900 s limit on an idle machine (2026-12-22). The owner chose this step over a higher limit | any step |
| 8 | Merge gate. Then the owner reviews the branch and decides on its merge | none |

## Glossary of terms

| Term | Definition | First use |
|---|---|---|
| blast radius | The tests that import a changed module, as `tools/test_impact.py` finds them. Only these tests run between gates. | [Consequences](#consequences) |
| data clump | A group of parameters that travel together through many function signatures. | [Decision 4](#decision-4-data-records-for-parameter-groups) |
| freeze guard | The check in `lpcstudy/rq5/guard.py` that refuses the held-out seeds if code differs from the RQ5 freeze tag. | [Context](#context) |
| held-out seeds | The development seeds DEV-10 to DEV-14. The RQ5 campaign kept them apart from the design seeds DEV-1 to DEV-4. | [Context](#context) |
| identical | Outputs for which `tools/leafdiff.py` reports 0 different, removed and added leaves. | [Decision 1](#decision-1-bit-identity-contract) |
| leaf | One scalar value in a `results.json` file, found by its key path. | [Decision 1](#decision-1-bit-identity-contract) |
| LPC | Local predictability conditions: recurrence, observability, instability and noise sensitivity. | [Decision 6](#decision-6-names) |
| pre-registered criterion | A threshold, band or level that the study design fixed before the confirmatory run. | [Decision 3](#decision-3-constants-and-configuration) |
| preset | A named set of design choices in `StudyConfig`: `full`, `phasej`, `pilot`, `rq5hd` or `smoke`. | [Decision 3](#decision-3-constants-and-configuration) |
| re-export | A name that a package `__init__.py` imports from a submodule, so that the old import path stays valid. | [Decision 2](#decision-2-package-layout) |
