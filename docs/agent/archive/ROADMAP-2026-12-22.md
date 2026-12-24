# Roadmap: the plan of the LPC study, from the first commit to promotion and the follow-on studies

<!-- techlint: ste flavored -->

This file is the plan of the research code of the local predictability conditions (LPC) study. The study compares two forecasters of chaotic systems:

- *CP*: the analog forecaster (context parroting). It copies the future of the nearest past delay vector.
- *PLP*: the physics-based forecaster (latent-state propagation). It estimates the hidden state, then integrates the known equations.

It tests whether four local predictability conditions (recurrence, observability, instability and noise sensitivity) decide how to blend the two forecasts, on Lorenz-63, Rössler and Chua's circuit.

The plan has historical sections and one current section:

- Sections 1 to 7 plan the first confirmatory study, phases A to G. That study ended with the promotion of the CONF-1 result.
- Section 8 (phase H) and section 9 (phase I) plan extensions to more chaotic systems.
- Section 10 (phase J) plans the study of which conditions carry information, and its confirmatory round.
- Section 11 records the RQ5 Central Fair campaign.

Read the [Current status](#current-status-2026-12-22) first. The [registers and glossaries](#appendix-a-registers-of-cited-records) at the end give the meaning of each identifier, term and symbol.

**Status of this file.** The planner (Fable) proposed this file on 2026-10-10 for adoption by the human owner. This file is the plan. `docs/agent/records/work/queue.md` is the live status, and it has priority for what is open, in progress or done. Where this file and the governance (`docs/agent/governance/`) differ, the governance has priority. The *governance* is the set of rules of the project. The unit files under `docs/agent/records/work/` hold the plan, log, review and audit of each unit of work. This file only summarizes them and adds the breakdown into sub-tasks. `DEVELOPMENT_WORKFLOW.md` defines the test tiers, the markers and the blast-radius rule that this file names. Since 2026-12-22, the ledger no longer tracks the hash of this file. Git history records its changes (ledger seq 74, the owner: "if git can track it, that's sufficient").

## Current status (2026-12-22)

The source of this status is the last block of `docs/agent/records/work/queue.md` (2026-12-22).

| Work | Status |
| --- | --- |
| First confirmatory study, phases A to G (sections 1 to 7) | **Done.** The CONF-1 result was promoted on 2026-10-23 (ledger seq 40). The close-out unit WU-0019 (retention and governance review) is held by the owner |
| Phase H, extension systems (section 8) | Development runs done. The results are exploratory and labeled DEVELOPMENT |
| Phase I, follow-on confirmatory study of the extension systems (section 9) | **Paused.** Stages P3 to P6 wait behind phase J |
| Phase J, which conditions carry information (section 10) | **Done.** The confirmatory round on the sealed seeds CONF-5 to CONF-9 was promoted on 2026-10-28 (ledger seq 69) |
| RQ5 Central Fair campaign (section 11) | **Done** as development work. Merged to `main` on 2026-12-01 (ledger seq 73) |

These decisions are open for the owner:

| Decision | Options | Waiting work |
| --- | --- | --- |
| Resume or retire phase I | (a) Resume stages P3 to P6 (section 9). (b) Retire phase I | Phase I units WU-0040 to WU-0043 |
| Run a confirmatory round on the T5c library-direction result of RQ5 | (a) Plan a pre-registered confirmatory round on new sealed seeds. (b) No round. Section 11 says that no round is planned unless the owner asks for one | None planned |
| Close out the first study | WU-0019: retention of the records and a review of the governance | Nothing else waits for it |

The *T5c library-direction result* is the RQ5 development reading that, when the library grows, the LPC model predicts the direction of the change of the best blend weight better than the empirical and constant models, on 5 of 5 seeds and all three systems (`docs/agent/notes/rq5/report.md`, section 8). It is a development reading with provisional thresholds, not a hypothesis test.

## 0. How to read the tables

- **Identifiers.** Each unit of work has an identifier `WU-nnnn`. A *unit of work* is a task with its own definition of done and acceptance criteria, recorded in a unit file. The units WU-0001 to WU-0008 keep their identifiers and are broken into sub-tasks `WU-nnnn.k`. New work starts at WU-0009. Sub-tasks are the unit of planning, implementation and review. A sub-task MAY be executed as its own branch and commit series under the file of its parent unit.
- **Owner.** The agent role that executes the task: `planner`, `developer`, `applied-mathematician`, `researcher`, `reviewer`, `critical-elite-auditor`, or `main session` for the control of the other agents. The value `human owner` marks acts that the governance reserves for the owner.
- **Class.** The *consequence class* of the work (LPC.PC.5, component classes). CSQ3 is development work: its outputs are relied upon only by the project team and are never reported as hypothesis tests. CSQ2 is the confirmatory pipeline: the frozen code, the confirmatory run and its reported results.
- **Serves.** The provision, Methods v2 §M15 item, v3 difference or defect that the task comes from. [Appendix A](#appendix-a-registers-of-cited-records) gives the descriptor and the file of each identifier. Nothing in this file adds study design (LPC.PC.1, scope).
- **Radius.** The blast-radius test set that the task needs, in the layout after the split of WU-0010 (`tests/unit/test_<module>.py`, `tests/integration/`, `tests/slow/`, `tests/gpu/`). The *blast radius* of a change is the set of tests that the change can affect (`DEVELOPMENT_WORKFLOW.md`, section 4.2). Until WU-0010 was done, every unit-tier radius meant `tests/test_core.py` (14 tests, about 5 s). `smoke` means the smoke preset on the CPU on DEV-0 or DEV-3.
- **Effort.** S: under about one hour of agent time. M: up to half a day. L: about a day. No sub-task is planned above M, so the four-hour bound of the stopping rule (LPC.PC.10) can be checked for each sub-task.
- **Acceptance criteria are fixed now** (VV.3, acceptance criteria fixed in advance; LPC.AI.6, units of work). Some tolerances say "confirmed by the applied-mathematician". That confirmation happens in the plan of the unit, before execution, and it can only make the number here tighter. It never makes it looser after a result is seen (PRIME.2, honest evidence).

## 1. Phases and gates

The first study had seven phases, A to G. Each phase has an entry condition, an exit gate and an owner checkpoint. All seven phases are done, except the close-out unit WU-0019 ([Current status](#current-status-2026-12-22)).

| Phase | Content | Entry | Exit gate | Owner checkpoint |
| --- | --- | --- | --- | --- |
| A. Foundations | Repository baseline, environment, test tiers, test-impact tooling, run wrappers, DEF-0007 audit, v3 export and concordance | now | Unit tier green at the gate; WU-0009 to WU-0014 done | Environment set up; v3 exported |
| B. v3 code changes | WU-0001 (seeds, provenance), WU-0002 (Methods v2 §M15 and v3 identifiers), DEV-0 regression against the pilot | A: WU-0009, WU-0010 | Phase-end audit; owner review of seed, provenance, verdict and statistics code queued | Review before the freeze (LPC.PC.11) |
| C. NVVUQ verification | WU-0005 to WU-0008 | B for WU-0006 and WU-0008; A for WU-0005 and WU-0007 | Each gap in `NVVUQ-instantiation-LPC.md` closed or recorded as a known limitation | Review of WU-0006 and WU-0008 before the freeze |
| D. Rehearsal and precision | WU-0003 on the GPU and the CPU: DEV-1 pilot rehearsal, precision report, reproducibility tolerance, DEV-2 full | B, C, WU-0012 | Precision report delivered; tolerance proposed | Sample-size decision; tolerance declared |
| E. Freeze | WU-0004: checklist, pre-freeze audit, owner reviews, full suite, v3 SHA-256, CONF-1 commitment, freeze transaction | D | Freeze ledger entry; tag | The freeze itself |
| F. Confirmatory run and regeneration | WU-0015 confirmatory run; WU-0016 regeneration by another actor (QA.9) | E | Both runs recorded in the manifest; agreement within the declared tolerance | Per-action authorizations (LPC.AUTH.6) |
| G. Reporting and promotion | WU-0017 v3 report and figures; WU-0018 pre-promotion audit and promotion; WU-0019 close-out | F | Promotion ledger entry; retention done | Promotion; governance review (LPC.PC.25) |

**Timeline (as planned on 2026-10-10).** The proposal and methods were due on 2026-10-30, and they needed no results. Phases A and B ran in parallel with the writing. The freeze followed the rehearsal (phase D), and the confirmatory run followed the freeze. No calendar dates were fixed for phases D to G. The development compute limits (LPC.AUTH.3, development compute) bounded phase D: one run at a time, under 12 h each, 60 GPU-hours each week, development seeds only.

## 2. Tasks

Each phase has two tables. The first table lists the sub-tasks, with their owner, dependencies, class, source, test radius and effort. The second table gives the definition of done and the acceptance criteria of each sub-task. The acceptance criteria were fixed before execution. They are kept here as they were written, with the dated amendments in place.

### Phase A. Foundations

**In plain words.** Phase A set up the base for all later work: the first git commit of the code as the v1 baseline, the software environment, a reference smoke run, and the test tiers. It built the tool that selects the tests a change can affect (`tools/test_impact.py`) and the run wrappers that limit threads, time and GPU use. It audited the 14 original tests for independent references (DEF-0007, tests not yet audited). It exported the v3 design to `docs/study/proposal_and_methods_v3.md` and compared it, row by row, with Methods v2 and the code (the concordance).

| Id | Title | Owner | Depends on | Class | Serves | Radius | Effort |
| --- | --- | --- | --- | --- | --- | --- | --- |
| WU-0009.1 | Initialize git and commit the bundle as the v1 baseline; tag `v1-baseline` | main session (or human owner) | — | CSQ3 | REPRO.1, LPC.AI.3, LPC.AI.8; manifest row "Pilot v1" | none | S |
| WU-0009.2 | Environment on the workstation: `.venv`, `jax[cuda12]==0.11.2`, pins from `requirements.txt`; record devices and x64 | human owner | WU-0009.1 | CSQ3 | LPC.PC.17, LPC.AUTH.1, LPC.PC.18 | none | S |
| WU-0009.3 | Baseline smoke reference: smoke preset on CPU at the baseline commit, kept as `runs/baseline/smoke/` and cited in the manifest | developer | WU-0009.1, WU-0009.2 | CSQ3 | WU-0001 acceptance ("v1 smoke output"); LPC.EXC.2 | smoke | S |
| WU-0009.4 | Reconcile `queue.md` with this roadmap: add WU-0009 to WU-0019, sub-task columns, dependencies | planner | — | CSQ3 | LPC.PC.9 | none | S |
| WU-0010.1 | `pytest.ini` (or `[tool.pytest.ini_options]`) registering markers `unit`, `integration`, `slow`, `gpu`, with `--strict-markers`; `tests/conftest.py` applying the marker from the directory and refusing GPU use outside the `gpu` tier | developer | WU-0009.1 | CSQ3 | LPC.PC.12, RSRC.11; `.claude/rules/tests.md` | unit (all) | S |
| WU-0010.2 | Split `tests/test_core.py` into `tests/unit/test_<module>.py` by the module each test exercises; no test text changes other than moves and imports | developer | WU-0010.1 | CSQ3 | LPC.PC.12; blast-radius mapping | unit (all) | S |
| WU-0010.3 | `tests/integration/test_smoke_pipeline.py`: runs the smoke preset on CPU through `python -m lpcstudy` into `tmp_path`, checks that `results.json`, `RESULTS.md`, `run.log` and `figures/` exist and that the gate flags parse | developer | WU-0010.1 | CSQ3 | LPC.PC.12 ("smoke preset when the pipeline is touched") | integration | S |
| WU-0011.1 | `tools/test_impact.py`: module dependency graph of `lpcstudy/` from `ast`, change set from git, mapping to test files and tiers, printed pytest command; `--explain`, `--run`, `--base` | developer | WU-0010.2 | CSQ3 | RSRC.11, LPC.PC.12; DEVELOPMENT_WORKFLOW §4.2 | `tests/unit/test_tools_test_impact.py` | M |
| WU-0011.2 | Reference graph fixture `tests/unit/fixtures/lpcstudy_graph.json`, derived by hand from the import statements, and the comparison test | planner (derives), developer (test) | WU-0011.1 | CSQ3 | LPC.PC.21a (independent reference) | as above | S |
| WU-0012.1 | `tools/run_tests.sh`: sets `JAX_PLATFORMS=cpu` for non-GPU tiers, thread caps, `-q --tb=short -rfE`, `timeout` per tier, and `flock` plus `XLA_PYTHON_CLIENT_PREALLOCATE=false` for the `gpu` tier | developer | WU-0010.1 | CSQ3 | LPC.AUTH.3; DEVELOPMENT_WORKFLOW §4.5 | `tests/unit/test_tools_wrappers.py` | S |
| WU-0012.2 | `tools/run_preset.sh`: seed-id check against the registry, refusal of `--confirmatory`, GPU lock (`flock -n`), preallocation off, background start with `nohup`, `timeout 12h`, `run.meta.json` with start and end times and device | developer | WU-0012.1 | CSQ3 | LPC.AUTH.3, LPC.PC.7, LPC.PC.22; skill `dev-run` | as above; smoke | S |
| WU-0012.3 | `tools/gpu_hours.py`: sums GPU wall-clock from `runs/**/run.meta.json` for the current ISO week and refuses a start that would pass 60 h | developer | WU-0012.2 | CSQ3 | LPC.AUTH.3 (60 GPU-hours per week) | as above | S |
| WU-0013.1 | DEF-0007 audit: for each of the 14 v1 tests, record the reference, its independence from the code under test, and the tolerance justification; label regression guards `test_regression_*` | reviewer (audit), developer (edits) | WU-0010.2 | CSQ3 | DEF-0007, VV.7, LPC.PC.21a–b, `.claude/rules/tests.md` | unit (all) | M |
| WU-0013.2 | Fix every test the audit finds without a justified tolerance or with a self-referential reference, without loosening any tolerance | developer | WU-0013.1 | CSQ3 | DEF-0007, PRIME.2 | the fixed files | S |
| WU-0014.1 | Export the proposal and methods v3 Claude Doc to `docs/study/proposal_and_methods_v3.md`; compute its SHA-256 | human owner | — | CSQ3 | LPC.PC.1, LPC.PC.8; CLAUDE.md "Design documents" | none | S |
| WU-0014.2 | Concordance table `docs/agent/notes/<date>-v3-concordance.md`: every v3 hypothesis, experiment, rule and criterion against Methods v2 §M11, the decision-log map, and the code symbol that implements it | planner | WU-0014.1 | CSQ3 | DEF-0005, INTPR.3; v3 differences (renumbering, no shift, E0 to E6) | none | M |
| WU-0014.3 | Resolve any discrepancy the concordance finds: a code item goes to WU-0002; a document discrepancy is referred to the owner (agents do not change criteria) | planner, human owner | WU-0014.2 | CSQ3 | `.claude/rules/study-docs.md`, LPC.AI.12 | none | S |

**Definition of done and acceptance criteria, phase A.**

| Id | Definition of done | Acceptance criteria (checkable) |
| --- | --- | --- |
| WU-0009.1 | `git log` shows one baseline commit of every tracked file; `.gitignore` honored | `git status --porcelain` is empty after the commit; the manifest's "Pilot v1" row gets a dated line naming the baseline commit hash. No file content changes. |
| WU-0009.2 | Environment recorded in the WU-0009 log | `python -c "import jax; print(jax.devices(), jax.config.jax_enable_x64)"` after `import lpcstudy.systems` prints a CUDA device and `True`; `pip freeze` matches every pin in `requirements.txt`; `nvidia-smi` output pasted. `tools/run_tests.sh unit` passes once on CPU. |
| WU-0009.3 | `runs/baseline/smoke/results.json` exists and the manifest cites it | Run on CPU with `JAX_PLATFORMS=cpu` at the baseline commit; `results.json` contains `config.seed == 20261005`; the manifest row records commit, device "cpu", Python and JAX versions. A second CPU run at the same commit is bitwise identical (`cmp` on `results.json` after removing the `seconds` fields): this fixes the CPU-determinism premise of LPC.PC.18 on this machine. If it is not identical, record DEF and stop: the WU-0001 and WU-0002 bitwise criteria then need an owner decision before execution. |
| WU-0009.4 | `queue.md` lists every unit and sub-task in this file | Every WU id in this file appears in `queue.md` with its dependencies; no existing row is edited (append a dated amendment block). |
| WU-0010.1 | Markers registered; conftest in place | `pytest --strict-markers --collect-only -q tests` succeeds; a test placed under `tests/gpu/` carries `gpu`, under `tests/slow/` carries `slow`, and so on (asserted by `tests/unit/test_conftest_markers.py` on a synthetic item); a test outside `tests/gpu/` that calls `jax.devices("gpu")` fails with a clear message when `JAX_PLATFORMS=cpu` is unset. |
| WU-0010.2 | 14 tests pass from their new files; `tests/test_core.py` removed | `pytest -q tests/unit` reports exactly 14 passed; `git diff --stat` shows only moves and import lines (`git diff -M` detects renames). Each file's name matches the module its tests import first. |
| WU-0010.3 | Integration test exists and passes under the `integration` marker | Run under `JAX_PLATFORMS=cpu`; wall-clock under 5 min on the workstation (the smoke preset is about 1 min); the test asserts presence of the four outputs and `validation.gate.gate_pass` is a bool. It is excluded from the `unit` tier by marker. |
| WU-0011.1 | Tool prints a correct test selection for every change class in DEVELOPMENT_WORKFLOW §4.2 | On a synthetic package in `tmp_path` with a known graph: (a) a leaf-module change selects its own test file plus its direct dependents' files; (b) a core-module change selects all transitive dependents plus `tests/integration`; (c) a docs-only or `.claude/`-only change selects nothing and exits 0 with "no tests"; (d) a change in `tests/unit/test_x.py` selects that file only; (e) a change to `requirements.txt`, `pytest.ini` or `tests/conftest.py` selects the whole `unit` tier and prints a warning that this is a gate-sized run; (f) a new module with no test file selects its direct dependents' files and prints a warning; (g) the tool never selects `slow` or `gpu` without `--include-slow` or `--include-gpu`; (h) no pytest process is started without `--run`. Runtime of the selection under 1 s on the real package. |
| WU-0011.2 | Fixture committed; comparison test passes | The fixture is written by reading the `from .x import` statements of each module, including function-level imports; the test asserts the tool's graph equals the fixture exactly. The fixture docstring names it as the independent reference (LPC.PC.21a). A change to the import graph fails this test until the fixture is updated by hand in the same change. |
| WU-0012.1 | Wrapper used by every agent test invocation | Shell test: with the `unit` tier, the child process environment has `JAX_PLATFORMS=cpu`, `OMP_NUM_THREADS`, `MKL_NUM_THREADS` and `OPENBLAS_NUM_THREADS` equal to `LPC_THREADS` (default 4), and the pytest arguments include `-q --tb=short -rfE`; with the `gpu` tier, `XLA_PYTHON_CLIENT_PREALLOCATE=false` is set and the wrapper exits 75 within 30 s when another process holds the lock. The timeouts are those of DEVELOPMENT_WORKFLOW §4.5. |
| WU-0012.2 | Every `pilot` and `full` run goes through the wrapper | Refuses an id not in `seeds/development_seeds.json`, a raw integer, and any argument containing `confirmatory`, each with exit 64 and a one-line reason. With the lock held, exits 75 at once. Writes `run.meta.json` with `preset`, `seed_id`, `start_utc`, `end_utc`, `device`, `wall_seconds`, `exit_code`. The smoke preset through the wrapper on CPU produces the same `results.json` as a direct invocation. |
| WU-0012.3 | GPU-hour tally available to `dev-run` and the wrapper | On a fixture tree of `run.meta.json` files, the weekly sum matches a hand sum; a start that would exceed 60 h returns exit 65. The wrapper calls it before a `pilot` or `full` start. |
| WU-0013.1 | `docs/agent/records/audits/<date>-def-0007-tests.md` lists all 14 tests with reference, independence and tolerance status | Every test is classified `reference`, `regression guard` or `defective`; each `reference` row names the reference kind from LPC.PC.21a. Tests found self-referential are listed for WU-0013.2. The audit touches no test. |
| WU-0013.2 | Every test has a docstring naming its reference and tolerance justification (`.claude/rules/tests.md`) | All 14 tests pass; `git diff` shows no tolerance that grew (reviewer checks each numeric literal in an `assert` or `approx`); DEF-0007 gets a dated `resolved` line with the audit path. |
| WU-0014.1 | File present with SHA-256 recorded in the WU-0014 log | `sha256sum docs/study/proposal_and_methods_v3.md` recorded; the document states the v3 identifiers of the decision log and experiments E0 to E6. Owner-only: agents have no web access to the Claude Doc. |
| WU-0014.2 | Concordance covers 14 hypothesis rows (H1a–H1d, Q-N, H2a–H2e, gain bound, H3a–H3c), 7 experiments (E0–E6), rules A0–A5, A4o, A* | Every row names the v2 id, the v3 id, the Methods v2 section, and the function in `lpcstudy/analysis.py` or `lpcstudy/experiments.py` that computes it, or "to add in WU-0002.k". The shift experiment appears as "dropped in v3". |
| WU-0014.3 | No open discrepancy without a WU item or a referral | List of discrepancies with their disposition; referrals use the LPC.AI.13 form. |

### Phase B. v3 code changes

**In plain words.** Phase B changed the code to implement the v3 design. WU-0001 added the seed registry, the guard that refuses the confirmatory seed without its commitment, and a provenance block in every output. WU-0002 removed the experiments that v3 dropped, put the v3 hypothesis identifiers in one table, corrected the statistics and the verdict logic to v3 section 7, and counted every special-value replacement. A pilot run on DEV-0 then compared the new code with the old pilot results.

| Id | Title | Owner | Depends on | Class | Serves | Radius | Effort |
| --- | --- | --- | --- | --- | --- | --- | --- |
| WU-0001.1 | `--seed-id DEV-n` reads `seeds/development_seeds.json`; `StudyConfig` carries `seed_id`; the raw `seed` is derived from the registry; `--seed` integer rejected | developer | WU-0010.2 | CSQ3 | LPC.PC.7, NVVUQ.18, WU-0001 plan | `test_config`, `test_seeds` (new), `test_data`; smoke | S |
| WU-0001.2 | `--confirmatory`: seed and salt from `LPC_CONF_SEED` and `LPC_CONF_SALT`; commitment check against the latest ledger `commitment` entry for `CONF-1` via `tools/seal_confirmatory_seed.make_commitment` and `tools/ledger.py` readers | developer | WU-0001.1 | CSQ3 | LPC.PC.7, LPC.PC.8, DEC-0001 | `test_seeds`, `test_tools_ledger` (new) | M |
| WU-0001.3 | Loud refusals: unknown seed id, missing or mismatched commitment, `--confirmatory` without the variables, raw integer seed | developer | WU-0001.2 | CSQ3 | PRIME.4, LPC.PC.7 | `test_seeds`; `tests/integration/test_cli_seeds.py` (new) | S |
| WU-0001.4 | Provenance block in `results.json` and the `RESULTS.md` header: seed id (never the confirmatory value), commit and dirty flag, preset and full configuration, Python and package versions, device and x64 flag, wall-clock and peak memory; header labels `DEVELOPMENT (DEV-n): not a hypothesis test` or `CONFIRMATORY: UNPROMOTED` | developer | WU-0001.1 | CSQ3 | LPC.PC.18, LPC.PC.22, LPC.PC.13, DEF-0006, NVVUQ.8, NVVUQ.22 | `test_report`, `test_main` (new); smoke | M |
| WU-0001.5 | Smoke regression against the baseline smoke reference (WU-0009.3) | developer | WU-0001.4 | CSQ3 | WU-0001 plan | smoke | S |
| WU-0001.6 | Independent review; queue the owner checkpoint | reviewer; human owner | WU-0001.5 | CSQ3 | LPC.PC.11 (seed and provenance machinery) | per review | S |
| WU-0002.1 | Removals: A4f, Lorenz-96, transfer (`run_transfer*`, `transfer_*` config fields, `--skip-transfer`), the τ_d-halved variant, the shift cells and `shift_gaps`, T1 | developer | WU-0010.2 | CSQ3 | §M15 item 9; v3 drops E5 (shift); D3; LPC.PC.1 | `test_config`, `test_allocation`, `test_analysis`, `test_report`; smoke | M |
| WU-0002.2 | One identifier table (v3 ids, roles primary/secondary/estimate/reported, criterion text) used by analysis, report and figures; rename library size to `n_lib` in config labels and report text | developer | WU-0002.1 | CSQ3 | §M15 items 1 and 10; decision-log map; DEF-0005 | `test_report`, `test_analysis`, `test_config`; smoke | M |
| WU-0002.3 | Exact excess MSE V(w) − V(w*) from the moments (P1); regime weight clip(Σcᵢuᵢ/Σcᵢ) with unclipped uᵢ (P3a); K rule: smallest K in {2, 3, 4, 5, 6, 8} within 5% of the minimum calibration excess | applied-mathematician (check), developer | WU-0002.2 | CSQ3 | §M15 item 2; DEF-0002, DEF-0003; §M7 | `test_oracle`, `test_allocation`, `test_pipeline` (new); smoke | M |
| WU-0002.4 | H1a (v2 H1b): fit the median ε_s² over states; H1b (v2 H1c): PLP-only verdict, CP slope reported | developer | WU-0002.2 | CSQ3 | §M15 item 3; §M11 rows H1b, H1c | `test_analysis` | S |
| WU-0002.5 | H1d (v2 H1e): block-bootstrap intervals for the three Spearman correlations; N̂ fidelity reported without a pass flag | developer | WU-0002.2 | CSQ3 | §M15 item 4; DEF-0004; §M11 row H1e | `test_analysis`, `test_statistics` | S |
| WU-0002.6 | Q-N: oracle ΔR² primary with the four-way reading table; deployable ΔR² secondary; R² of N from the other three reported | developer | WU-0002.2 | CSQ3 | §M15 item 5; §M10 E3; §M11 reading table; D1 | `test_analysis` | M |
| WU-0002.7 | H2b(ii): mean paired change in w*(H_ref) from n_lib = 10³ to 10⁴ at ρ = 1% at level 1 − 0.05/3, with the mean and median w* curves and intervals; H2e (v2 H2f): median per-state change in corr(e_C, e_P) from 10³ to 10⁵ at ρ = 1% and 2%, correlation set to 0 and counted where CP's error does not vary | developer | WU-0002.2 | CSQ3 | §M15 item 6; §M11 rows H2b, H2f; DEF-0001 | `test_analysis`, `test_statistics` | M |
| WU-0002.8 | H3a: log-rank only, IQR reported; remove v2 H3b; H3c (v2 H3d): block-bootstrap interval of MSE_A5/MSE_A4 at level 1 − 0.05/3; H2d: part (ii) removed | developer | WU-0002.1 | CSQ3 | §M15 item 7; DEF-0004; §M11 rows H3a, H3d, H2d | `test_analysis` | M |
| WU-0002.9 | Verdict logic of v3 §7: per system pass / fail / inconclusive from interval against band or bound; multi-part criteria; overall supported / not supported / inconclusive; "partially supported" removed | developer | WU-0002.2 | CSQ3 | §M15 item 8; §M11; NVVUQ.19 | `test_report` | S |
| WU-0002.10 | V7 (estimator efficiency) in the validation gate; full preset `n_test_sweep = 1000` | developer | WU-0002.2 | CSQ3 | §M15 item 10; §M10 E0; §M8 | `test_validation` (new), `test_config`; smoke | S |
| WU-0002.11 | DEF-0001 counters: per cell and per run, counts of invariant-mean replacements, error clips at 10 σ_x (CP, PLP, non-finite), regime-count fallback, zero-variance correlations, written to `results.json` under `handling` and to `run.log` | developer | WU-0002.1 | CSQ3 | §M15 item 11 (WU-0002 plan); DEF-0001; LPC.PC.21d; NVVUQ.11 | `test_ensemble`, `test_estimation` (new), `test_allocation`, `test_analysis`; smoke | M |
| WU-0002.12 | DEV-0 regression against the pilot: pilot preset on CPU on DEV-0, `tools/compare_pilot.py` against `docs/study/pilot_results_v1.json`, table of changed statistics with old value, new value and reason | developer | WU-0002.1–.11, WU-0012.2 | CSQ3 | WU-0002 acceptance; LPC.PC.12; manifest row "Pilot v1" | pilot preset (CPU, LPC.AUTH.3) | M |
| WU-0002.13 | Independent review of each sub-task (fresh reviewer per sub-task or per group of three); queue the owner checkpoint for verdict and statistics code | reviewer; human owner | each sub-task | CSQ3 | LPC.PC.11 | per review | M |
| WU-0002.15 | Gain-bound screen (concordance D-21(b), (c); DEC-0016 O2): add to `analysis.gain_horizon_bound` the subset of states with raw C = E[e_C e_P] ≥ 0 at every horizon (P1(c), (d)), its fraction within ln 2/(2Λ̄) + 1 step, and the per-screen counts (growth ≤ 0, censored, raw C < 0 at some horizon); keep the v1 screen's numbers; no bar; remove `GAIN_BOUND_PENDING` | applied-mathematician (horizon range of the screen), developer | WU-0002.9 | CSQ3 | §M11 row H2e; v3 §2 (after RQ3); DEF-0005 | `test_analysis`, `test_identifiers`, `test_report`; smoke | S |

**Definition of done and acceptance criteria, phase B.**

| Id | Definition of done | Acceptance criteria (checkable) |
| --- | --- | --- |
| WU-0001.1 | `python -m lpcstudy --preset smoke --seed-id DEV-0` runs; `config.seed_id` and `config.seed` are in `results.json` | Unit: `DEV-0` resolves to 20261005, `DEV-1` to the registry value; `--seed 5` and `--seed-id 5` exit non-zero with a message naming LPC.PC.7; the registry loader rejects a file whose `schema` field differs from `lpcstudy.seed-registry/1`. |
| WU-0001.2 | Commitment check implemented against a ledger file passed as a path | Unit: with a throwaway ledger fixture in `tmp_path` holding a `commitment` entry whose digest the test computes independently with `hashlib.sha256(f"{seed}:{salt}".encode()).hexdigest()`, the check accepts the matching pair and rejects a wrong seed, a wrong salt, and a ledger with no `CONF-1` entry. The real ledger and any real seed never appear in tests (asserted: the fixture path is under `tmp_path`). |
| WU-0001.3 | Every refusal path has a test | Integration: each of the four refusal cases exits with a non-zero code and a one-line reason on stderr, and writes no `results.json`. `--confirmatory` is never invoked outside `tmp_path` fixtures (the `settings.json` deny rule stays). |
| WU-0001.4 | Provenance block present in smoke output and the header label correct | Unit on a fake results dict: every LPC.PC.18 field is present and typed; the confirmatory value never appears in any output (test greps `results.json` and `RESULTS.md` for the fixture seed value); `commit` equals `git rev-parse HEAD` and `dirty` equals `bool(git status --porcelain)`; `peak_rss_bytes` from `resource.getrusage` is greater than 0; `wall_seconds` is within 1% of the elapsed time measured by the test. |
| WU-0001.5 | Numbers unchanged by the unit | On CPU, `--seed-id DEV-0` smoke `results.json` equals `runs/baseline/smoke/results.json` bitwise after removing `provenance`, `seconds` and `handling` keys (the unit adds nothing else); the provenance block parses. |
| WU-0001.6 | `## Review` filled; queue marks "needs owner review before freeze" | Reviewer verdict `approve` or `approve with fixes` with every finding resolved; rounds within DEVELOPMENT_WORKFLOW §2.3. |
| WU-0002.1 | No Lorenz-96, transfer, A4f, τ_d-halved or shift code path remains; smoke runs | `grep -rn "lorenz96\|transfer\|A4f\|shift" lpcstudy/` returns only comments explaining the removal, or nothing; `StudyConfig` has no `transfer_*` fields; `tests/unit` pass; smoke passes the gate on DEV-0. Removed tests are listed in the log with the reason (none of the 14 v1 tests exercises removed code, so none should go). |
| WU-0002.2 | Every hypothesis key in `results.json`, `RESULTS.md` and figure labels is a v3 id | Unit: the identifier table has exactly the rows of the decision-log map (14 rows) and each v2 id maps to the v3 id of that table; `grep -rn "H1f\|H3d" lpcstudy/` finds no live code symbol (v2 `H3d` becomes v3 `H3c`; v2 `H1f` becomes `Q-N`); the docstrings of `config.py` and `data.py` that call the library size ``N``, the `N=` log and result labels in `pipeline.py`, `experiments.py` and `report.py`, and every figure axis for library size read `n_lib`. |
| WU-0002.3 | Exact excess MSE, P3a regime weight and the §M7 K rule implemented with docstrings citing P1(a) and P3(a) | Unit: (a) excess MSE agrees with brute-force minimization of V(w) on a 10⁴-point grid of w in [0, 1], within 10⁻⁶ relative, on 200 random moment triples including cases with u < 0 and u > 1 (the grid spacing of 10⁻⁴ bounds the grid's error by c·(5·10⁻⁵)², which is below 10⁻⁶ relative whenever the test's w is at least 0.1 from w*; the applied-mathematician confirms this before execution); (b) the regime weight agrees with a brute-force minimizer of Σ Vᵢ(w) on the same grid within 10⁻⁶ absolute, on 50 random regimes including all-clipped regimes; (c) the K rule returns the hand-expected K on five fixed excess-vs-K vectors (monotone, flat within 5%, non-monotone, minimum at K = 8, tie at the 5% edge, treated as inside); (d) `test_regret_identity` is kept for the unclipped case and a new test shows the clipped case where c(w − w*)² underestimates V(w) − V(w*) (reference: direct evaluation of the quadratic). |
| WU-0002.4 | H1a uses the median; H1b verdict uses the PLP slope only | Unit: on synthetic per-state ε_s² = b²n^(−2/d) + f² with d = 2.2, multiplied by log-normal noise with 5% of states inflated by a factor of 100 (heavy tail), the median fit recovers 1/d within ±5% at the five `library_sizes` of `StudyConfig` (tolerance from the fit's sensitivity to the median's sampling error at 300 states, confirmed by the applied-mathematician); the H1b result dict has `pass` computed from `slope_plp` only, with `slope_cp` present and ignored (test with CP slope 1.6, PLP slope 1.0 giving pass). |
| WU-0002.5 | Spearman intervals present; N̂ row has no `pass` | Unit: the Spearman point estimate equals `scipy.stats.spearmanr` to 10⁻¹² on 500 bivariate-normal points; the block-bootstrap interval (blocks of 5, 2000 resamples, seed from `make_rng`) contains the point estimate; the `nhat` row has keys `spearman` and `interval` and no `pass`. Coverage is verified in WU-0006. |
| WU-0002.6 | Oracle ΔR² is the primary Q-N output with a reading; deployable is `secondary` | Unit: the reading function returns each of the four readings on intervals constructed to hit each branch, including boundary cases (upper bound exactly 0.05 reads as "≥ 0.05"); the gradient-boosted regressor is constructed with 300 iterations, learning rate 0.05, at most 15 leaves and at least 20 samples per leaf (asserted on the estimator parameters); ΔR² equals R²(four) − R²(three) computed by hand from `sklearn.metrics.r2_score` on a fixed synthetic case to 10⁻¹². |
| WU-0002.7 | H2b(ii) and H2e implemented with curves and intervals | Unit: on a six-state synthetic w* table across the five `library_sizes`, the mean paired change 10³ → 10⁴ equals the hand value to 10⁻¹² and the interval level is 1 − 0.05/3; the mean and median curves have one entry per n_lib with an interval each; H2e on a synthetic error table gives the hand-computed median change, and a state whose CP error is constant across draws yields correlation 0 (not NaN) and increments `handling.zero_variance_corr` by 1. |
| WU-0002.8 | H3a, H3c, H2d match §M11 | Unit: H3a result has `logrank_p_holm` (equal to `holm_adjust` of hand-computed log-rank p's on three synthetic regimes), `iqr_lt`, `pass = all(p < 0.01)` and no regret key; no `H3b` key exists anywhere in results; H3c ratio equals mean(MSE_A5)/mean(MSE_A4) on a synthetic score table to 10⁻¹², with an interval at level 1 − 0.05/3; H2d result has one part and no shift keys. |
| WU-0002.9 | Verdicts follow v3 §7 exactly | Unit: exhaustive enumeration of per-system outcomes {pass, fail, inconclusive}³ (27 cases) gives supported only for (pass, pass, pass), not supported whenever any system fails, inconclusive otherwise; multi-part logic enumerated for two- and three-part criteria (9 and 27 cases); band and bound tests on synthetic intervals including an endpoint exactly on the bound. **Owner decision needed before execution:** Methods v2 §M11 does not state whether an endpoint equal to the bound counts as inside; the planner proposes closed comparison (inside) and the owner records the choice in `decisions.md`. The string "partially supported" appears nowhere in `lpcstudy/`. |
| WU-0002.10 | Gate has V7; full preset sweep states 1000 | Unit: `gate_status` returns `V7` and `gate_pass` requires it; V7 passes on a synthetic cell with δ/(ρν) = 1 and fails at 0.85; `FULL.n_test_sweep == 1000`, `PILOT.n_test_sweep == 300`; smoke output lists V1–V7. |
| WU-0002.11 | Every DEF-0001 case counted and reported; nothing silent | Unit: injecting one non-finite estimate increments `handling.invariant_mean_replacements` by 1; one error of 20 σ_x increments `handling.error_clips`; a regime map with an empty leaf increments `handling.regime_count_fallback`; each nonzero counter writes one `run.log` line. Smoke `results.json` has the `handling` block for every cell with every counter present (zero allowed). Reviewer greps for `np.clip`, `nan_to_num`, `np.where(np.isfinite` and confirms each site is counted. |
| WU-0002.12 | Comparison table in the WU-0002 log and in `docs/study/dev_regression_dev0.md` labeled `DEVELOPMENT (DEV-0): not a hypothesis test` | Every quantity recorded in `pilot_results_v1.json` that the unit does not intend to change agrees bitwise, or within 10⁻¹² relative where a summation order changed: the `context` block (λ_max, τ_d, τ_ac, spacing, obs_scale), the `validation` numbers V1–V6, the fitted proxy coefficients, the rule `scores`, and the unchanged hypothesis statistics. (The pilot JSON holds summaries only, not per-state oracle moments or w*; those are compared only through the summaries they feed.) Every changed statistic is listed with old and new value and the §M15 item that changed it. **Risk R1 applies:** the pilot was produced on different hardware and is not under version control; if the `context` floats differ beyond 10⁻¹² relative, the run is not bitwise reproducible here for reasons unrelated to the code. The fallback criterion, to be fixed by the owner before this run, is: integer context quantities (τ_d, τ_ac, spacing) identical; λ_max within the Benettin sampling error stated by the applied-mathematician; each unchanged pilot statistic inside the pilot's own 95% interval where one exists; the V1–V6 checks passing at their §M10 criteria. The run is CPU-only (bitwise identity is expected on CPU only, LPC.PC.18) and goes through `tools/run_preset.sh` with `LPC_THREADS=8`. |
| WU-0002.13 | `## Review` per sub-task; owner checkpoint queued | As WU-0001.6. Verdict and statistics code (WU-0002.3 to .9) is marked "needs owner review before freeze". |
| WU-0002.15 | Subset and counts in `results.json` and `RESULTS.md`; no pending marker | Unit, hand-built moments (independent reference: arrays written in the test): a state with raw C < 0 at exactly one horizon and centered covariance ≥ 0 is out of the subset and counted once; the subset fraction equals the hand count ratio exactly (dyadic case, e.g. 3/8); the bound equals ln 2/(2Λ̄) + 1 step computed by NumPy in the test to 1e-15 relative; no `pass`, `threshold` or `verdict` key; `identifiers.ROWS` has no `pending` entry and `test_identifiers` pins it. Integration: a DEV-0 smoke differs from the pre-change smoke only by added `gain_bound` leaves (leafdiff: 0 changed, 0 removed). Marked "needs owner review before freeze" (statistics code). |

### Phase C. NVVUQ verification

**In plain words.** Phase C closed the gaps in numerical verification, validation and uncertainty quantification (NVVUQ, `docs/agent/governance/NVVUQ-instantiation-LPC.md`). WU-0005 tested the numerical parts against independent references: the order of the fourth-order Runge–Kutta (RK4) integrator, the nearest-neighbor search, the Levina–Bickel dimension estimator, the Levenberg–Marquardt residuals and the Theorem P2 bound. WU-0006 measured the coverage and size of the statistical procedures by simulation. WU-0007 compared the Lyapunov exponents with published values. WU-0008 added the uncertainty budget and the interval labels to the report.

| Id | Title | Owner | Depends on | Class | Serves | Radius | Effort |
| --- | --- | --- | --- | --- | --- | --- | --- |
| WU-0005.1 | RK4 observed-order test on a linear ODE with an exact solution | applied-mathematician (reference, tolerance), developer | WU-0010.2 | CSQ3 | NVVUQ.5; LPC.NV.1; instantiation row "RK4" | `test_systems` | S |
| WU-0005.2 | k-d tree analog search against brute-force nearest neighbor | developer | WU-0010.2 | CSQ3 | NVVUQ.5; row "Analog search" | `test_ensemble` | S |
| WU-0005.3 | Levina–Bickel dimension on sets of known dimension | applied-mathematician (tolerance), developer | WU-0010.2 | CSQ3 | NVVUQ.5; row "Levina–Bickel" | `test_oracle` | S |
| WU-0005.4 | Levenberg–Marquardt: report achieved residual and accepted-iteration count per estimate, summarized per cell | developer | WU-0002.11 | CSQ3 | NVVUQ.9, NVVUQ.10; row "Levenberg–Marquardt" | `test_estimation`; smoke | M |
| WU-0005.5 | N against the Theorem P2(c) bound, state by state, on a development cell | applied-mathematician (exact form), developer | WU-0002.2 | CSQ3 | NVVUQ.5, NVVUQ.14; row "Noise sensitivity N" | `test_ensemble`; `tests/slow/test_p2_bound.py` | M |
| WU-0005.6 | Review; status lines proposed for `NVVUQ-instantiation-LPC.md` (as a note and `proposal` ledger entry; agents do not edit governance) | reviewer; planner | WU-0005.1–.5 | CSQ3 | LPC.PC.11; GOV.49 | per review | S |
| WU-0006.1 | Simulation harness under `tests/slow/`: synthetic dependent data (AR(1) with lag-1 autocorrelation 0 and 0.3), fixed seeds from `make_rng`, replication count R with the Monte Carlo error stated in each test | applied-mathematician (design), developer | WU-0002.5, WU-0002.7, WU-0002.8 | CSQ3 | NVVUQ.7; row "Statistical procedures"; `.claude/rules/tests.md` | `tests/slow/test_coverage_bootstrap.py` | M |
| WU-0006.2 | Coverage of the moving-block bootstrap intervals for mean, median, Spearman, partial correlation, paired change and MSE ratio at pilot sample sizes (500 test states, 300 sweep states) and at both levels (95%, 1 − 0.05/3) | developer | WU-0006.1 | CSQ3 | NVVUQ.7, NVVUQ.16 | as above (slow) | M |
| WU-0006.3 | Size of the Holm-adjusted log-rank family under equal hazards; null ΔR²: false "distinct" rate (N2) and coverage of the conditional gain (N3), with coverage of 0 (N1) reported | developer | WU-0006.1 | CSQ3 | NVVUQ.7 | `tests/slow/test_size_logrank.py`, `tests/slow/test_null_delta_r2.py` | M |
| WU-0006.4 | Review by the applied-mathematician of the Monte Carlo error statements, then independent review; owner checkpoint | applied-mathematician; reviewer; human owner | WU-0006.2, .3 | CSQ3 | LPC.PC.11 ("code that computes a statistic") | per review | S |
| WU-0007.1 | Researcher retrieves published λ_max and parameter sets for Lorenz-63, Rössler and Chua (piecewise-linear diode) with integrator, step and conditions | researcher | — | CSQ3 | NVVUQ.13(a), VV.2; row "Validation" | none | S |
| WU-0007.2 | Test: the code's Benettin estimate against the confirmed published value per system | applied-mathematician (tolerance), developer | WU-0007.1 | CSQ3 | NVVUQ.13 | `test_systems` (slow if over 5 s) | S |
| WU-0007.3 | Validation section of the report states the comparison and the LPC.NV.1 convention | developer | WU-0007.2 | CSQ3 | NVVUQ.13, NVVUQ.22 | `test_report` | S |
| WU-0008.1 | Budget-table generator: one table per primary QoI (H2a(i), H2a(ii), H2b(i), H2b(ii), H3c) in the `uq-budget` skill's form, filled from `results.json` | applied-mathematician (design), developer | WU-0002.9, WU-0005.4 | CSQ3 | NVVUQ.15; row "Uncertainty budget" | `test_report` | M |
| WU-0008.2 | Numerical-error rows: V6 step-halving deviation, LM residual summary, bootstrap Monte Carlo error of interval endpoints (binomial error of the percentile at 2000 resamples), oracle Monte Carlo error from V4 | developer | WU-0008.1 | CSQ3 | NVVUQ.9, NVVUQ.10; rows "Numerical error", "Convergence" | `test_report`, `test_statistics` | M |
| WU-0008.3 | Interval labels on every figure and table: procedure, level, dependence assumption, multiplicity adjustment | developer | WU-0002.2 | CSQ3 | NVVUQ.16; row "Intervals" | `test_report` | S |
| WU-0008.4 | QoI declaration table restated in `RESULTS.md`: definition, units, criterion, decision-relevant error, decision | developer | WU-0002.2 | CSQ3 | NVVUQ.3, NVVUQ.22 | `test_report` | S |
| WU-0008.5 | Review; owner checkpoint | reviewer; human owner | WU-0008.1–.4 | CSQ3 | LPC.PC.11 | per review | S |

**Definition of done and acceptance criteria, phase C.**

| Id | Definition of done | Acceptance criteria (checkable) |
| --- | --- | --- |
| WU-0005.1 | Test in `test_systems` passes | Reference: `scipy.linalg.expm(A t) x0` for a fixed 3×3 A with complex eigenvalues (independent of the integrator). Steps h, h/2, h/4 chosen so that the finest error is above 10⁻¹¹ (well above round-off) and the coarsest below 10⁻³; observed order in [3.8, 4.2]. Uses `make_flow_step` on a `SystemSpec` built in the test with the linear field and `max_dt` set to each step. Under 5 s. |
| WU-0005.2 | Test in `test_ensemble` passes | 10⁴ library vectors in ℝ⁷ and 200 queries from `np.random.default_rng(<fixed>)`: nearest index identical to an exhaustive `np.argmin` of squared distances for every query (exact), nearest distance within 10⁻¹² relative (round-off of a 7-term sum). Second-nearest also checked where the margin is reported. |
| WU-0005.3 | Test in `test_oracle` passes | Sets: uniform on a line segment, a unit square and a unit cube embedded in ℝ⁷ by a fixed orthonormal map, 2×10⁴ points, k = 20 (the study's setting). Estimate within ±10% of 1, 2 and 3 respectively; the applied-mathematician confirms this from the estimator's bias and variance at k = 20 and n = 2×10⁴ before execution, and may tighten it. Fixed seed. |
| WU-0005.4 | Residual and iteration count per estimate in the cell results and summarized in `results.json` (`median_residual`, `p95_residual`, `median_iterations`, `fraction_no_decrease`) | Unit: starting from the true state with no noise and the exact model, every accepted step keeps the cost non-increasing (asserted per iteration) and the final residual is at most 10⁻¹²·D (float64 round-off on D = 7 squared terms); the iteration count reported equals the number of accepted steps counted by the test. Smoke output shows the summary per cell. |
| WU-0005.5 | Per-state check implemented and reported for the core cell of each system in the rehearsal | The applied-mathematician fixes the exact empirical form of P2(c) before execution (which quantity plays Ȳ, and whether the expectation is taken over the same M draws). Unit: on a synthetic library with a chosen margin Δ and noise ρ, the bound holds for every state (fraction of violations 0), and a case with ‖η‖ < Δ/2 for all draws gives N = 0. Slow: on a development cell, the fraction of states violating the bound is reported in `results.json` and is 0 when the bound is evaluated on the same draws; any nonzero fraction is a defect, not a tolerance. |
| WU-0005.6 | `## Review` filled; note with proposed status lines | Each of the five instantiation rows gets a proposed `met` line with the test name as evidence. |
| WU-0006.1 | Harness reusable by .2 and .3 | Each test states R and the Monte Carlo standard error `sqrt(p(1 − p)/R)` for a coverage p in its docstring; data generation uses `make_rng(seed, "wu0006", <name>)`; runtime of the whole `tests/slow/` directory under 30 min on CPU with `LPC_THREADS=4`. |
| WU-0006.2 | Coverage results recorded in the unit file and the tests pass | R = 1000 replications per statistic, level and dependence setting. Acceptance: empirical coverage ≥ nominal − 3·sqrt(nominal(1 − nominal)/R), that is ≥ 0.929 at 95% and ≥ 0.971 at 98.3%. Undercoverage below that bound fails the test and opens a DEF; it is never tuned away. **Amended 2026-10-18 (owner ruling M1 of the freeze audit; DEC-0018 Option C, DEC-0026 item 2, DEC-0033):** the bound rows are recorded characterization rows (`ASSERT_ROADMAP_BOUNDS = False` in `tests/slow/wu0006_harness.py`). An undercoverage below the bound is written to the results table and raised as a warning, it is recorded under DEF-0020, and it does not fail the test; the asserted criterion is the consistency ranges and exact checks of the test. The intervals are kept, and their undercoverage is disclosed in v3 section 8. Truth values: the population quantity of the generating process (for the median and Spearman, computed analytically or from 10⁷ draws, stated in the test). The paired change and MSE ratio use paired AR(1) series with a known mean difference and ratio. |
| WU-0006.3 | Size and null-coverage tests pass | Log-rank with Holm: three regimes with equal geometric hazards, 200 states each, R = 2000 families: family-wise rejection rate at the 0.01 level ≤ 0.01 + 3·sqrt(0.01·0.99/2000) = 0.0167. Null ΔR²: target independent of the fourth coordinate given the other three (synthetic, 3000 training and 1000 test states, R = 500): N2, the lower bound exceeds 0 in at most 22 of 500 replications; N3, the 95% interval contains the conditional gain of the two fitted models (training held fixed) in at least 461 of 500; N1, the interval contains 0, is reported (it fails by construction, DEF-0021). Under Option C (DEC-0026 item 2) N1 to N3 and the other nominal bounds are recorded, not asserted; the pre-registered consistency ranges are asserted. |
| WU-0006.4 | Reviews recorded | The applied-mathematician's section confirms each Monte Carlo error statement; the reviewer confirms no R, level or bound changed after a result was seen (compares the plan's numbers with the tests'). Marked "needs owner review before freeze". |
| WU-0007.1 | `docs/agent/notes/<date>-research-lyapunov.md` with one row per system | Each row: value, source with DOI or URL, status `confirmed`, quote, integrator and step conditions, date. Values from memory are labeled `unconfirmed (memory)` and not used. At most 50 pages for the unit (LPC.AUTH.2). |
| WU-0007.2 | Test passes or a DEF records the discrepancy | The code's `estimate_lyapunov` at the configured interval agrees with the confirmed value within 3% relative (Benettin estimates over 2×10⁵ steps carry a standard error near 1%; the applied-mathematician confirms or tightens before execution). A larger discrepancy is reported with the step size as the suspected cause (LPC.NV.1) and is not tuned away. The Methods v2 §M2 values (0.905, 0.0719, 0.431) are compared with the confirmed values in the note. |
| WU-0007.3 | `RESULTS.md` validation section has the three comparisons and the sentence that validation against a real-world referent does not apply (NVVUQ.13) | `test_report` asserts both on a fake results dict. |
| WU-0008.1 | Budget tables generated from `results.json` by `--report-only` | For each of the five primary QoIs, a table with the eight rows of the `uq-budget` skill; every row shows a size or "not estimated: <reason>"; `test_report` checks the row set and that no cell is empty. |
| WU-0008.2 | Numerical rows have numbers | Bootstrap endpoint Monte Carlo error: for the percentile q at B = 2000 resamples, the binomial standard error of the percentile index `sqrt(q(1 − q)/B)` converted to the statistic's scale by the empirical bootstrap distribution; checked against a nested bootstrap on one fixed synthetic case within a factor of 2 (the nested bootstrap's own error; the applied-mathematician confirms). Oracle Monte Carlo row from the V4 half-width at M = 200. LM row from WU-0005.4. V6 row from the validation results. Each numerical row flags `below 10% of the sampling half-width: yes/no`. |
| WU-0008.3 | Every interval-bearing figure and table carries its label | `test_report` greps the generated `RESULTS.md` for the four label elements next to every interval table; figure captions include the level and "moving-block bootstrap, blocks of 5". |
| WU-0008.4 | Table present with one row per QoI of the identifier table | `test_report` asserts row count equals the identifier table's tested rows plus Q-N. |
| WU-0008.5 | Reviews recorded | Marked "needs owner review before freeze". |

### Phase D. Rehearsal and precision

**In plain words.** Phase D rehearsed the confirmatory run on development seeds. It ran the pilot preset on DEV-1 on the GPU, projected the interval widths to the full sample size (the precision report), and measured how much the results change between runs and devices. From this evidence, the owner decided the sample size and the reproducibility tolerance.

| Id | Title | Owner | Depends on | Class | Serves | Radius | Effort |
| --- | --- | --- | --- | --- | --- | --- | --- |
| WU-0003.1 | GPU environment check: CUDA device visible, x64 on, `XLA_PYTHON_CLIENT_PREALLOCATE=false` honored, smoke preset on GPU through the wrapper | developer | WU-0009.2, WU-0012.2 | CSQ3 | LPC.PC.18, LPC.AUTH.3 | smoke (gpu) | S |
| WU-0003.2 | Pilot preset on DEV-1 on the GPU, in the background through `tools/run_preset.sh` | developer (dispatch), main session (polling) | WU-0002.13, WU-0003.1, WU-0005.4, WU-0008.3 | CSQ3 | WU-0003 plan item 1; NVVUQ.20 | pilot (gpu) | M (mostly wall-clock) |
| WU-0003.3 | `tools/rehearsal_report.py` (WU-0003.3a) and `docs/study/dev_rehearsal_report.md`: per v3 criterion the half-width at rehearsal size (R1, pilot) and observed at full size (R5, R6), the projection to the full preset by √(n_run/n_full) times the resampling factor for B, with the pre-registered ranges for κ_E (H2c, H2d, H3c) and the Q-N training size; reachability computed for H3a and H2a(ii); H3c included | applied-mathematician (projection), developer | WU-0003.2 | CSQ3 | WU-0003 plan item 3; NVVUQ.20; §M12 | `tests/unit/test_tools_rehearsal_report.py` | M |
| WU-0003.4 | Reproducibility: whole-pilot and full-preset comparisons with `tools/compare_runs.py` (WU-0003.9, .9b, .9c): R1 against R2 (DEV-1 pilot, GPU twice), R1/R2 against R3 (GPU against CPU), R5 against R6 (DEV-2 full, GPU against CPU), plus the R0 smoke probes; tiers chosen from the context digests; tolerance proposed per tier (T0 bitwise; T1 to T3 per-leaf rules; TD statistic across devices); `tests/gpu/test_reproducibility.py` (smoke DEV-0 twice on the GPU, bitwise) | developer; applied-mathematician (tolerance) | WU-0003.1, WU-0003.9 | CSQ3 | WU-0003 plan item 4; NVVUQ.12; LPC.PC.18; `tests/gpu/test_reproducibility.py` | gpu | M |
| WU-0003.5 | Optional full preset on DEV-2 within 12 h; wall-clock and peak memory recorded against the LPC.PC.22 budget | human owner (authorizes), developer | WU-0003.2 | CSQ3 | WU-0003 plan item 2; LPC.PC.22; LPC.AUTH.3 | full (gpu) | M (wall-clock) |
| WU-0003.6 | Owner checkpoint: sample-size decision and tolerance declaration recorded in `decisions.md` | human owner | WU-0003.3, WU-0003.4 | CSQ3 | LPC.PC.5, LPC.PC.18, NVVUQ.12, NVVUQ.20 | none | S |

**Definition of done and acceptance criteria, phase D.**

| Id | Definition of done | Acceptance criteria (checkable) |
| --- | --- | --- |
| WU-0003.1 | Smoke on GPU passes the gate; `nvidia-smi` shows memory use well below the card's total during the run | `results.json` provenance says device is a CUDA GPU and x64 is true; memory used, read from `nvidia-smi` at 30 s, is less than half the card's total (preallocation off); the run holds the GPU lock. |
| WU-0003.2 | Run completes; gate passes on all three systems, or the failure is reported | `run.meta.json` shows exit 0 and a wall-clock under 12 h; the log is polled, not streamed; the output path, wall-clock and peak memory are logged in WU-0003; GPU-hours tally updated. The report header reads `DEVELOPMENT (DEV-1): not a hypothesis test`. |
| WU-0003.3 | Report assembled from the committed tool outputs; owner-adopted | The tool's output is identical on two runs (golden reports, WU-0003.10); every number states its seed id; the table has one row per v3 criterion with half-width, projected half-width and reachable verdicts; the H3c row has an interval; `test_tools_rehearsal_report` checks the projection factors on hand cases. The report is assembled from the committed tool outputs and run records (git blob ids cited), not regenerated by one script; the `results.json` files are not committed. Done when the owner adopts the report and it is committed as `docs/study/dev_rehearsal_report.md`. |
| WU-0003.4 | Comparison records in the unit file; tolerance declaration drafted for WU-0003.6 | R1 against R2: tier T0, every leaf bitwise equal (20533 of 20533), so the rule "ten times the GPU-to-GPU difference" is degenerate and is replaced by "bitwise on the same device type and host". GPU against CPU (R0 smoke, R1/R3 pilot, R5/R6 full): tier TD (contexts differ), the 18 primary parts pass the TD statistic (away-arm z, bound 3.4) and the differing verdict-type leaves are counted (30 pilot, 52 full). V1's 1e-12 rule applies only to equal contexts (OF-2). Tiers T1 to T3 rest on the WU-0003.9 kernel-pair evidence (R4 not run). `tests/gpu/test_reproducibility.py` asserts the two GPU smoke runs are bitwise equal (tier T0) and is not rerun to make it pass. |
| WU-0003.5 | Wall-clock recorded | Under 12 h, or the run is stopped at 12 h by the wrapper and the shortfall is referred (LPC.PC.22: optimization only against a measured shortfall). |
| WU-0003.6 | Decision entries exist | `DEC-nnnn` for the sample size and `DEC-nnnn` for the reproducibility tolerance, by the owner. |

### Phase E. Freeze (owner act)

**In plain words.** Phase E fixed the code, the design and the configuration before the confirmatory run. The steps were a checklist, the full test suite, a pre-freeze audit and the reviews of the owner. Then the owner drew the sealed seed CONF-1, recorded only its hash commitment in the ledger, and made the freeze entry with the git tag `freeze-1`.

| Id | Title | Owner | Depends on | Class | Serves | Radius | Effort |
| --- | --- | --- | --- | --- | --- | --- | --- |
| WU-0004.1 | Freeze checklist via `/freeze-checklist`, each item with evidence | main session | WU-0003.6, WU-0005.6, WU-0006.4, WU-0007.3, WU-0008.5, WU-0013.2, WU-0014.3 | CSQ3 | LPC.PC.6 (freeze row), LPC.PC.8 | none | S |
| WU-0004.2 | Full suite at the gate: `unit`, `integration`, `slow` on CPU and `gpu` on the GPU, on the freeze-candidate commit, by the main session; output pasted into the checklist | main session | WU-0004.1 | CSQ3 | LPC.PC.12 ("at the freeze: the full suite") | full suite (gate) | S |
| WU-0004.3 | Validation gate V1–V7 on all three systems and the DEV-0 regression comparison, from the rehearsal and WU-0002.12 records | main session | WU-0004.1 | CSQ3 | LPC.PC.12 | none (records) | S |
| WU-0004.4 | Pre-freeze audit `/audit freeze` of the full codebase; blockers resolved or waived by the owner | critical-elite-auditor; human owner | WU-0004.2 | CSQ3 | LPC.PC.6; DEVELOPMENT_WORKFLOW §2.4 | none | M |
| WU-0004.5 | Owner reviews: verdict and statistics code, seed and provenance code, dependency pins (`requirements.txt` and `dependencies.md`) | human owner | WU-0004.4 | CSQ3 | LPC.PC.11, LPC.PC.17 | none | M |
| WU-0004.6 | Owner draws CONF-1 with `tools/seal_confirmatory_seed.py`, stores seed and salt outside the repository, appends the `commitment` entry | human owner | WU-0004.5 | CSQ2 | LPC.PC.7, DEC-0001, NVVUQ.18 | none | S |
| WU-0004.7 | Freeze transaction: commit hash, SHA-256 of the v3 export, configuration, dependency lock (`pip freeze` output committed as `requirements.lock`), commitment; git tag `freeze-1` | human owner | WU-0004.6 | CSQ2 | LPC.PC.8 | none | S |
| WU-0004.8 | Governance reread at the freeze recorded in the ledger | human owner | WU-0004.7 | CSQ2 | LPC.PC.25 | none | S |

**Definition of done and acceptance criteria, phase E.** WU-0004.1: every checklist item of the `freeze-checklist` skill is marked done with evidence, or the owner waives it by ledger entry. WU-0004.2: all tiers pass once; the `slow` tier runs once and its coverage numbers are pasted; no test is rerun. WU-0004.4: the audit file lists zero open blockers. WU-0004.5: the owner's review is recorded in each unit's `## Review` under their name. WU-0004.6: `tools/ledger.py verify` passes and the entry has `seed_id: CONF-1` and a 64-hex digest; the owner confirms the seed and salt are stored outside the repository; an agent later checks that no log, unit file or output echoes an `LPC_CONF_SEED` or `LPC_CONF_SALT` value. WU-0004.7: `python3 tools/ledger.py status` shows every governed file adopted and unchanged; the tag points at the committed hash in the entry.

### Phase F. Confirmatory run and regeneration (owner-authorized)

**In plain words.** Phase F ran the frozen code one time on the sealed seed CONF-1, on the CPU, as the official run. A GPU run of the same seed was a cross-check for information only. A second CPU run at the same commit (the regeneration) checked that the results are reproducible.

| Id | Title | Owner | Depends on | Class | Serves | Radius | Effort |
| --- | --- | --- | --- | --- | --- | --- | --- |
| WU-0015.1 | Pre-run checks: working tree clean at `freeze-1`, environment matches `requirements.lock`, no other preset run on the CPU, `LPC_THREADS=8` as frozen, the run lock free, per-action authorization recorded (LPC.AUTH.6) | human owner (authorization), main session (checks) | WU-0004.7 | CSQ2 | LPC.AUTH.6, LPC.PC.7 | none | S |
| WU-0015.2 | Confirmatory run (official): full preset, `--confirmatory`, seed and salt supplied by the owner at run time through the environment, on the CPU with `LPC_THREADS=8` through `tools/run_preset.sh`, under the lock | human owner (or an agent under the per-action authorization) | WU-0015.1 | CSQ2 | LPC.PC.7, LPC.PC.8, NVVUQ.18 | none | M (wall-clock) |
| WU-0015.2b | GPU cross-check: the same sealed seed, full preset, on the GPU under the lock; compared with the official run by `tools/compare_runs.py` (TD statistic, away-arm form, bound 3.4); the CPU verdicts stand and the GPU result informs only; outputs released only with the official run's release decision | human owner (separate per-action authorization, LPC.AUTH.6), or an agent under it | WU-0015.2 | CSQ2 | LPC.AUTH.6, LPC.PC.7, LPC.PC.18 | none | M (wall-clock) |
| WU-0015.3 | Manifest entry `unpromoted` with seed id CONF-1, commit, configuration, environment; outputs stored under `runs/confirmatory/run-1/` and committed because the manifest lists them | human owner | WU-0015.2 | CSQ2 | LPC.PC.15, LPC.AI.8 | none | S |
| WU-0015.4 | Owner releases the outputs to agents | human owner | WU-0015.3 | CSQ2 | LPC.AI.5 ("confirmatory data") | none | S |
| WU-0016.1 | Per-action authorization for regeneration by an actor other than the producer | human owner | WU-0015.3 | CSQ2 | QA.9, LPC.PC.13 | none | S |
| WU-0016.2 | Regeneration run on the CPU with `LPC_THREADS=8`, same commit, same inputs | an agent session other than the producer, or the owner | WU-0016.1 | CSQ2 | QA.9, LPC.PC.13 | none | M (wall-clock) |
| WU-0016.3 | `tools/compare_runs.py`: every reported QoI of run-1 against run-2 within the declared tolerance (WU-0003.6); verdicts identical | developer | WU-0003.6 | CSQ3 (tool), CSQ2 (use) | QA.9, NVVUQ.12, REPRO.3 | `tests/unit/test_tools_compare.py` | S |
| WU-0016.4 | Manifest entry for run-2; comparison report committed | human owner | WU-0016.3 | CSQ2 | LPC.PC.15 | none | S |

**Definition of done and acceptance criteria, phase F.** WU-0015.1: `git status --porcelain` empty and `git describe --tags` equals `freeze-1`; `pip freeze` equals `requirements.lock`; the ledger holds the per-action `authorization` entry quoting the owner's words. WU-0015.2: the code's commitment check passes (the run refuses otherwise); the header reads `CONFIRMATORY: UNPROMOTED`; the seed value appears in no output (the provenance block carries only `CONF-1`); wall-clock under 12 h; provenance records the CPU device and `LPC_THREADS=8`. WU-0015.2b: the comparison report is committed; a differing verdict-type leaf, a failing TD part or a GPU gate failure is recorded as information and changes no verdict. WU-0016.3: the tool reports, per QoI, the absolute and relative difference and whether it is within tolerance; unit test on two synthetic results files with one planted out-of-tolerance value fails that QoI only. WU-0016.2 and .4: tier T0 (bitwise) on the same platform; otherwise every QoI within the WU-0003.6 tolerance of its tier and every verdict identical; otherwise a DEF is opened and promotion is blocked (LPC.PC.14).

### Phase G. Reporting and promotion

**In plain words.** Phase G wrote the v3 report and its figures from the confirmatory results, audited the report against `results.json` and the decision rules, and promoted the result by an owner entry in the ledger. The close-out unit WU-0019 (retention and governance review) is held by the owner.

| Id | Title | Owner | Depends on | Class | Serves | Radius | Effort |
| --- | --- | --- | --- | --- | --- | --- | --- |
| WU-0017.1 | v3 report: `RESULTS.md` from the confirmatory `results.json` by `--report-only`, with v3 identifiers, verdicts per §M11, budget tables (WU-0008) with confirmatory numbers, QoI table, interval labels, V&V status per QoI, known limitations (DEF-0008, DEF-0009, §M13), `UNPROMOTED` header | developer | WU-0015.4, WU-0016.4 | CSQ2 | NVVUQ.22, VV.5, LPC.PC.13, INTPR.10 | `test_report` (CPU, no recomputation) | M |
| WU-0017.2 | Figures for v3: every figure names the experiment (E1 to E6) and the v3 identifier it reports, with interval labels; no figure for removed experiments (shift, transfer, Lorenz-96, A4f) | developer | WU-0017.1 | CSQ2 | NVVUQ.16; v3 experiment list | `test_report` | S |
| WU-0017.3 | Student and owner read the report; interpretations proposed by the student are recorded as notes, not edits to criteria | human owner, student | WU-0017.1 | CSQ2 | LPC.PC.2 | none | S |
| WU-0018.1 | Pre-promotion audit `/audit promotion`: numbers in the report against `results.json`, verdicts against the decision rules, labels, regeneration evidence | critical-elite-auditor | WU-0017.2 | CSQ2 | LPC.PC.6 (promotion row), QA.9, VV.3, VV.5 | none | M |
| WU-0018.2 | Promotion proposal by an agent (`proposal` ledger entry) listing the result, its manifest row, the regeneration comparison and the audit | main session | WU-0018.1 | CSQ2 | LPC.PC.13 | none | S |
| WU-0018.3 | Promotion transaction by the owner; manifest row set to `promoted` with the entry number; header label removed from the promoted copy only | human owner | WU-0018.2 | CSQ2 | LPC.PC.13, QA.11 | none | S |
| WU-0019.1 | Retention: records, governance, ledger and cited results copied outside the working machine; development outputs not cited deleted after listing (LPC.EXC.2) | human owner | WU-0018.3 | CSQ2 | LPC.PC.19, GUARD.6 | none | S |
| WU-0019.2 | End-of-project governance review recorded in the ledger; incidents, if any, recorded | human owner | WU-0018.3 | CSQ2 | LPC.PC.25, LPC.PC.16 | none | S |

**Definition of done and acceptance criteria, phase G.** WU-0017.1: `--report-only` on the confirmatory `results.json` regenerates `RESULTS.md` identically on two runs; every number in the narrative is traceable to a key in `results.json` (the auditor samples ten); every reported QoI carries the six NVVUQ.22 items; every interval carries the four NVVUQ.16 items; the three primaries are labeled with level 1 − 0.05/3 and the intersection–union rule is stated. WU-0017.2: every figure caption names its experiment, its v3 identifier and the interval procedure; `grep` of the figure code and captions finds no shift, transfer, Lorenz-96 or A4f reference. WU-0018.1: audit file with zero blockers. WU-0018.3: `tools/ledger.py verify` passes; the manifest row names the `promotion` entry.

## 3. Dependency and critical-path view

The *critical path* is the sequence of tasks that set the earliest date of the confirmatory run. The table gives it in order. All other tasks ran in parallel, off the path.

| Step | Task | Why it is on the path |
| --- | --- | --- |
| 1 | WU-0009.1, WU-0009.2 | Nothing can be committed or run on the GPU before the baseline commit and the environment exist |
| 2 | WU-0010.1, WU-0010.2 | The tiers and the module-per-file split are what the blast-radius rule and every later radius refer to |
| 3 | WU-0009.3 | The smoke reference that WU-0001.5 compares against must come from the baseline commit, before any code change |
| 4 | WU-0001.1 to .5 | Seed ids and provenance are prerequisites for every later development run to be recorded under REPRO |
| 5 | WU-0002.1 to .11 | The v3 code changes; WU-0002.3 (excess MSE, regime weight, K rule) and WU-0002.9 (verdicts) are the longest sub-tasks and gate WU-0006 and WU-0008 |
| 6 | WU-0002.12 | The DEV-0 regression is the first long CPU run and must precede the rehearsal, because it validates the unchanged quantities |
| 7 | WU-0006.1 to .3 | Statistical verification is required before confirmatory use at CSQ2 (NVVUQ.23) and depends on the final form of the statistics |
| 8 | WU-0003.2 to .4 | The rehearsal and the reproducibility tolerance are freeze prerequisites (LPC.PC.6) |
| 9 | WU-0003.6 | The owner's sample-size and tolerance decisions |
| 10 | WU-0004.1 to .8 | The freeze |
| 11 | WU-0015, WU-0016 | Confirmatory run, then regeneration by another actor |
| 12 | WU-0017, WU-0018 | Report, pre-promotion audit, promotion |

**Off the critical path, with their latest start.** WU-0011 and WU-0012 (tooling): before the first `pilot` run (WU-0002.12). WU-0013 (DEF-0007): before the freeze checklist. WU-0014 (v3 export and concordance): the concordance must close before WU-0002.13's owner review, since it is the check that the code implements v3 and not only the stated differences. WU-0005 and WU-0007: any time after WU-0010; they feed WU-0008.2 and the freeze checklist. WU-0008.1 to .4: after WU-0002.9 and WU-0005.4, before WU-0003.2 so the rehearsal report carries budget tables.

**Parallel lanes for several agents.** A *lane* is a sequence of tasks that one agent does in its own git worktree. Lane 1: WU-0001 then WU-0002.1–.3. Lane 2: WU-0010 then WU-0011 then WU-0012. Lane 3: WU-0005 and WU-0007 (researcher dispatch), then WU-0013. WU-0002.4–.11 split across lanes once WU-0002.2 has merged, since they touch disjoint functions of `analysis.py`; merge conflicts in `analysis.py` and `report.py` are expected and resolved by the main session, never by history rewrite. Each lane is a git worktree (DEVELOPMENT_WORKFLOW §3).

## 4. Owner checkpoints

The table lists the acts that only the owner can do in phases A to G. The Provision column gives the governance rule that reserves each act (Appendix A).

| When | What the owner does | Provision |
| --- | --- | --- |
| Phase A start | Adopts the governance (ledger entries), fills LPC.PC.23 and LPC.AUTH.4, sets up the environment (WU-0009.2), exports v3 (WU-0014.1) | GOV.41, LPC.AUTH.1 |
| Before WU-0002.9 executes | Decides the boundary convention for interval endpoints on a bound | VV.3, REPRO.7 |
| Before WU-0002.12 executes | Decides the fallback regression criterion if the pilot is not bitwise reproducible on the workstation (risk R1) | VV.3 |
| Phase B end | Reviews seed and provenance code (WU-0001) and verdict and statistics code (WU-0002.3–.9) | LPC.PC.11 |
| Phase C end | Reviews WU-0006 and WU-0008 | LPC.PC.11 |
| Phase D | Authorizes the optional DEV-2 full run; records the sample-size decision and the reproducibility tolerance | LPC.AUTH.3, LPC.PC.18 |
| Phase E | Every WU-0004 item from .4 onward | LPC.PC.8 |
| Phase F | Per-action authorizations for the confirmatory run and the regeneration; releases outputs | LPC.AUTH.6, LPC.PC.13 |
| Phase G | Promotion; retention; governance review | LPC.PC.13, LPC.PC.19, LPC.PC.25 |
| Any time | Rulings on referrals; waivers; stopping-rule extensions | PRIME.14, LPC.PC.10 |

## 5. Out of scope

The items below were out of scope for the first study. The governance refuses them, or moves them to a separate study (LPC.PC.1, scope; LPC.AI.11, scope of agent work). An agent that finds one of them necessary records a note and refers it to the owner. Phases H, I and J later added scoped exceptions for some of them (sections 8 to 10).

- Lorenz-96 and transfer experiments (dropped by D3; WU-0002.1 removes the code);
- a misspecified-model forecaster arm (future work, Methods v2 §M16; the ±5% and ±10% perturbation stays as the E6 robustness variant);
- Lean formalization of P1–P3;
- new hypotheses, systems, rules or criteria not in the v3 design, including a corrected N̂ (DEF-0008) and the doubled-thinning check (DEF-0009), which are reported as limitations;
- performance optimization not driven by a measured shortfall against the 12-hour full-preset budget (LPC.PC.22, RSRC.4);
- new dependencies, including `pytest-xdist` and `pytest-timeout`, unless recorded as a decision under LPC.PC.17 (the wrappers use thread caps and coreutils `timeout` instead);
- changes to governance or `.claude/` by agents (proposals only).

## 6. Risks and open items

These are the risks of the plan of 2026-10-10. Each risk has an identifier R1 to R6 in this file only.

| Id | Risk | Mitigation in this plan |
| --- | --- | --- |
| R1 | The pilot was produced in a sandbox on different hardware and is not under version control (manifest). Bitwise reproduction on the workstation is not assured; chaotic trajectories amplify any one-ulp difference, so a mismatch at step one invalidates the bitwise criterion of WU-0002.12 for reasons unrelated to the code. | WU-0009.3 establishes CPU-to-CPU determinism on the workstation first; the owner fixes the fallback criterion before WU-0002.12 runs. |
| R2 | The v3 document is not in the bundle; the code changes rely on the stated differences. | WU-0014 exports it and builds the concordance before the owner review of WU-0002. |
| R3 | The `slow` tier (WU-0006) could grow past the 30-minute budget. | Budget is an acceptance criterion of WU-0006.1; R is fixed per test and not increased without a plan amendment. |
| R4 | Parallel agents contend for the GPU or oversubscribe the CPU. | WU-0012 wrappers; DEVELOPMENT_WORKFLOW §4.5. |
| R5 | The weekly 60 GPU-hour cap is reached by the rehearsal plus the optional full run. | WU-0012.3 tally; the full run on DEV-2 is optional and owner-authorized. |
| R6 | Repository is not yet a git repository; CLAUDE.md commands and skills assume one. | WU-0009.1 is the first task. |

## 7. Changes to `queue.md` (for WU-0009.4)

WU-0009.4 (reconcile `queue.md` with this roadmap) made these changes. Append, do not edit: a dated block listing WU-0009 to WU-0019 with the dependencies of §2, and a line under the existing table stating that WU-0001 to WU-0008 are executed as the sub-tasks of this roadmap, with status tracked per sub-task in each unit file.

## 8. Phase H. Extension: additional attractors and Dysts context

**In plain words.** Phase H added more chaotic systems to the code, as an exploration. It added two new attractors (S1, a hyperchaotic Rössler system, and S2, Lorenz-63 at r = 166.1), with S3 (Rössler observed through z) as an option. It compared the three studied systems with the Dysts benchmark library, added further Dysts systems, and gave a descriptive comparison with the Dysts benchmark. *Dysts* is a published collection of chaotic systems with their equations and reference values.

**Amended 2026-10-20 by the owner instruction DEC-0037 (extension program authorized, `docs/agent/records/decisions.md`).** The planner (claude-opus-5-5) proposed this section on branch `wu/ext-plan`. Sections 1 to 7 above are unchanged. DEC-0037 quotes the words of the owner. Phase H is **exploratory development work** (CSQ3):

- development seeds only;
- labeled `DEVELOPMENT (DEV-n): not a hypothesis test`;
- never beside the sealed result, and never confirmatory.

It does not touch the freeze, the sealed verdict, `main`, phases F and G, or the promotion. The documents of WU-0017 (v3 report) and WU-0018 (promotion) are built from the `freeze-1` code, never from extension code.

**What the ledger entries of the owner must cover.** ROADMAP.md was a governed file at that time, so this section took effect only when the owner appended the entries. The planner does not append to the ledger.

1. **An `amendment` entry for ROADMAP.md.** It names this section 8 (phase H, units WU-0021 to WU-0026) and the new SHA-256 of the file.
2. **A `ruling` entry for DEC-0037 that settles scope.** LPC.PC.1 (project constitution) lists "new hypotheses, systems or rules not in the v3 design" as out of scope, to be refused or spun off. Section 5 above says the same. A ROADMAP amendment cannot override the constitution. The ruling must therefore say one of the following:
   - (a) Phase H is a **spin-off** under LPC.PC.1's own words. It is development-only and labeled, and it lives in this repository on `develop`. This is recommended, because it needs no constitution change.
   - (b) An `amendment` of LPC.PC.1 that adds a scoped exception.

   Either way, the entry restates three things:
   - Lorenz-96 and a misspecified-model arm stay out of scope, because the constitution names them.
   - No new hypothesis, criterion or verdict applies to the three studied systems.
   - The readings for the new systems are pre-specified exploratory readings and not v3 hypotheses.
3. **The owner decisions O1 to O9 of `docs/agent/notes/2026-10-20-extension-schedule.md` §5,** or the planner defaults stated there.

**Phase row (as in the table of section 1).**

| Phase | Content | Entry | Exit gate | Owner checkpoint |
| --- | --- | --- | --- | --- |
| H. Extension | WU-0021 two new attractors (S1 hyperchaotic Rössler, S2 Lorenz-63 at r = 166.1; S3 Rössler observed through z optional); WU-0022 Dysts cross-check of the three studied systems; WU-0023 further Dysts systems; WU-0024 descriptive comparison with the Dysts benchmark; WU-0025 entry into the 10/28 materials; WU-0026 development ensemble records | DEC-0037 ledger entries (above); for code, the WU-0021.3 smoke reference | WU-0021 done by 2026-10-22; the development appendix reviewed by 2026-10-27 | Scope ruling; O1 to O9; the S3 guard change (DEF-0015 guard) if S3 is taken |

**Tasks.**

| Id | Title | Owner | Depends on | Class | Serves | Radius | Effort |
| --- | --- | --- | --- | --- | --- | --- | --- |
| WU-0021.1 | Dysts and literature values for S1 and S2 (and S3): equations, parameters, published λ spectrum, d_KY, Dysts metadata; note `docs/agent/notes/2026-10-20-researcher-dysts-extension.md` (running) | researcher | — | CSQ3 | VV.2, NVVUQ.13; DEC-0037 item 2 | none | M |
| WU-0021.2 | Specification per system: parameters, `max_dt` (V6), orbit bound, start state, Lyapunov run length and target SE, delay check, preset and seed, the pre-specified exploratory readings, the regression requirement; note `docs/agent/notes/2026-10-20-math-extension-specs.md` (running) | applied-mathematician | WU-0021.1 for values; may start from the 2026-10-19 note | CSQ3 | VV.3, LPC.PC.21; math note 2026-10-19 §A.4, §C.3 | none | M |
| WU-0021.3 | Freeze-1 smoke reference of the three frozen systems: smoke, DEV-0, `--systems lorenz63 rossler chua`, CPU, `LPC_THREADS=1`, from a clean tree whose `lpcstudy/` equals `freeze-1` | developer | — | CSQ3 | DEC-0037 item 3; LPC.PC.18 | smoke (CPU) | S |
| WU-0021.4 | Additive implementation: `SystemSpec` entries and fields, start state, orbit bound, per-system Lyapunov run length if the specification asks for one, report reference rows, tests that name independent references | developer | WU-0021.2 (values), WU-0021.3 | CSQ3 | DEC-0037 items 2, 3 | core-module radius (see unit file) plus `tests/integration/`; two new slow tests run once | M |
| WU-0021.5 | Smoke evidence: bitwise regression against WU-0021.3; one smoke per new system (plumbing, gate keys present) | developer | WU-0021.4 | CSQ3 | DEC-0037 item 3 | smoke (CPU) | S |
| WU-0021.6 | Pilot, DEV-3, both new systems, GPU under the lock, `--skip-robustness`; V1 to V7 read at the v3 §6 criteria | developer (dispatch), main session (polling) | WU-0021.5; GPU free | CSQ3 | v3 §6 E0; LPC.AUTH.3 | pilot (gpu) | S (wall clock about 1 h) |
| WU-0021.7 | Independent review (fresh context), at most two fix rounds, then merge to `develop` | reviewer; main session | WU-0021.5 | CSQ3 | LPC.PC.11, LPC.AI.7 | per review | M |
| WU-0021.8 | Labeled development run per new system: full preset, DEV-3, GPU under the lock, `--skip-robustness`, from a clean worktree at the merged commit | developer (dispatch), main session | WU-0021.6, WU-0021.7 | CSQ3 | DEC-0037 item 1 | full (gpu) | S (wall clock 1 to 1.5 h) |
| WU-0021.9 | Development note: gate, readings as pre-specified in WU-0021.2, per-system stored verdict words, λ and time-unit uncertainty; mathematician reads the readings | main session; applied-mathematician | WU-0021.8 | CSQ3 | DEC-0037; D4 | none | M |
| WU-0022.1 | Dysts entries of Lorenz-63, Rössler and Chua: parameters, time and sampling convention, published or estimated λ_max with method; table against the code's parameters and the DEV-0 reference λ | researcher | — | CSQ3 | VV.2, NVVUQ.13; DEC-0010 limitation | none | S |
| WU-0022.2 | Attribution of the Chua exponent difference: each candidate cause tested by a scratch computation (one thread, niced) | applied-mathematician | WU-0022.1 | CSQ3 | NVVUQ.13 | none | S |
| WU-0023.1 | Recommendation of further Dysts systems against fixed selection rules (unit file); count capped by the owner (O9) | researcher | WU-0021.1 | CSQ3 | DEC-0037 (owner's item 2) | none | S |
| WU-0023.2 | Specification per selected system, as WU-0021.2 | applied-mathematician | WU-0023.1 | CSQ3 | VV.3 | none | S per system |
| WU-0023.3 | Implementation per system, as WU-0021.4 and .5, including the bitwise regression | developer | WU-0021.7, WU-0023.2 | CSQ3 | DEC-0037 | as WU-0021.4 | S per system |
| WU-0023.4 | Pilot per system, DEV-3, GPU under the lock, `--skip-robustness`; review of .3 | developer; reviewer | WU-0023.3 | CSQ3 | v3 §6 E0 | pilot (gpu) | S per system |
| WU-0023.5 | First-set development appendix table (gate, stored verdict words, λ, VPT) | main session | WU-0023.4 | CSQ3 | D4 | none | S |
| WU-0024.1 | Benchmark definitions and published values: Gilpin (2023) and Zhang & Gilpin (2026), VPT definition, time unit, noise, training length, metrics | researcher | — | CSQ3 | v3 §6 V3; VV.2 | none | S |
| WU-0024.2 | Mapping of units, noise and metrics between the benchmark and this study; comparability per row | applied-mathematician | WU-0024.1 | CSQ3 | NVVUQ.22 | none | S |
| WU-0024.3 | Descriptive table with development values (ensemble runs, WU-0026) and cited published values; no ranking claim | main session | WU-0024.2, WU-0026.2 | CSQ3 | D4 | none | S |
| WU-0025.1 | `tools/findings_build.py`: several `--development` runs (the ensemble) and `--extension` runs (systems outside v3) in appendix A, with the tool's guarantees kept | developer | — | CSQ3 | WU-0020 A2, A3, A6, A12; D4 | `tests/unit/test_tools_findings_build.py` | M |
| WU-0025.2 | Independent review of .1 | reviewer | WU-0025.1 | CSQ3 | LPC.PC.11 | per review | S |
| WU-0025.3 | Research statement: number-free paragraph on the extension and the Dysts context | planner or developer drafts; student edits | WU-0021.2, WU-0022.1 | CSQ3 | WU-0020.10 | none | S |
| WU-0025.4 | Poster outline: the "no new DEV ensemble" line replaced; appendix panel and slide for the ensemble, the extension and the Dysts context; honesty checklist items | planner drafts; student edits | WU-0025.1 | CSQ3 | WU-0020.5; D4 | none | S |
| WU-0025.5 | Build of appendix A from the reviewed inputs; cutoff 2026-10-26 18:00 | main session | WU-0025.2, WU-0026.2, WU-0021.9, WU-0023.5, WU-0024.3 (each if ready) | CSQ3 | D4 | none | S |
| WU-0025.6 | Fresh-context review of appendix A and the updated statement and outline | reviewer | WU-0025.5 | CSQ3 | LPC.PC.11 | none | S |
| WU-0026.1 | Ensemble records: manifest rows (DEV-1, DEV-3, DEV-4; full; GPU; develop 3dec086), GPU hours added to the tally | main session | the runs end | CSQ3 | LPC.PC.15, LPC.AUTH.3 | none | S |
| WU-0026.2 | Gate flags and completeness per run, read by one-line `python -c`; inputs for WU-0025.5 | main session | WU-0026.1 | CSQ3 | v3 §6 E0 | none | S |

**Definition of done and acceptance criteria, phase H** (fixed now, VV.3; the unit files carry the full form; a tolerance the applied-mathematician confirms may be tightened, never loosened).

| Id | Definition of done | Acceptance criteria (checkable) |
| --- | --- | --- |
| WU-0021 | S1 and S2 in `SYSTEMS` on `develop`; one labeled full development run per system; development note | **R1 bitwise regression:** a smoke run (DEV-0, `--systems lorenz63 rossler chua`, CPU, `LPC_THREADS=1`) at the extension tip, compared with the WU-0021.3 reference by `tools/leafdiff.py`, differs only in leaves under `provenance/` and in `seconds` leaves. Zero tolerance: same CPU, same thread count and same inputs (WU-0009.3). **R2 additivity:** `git diff --numstat freeze-1 -- lpcstudy/` deletes no line except the lines named in the unit file. **R3** frozen specs and presets pinned by a test against literals from `git show freeze-1:lpcstudy/systems.py`. **Field, Jacobian, RK4 order, V6, bound and λ checks** as in the unit file, each with an independent reference. **Gate** V1 to V7 read at v3 §6. A failure marks the system provisional and is reported, never retuned. |
| WU-0022 | Table and attribution note | Every value carries a source, a quote and a status (confirmed or not); the code's λ comes from the DEV-0 reference leaf; agreement is judged by \|Δ\| ≤ 3 × combined SE where an SE exists, otherwise the difference is reported without a verdict word; every candidate cause is tested or marked untested. |
| WU-0023 | Up to the owner's cap of further systems with a pilot each; appendix table | Selection rules of the unit file; R1 to R3 again per added system; gate per v3 §6, failures reported. |
| WU-0024 | Mapping table and descriptive table | Every row cites the benchmark text and names the code symbol; comparability is yes, partly or no, with a reason; zero hits of the banned ranking words of the unit file. |
| WU-0025 | Tool extended and reviewed; appendix built; statement and outline updated | **Tool regression:** a render without the new arguments is byte-identical to the committed DEV-2 dry-run outputs, and the main session's re-render of the sealed document passes `check`, byte-identical to the committed one. Every new number is traced. Nothing is recomputed. `[DEVELOPMENT]` sources appear only in appendix A. |
| WU-0026 | Records complete | One manifest row per run with commit, seed id, device, wall clock and the SHA-256 of `results.json`; `git diff --quiet freeze-1 3dec086 -- lpcstudy/` recorded. |

**Critical path (phase H).** WU-0021.2 → .4 → .5 → .6 → .7 → .8 → .9 (2026-10-22), then WU-0023.2 → .3 → .4 → .5 (2026-10-26), then WU-0025.5 → .6 (2026-10-27). WU-0022, WU-0024, WU-0025.1 to .4 and WU-0026 run beside it. Day-by-day schedule, the GPU queue, the CPU constraint and the drop order are in `docs/agent/notes/2026-10-20-extension-schedule.md`.

**Out of scope for phase H.** Lorenz-96 (named in LPC.PC.1 and D3) and any misspecified-model arm. Maps, delay equations and PDEs, because the design's PLP is undefined for them (math note 2026-10-19 §A.2). Any change to the three studied systems' code paths, the verdict rules or the frozen presets. Installing `dysts` (O4: values are transcribed by hand with citations). Any confirmatory run on a new system: that would need a new sealed seed and a new freeze, which only the owner can decide.

### Additions of 2026-10-21 (DEC-0040, owner rulings after the pre-promotion audit; they take effect when the owner appends an `amendment` entry)

| Id | Title | Owner | Depends on | Class | Serves | Radius | Effort |
| --- | --- | --- | --- | --- | --- | --- | --- |
| WU-0027 | Verification of the theorem proofs and checks (SymPy and numerics); drafts C1.2 and C1.3. Done, merged. | applied-mathematician | — | CSQ3 | theorem program | none | M |
| WU-0028 | Theory checks on the existing per-state dumps (DEV-1, DEV-2). Done, merged. | developer | — | CSQ3 | theorem program | none | M |
| WU-0029 | Dump schema /3 for N2, N3, N7, N4, N6, N8 (rho and theta in meta, per-horizon moments, A5 at every K, switching indicators, mismatch vector, Σ_s, Γ_H, competitor gaps, analog index, A, z, q); checks that can fail; censored skips counted. Development seeds. Owner review (provenance and statistics code). | developer | WU-0027, WU-0028 | CSQ3 | theorem program | per plan | L |
| WU-0030 | One-command ledger entry tool `tools/enter.sh` and README process | developer | — | CSQ2 | PRIME.5, M2 of the audit | `tests/unit` for the tool | S |
| WU-0031 | Gain screen option C: envelope and raw-C fixes and P1(d′) verification row (acceptance criteria in `2026-10-21-draft-gain-screen-decision.md` section 4). Reported-only quantity; no verdict depends on it. | developer | WU-0027 | CSQ3 | DEC-0033 M3, DEC-0040 | per plan | M |
| WU-0015 to WU-0018 | Records and the report-only check (B1 of the audit) | main session | — | CSQ2 | promotion | none | S |

## 9. Phase I. Follow-on study: confirmatory extension systems and two ablations

**In plain words.** Phase I planned a second pre-registered confirmatory study. It would test the extension systems S1 to S6 together with the three studied systems, and add two ablations: the coefficients of the closed-form rule A4, and the conditions of the profile. Phase I is **paused**: phase J went first (section 10), and stages P3 to P6 wait for the decision of the owner to resume or retire them ([Current status](#current-status-2026-12-22)).

**Amended 2026-10-25 (owner ruling "proceed as recommended"; scoped exception to LPC.PC.1, scope, of the same date).** The main session (claude-opus-5-5) proposed this section. Sections 1 to 8 are unchanged, and CONF-1 is not run again. This is a follow-on study with no deadline. It runs until it is done, and evidence, not dates, controls each step. It does not touch the materials of 2026-10-28.

**Decisions taken (owner, 2026-10-25).**

1. Scope: S1 to S6 enter one pre-registered confirmatory follow-on study (a scoped exception to LPC.PC.1, scope).
2. Admission: a system enters the freeze only if V1 to V7 pass at their v3 §6 criteria on DEV-1, DEV-3 and DEV-4 at the code that is frozen. A system that fails V7 gets at most two estimator-side fixes, for the new systems only, then is reported as not admitted, with its reason. No band, criterion or level changes.
3. Code review: the owner's review of the extension verdict-reporting code and the system specifications is waived for confirmatory use, on the condition that the researcher checks the S1 to S6 parameter table against Dysts and the literature.
4. Device: the GPU (RTX 4090) is the official device. Regeneration is a second GPU run on the same host, expected bitwise. A CPU run happens only on a trigger named in the pre-registration, and it informs only; it never replaces or rescues a GPU verdict.
5. Ablations: both, as pre-specified estimate rows; the A4 coefficient ablation first.
6. Seeds: three sealed seeds (CONF-2, CONF-3, CONF-4). Verdicts are per seed. A per-system word is promoted only if all three seeds give it; otherwise it is reported as "seed-dependent". No pooling.
7. The extension code that reached `main` in fe0193b is accepted there.

**Phases.**

| Phase | Units | Gate to the next phase |
| --- | --- | --- |
| P0 | WU-0035: settings, hook, CLAUDE.md, this section, ledger rulings | owner approval (given) |
| P1 | WU-0036 coefficient ablation stage 1 (offline, existing dumps); WU-0037 V7 diagnosis for S2 to S6; WU-0038 `CONF-n` seed ids; WU-0041 pre-registration draft; WU-0044 parameter-table check (researcher) | WU-0036 approximation check passes; WU-0037 diagnosis written |
| P2 | WU-0039: one code change with the V7 fixes (new systems only), the A4 coefficient variants and the profile ablations | the frozen-pipeline regression and the synthetic references pass |
| P3 | WU-0040: development runs of every extension system and the three frozen systems on DEV-1, DEV-3 and DEV-4 at the P2 commit | runs complete; failing systems loop back to P2 within their fix budget |
| P4 | WU-0041: admitted set and final pre-registration | owner approval |
| P5 | WU-0042: freeze gate, merge to `main`, tag `freeze-x`; the owner seals CONF-2 to CONF-4; one owner command runs the GPU official and GPU regeneration runs | runs complete |
| P6 | WU-0043: comparison, `--report-only` twice, promotion report, one auditor pass | owner promotion |

**Acceptance criteria (fixed now; a tolerance the applied-mathematician sets before a run may be tightened, never loosened).**

| Unit | Criteria |
| --- | --- |
| WU-0036 | For the unchanged A4, the exact quadratic V(w) on the oracle moments, averaged over the evaluation draws, agrees with the stored `state_mse/A4` at H_ref within a tolerance the applied-mathematician states before computing it; if it does not, stage 1 reports no number. Each variant's weight equals the hand formula within 1e-12 relative. Development label on every number. |
| WU-0037 | For each of S2 to S6, the mechanisms named in the 2026-10-20 specification notes (wrong-basin estimate, nonlinear regime at large ρ) are each tested or marked untested, with the evidence; proposed fixes act on the estimator for that system only. |
| WU-0038 | The confirmatory flag accepts `CONF-n` and checks the latest `commitment` entry for that id; the CONF-1 path is unchanged (its existing tests pass unedited); tests use ledger fixtures under `tmp_path` only; no real seed appears in any test or output. |
| WU-0039 | Frozen-system smoke on DEV-0 differs from the pre-change smoke only by added leaves (leafdiff: 0 changed, 0 removed). A4 variants: zero-term weights equal the hand formula within 1e-12; a refit on synthetic data generated without the term recovers the other coefficients within the stated tolerance; the full variant reproduces the stored A4 bitwise. Profile ablation: the drop-N row reproduces the stored Q-N leaves bitwise; on a synthetic target that depends on known conditions, the irrelevant conditions stay within the WU-0006.3 null rate; Shapley shares sum to R²(full) − R²(empty) within 1e-12. New randomness only through new `make_rng` labels. |
| WU-0040 | One manifest line per run (commit, seed id, device, wall clock, SHA-256 of `results.json`); gate table per system and seed. |
| WU-0041 | Before any seal, the pre-registration states: the admitted systems; the v3 rows applied per system; the ablation estimate rows with their reading table and written predictions; the seed-combination rule; the CPU trigger; the S1 start-state refusal handling; the known limitations. |
| WU-0042 | Freeze gate green (all tiers, `LPC_GATE=freeze-x`); tag on `main`; commitments for CONF-2 to CONF-4 in the ledger; seed values in no output. |
| WU-0043 | Regeneration bitwise equal (tier T0) on every compared leaf; `--report-only` byte-identical twice; every reported number traced to `results.json`; auditor pass with zero blockers. |
| WU-0044 | Every S1 to S6 equation and parameter matches a cited source (Dysts entry or the original paper), with a quote; a mismatch is reported, never silently fixed. |

## 10. Phase J. LPC contribution study (development priority)

**In plain words.** Phase J asked which of the four conditions carry information for the blend and for the forecast horizon. It found candidate claims on development seeds, replicated them on held-out development seeds, and then tested them in a pre-registered confirmatory round (section 10.1). The round was promoted on 2026-10-28 (ledger seq 69).

**Amended 2026-10-26 (owner ruling "Proceed", ledger seq 47; scoped exception to LPC.PC.1, scope, of the same date, owner "I approve, proceed", ledger seq 48).** The plan is `docs/agent/notes/2026-10-26-phase-j-lpc-contribution-plan.md` (WU-0045 to WU-0052). The owner adopted it with all its provisions: the deviations from the current plan DV-1 to DV-5 and the departures from the student's proposal DS-1 to DS-7. Sections 1 to 9 are unchanged.

**Decisions taken (owner, 2026-10-26).**

1. Priority: phase J goes first. Phase I P3 to P6 are paused; phase I runs use the GPU only when phase J does not need it (DV-1).
2. The December empirical-baseline comparison is deferred; experiment D carries the empirical benchmarks (DV-2).
3. Phase J is development work on development seeds, estimates with readings and no verdict, with the intention of promoting it after a pre-registered confirmatory round (DV-3). That round needs its own pre-registration, freeze and sealed seeds, and is planned after WU-0052.
4. Five new development seeds DEV-5 to DEV-9 form the held-out replication set (DV-4).
5. The opt-in state dump gains schema /3, flag-gated and bitwise neutral for `results.json` (DV-5).

**Phases.**

| Phase | Units | Gate to the next phase |
| --- | --- | --- |
| J0 to J1 | WU-0045 analysis specification (applied-mathematician); WU-0046 dump schema /3; WU-0048a quick look on the DEV-2 dumps | WU-0046 acceptance criteria pass |
| J2 | WU-0047: register DEV-5 to DEV-9; exploration runs DEV-1, DEV-3, DEV-4 (full preset, GPU, three core systems, `--states-dump`) | runs complete; gate per system and seed |
| J3 to J5 | WU-0048 experiments A, B, D; WU-0049 experiments C, E; WU-0050 exploration report | the plan's tests pass; every number traced |
| J6 | WU-0051: freeze the analysis commit and the replication rule; replication runs DEV-5 to DEV-9 | script unchanged since the freeze commit |
| J7 | WU-0052: replication analysis, run once; phase J report | owner and student read; owner decides the confirmatory round |

Acceptance criteria: as in the plan's section 5 (fixed now; tightened, never loosened).

### 10.1 Phase J confirmatory round

**Amended 2026-10-27 (owner ruling "Proceed with all as recommended").** The plan is `docs/agent/notes/2026-10-27-phase-j-confirmatory-plan.md` (WU-0053 to WU-0058). The owner adopted it with the confirmatory-round decisions DC-1 to DC-8, as that plan recommends:

1. **DC-1, claims.** Tiers 1 and 2 of plan §3 are pre-registered. Tier 3 enters only if the student asks for it before the pre-registration is approved.
2. **DC-2, seeds.** Five sealed seeds, CONF-5 to CONF-9. A claim is confirmed on a system when it holds on at least 4 of 5 seeds with no contradiction (M-6, the rule that the held-out development set used, here on pre-registered rows only). No pooling.
3. **DC-3, O6 (state dump in a sealed run).** A sealed run may write the state dump (`--states-dump` with the confirmatory flag).
4. **DC-4, device.** The official device is the GPU, with a pinned `lyapunov.json` whose hash is in the pre-registration. Regeneration is a second GPU run, expected bitwise. A CPU run informs only.
5. **DC-5, gate failures.** A validation-gate failure removes that system's rows for that seed ("absent"). It does not stop the round. There is no redraw and no retuning.
6. **DC-6, freeze.** Merge to `main` after a green freeze gate (owner), tag `freeze-j`. The lock-hook amendment (ledger seq 50: the GPU-lock check of the test-gate hook also covers the `phasej` preset) goes in the same merge.
7. **DC-7, docstring.** The docstring of `allocation.pooled_floor_count` (DEF-0030, a curvature floor that the data does not meet) is fixed in the WU-0054 code change.
8. **DC-8, phase I.** Phase I stays paused.

Units and acceptance criteria: plan §4 (fixed now; tightened, never loosened). Owner-only acts: approving the pre-registration, the merge to `main`, sealing CONF-5 to CONF-9, the sealed runs, and promotion.

## 11. RQ5 Central Fair campaign (done, development)

The RQ5 campaign asked whether the LPC model is useful in practice, against outside methods and simple empirical rules. It ran six development tests, T5a to T5f, and two formal development hypotheses, H5a and H5b. The tests asked these questions (`docs/agent/notes/rq5/report.md`, "Summary of results"):

| Test | Question |
| --- | --- |
| Family (H5a, H5b) | Do the two formal hypotheses hold after the Holm adjustment for multiple tests? |
| T5a | Is the A5 hybrid within 20% of the error of next-generation reservoir computing (NGRC) at 1 LT? |
| T5b | Do LPC inputs diagnose the response category better than the raw history? |
| T5c | Does the LPC model predict how the best blend weight shifts? |
| T5d | Are the explanations of the allocator faithful and stable? |
| T5e | Does an LPC action policy reduce the error more than an empirical policy? |
| T5f | Do the T5a to T5e readings persist under 12 to 15 variations of each test? |

- The plan is `docs/agent/notes/rq5/plan-master.md`, with the work packages RQ5-01 to RQ5-21. The report is `docs/agent/notes/rq5/report.md` (v3), and the release is `docs/release/rq5-central-fair/`.
- Seeds: the development seeds DEV-1 to DEV-4 for design and tuning, and DEV-10 to DEV-14 as the held-out set. DEV-5 to DEV-9 were not used.
- Every RQ5 result is DEVELOPMENT: exploratory, not a hypothesis test, with provisional thresholds. It is kept apart from the sealed results.
- Merged to `main` on 2026-12-01 (ledger seq 73).
- No confirmatory round is planned unless the owner asks for one. The open owner decision is in the [Current status](#current-status-2026-12-22).
## Appendix A. Registers of cited records

The tables give the descriptor and the place of each identifier that this file cites. Use them to find the full text. In the text, an identifier has its descriptor at its first mention in a paragraph, or it points to this appendix from a table.

### A.1 Governance provisions

All files are in `docs/agent/governance/`. The ledger ruling of 2026-10-23 (seq 42) retired the formal review cycles, audits, unit-file logs, decision and incident records and manifest bookkeeping for this study. The other provisions stay in force.

| ID | Descriptor | File |
| --- | --- | --- |
| GOV.41 | Adoption | `LVL0-constitution.md` |
| GOV.49 | No self-adoption | `LVL0-constitution.md` |
| GUARD.6 | Bulk actions | `LVL0-constitution.md` |
| INTPR.3 | Documentation consistency | `LVL0-constitution.md` |
| INTPR.10 | Visible limits | `LVL0-constitution.md` |
| LPC.AI.3 | Free actions | `agent-instructions.md` |
| LPC.AI.5 | Never: the actions that agents never take | `agent-instructions.md` |
| LPC.AI.6 | Units of work | `agent-instructions.md` |
| LPC.AI.7 | Review | `agent-instructions.md` |
| LPC.AI.8 | Commits | `agent-instructions.md` |
| LPC.AI.11 | Scope | `agent-instructions.md` |
| LPC.AI.12 | When to halt | `agent-instructions.md` |
| LPC.AI.13 | Findings and justification statement | `agent-instructions.md` |
| LPC.AUTH.1 | Package installation | `authorizations.md` |
| LPC.AUTH.2 | Network access | `authorizations.md` |
| LPC.AUTH.3 | Development compute and its expenditure | `authorizations.md` |
| LPC.AUTH.4 | Agent operating cost | `authorizations.md` |
| LPC.AUTH.6 | Confirmatory run | `authorizations.md` |
| LPC.EXC.2 | Regenerable development outputs | `reserved-action-register.md` |
| LPC.NV.1 | The system is the discrete map | `NVVUQ-instantiation-LPC.md` |
| LPC.PC.1 | Scope | `project-constitution.md` |
| LPC.PC.2 | Roles | `project-constitution.md` |
| LPC.PC.5 | Component classes | `project-constitution.md` |
| LPC.PC.6 | Proportionality judgment | `project-constitution.md` |
| LPC.PC.7 | Seed separation | `project-constitution.md` |
| LPC.PC.8 | Freeze | `project-constitution.md` |
| LPC.PC.9 | Work process | `project-constitution.md` |
| LPC.PC.10 | Stopping rule | `project-constitution.md` |
| LPC.PC.11 | Review | `project-constitution.md` |
| LPC.PC.12 | Verification cadence | `project-constitution.md` |
| LPC.PC.13 | Regeneration and promotion | `project-constitution.md` |
| LPC.PC.14 | Defect tracking | `project-constitution.md` |
| LPC.PC.15 | Correction propagation | `project-constitution.md` |
| LPC.PC.16 | Incidents | `project-constitution.md` |
| LPC.PC.17 | Dependency management | `project-constitution.md` |
| LPC.PC.18 | Provenance and determinism | `project-constitution.md` |
| LPC.PC.19 | Retention | `project-constitution.md` |
| LPC.PC.21 | Numerical evidence. Items: (a) every test names its reference; (b) tolerances are justified; (c) invariants are asserted; (d) visible handling of bad values | `project-constitution.md` |
| LPC.PC.22 | Compute | `project-constitution.md` |
| LPC.PC.23 | Agent operating cost | `project-constitution.md` |
| LPC.PC.25 | Review of this constitution | `project-constitution.md` |
| NVVUQ.3 | QoIs declared | `LVL1-profile-NVVUQ.md` |
| NVVUQ.5 | Order and exactness tests | `LVL1-profile-NVVUQ.md` |
| NVVUQ.7 | Statistical procedures | `LVL1-profile-NVVUQ.md` |
| NVVUQ.8 | Random streams | `LVL1-profile-NVVUQ.md` |
| NVVUQ.9 | Numerical error estimated | `LVL1-profile-NVVUQ.md` |
| NVVUQ.10 | Convergence evidence | `LVL1-profile-NVVUQ.md` |
| NVVUQ.11 | Nonconvergence and special values | `LVL1-profile-NVVUQ.md` |
| NVVUQ.12 | Precision and determinism | `LVL1-profile-NVVUQ.md` |
| NVVUQ.13 | Referent and status | `LVL1-profile-NVVUQ.md` |
| NVVUQ.14 | Theorem hypotheses | `LVL1-profile-NVVUQ.md` |
| NVVUQ.15 | Uncertainty budget | `LVL1-profile-NVVUQ.md` |
| NVVUQ.16 | Intervals | `LVL1-profile-NVVUQ.md` |
| NVVUQ.18 | Confirmatory and exploratory separation | `LVL1-profile-NVVUQ.md` |
| NVVUQ.19 | Decision rules | `LVL1-profile-NVVUQ.md` |
| NVVUQ.20 | Precision planning | `LVL1-profile-NVVUQ.md` |
| NVVUQ.22 | Reported QoIs | `LVL1-profile-NVVUQ.md` |
| NVVUQ.23 | Burden by consequence class | `LVL1-profile-NVVUQ.md` |
| PRIME.2 | Honest evidence | `LVL0-constitution.md` |
| PRIME.4 | Loud failure | `LVL0-constitution.md` |
| PRIME.5 | Preserved history | `LVL0-constitution.md` |
| PRIME.14 | Halt and refer | `LVL0-constitution.md` |
| QA.9 | Regeneration | `LVL0-constitution.md` |
| QA.11 | Promotion | `LVL0-constitution.md` |
| REPRO.1 | Recorded inputs | `LVL0-constitution.md` |
| REPRO.3 | Determinism | `LVL0-constitution.md` |
| REPRO.7 | Decision records | `LVL0-constitution.md` |
| RSRC.4 | Measured optimization | `LVL0-constitution.md` |
| RSRC.11 | Targeted verification | `LVL0-constitution.md` |
| VV.2 | Citations | `LVL0-constitution.md` |
| VV.3 | Acceptance criteria | `LVL0-constitution.md` |
| VV.5 | Verification and validation status | `LVL0-constitution.md` |
| VV.7 | Tests | `LVL0-constitution.md` |

### A.2 Decision records

The decision register is `docs/agent/records/decisions.md`. It gives the status of each decision.

| ID | Descriptor |
| --- | --- |
| DEC-0001 | Development and confirmatory seeds are separated by commitment |
| DEC-0010 | Chua reference, AMI band and XLA thread cap: handling of the retrieval results (WU-0007) |
| DEC-0016 | The overall verdict, H1c on PLP only, the gain-bound row, and `gate_pass` (WU-0002.9) |
| DEC-0018 | The simulation studies: what is asserted, and the open choice of the owner, Option C or K (WU-0006) |
| DEC-0026 | The owner ratifies the recommendations on the table: scope, what stays open, and the order of work |
| DEC-0033 | Owner rulings of 2026-10-18 on the freeze-audit majors M1 to M4 |
| DEC-0037 | Owner authorizes the extension program (additional attractors, Dysts context) and the development ensemble |
| DEC-0040 | Owner rulings after the pre-promotion audit of the CONF-1 findings, and agreement with the theorem items |

### A.3 Defect records

The defect register is `docs/agent/records/defects.md`. It gives the status of each defect in its dated status lines.

| ID | Descriptor |
| --- | --- |
| DEF-0001 | Silent handling of bad values is not counted or reported |
| DEF-0002 | Excess MSE uses c(w − w\*)² with clipped w\* |
| DEF-0003 | Regime weight is the curvature-weighted mean of clipped w\*, not the optimum |
| DEF-0004 | Missing intervals for some tested statistics |
| DEF-0005 | Hypothesis identifiers and criteria in code follow v1/v2, not v3 |
| DEF-0006 | Outputs carry no provenance block |
| DEF-0007 | Tests not yet audited for regression guards versus reference tests |
| DEF-0008 | N̂ does not estimate N without bias |
| DEF-0009 | Bootstrap-interval stability under doubled thinning not checked |
| DEF-0015 | `estimate_lyapunov` returns a finite, positive, plausible value for orbits that diverge |
| DEF-0020 | The block-5 percentile bootstrap intervals undercover the WU-0006 bounds at pilot sample sizes |
| DEF-0021 | The null ΔR² criterion N1 ("interval contains 0") fails by construction |
| DEF-0030 | The docstring of `allocation.pooled_floor_count` states a per-state curvature floor that the data does not meet |

### A.4 Ledger entries

The ledger is `docs/agent/governance/ledger.jsonl`. Check its chain with `python3 tools/ledger.py verify`.

| Seq | Type | Descriptor |
| --- | --- | --- |
| 40 | promotion | Promotion of the CONF-1 result |
| 42 | ruling | Formality retired for this study |
| 47 | ruling | Phase J adopted as the development priority; phase I P3 to P6 paused |
| 48 | amendment | Scoped exception to LPC.PC.1 for the phase J study, and section 10 of this file |
| 50 | amendment | The GPU-lock check of the test-gate hook also covers the `phasej` preset |
| 69 | promotion | Promotion of the phase J confirmatory round (CONF-5 to CONF-9) |
| 73 | note | Owner authorizes the merge of the RQ5 Central Fair campaign into `develop` and `main` |
| 74 | revocation | ROADMAP.md is no longer hash-tracked; git history records its changes |

## Glossary of terms

| Term | Definition | First use |
| --- | --- | --- |
| A0 to A5, A4o, A\* | The allocation rules of v3 section 5: A0 CP alone, A1 PLP alone, A2 one global weight for each horizon, A3 the learned allocator, A4 the closed form, A5 the regime lookup, A4o A4 with exact error seeds, A\* the state-optimal weight. | [Phase A](#phase-a-foundations) |
| blast radius | The set of tests that a change can affect (`DEVELOPMENT_WORKFLOW.md`, section 4.2). Also called radius. | [0](#0-how-to-read-the-tables) |
| concordance | The table that compares each v3 hypothesis, experiment, rule and criterion with Methods v2 and with the code that implements it. | [Phase A](#phase-a-foundations) |
| CONF-n | A sealed random seed: CONF-1 for the first study, CONF-2 to CONF-4 reserved for phase I, CONF-5 to CONF-9 for phase J. | [Current status](#current-status-2026-12-22) |
| consequence class | The class of a component by the consequence of an error in it. CSQ2 is the confirmatory pipeline. CSQ3 is development work. | [0](#0-how-to-read-the-tables) |
| CP | The analog forecaster (context parroting). It copies the future of the nearest past delay vector. | [Introduction](#roadmap-the-plan-of-the-lpc-study-from-the-first-commit-to-promotion-and-the-follow-on-studies) |
| critical path | The sequence of tasks that set the earliest date of the confirmatory run. | [3](#3-dependency-and-critical-path-view) |
| DEV-n | A registered development seed, for exploration and tuning, never for a hypothesis test. | [0](#0-how-to-read-the-tables) |
| DEVELOPMENT | The label on every development result: exploratory, not a hypothesis test. | [Current status](#current-status-2026-12-22) |
| Dysts | A published collection of chaotic systems with their equations and reference values. | [8](#8-phase-h-extension-additional-attractors-and-dysts-context) |
| freeze | The owner act that fixes the code, the design and the configuration before a confirmatory run, marked by a git tag (`freeze-1`, `freeze-j`). | [Phase E](#phase-e-freeze-owner-act) |
| gate | A check that a phase or a merge must pass. The validation gate V1 to V7 checks a run. A test gate runs named test tiers one time. | [1](#1-phases-and-gates) |
| governance | The set of rules of the project, in `docs/agent/governance/`. | [Introduction](#roadmap-the-plan-of-the-lpc-study-from-the-first-commit-to-promotion-and-the-follow-on-studies) |
| lane | A sequence of tasks that one agent does in its own git worktree. | [3](#3-dependency-and-critical-path-view) |
| ledger | The hash-chained, append-only record of every decision, `docs/agent/governance/ledger.jsonl`. | [Introduction](#roadmap-the-plan-of-the-lpc-study-from-the-first-commit-to-promotion-and-the-follow-on-studies) |
| LPC | Local predictability conditions: recurrence, observability, instability and noise sensitivity. | [Introduction](#roadmap-the-plan-of-the-lpc-study-from-the-first-commit-to-promotion-and-the-follow-on-studies) |
| NGRC | Next-generation reservoir computing, the outside forecaster of RQ5 test T5a. | [11](#11-rq5-central-fair-campaign-done-development) |
| NVVUQ | Numerical verification, validation and uncertainty quantification: the profile of the governance for numerical work. | [Phase C](#phase-c-nvvuq-verification) |
| paused | A status: the work stopped, and it waits for an owner decision to resume or retire it. | [Current status](#current-status-2026-12-22) |
| PLP | The physics-based forecaster (latent-state propagation). It estimates the hidden state, then integrates the known equations. | [Introduction](#roadmap-the-plan-of-the-lpc-study-from-the-first-commit-to-promotion-and-the-follow-on-studies) |
| preset | A named size of the study run: `smoke`, `pilot`, `full`, `phasej`. | [0](#0-how-to-read-the-tables) |
| promoted | Recorded by the owner in the ledger as an official result of the study. | [Current status](#current-status-2026-12-22) |
| regeneration | A second run of the same code on the same inputs, to check that the results are reproducible. | [Phase F](#phase-f-confirmatory-run-and-regeneration-owner-authorized) |
| S1 to S6 | The extension systems: S1 `rossler_hyper` (hyperchaotic Rössler), S2 `lorenz63_r166` (Lorenz-63 at r = 166.1), S3 `rossler_z` (Rössler observed through z), S4 `hindmarsh_rose` (Hindmarsh–Rose type), S5 `hyper_jha` (Dysts HyperJha), S6 `lorenz96_4` (Lorenz-96 with 4 variables, F = 20). | [8](#8-phase-h-extension-additional-attractors-and-dysts-context) |
| sealed seed | A random seed that the owner drew after the freeze and recorded only as a hash in the ledger. | [Phase E](#phase-e-freeze-owner-act) |
| T5c library-direction result | The RQ5 development reading that, when the library grows, the LPC model predicts the direction of the change of the best blend weight better than the empirical and constant models. | [Current status](#current-status-2026-12-22) |
| unit of work | A task with its own definition of done and acceptance criteria, recorded in a unit file. Its identifier is `WU-nnnn`, and a sub-task is `WU-nnnn.k`. Also called unit. | [0](#0-how-to-read-the-tables) |
| V1 to V7 | The checks of the validation gate of a run (v3 section 6, experiment E0). A system that fails a check is marked provisional. | [Phase B](#phase-b-v3-code-changes) |
| v3 | The study design, `docs/study/proposal_and_methods_v3.md`. | [Phase A](#phase-a-foundations) |

## Glossary of symbols

The definitions are in v3 sections 2 to 5, which give the full form of each symbol.

| Symbol | Meaning | Units | First use |
| --- | --- | --- | --- |
| C | Mean over the noise draws of the product of the CP and PLP errors, E[e_C e_P] | squared error units | [Phase B](#phase-b-v3-code-changes) |
| d | Local dimension of the attractor (Levina–Bickel estimate) | 1 | [Phase B](#phase-b-v3-code-changes) |
| e_C, e_P | The CP and PLP forecast errors against the noise-free truth | units of σ_x | [Phase B](#phase-b-v3-code-changes) |
| H_ref | Reference horizon, 1 LT | steps | [Phase B](#phase-b-v3-code-changes) |
| K | Number of regimes (leaves of the regression tree of rule A5) | 1 | [Phase B](#phase-b-v3-code-changes) |
| n_lib | Library size (also written N_lib) | 1 | [Phase B](#phase-b-v3-code-changes) |
| R | Number of replications of a simulation test | 1 | [Phase C](#phase-c-nvvuq-verification) |
| u | Unclipped minimizer of the error quadratic, E[e_P (e_P − e_C)] / κ | 1 | [Phase B](#phase-b-v3-code-changes) |
| V(w) | Mean squared error of the blended forecast with weight w | squared error units | [Phase B](#phase-b-v3-code-changes) |
| w | Weight on CP in the blended forecast | 1 | [Phase B](#phase-b-v3-code-changes) |
| w\* | Best weight on CP, clip(u, 0, 1) (Theorem P1) | 1 | [Phase B](#phase-b-v3-code-changes) |
| δ | r.m.s. size of the PLP error seed (state-estimation error) | units of σ_x | [Phase B](#phase-b-v3-code-changes) |
| ε_s | r.m.s. size of the CP error seed (analog mismatch) | units of σ_x | [Phase B](#phase-b-v3-code-changes) |
| κ | Curvature of the error quadratic, E[(e_C − e_P)²] | squared error units | [Glossary of symbols](#glossary-of-symbols) |
| λ_max | Largest Lyapunov exponent | 1/(time unit of the equations) | [Phase C](#phase-c-nvvuq-verification) |
| Λ̄ | Local growth rate: slope of ln g_H over 1 LT | 1/step | [Phase B](#phase-b-v3-code-changes) |
| Λ̃ | Local growth exponent, 30 Λ̄ | 1/LT | [Phase B](#phase-b-v3-code-changes) |
| ν | Observability of a state, ν² = tr[(JᵀJ)⁻¹] (v3 section 5) | 1 | [Phase C](#phase-c-nvvuq-verification) |
| ρ | Noise level, as a fraction of σ_x | 1 | [Phase B](#phase-b-v3-code-changes) |
| σ_x | Standard deviation of the measured variable on the attractor | units of the measured variable | [Phase B](#phase-b-v3-code-changes) |
