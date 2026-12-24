# Development workflow: how code changes are made, tested, reviewed and merged

<!-- techlint: ste strict -->

This file gives the procedure that every change to the `lpcstudy` code follows. The planner (Fable) proposed it on 2026-10-10 for adoption by the human owner. Three other files are related:

- `ROADMAP.md` is the plan.
- `docs/agent/records/work/queue.md` is the live status.
- `docs/agent/governance/` holds the governance: the rules of the project. Where this file and the governance differ, the governance has priority (GOV.38: governance software has no authority of its own, in `docs/agent/governance/LVL0-constitution.md`).

The governance files that this document cites are these:

| Prefix | File |
|---|---|
| GOV, PRIME, QA, VV, SIMPL, RSRC | `docs/agent/governance/LVL0-constitution.md` |
| LPC.PC | `docs/agent/governance/project-constitution.md` |
| LPC.AI | `docs/agent/governance/agent-instructions.md` |
| LPC.AUTH | `docs/agent/governance/authorizations.md` |
| LPC.RAR | `docs/agent/governance/reserved-action-register.md` |
| NVVUQ | `docs/agent/governance/LVL1-profile-NVVUQ.md` |

The words SHALL, SHOULD and MAY have their governance meanings:

- SHALL is an obligation.
- SHOULD is a default. A departure from it needs a recorded reason.
- MAY is a permission.

The [Glossary of terms](#glossary-of-terms) at the end defines the terms of this file.

## 0. Current status of this procedure

On 2026-10-23, the owner retired most of the formality of this procedure (ledger seq 42, "Formality retired for this study"). These steps are not required unless the owner asks for them:

- independent review cycles (section 2.3)
- audits (section 2.4)
- unit-file logs
- decision and incident records
- manifest bookkeeping.

These rules stay in force:

- the ledger chain, and owner approval of each ledger statement
- the exact stored verdict words and labels
- acceptance criteria fixed before the results are seen
- the test tiers, the blast-radius rule and the GPU locks (section 4)
- merges to `main` only with the authorization of the owner.

The procedure below is kept in full. When the owner asks for a review, an audit or a log, use the procedure of the related section.

## 1. Scope

This file applies to every change to these paths:

- `lpcstudy/`
- `tests/`
- `tools/`
- `seeds/`
- `requirements.txt`
- the records under `docs/agent/records/`

This file does not apply to two areas:

- The study documents in `docs/study/`. Agents do not change criteria (`.claude/rules/study-docs.md`).
- The governance. Only the owner changes it (GOV.49: no self-adoption).

## 2. Roles and the cycle

Every *unit of work* goes through the steps below (LPC.PC.9: work process). A unit of work is a task with its own definition of done and acceptance criteria, recorded in a unit file under `docs/agent/records/work/`. A sub-task `WU-nnnn.k` of `ROADMAP.md` is a unit for this purpose.

### 2.1 Planner

The planner writes the plan of the unit. The planner runs no tests and no computations.

1. Write the `## Plan` section of the unit before any code changes. Include these items:
   - the scope, in and out
   - the definition of done
   - the acceptance criteria, with their references and tolerances
   - the affected checks
   - the owner checkpoints (QA.1: definition of done, VV.3: acceptance criteria fixed in advance, LPC.AI.6: units of work).
2. In "Affected checks", give the blast-radius test set of section 4.2.

The acceptance criteria are fixed when execution starts. After that, change them only with an appended, dated amendment that keeps the original (`.claude/rules/records.md`). Never change them after a result is seen (PRIME.2: honest evidence).

### 2.2 Developer, with self-check

The developer implements the plan.

1. Write a failing test first, with an independent reference (skill `numerical-test`, and LPC.PC.21: numerical evidence).
2. Make the simplest change that meets the plan (SIMPL.1: simplest sufficient design).
3. Before you ask for review, do the self-check below, and record it in `## Log`.

Self-check:

1. Read the full diff again against the plan, item by item. The diff is `git diff main...HEAD` plus the working tree.
2. Calculate the blast radius (section 4.2). Run exactly that set through `tools/run_tests.sh`, one time.
3. Search the diff for `clip`, `nan_to_num`, `isfinite`, `where(`, `try:` and `except`. Make sure that each site is counted and reported (PRIME.4: loud failure, NVVUQ.11: special values are counted).
4. Search the diff for `default_rng`, `random.` and `PRNGKey`. Make sure that randomness comes only from `make_rng` with the master seed of the run, or from a fixed seed in a test (LPC.AI.9: numerical work).
5. Make sure that no tolerance, reference or criterion became looser. Compare each numeric literal in a changed `assert` or `approx` with the plan.
6. Correct your own defects. Then commit (section 3) and report back:
   - what changed
   - the test command and its summary line
   - what is open.

The developer SHALL NOT ask for review in these conditions:

- a test is known to fail
- the blast-radius set did not run
- a special value is not counted.

### 2.3 Reviewer, without prior context

Review is independent (QA.7: review, LPC.PC.11: review, LPC.AI.7: review).

1. The main session runs `/independent-review WU-nnnn`. This command starts a new `reviewer` subagent. The reviewer gets only the diff, the unit file and the governance.
2. The reviewer runs the blast-radius set itself, one time, and pastes the summary line.
3. The reviewer never edits code.

**Findings.** The reviewer writes `## Review` in the unit file. The section has these items:

- the identity of the reviewer
- a verdict: `approve`, `approve with fixes` or `changes required`
- numbered findings `R1`, `R2`, and so on. Each finding gives the file, the line, why it is important, and the fix.

**How findings go back to the developer.**

1. The main session resumes the developer agent that implemented the change. Use the same subagent, by `SendMessage` or resume. If that agent is not available, start a new developer with the unit file and the diff.
2. Send this message: "address R1–Rn in `## Review` of WU-nnnn".
3. The developer answers each finding in the unit file, below the finding, as `fixed in <commit>` or `disputed: <reason>`.
4. The developer SHALL NOT dispute a finding that names a governance provision without a referral to the owner.
5. A re-review covers only the fixed and the disputed findings. It is a new reviewer context.

**Rounds.** At most two fix rounds come after the first review, so three reviewer contexts in total. If findings remain, or if the same finding occurs again, the main session stops the unit. It refers the unit to the owner with the findings and justification statement (LPC.AI.13, and section 5 of this file). If a finding shows that an acceptance criterion is wrong, do not correct it by a change to the criterion. Record it as a decision for the owner (QA.6: broken checks).

**Merge.**

1. Merge to `main` (section 3) after `approve`, or after `approve with fixes` when each finding is resolved. The main session does the merge.
2. Some code needs owner review before the freeze. Mark these changes `needs owner review before freeze` in `queue.md`:
   - code that calculates a verdict, a statistic or an acceptance criterion
   - seed and provenance code
   - new dependencies.

   These changes merge now, and the owner reviews them before the freeze (LPC.PC.11).
3. The merge is a gate. At the merge, the main session runs the full `unit` and `integration` tiers, one time (section 4.3). During development, these full tiers run nowhere else.

### 2.4 Auditor

The `critical-elite-auditor` reviews the whole code, not one diff. It checks these items:

- consistency across units
- agreement with the v3 design and the decision-log map
- the governance
- the numerical verification, validation and uncertainty quantification rules (NVVUQ)
- the integrity of the pre-registration.

The owner sets the scope with `/audit <scope>`: the full feature set of a phase, or the full codebase. Audits occur at these times:

- at the end of each phase of `ROADMAP.md` (A to D), on the merged `main`
- before the freeze (`/audit freeze`, WU-0004.4, pre-freeze audit), on the full codebase
- before promotion (`/audit promotion`, WU-0018.1, pre-promotion audit), on the report and the results
- when someone asks for one.

The auditor writes `docs/agent/records/audits/<date>-<scope>.md` and edits nothing else. Each blocker becomes a defect record `DEF-nnnn` (LPC.PC.14: defect tracking) and a unit in the queue. A phase does not close while a blocker is open.

### 2.5 Specialized agents and when to use them

| Agent | Use it when | Output |
| --- | --- | --- |
| `applied-mathematician` | A plan or a change has a derivation, a numerical method, a statistical procedure, a tolerance, a Monte Carlo error statement, a projection, or a theorem hypothesis (LPC.PC.21b, NVVUQ.5 to NVVUQ.7, NVVUQ.14). In `ROADMAP.md`, this is each task that names it. | `## Mathematics review` in the unit file, before execution. It MAY make a tolerance tighter. It never makes one looser |
| `researcher` | An external fact is necessary: a citation, a published reference value, or the documentation of a library or method (VV.2: citations, LPC.AUTH.2: network access). No other agent gets anything from the web (PRIME.12: no circumvention). A hook (the web gate) blocks web access for the other agents. | A note under `docs/agent/notes/`, with a status for each claim |
| `reviewer` | Every change, before merge (section 2.3). | `## Review` |
| `critical-elite-auditor` | Section 2.4. | The audit file |

Subagents do not start subagents (`CLAUDE_CODE_MAX_SUBAGENT_SPAWN_DEPTH=1` in `.claude/settings.json`). The main session controls all agents.

### 2.6 The owner

The owner adopts the governance and answers referrals. The owner also does the checkpoints in section 4 of `ROADMAP.md`:

- reviews of verdict, statistics, seed and provenance code and of the dependencies, before the freeze
- the sample-size and tolerance decisions
- the freeze
- the authorization of each action for the confirmatory run and for the regeneration
- promotion.

Agents SHALL put their questions into one referral for each unit. While a referral waits, agents continue with other units (LPC.PC.24: autonomy).

## 3. Commits, branches and worktrees

- **Branches.**
  - Use one branch for each unit or sub-task, named `wu/<nnnn>-<k>-<slug>`, from `main`.
  - `main` gets only reviewed merges (LPC.PC.11).
  - Merges are ordinary merge commits. A merge to `main` needs the authorization of the owner.
- **Commits.**
  - Commit small changes, and commit frequently.
  - The message says what changed and why, and names `WU-nnnn`.
  - An agent commit ends with `Agent: <model id>` (LPC.AI.8: commits).
  - Never commit a results folder unless `results-manifest.md` lists it.
- **No history rewrite.** Never use `--amend`, `rebase`, `reset --hard`, `filter-branch` or a force push (LPC.AI.5: actions that agents never take, LPC.RAR.2: history rewrite). Correct a mistake with a new commit. Resolve a merge conflict in a merge commit.
- **Worktrees.**
  - Agents that work in parallel SHALL use `git worktree add ../lpcstudy-wt/<branch> <branch>`, with one worktree for each branch.
  - Each worktree has its own `runs/` and `.pytest_cache/`.
  - All worktrees share the GPU locks (section 4.5), the one weekly tally of GPU-hours and the one ledger.
  - The ledger is on `main`. A worktree appends only `proposal` and `note` entries, and merges them.
  - Two agents SHALL NOT edit the same function in parallel. The main session gives disjoint sub-tasks to the agents (the lanes of section 3 of `ROADMAP.md`).
- **Records.** Records are append-only (`.claude/rules/records.md`). The unit file of a worktree merges with its branch.

## 4. Test discipline

This section is strict, because the test suites become larger and agents share one machine. The general rule is: **run the smallest set that gives the evidence, one time, on the correct device, with a limited number of threads and a time limit** (LPC.PC.12: verification cadence, RSRC.11: targeted verification, RSRC.12: deferred verification).

### 4.1 Tiers

`pytest.ini` registers the markers with `--strict-markers`. `tests/conftest.py` applies the marker from the folder of the test (WU-0010.1, test markers and conftest).

| Tier (marker) | Where | What | Time budget | Device | Who can run it | When |
| --- | --- | --- | --- | --- | --- | --- |
| `unit` | `tests/unit/test_<module>.py` | Fast reference tests of one module | under 5 s each; the whole tier under 2 min | CPU only (`JAX_PLATFORMS=cpu`) | any agent | the blast-radius subset for each change; the whole tier at gates |
| `integration` | `tests/integration/` | End-to-end runs at smoke size (`python -m lpcstudy --preset smoke`, refusals of the command line) | under 5 min each | CPU only | any agent | when the pipeline is touched (section 4.2); at gates |
| `slow` | `tests/slow/` | Coverage and size simulations, convergence studies, the Theorem P2 bound on a cell | under 30 min for the tier | CPU only | the developer or reviewer of the unit that owns the test, one time for each change to the statistic under test; the main session at gates | changes in WU-0006 (statistical-procedure verification) and WU-0005.5 (noise sensitivity against the Theorem P2 bound); gates |
| `gpu` | `tests/gpu/` | Reproducibility and device checks | under 30 min for the tier | GPU, under the lock | the developer of WU-0003 (rehearsal); the main session at the freeze | WU-0003.4 (reproducibility); the freeze gate |

Every test under `tests/unit/` SHALL finish in under 5 s (`.claude/rules/tests.md`). If a test cannot, move it to `slow`, with the reason in its docstring.

When this file was written (2026-10-10), the suite was 14 tests in `tests/test_core.py`. They took 4.8 s on a 2-core CPU, and the longest test, `test_observability_matches_independent_jacobians`, took 2.5 s. WU-0010 (test tiers) has since split the suite into the tiers above. At the phase J freeze gate (2026-10-27), the `unit` tier had 2234 tests.

### 4.2 The mandatory blast-radius check

The *blast radius* of a change is the set of tests that the change can affect. Before you run a test, calculate the blast radius and run only that set. Do not "run the suite to be safe" outside the gates of section 4.3.

**Change set.** The change set is `git diff --name-only <base>...HEAD` plus the working tree (`git status --porcelain`, untracked files included). The base `<base>` is `main`.

**Module dependency graph of `lpcstudy/`.** The graph comes from the `from .x import` statements, function-level imports included. The reference is the fixture `tests/unit/fixtures/lpcstudy_graph.json` (WU-0011.2, reference graph fixture). The table below is the graph of the core pipeline at 2026-10-10. Later modules, such as `identifiers`, `provenance`, `dump` and the `rq5` package, are in the fixture and in `tools/test_impact.py`, not in this table.

| Module | Imports from | Direct dependents |
| --- | --- | --- |
| `config` | none | `data`, `pipeline`, `analysis`, `experiments`, `report`, `__main__` |
| `systems` | none | `data`, `oracle`, `validation`, `pipeline` |
| `embedding` | none | `data`, `ensemble` |
| `dynamics` | none | `estimation`, `ensemble`, `oracle`, `validation`, `experiments` |
| `networks` | none | `estimation`, `allocation`, `pipeline` |
| `statistics` | none | `allocation`, `analysis`, `experiments`, `validation`, `pipeline` |
| `data` | `config`, `embedding`, `systems` | `estimation`, `ensemble`, `oracle`, `validation`, `pipeline` |
| `estimation` | `data`, `dynamics`, `networks` | `ensemble`, `pipeline` |
| `ensemble` | `data`, `dynamics`, `embedding`, `estimation` | `oracle`, `allocation`, `validation`, `pipeline`, `experiments` |
| `oracle` | `data`, `dynamics`, `ensemble`, `systems` | `allocation`, `analysis`, `validation`, `pipeline`, `experiments` |
| `allocation` | `ensemble`, `networks`, `oracle`, `statistics` | `analysis`, `pipeline`, `experiments`, `report` |
| `validation` | `data`, `dynamics`, `ensemble`, `oracle`, `statistics`, `systems` | `experiments` |
| `pipeline` | `allocation`, `config`, `data`, `ensemble`, `estimation`, `networks`, `oracle`, `statistics`, `systems` | `analysis`, `experiments`, `__main__` |
| `analysis` | `allocation`, `config`, `oracle`, `pipeline`, `statistics` | `experiments` |
| `experiments` | `analysis`, `allocation`, `config`, `dynamics`, `ensemble`, `oracle`, `pipeline`, `statistics`, `validation` | `__main__` |
| `report` | `allocation`, `config` | `__main__` |
| `__main__` | `config`, `experiments`, `pipeline`, `report` | none |

**Mapping rules.** Apply the rules to each changed file, and run the union of the sets.

| Changed file | Tests to run |
| --- | --- |
| `lpcstudy/<m>.py`, where `<m>` is not a core module | `tests/unit/test_<m>.py`, plus `tests/unit/test_<d>.py` for each direct dependent `<d>` |
| `lpcstudy/<m>.py`, where `<m>` is a **core module**: `config`, `data`, `systems`, `dynamics`, `statistics`, `ensemble`, `oracle` | `tests/unit/test_<m>.py`, plus the unit tests of every transitive dependent, plus `tests/integration/` |
| `lpcstudy/pipeline.py`, `experiments.py`, `report.py`, `__main__.py` ("the pipeline is touched", LPC.PC.12) | the unit tests of the module and of its direct dependents, plus `tests/integration/` |
| `tests/unit/test_x.py` or any single test file | that file only |
| `tests/conftest.py`, `pytest.ini` | the whole `unit` tier. This run has the size of a gate: say so in the log |
| `tools/<t>.py` or `tools/<t>.sh` | `tests/unit/test_tools_<t>.py` if it exists. If not, no tests, with a warning that the tool has no test |
| `seeds/development_seeds.json` | `tests/unit/test_seeds.py` and `tests/integration/test_cli_seeds.py` |
| `requirements.txt` | the whole `unit` tier plus `tests/integration/`, one time, by the main session. The change is a recorded decision (LPC.PC.17: dependency management) |
| `docs/**`, `.claude/**`, `README.md`, `ROADMAP.md`, this file, `seeds/README.md` | **no tests** |
| A statistic that `tests/slow/` verifies (`statistics.py`, the bootstrap, log-rank, Holm, ΔR², the verdict rules) | the rules above, plus the `slow` test that owns that statistic, one time |

The smoke preset run by hand and `tests/integration/test_smoke_pipeline.py` give the same evidence. Run one of them, not both.

**Unknown mapping.** Some files have no rule, for example a new module. For these files, run the test file of the file if one exists, plus the unit tests of its direct dependents from the graph. Write in the log that you used the default. Never run the whole suite.

**The tool.** `tools/test_impact.py` (WU-0011, test-impact tool) applies the rules. It prints:

- the selected files
- the tier
- the reasons, with `--explain`
- the exact command.

With `--run`, it runs the command through `tools/run_tests.sh`. It never selects `slow` or `gpu` without `--include-slow` or `--include-gpu`.

Two transitional rules applied before the tools existed. They no longer apply, and they are kept as a record:

- Before `tools/test_impact.py` existed, the agent applied the two tables above by hand. The agent wrote the derived set and the reason in the `## Log` of the unit before the run.
- While the suite was only `tests/test_core.py` (before WU-0010.2, the split of the test file), the radius for every `lpcstudy/` change was that one file (5 s), plus the smoke preset when the pipeline was touched.

### 4.3 When the full suite can run

The *full suite* is the `unit`, `integration` and `slow` tiers on the CPU and the `gpu` tier on the GPU. It runs only at the gates below, one time at each gate, by the named role. Paste the output into the unit file or the checklist. Set `LPC_GATE=<gate>` for a gate run. A hook blocks a whole-suite run without it.

| Gate | Who | Tiers |
| --- | --- | --- |
| Merge of a reviewed branch to `main` | main session | `unit` and `integration` |
| End of a roadmap phase | main session, before `/audit` | `unit`, `integration`, `slow` |
| The freeze (WU-0004.2, full suite at the freeze) | main session; then the owner can repeat it | all four |
| Promotion (WU-0018, promotion) | auditor, on the frozen commit, only if the environment changed after the freeze | all four |

If another role thinks that the full suite is necessary, it refers the question to the owner. "I changed a core module" is not a reason, because the core-module rule of section 4.2 already makes the radius larger.

### 4.4 No repeated runs

Do not run the same test two times without a code change between the runs. There is one exception: a planned measurement of flakiness or nondeterminism. That measurement has these properties:

- it is planned
- it states the number of repetitions in advance
- it records every outcome in the unit file
- it opens a defect record `DEF-nnnn` if the outcomes differ.

"Retry until green" violates PRIME.2 (honest evidence). It is a defect against the log of the agent, not a pass.

If a test fails, do these steps:

1. Correct the code.
2. Run only the failing test again, with `--lf` (section 4.6).
3. After the correction, run the radius again, one time.

### 4.5 Resource contention

The project has one workstation and one GPU, and several agents use them. These rules apply to every test and every preset run. `tools/run_tests.sh` and `tools/run_preset.sh` (WU-0012, run wrappers) apply them. Before those wrappers existed, the agent set the same variables by hand and recorded them.

- **Shared CPU pool.** On this shared machine, start builds and tests with `jobpool run -- COMMAND`. For K threads, use `jobpool run --cpus K --`. `tools/run_tests.sh` and `tools/run_preset.sh` do this themselves when `jobpool` is on the PATH: they run the command under `jobpool run --cpus LPC_THREADS --`. To turn this off, set `LPC_JOBPOOL=0`.
- **CPU-only tiers never use the GPU.** `unit`, `integration` and `slow` run with `JAX_PLATFORMS=cpu`. `tests/conftest.py` makes a test fail if it asks for a GPU device outside `tests/gpu/`.
- **No preallocation.** When a job uses the GPU, set `XLA_PYTHON_CLIENT_PREALLOCATE=false`. Then a smoke check or a `gpu` test does not take the memory of the card from a running job.
- **GPU locks.** Every GPU job runs under `flock` on a lock file. The rules are:
  - Development runs use at most two GPU slots. Each slot has its own lock: `LPC_GPU_LOCK=/tmp/lpcstudy-gpu.lock` (the default) or `LPC_GPU_LOCK=/tmp/lpcstudy-gpu-2.lock`. See DEC-0039 (concurrent development runs) in `docs/agent/records/decisions.md`.
  - A sealed run, its cross-check and any production run use the GPU alone. Start one only when both development slots are not in use.
  - A preset run uses `flock -n`. If the lock is held, the run stops at once with exit code 75. Record "GPU busy" and continue with other work. Try again later.
  - A `gpu` test waits at most 30 s (`flock -w 30`), then stops with exit code 75. `LPC_GPU_WAIT` can make the wait shorter.
  - Do not wait in a loop for the lock. A busy GPU is a reason to do other work.
- **Thread limit.** Every test run and every CPU preset run sets `OMP_NUM_THREADS`, `MKL_NUM_THREADS` and `OPENBLAS_NUM_THREADS` to `LPC_THREADS` (default 4). The wrappers also set `PJRT_NPROC` and `NPROC`, the thread pools of the XLA CPU backend, to the same count. The wrappers never set or change `XLA_FLAGS`. WU-0012.1 (the test wrapper) checks that the measured CPU use stays in the limit.
  - The CPU regression run (WU-0002.12, DEV-0 regression against the pilot) uses `LPC_THREADS=8`.
  - At most four agent test runs are active at the same time. The main session sets the budget.
  - `pytest-xdist` is not a dependency, and `-n` is not used.
- **Long runs in the background.** `pilot` and `full` presets, the `slow` tier and the `gpu` tier start in the background through the wrapper. The wrapper prints the process ID and the log path.
  - Read the log at intervals of minutes with `tail -n 5 <log>` or `grep -c finished <log>`.
  - Do not stream the log into your context.
  - Do not block a tool call on the run.
- **Do not start a preset while a heavy run is active.** Before `pilot`, `full`, `slow` or `gpu`, do these checks:
  1. Run `pgrep -f "lpcstudy --preset (pilot|full)"`.
  2. Look at the lock.
  3. If either is busy, do not start.

  The smoke preset on the CPU MAY run during a GPU job, because it holds no lock and uses at most `LPC_THREADS` threads.
- **Compute limits.** These limits apply to `pilot` and `full` development runs (LPC.AUTH.3: development compute, LPC.PC.22: compute):
  - only on registered development seeds
  - one run for each lock slot at a time
  - under 12 h each (`timeout 12h` in the wrapper)
  - at most 60 GPU-hours each week. `tools/gpu_hours.py` refuses a start that would go past this limit.
  - Record the wall-clock time in `run.meta.json` and in the unit file.
- **Time limits.** `tools/run_tests.sh` runs pytest under coreutils `timeout`:
  - `unit` 300 s
  - `integration` 900 s
  - `slow` 3600 s
  - `gpu` 1800 s.

  After the limit, the wrapper stops the run, and it forces the stop after 30 s more. A timeout is a failure to investigate. It is not a reason to make the limit larger. A larger limit is a plan amendment.

### 4.6 Output discipline

- **Quiet runs.** Use `-q --tb=short -rfE`.
  - Read the last lines of the output: the summary and the `FAILED` and `ERROR` lines.
  - Record in the unit file only the summary line and the failures.
  - Read full tracebacks with `--tb=long` only for the failing test, after `--lf`.
- **On a failure.** Run only the failing test again, with `pytest --lf -q --tb=short <file>`, not the radius. After the correction, run the radius one time (section 4.4).
- **Prohibited options.** Never use `-s`. Never use `-v` across a tier. Use `--durations` only one time for each unit, to justify a move to `slow`.
- **Preset runs.** Read `run.log` with `tail`. Read the gate flags from `results.json` with a one-line `python -c`, not the whole file.

### 4.7 Statistical and stochastic tests

- Use fixed seeds, from `make_rng(seed, "test", <name>)` or `np.random.default_rng(<int>)` in the test (`.claude/rules/tests.md`).
- State the Monte Carlo error of each test in its docstring, and set the tolerance above it (skill `numerical-test`):
  - for a coverage p from R replications, the error is z·sqrt(p(1 − p)/R)
  - for a mean, the error is z·sd/sqrt(R).

  WU-0006 (statistical-procedure verification) uses z = 3 and states R.
- A coverage, size or convergence simulation goes in the `slow` tier.
- A statistical test that fails is a finding about the code or about the error analysis of the test. Never change the seed, R, the level or the bound to make it pass (PRIME.2). Record the decision, and keep the original (QA.6).

### 4.8 Verification cadence

LPC.PC.12 (verification cadence) means these checks in practice:

- For each change, run the blast-radius set, plus `tests/integration/` when the pipeline is touched.
- At a merge, run the `unit` and `integration` tiers.
- At the end of a phase and at the freeze, run the gates of section 4.3.
- At the freeze, use the DEV-0 regression and the validation gate V1 to V7 from the recorded rehearsal.

If you defer a check, record it in the unit file with the gate at which it will run. **A deferred check is never omitted.** The freeze checklist (WU-0004.1) lists every deferred check, and the freeze does not continue while one is open.

### 4.9 Test-run checklist

Before each test run, answer these questions in the `## Log`, in one line each:

1. **Change set.** Which files does `git diff --name-only main...HEAD` plus `git status --porcelain` give?
2. **Radius.** Which test files and tier come from section 4.2 (the tool output, or the set derived by hand with its rule)? Is the set smaller than the whole suite? If not, which gate is this, and are you the named role?
3. **Already run?** Did this exact set run on this exact code? If yes, stop. Do not run again without a change (section 4.4).
4. **Device.** Is `JAX_PLATFORMS=cpu` set? The exception is the `gpu` tier under the lock, with `XLA_PYTHON_CLIENT_PREALLOCATE=false`.
5. **Threads and time.** Is `LPC_THREADS` in the budget? The timeout of the tier applies.
6. **Contention.** If this is `slow`, `gpu` or a preset, is no `pilot` or `full` run active? Is the lock free?
7. **Output.** Use `-q --tb=short -rfE`. Put only the summary and the failures in the record.
8. **Command.** Give the exact command, through `tools/run_tests.sh`.

## 5. Stopping rule and referral

A unit stops under LPC.PC.10 (stopping rule) at the first of these events:

- three attempts at the same failing approach without new information
- four hours without measurable progress toward its definition of done
- a cost of two times the recorded estimate.

The two fix rounds of section 2.3 count toward the three attempts.

When a unit stops, the agent does these steps:

1. Run `/refer`.
2. Write the findings and justification statement (LPC.AI.13) in the unit file.
3. Set the unit to `halted` in `queue.md`.
4. Leave the branch committed.
5. Continue with another unit that does not depend on it (LPC.AI.12: when to halt, LPC.PC.24: autonomy).

The agent never goes around the block (PRIME.12: no circumvention).

## 6. Owner checkpoints

Section 4 of `ROADMAP.md` lists the checkpoints of the owner. Work marked `needs owner review before freeze` merges to `main`, and the work continues. The owner reviews it in one session before the freeze. Referrals and proposals come in one batch for each unit, with the options and a recommendation. Thus each checkpoint costs the owner some minutes.

## Glossary of terms

| Term | Definition | First use |
|---|---|---|
| blast radius | The set of tests that a change can affect, from the mapping rules of section 4.2. | [4.2](#42-the-mandatory-blast-radius-check) |
| change set | The files that `git diff --name-only main...HEAD` and `git status --porcelain` give. | [4.2](#42-the-mandatory-blast-radius-check) |
| core module | One of `config`, `data`, `systems`, `dynamics`, `statistics`, `ensemble`, `oracle`. A change to one runs the tests of every transitive dependent and the integration tier. | [4.2](#42-the-mandatory-blast-radius-check) |
| DEF-nnnn | A defect record in `docs/agent/records/defects.md`. | [2.4](#24-auditor) |
| development seed | A registered random seed (DEV-n) for development runs, never for a hypothesis test. | [4.5](#45-resource-contention) |
| freeze | The owner act that fixes the code, the design and the configuration before a confirmatory run, marked by a git tag. | [2.3](#23-reviewer-without-prior-context) |
| full suite | The `unit`, `integration` and `slow` tiers on the CPU and the `gpu` tier on the GPU. | [4.3](#43-when-the-full-suite-can-run) |
| gate | A point at which the full suite, or named full tiers, run one time: a merge, the end of a phase, the freeze, promotion. | [4.3](#43-when-the-full-suite-can-run) |
| governance | The rules of the project, in `docs/agent/governance/`. | [Introduction](#development-workflow-how-code-changes-are-made-tested-reviewed-and-merged) |
| jobpool | The tool that shares the CPUs of this machine between jobs. `jobpool run --cpus K -- COMMAND` holds K CPU slots while the command runs. | [4.5](#45-resource-contention) |
| ledger | The hash-chained, append-only record of every decision, `docs/agent/governance/ledger.jsonl`. | [0](#0-current-status-of-this-procedure) |
| main session | The top-level agent session that controls the other agents. | [2.3](#23-reviewer-without-prior-context) |
| NVVUQ | The numerical verification, validation and uncertainty quantification profile of the governance. | [2.4](#24-auditor) |
| preset | A named size of the study run: `smoke`, `pilot`, `full`, and others. | [4.5](#45-resource-contention) |
| referral | A question or a stopped unit sent to the owner, with the findings, the options and a recommendation. | [2.6](#26-the-owner) |
| sealed run | A run on a sealed seed: a random seed that the owner drew after the freeze and recorded only as a hash. | [4.5](#45-resource-contention) |
| tier | A group of tests with one marker, budget and device: `unit`, `integration`, `slow` or `gpu`. | [4.1](#41-tiers) |
| unit of work | A task with its own definition of done and acceptance criteria, recorded in a unit file under `docs/agent/records/work/`. Also called unit. | [2](#2-roles-and-the-cycle) |
