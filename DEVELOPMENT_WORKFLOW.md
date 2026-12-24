# Development workflow

There are two modes. Almost all work is in the first.

| | Development | Sealed result |
|---|---|---|
| What | Code, tools, documents, runs on `DEV-n` seeds | A pre-registered result on a sealed `CONF-n` seed |
| Check | Affected tests | Everything in [Sealed results](#sealed-results) |
| Owner acts | Merges to `main` | Freeze, seal, run, promotion |
| Records | Git history and the pull request | The ledger |

## Development

1. Branch from `main` (`wu/<topic>`). Say in one or two sentences what "done" means. If the change has a numerical acceptance criterion, write it down before you see a result.
2. Make the change. New numerical code gets a test against an independent reference (skill `numerical-test`).
3. Run the affected tests: `python3 tools/test_impact.py --run`.
4. Open a pull request. Say what changed, how it was checked (the summary line of the affected tests), and what is still open.
5. The owner merges. No test service runs on GitHub, so the affected tests are the check. The gate (all unit and integration tests) is needed only before a freeze.

No plan file, log, review round, audit or decision record is needed. Ask for a review (`/review`) when a change computes a verdict, a statistic or an acceptance criterion, or handles seeds, or when the owner wants one.

**Refactors.** If a change must not alter numbers, compare a smoke run before and after with `tools/leafdiff.py`. The result must be 0 different, 0 removed and 0 added leaves.

**Questions for the owner.** Ask one time, with a recommendation. Continue with everything that does not depend on the answer.

## Tests

| Command | Runs |
|---|---|
| `python3 tools/test_impact.py --explain` | nothing; lists the tests that the change can affect, with the reasons |
| `python3 tools/test_impact.py --run` | those tests |
| `tools/run_tests.sh unit tests/unit/lpc/test_oracle.py` | one file |
| `tools/run_tests.sh gate` | all unit and integration tests |
| `tools/run_tests.sh slow` | the simulations of coverage and test size |
| `tools/run_tests.sh gpu` | the GPU reproducibility check, under the GPU lock |

- **CPU use.** A run uses `LPC_THREADS` CPUs (default 4). A whole tier splits them into that many processes with one thread each.
- **Time limits** only stop a run that hangs. `LPC_TEST_TIMEOUT` changes them.
- **Tiers.** The folder of a test sets its tier. Put a test that needs more than about 5 s in `integration` or `slow`. Integration tests that only read a smoke run use the `shared_smoke` fixture.
- **Slow tier.** Run a slow test when you change the statistic that it checks, and run the whole tier before a freeze.
- **A failing test** is fixed in the code. Never loosen a tolerance, change a seed or skip a test to make it pass. If the test itself is wrong, say so in the commit message and the pull request.
- **How tests are selected.** `tools/test_impact.py` reads the import graph from the source. A change to a core module selects the tests of all its dependents and the integration tier. Documents select nothing.

## Where to run

| Work | Place |
|---|---|
| Unit and integration tests, smoke runs | A cloud session or the owner's PC |
| Anything that needs the GPU or many CPU cores | The owner's PC |
| Production studies: each run whose numbers the study reports, and each sealed run | The owner's PC only |

The owner's PC has a job pool (`jobpool`) that shares its CPUs between agents and sessions. The test and study scripts in `tools/` reserve their CPUs in it, so start tests and runs only through them. Start any other heavy command with `jobpool run -- COMMAND`. The GPU has its own lock (see [Runs](#runs)).

In a cloud session, install `requirements.txt` in a virtual environment and set `LPC_PYTHON` to its Python. Results from two machines can differ in the last digits, so compare runs from one machine only.

## Runs

`tools/run_preset.sh <smoke|pilot|full|phasej> <DEV-n> <out-dir>` starts a study run. It checks the seed, takes the GPU lock, keeps the weekly GPU-hour budget and records the run in `run.meta.json`. Larger presets start in the background.

At most two development runs share the GPU, each with its own lock (`LPC_GPU_LOCK=/tmp/lpcstudy-gpu.lock` or `/tmp/lpcstudy-gpu-2.lock`). A sealed run uses the GPU alone. Exit code 75 means that the GPU is busy.

## Sealed results

These rules protect the promoted results and any later confirmatory round. They have no shortcut.

1. **Pre-registration.** Hypotheses, criteria and analysis are written before the freeze and approved by the owner.
2. **Freeze.** All four test tiers pass one time on the frozen commit. A development rehearsal ran from end to end. The code gets a tag (skill `freeze-checklist`).
3. **Seal.** The owner draws the seed. Only its hash goes into the ledger. Agents never draw, read or run a sealed seed.
4. **Run and regenerate.** The owner starts the runs. A second run regenerates the result.
5. **Promotion.** The owner promotes the result in the ledger. Files under `promoted/` never change after that.

The ledger (`docs/agent/governance/ledger.jsonl`) records freezes, seed commitments, promotions and rulings on sealed results. It is append-only: use `tools/ledger.py append`, and check it with `tools/ledger.py verify`. An agent appends an entry only for a statement that the owner approved, and quotes the approving words.

## What this page replaces

This page replaces the procedure of 2026-10-10 ([archive](docs/archive/workflow/DEVELOPMENT_WORKFLOW-2026-12-22.md)). Section numbers such as "4.5" in older notes and code comments refer to that file. The governance files describe the same retired steps. [Their README](docs/agent/governance/README.md#what-applies-now) says which parts apply.
