# Tests and runs

- After a change, run `python3 tools/test_impact.py --run`. It selects the affected tests and runs them in parallel.
- The affected tests are enough for a pull request. Put their summary line in it. Run the gate (`tools/run_tests.sh gate`, all unit and integration tests) only before a freeze or when the owner asks.
- Do not rerun tests that passed if nothing changed. After a failure, fix the code and rerun the failing tests with `--lf`.
- Never loosen a tolerance, change a seed, a number of replications or a bound, or skip a test to make it pass.
- Start study runs with `tools/run_preset.sh`. Exit code 75 means that the GPU is busy: do other work, do not wait in a loop.
- Everything else is in `DEVELOPMENT_WORKFLOW.md`.
