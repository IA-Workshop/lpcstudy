# Tools

**In use**

| Tool | Purpose |
|---|---|
| `test_impact.py` | Select and run the tests that a change can affect |
| `run_tests.sh` | Run tests: one file, one tier, or the merge gate |
| `run_preset.sh`, `gpu_hours.py` | Start a study run; add up the weekly GPU hours |
| `long_window.py` | Compare the long-window method (fit, misfit test, parameter correction) with the study method on development seeds; exploratory |
| `trust_horizon.py` | State how far ahead the long-window method can trust its corrected equations, and test that on development seeds; exploratory |
| `screen.py` | Fast exploratory screen of the predictability conditions; `--repeat` checks that runs repeat bit for bit; `--study budget` splits errors between the start state and the equations |
| `error_law.py` | Test the error law of the draft methods version 4 (hypotheses G1 to G6) on development seeds; `--repeat` checks that runs repeat bit for bit. The sealed mode is for the owner |
| `run_sealed_v4.sh` | Owner only: run the five sealed seeds of methods version 4, two times each, and combine the verdicts |
| `ngrc.py` | Fit and score the NGRC benchmark with GPU rollouts; `--check` compares them with the NumPy code |
| `leafdiff.py`, `compare_runs.py` | Compare the numbers of two runs |
| `ledger.py` | Append to and verify the ledger |
| `seal_confirmatory_seed.py`, `owner_freeze_run.sh` | Seal and freeze (owner only) |

**Finished.** These tools made a stored result. They stay so that the result can be reproduced from its tag. Do not extend them.

| Tools | Result | Reproduce from |
|---|---|---|
| `findings_build.py`, `findings/`, `compare_pilot.py`, `rehearsal_*.py`, `lm_doubling.py` | CONF-1 and its rehearsals | tag `v3-conf1-promoted` |
| `lpc_contrib.py`, `lpc_contrib_ce.py`, `lpc_replicate.py`, `lpc_confirm.py` | Phase J, CONF-5 to CONF-9 | tag `freeze-j` |
| `phasej_figures.py` | Figures of phase J, made after the freeze | tag `phase-j-promoted` |
| `rq5_*.py` | RQ5 Central Fair | tag `rq5-freeze-2` |
