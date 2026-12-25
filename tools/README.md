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
| `survey_check.py` | Check the numerics of each `dysts` system and say if it is usable; needs `requirements-survey.txt`. It computes no condition and no forecast error |
| `circuit_twin.py` | Test the long-window diagnosis on a simulated copy of a real chaotic circuit; paused, no result yet |
| `pendulum_test.py` | Test the error law on filmed launches of a real double pendulum. The reserved launches need the owner's approval |
| `stick_test.py` | Test the error law and the named causes on filmed clips of the swinging sticks. The reserved clips need the owner's approval |
| `freeze_v4.sh` | Owner only: compare a GPU run with the rehearsal, then freeze methods version 4 and seal its five seeds |
| `run_sealed_v4.sh` | Owner only: run the five sealed seeds of methods version 4, two times each, and combine the verdicts |
| `ngrc.py` | Fit and score the NGRC benchmark with GPU rollouts; `--check` compares them with the NumPy code |
| `leafdiff.py`, `compare_runs.py`, `compare_pilot.py` | Compare the numbers of two runs. `compare_runs.py` uses the rules in `compare_pilot.py` |
| `ledger.py` | Append to and verify the ledger |
| `seal_confirmatory_seed.py`, `owner_freeze_run.sh` | Seal and freeze (owner only) |

**Finished.** These tools made a stored result. They are not on `main` anymore. To run one, check out its tag, which has the code that made the result.

| Tools | Result | Tag |
|---|---|---|
| `findings_build.py`, `findings/`, `rehearsal_*.py`, `lm_doubling.py` | CONF-1 and its rehearsals | `v3-conf1-promoted` |
| `lpc_contrib.py`, `lpc_contrib_ce.py`, `lpc_replicate.py`, `lpc_confirm.py` | Phase J, CONF-5 to CONF-9 | `freeze-j` |
| `phasej_figures.py` | Figures of phase J, made after the freeze | `phase-j-promoted` |
| `rq5_*.py` | RQ5 Central Fair | `rq5-freeze-2` |

After the tags, these tools and their tests got clearer comments, a common format and small corrections. The last version on `main` is in commit `3c0079f`. To read a file from it, use `git show 3c0079f:tools/lpc_confirm.py`. Comments in `lpcstudy/` that name one of these tools refer to that version.
