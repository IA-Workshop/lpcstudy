# Code map

<!-- techlint: ste flavored -->
<!-- techlint: allow RK4 V1 V7 A0 A5 H1a H1d H2a H2e H3a H3c Q-N G1 G6 DEV-0 RQ5 PNG CONF-1 -->

This page tells you where each part of the code is. Read the [method page](method.md) first: it explains the ideas. The [Glossary of terms](#glossary-of-terms) and the [Glossary of symbols](#glossary-of-symbols) are at the end.

## Two packages

A *package* is a folder of code that a program can import by name. A *module* is one file in it. The repository has two packages:

- `lpc` is the method. It measures how predictable a moment is, makes the two forecasts and mixes them. You can use it on your own system.
- `lpcstudy` is the study. It tests the method on three chaotic systems and writes the report.

The study uses the method, and the method never uses the study. The method also names no particular system: the equations of Lorenz-63, Rössler and Chua are in `lpcstudy/systems/`. Tests check both rules, and also that the folders depend on one another in one direction only.

Each module has one job, and the first line of the file states it. Each folder has a file `__init__.py` that lists its modules and explains the ideas that they share. Thus you can read the tree from the top: folder, module, function.

## The method: `lpc`

The folders follow the steps of the [method page](method.md). The *analog* is the past moment that looks most like the present one.

```text
lpc/
├── systems/      a system of equations, and its orbits
│   ├── spec.py              what the caller says about a system
│   ├── starts.py            names of the starting guesses for the state fit
│   ├── orbits.py            integration in time
│   └── lyapunov.py          average growth rate of small errors
├── signal/       the measured signal
│   ├── delay_vectors.py     the recent past as a list of values
│   └── model.py             the equations, units and training pairs of a signal
├── state/        the hidden state
│   ├── network.py           first guess by a small neural network
│   ├── window_fit.py        fit of the equations to the recent signal
│   ├── settings.py          tuning numbers of the fit
│   ├── estimator.py         both steps together
│   └── fit_quality.py       how well the fit went
├── conditions/   the four conditions
│   ├── instability.py       how fast small errors grow
│   ├── observability.py     how well the signal shows the state
│   └── local_dimension.py   local dimension of the attractor
├── forecast/     the two forecasts, and the conditions of a moment
│   ├── analog.py            copy the past; recurrence and noise sensitivity
│   ├── paths.py             solve the equations
│   ├── setup.py             what both forecasts need, compiled once
│   └── estimates.py         the four conditions, from the signal alone
├── blend/        the mix of the two forecasts
│   ├── errors.py            the known errors, from which a weight is learned
│   ├── weight.py            the best weight, and the cost of another
│   ├── profile.py           the four conditions as the inputs of a weight
│   ├── constant.py          one weight for all moments
│   ├── closed_form.py       weight from a formula
│   └── regimes.py           one weight for each group of moments
├── causes/       what limits a forecast
│   ├── windows.py           fit of a state to any window of readings
│   ├── rehearsal.py         search among the nearby stored moments
│   └── naming.py            the repair that should help most
├── horizon/      how long a forecast lasts
│   ├── crossing.py          first time outside the tolerance
│   └── survival.py          share of forecasts still good after each time
├── alignment/    the part of the growth that an error receives
│   ├── arithmetic.py        integration in single, paired or double precision
│   ├── kernels.py           gain and alignment
│   └── shares.py            how much of an error a prediction explains
├── diagnosis/    a separate method: test the equations on a long window
│   ├── window_fit.py        fit of the state to each sample
│   ├── settings.py          limits of the verdict and tuning numbers
│   ├── parameter_fit.py     correction of the parameters from the stored data
│   ├── correction.py        verdict: adequate, corrected or cannot tell
│   └── trust.py             how far ahead the corrected equations hold
├── randomness.py   the only source of random numbers
├── floors.py       the smallest denominator and logarithm argument
├── digests.py      short fingerprints of arrays
└── threads.py      number of worker threads
```

The folder `diagnosis/` is the long-window method, which is in development. It is not part of the mix. See [Two ways to find the present state](method.md#two-ways-to-find-the-present-state).

### Where a number belongs

| Number | Place |
|---|---|
| A tuning number of the method | A field of a settings class, such as `FitSettings`, or a default argument |
| A choice of the study design | `StudyConfig` in `lpcstudy/config.py` |
| A pass or fail limit | `lpcstudy/acceptance.py` |
| A name, a file format or a numerical limit | A constant in capitals, in the module that uses it |

## The study: `lpcstudy`

The command `python -m lpcstudy` starts in `__main__.py`. The stages of a run are in `run/system.py`, and `run/sweeps.py` computes the cells at the other noise levels and record lengths. For each system, they use the other folders in this order:

| Order | Folder | Job | Read first |
|---|---|---|---|
| 1 | `data/` | Make the trajectories, the units and the splits | `build.py` |
| 2 | `cells/` | Make the forecasts for one noise level and record length, then fit and score the rules | `study.py` |
| 3 | `validation/` | Check the numerical methods before a result counts (V1 to V7) | `gate.py` |
| 4 | `hypotheses/` | Test each hypothesis: `h1/` for the errors, `h2/` for the weight, `h3/` for the groups | `identifiers.py` |
| 5 | `sensitivity/` | Remove one part of the method (`ablation/`), or double the error limit (`error_clip/`) | `ablation/block.py` |
| 6 | `report/` | Write the verdicts, the tables, the uncertainty budget and the figures | `document.py` |

These parts serve all stages:

| Folder or module | Job |
|---|---|
| `systems/` | The equations and parameters of Lorenz-63, Rössler, Chua and the other test systems. [`fission_loop.py`](fission_loop.md) is an exploratory system outside the catalog |
| `baselines/` | A rule that does not use the conditions, for comparison |
| `config.py` | Each setting of the study design, and the presets `full`, `pilot` and `smoke`. Each result file has a copy |
| `acceptance.py` | The confidence levels and the limits that decide if a result passes. They are constants, so that no option can move a limit after a result is seen |
| `seeds.py` | Which master seed a run can use. It guards the sealed seeds |
| `progress.py` | Progress lines of a long run, with the time that is left |
| `records.py` | The types that the stages pass to one another |
| `evaluation/` | Both forecasts scored against the true state, over many draws of the noise. It also has the limit on very large errors |
| `statistics/` | Intervals, tests and verdicts |
| `counts/` | The count of each clipped, replaced or failed value |
| `provenance/` | What made a result: code version, seed, settings and computer |
| `dump/` | The optional [file with one value for each state](states_file.md) (`--states-dump`) |
| `run/` | The order of the stages, the robustness runs and the command-line options |

Later studies have their own folders:

| Folder | Job |
|---|---|
| `phase_j/` | [Phase J](phase_j.md): what each condition adds to the weight and to the horizon. `joint/` asks if one profile serves both decisions, and `mechanisms/` asks why some results differ between systems |
| `screens/` | [Screens](screens.md): fast trials of an idea, used by `tools/screen.py` |
| `error_law/` | Test of the error law of the draft methods version 4 (G1 to G6), used by `tools/error_law.py` |
| `causes/` | Test of the names for the cause of a forecast failure, used by `tools/name_causes.py`. `worth.py` asks when such names are worth it, for `tools/naming_worth.py`. `caution.py` tests a rule that blames the equations less readily, for `tools/cautious_names.py` |
| `survey/` | The test on films of a real double pendulum, used by `tools/pendulum_test.py`, and the names for the cause of each error there, for `tools/pendulum_causes.py` |
| `rq5/` | The RQ5 "Central Fair" experiments. Its files are part of a frozen experiment, so they stay as they are |

## The tests

| Folder | Tests |
|---|---|
| `tests/unit/lpc/`, `tests/unit/lpcstudy/` | Fast tests of the two packages |
| `tests/unit/tools/` | Fast tests of the programs in `tools/` |
| `tests/unit/repository/` | Rules for the whole repository, such as the direction of the imports and the random streams |
| `tests/integration/` | Small complete runs |
| `tests/slow/` | Long simulations of the statistics |
| `tests/gpu/` | The repeatability check on the GPU |

## Find a module by its old name

Until December 2026, all modules were in one folder. The archive, the tags and older notes use the old names.

| Old module | New place |
|---|---|
| `ablation` | `lpcstudy/sensitivity/ablation/` |
| `allocation` | `lpc/blend/` |
| `budget` | `lpcstudy/report/` (`interval_labels`, `captions`, `quantities`, `coverage`, and the folder `budget/`) |
| `clip_sensitivity` | `lpcstudy/sensitivity/error_clip/` |
| `contribution` | `lpcstudy/phase_j/` |
| `correction`, `trust`, `window_fit` | `lpc/diagnosis/` |
| `criteria`, `gain_bound`, `identifiers` | `lpcstudy/hypotheses/` |
| `data` | `lpcstudy/data/`, `lpc/signal/model.py`, `lpc/randomness.py` |
| `dump` | `lpcstudy/dump/` |
| `dynamics` | `lpc/conditions/`, `lpcstudy/evaluation/exact.py`, `lpc/forecast/paths.py` |
| `embedding` | `lpc/signal/delay_vectors.py` |
| `ensemble` | `lpc/forecast/`, `lpcstudy/evaluation/` |
| `error_budget` | `lpcstudy/screens/error_budget.py` |
| `error_law` | `lpcstudy/error_law/` |
| `estimation`, `networks` | `lpc/state/` |
| `experiments` | `lpcstudy/run/`, `lpcstudy/validation/convergence.py`, `lpcstudy/validation/theorems.py` |
| `h1`, `h2`, `h3` | `lpcstudy/hypotheses/h1/`, `h2/`, `h3/` |
| `handling` | `lpcstudy/counts/` |
| `joint_decisions` | `lpcstudy/phase_j/joint/` |
| `mechanisms` | `lpcstudy/phase_j/mechanisms/` |
| `oracle` | `lpc/blend/weight.py`, `lpc/conditions/`, `lpc/horizon/crossing.py` |
| `pipeline`, `rules`, `scoring`, `summaries` | `lpcstudy/cells/` |
| `provenance` | `lpcstudy/provenance/`, `lpc/digests.py` |
| `qn` | `lpcstudy/hypotheses/noise_redundancy.py` |
| `report` | `lpcstudy/report/` |
| `screening` | `lpcstudy/screens/`, `lpc/alignment/` |
| `statistics` | `lpcstudy/statistics/`, `lpc/horizon/survival.py` |
| `systems` | `lpc/systems/`, `lpcstudy/systems/` |
| `v7`, `validation` | `lpcstudy/validation/` |

## Run the study

The command is `python -m lpcstudy`. A *preset* is a named set of sample sizes:

```bash
python -m lpcstudy --preset smoke --out results   # check that the program works (about 1 min)
python -m lpcstudy --preset pilot --out results   # smaller samples (about 70 min on 2 CPU cores)
python -m lpcstudy --preset full  --out results   # the sizes of the study (hours on a CPU)
python -m lpcstudy --preset pilot --out results --report-only   # write the report again from results.json
```

Useful options:

- `--seed-id DEV-1` selects a development seed, which is a public random seed for exploration. Without this option, the seed is DEV-0.
- `--systems lorenz63 rossler` limits the run to the named core systems.
- `--skip-robustness` skips the robustness stage (stage (v) in `lpcstudy/run/robustness.py`).

On the computer of the owner, start runs with `tools/run_preset.sh`. The [development workflow](../DEVELOPMENT_WORKFLOW.md) explains this and the tests.

## Files that a run writes

The folder `results/<preset>/` contains:

- `results.json`: all numbers.
- `RESULTS.md`: the table of hypotheses, the scores of the rules, and the validation and robustness tables.
- `figures/*.png`: the figures.
- `run.log`: the messages of the run.

## Conventions

- Time is in observation steps. For every system, 30 steps are 1 Lyapunov time, the time in which a small error grows by a factor of e on average.
- Observations are in units of σ_x, the standard deviation of the measured variable. Latent quantities, which are quantities of the full state, are in whitened coordinates. In these coordinates, each component has variance 1 and no correlation with the others. Thus the starting errors, ν, g_H and the profile of the four conditions are dimensionless.
- The forecast that copies the past is context parroting (CP). The forecast that solves the equations is latent-state propagation (PLP). The weight w is always the weight on CP.
- *Oracle* values use the true state, which a forecaster does not know. The code uses them as reference answers only.
- Errors are measured against the noise-free truth. Realized horizons use the noisy observation at the time of the check.
- All computations use 64-bit floating-point numbers.
- All random numbers come from `lpc.randomness.make_rng`.

## Glossary of terms

| Term | Definition | First use |
|---|---|---|
| analog | The past moment that looks most like the present one, also called the match. | [The method: `lpc`](#the-method-lpc) |
| CP | Context parroting, the forecast that copies the past. | [Conventions](#conventions) |
| CPU | Central processing unit, the main processor of a computer. | [Run the study](#run-the-study) |
| module | One file of Python code. | [Two packages](#two-packages) |
| oracle | Values that use the true state. They are not available in practice. | [Conventions](#conventions) |
| package | A folder of modules that a program can import by name. | [Two packages](#two-packages) |
| PLP | Latent-state propagation, the forecast that solves the equations. | [Conventions](#conventions) |
| preset | A named set of sample sizes for a run. | [Run the study](#run-the-study) |
| profile | The four conditions of one moment together. | [Conventions](#conventions) |

## Glossary of symbols

| Symbol | Meaning | Units | First use |
|---|---|---|---|
| g_H | Amplifier: the factor by which the system multiplies a starting error after H steps | 1 | [Conventions](#conventions) |
| w | Weight on CP in the mix of the two forecasts | 1 | [Conventions](#conventions) |
| ν | Observability factor of a state: the error of the estimated state for each unit of noise | 1 | [Conventions](#conventions) |
| σ_x | Standard deviation of the measured variable | units of the measured variable | [Conventions](#conventions) |
