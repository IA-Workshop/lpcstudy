# Code map

<!-- techlint: ste flavored -->
<!-- techlint: allow RK4 V1 V2 V3 V4 V5 V6 V7 A0 A4o A5 H1a H1d H2a H2e H3a H3c Q-N DEV-0 RQ5 PNG -->

This page tells you what each module of the code does. Read the [method page](method.md) first: it explains the ideas and names the main functions. The [Glossary of terms](#glossary-of-terms) and the [Glossary of symbols](#glossary-of-symbols) are at the end.

At present, one package, `lpcstudy`, holds both the method and the study that tests it. The plan is to split it into two packages, so that the method can be used on other problems ([roadmap](../ROADMAP.md)). The first group below is most of what the method package will contain.

## Modules

### The method

These modules hold the ideas of the [method page](method.md): the systems, the four conditions, the two forecasts and the mix.

| Module | Contents |
|---|---|
| `systems.py` | Lorenz-63, Rössler, Chua, RK4 flow maps, largest Lyapunov exponent λ_max (Benettin) |
| `embedding.py` | delay vectors, AMI delay selection, autocorrelation time |
| `networks.py` | MLP training (learned initial guess of ψ, error-predictor allocator) |
| `estimation.py` | ψ = learned initial guess + Levenberg–Marquardt refinement with the model |
| `dynamics.py` | batched forecasts, amplifier g_H, growth exponents, observability ν (forward formula) |
| `ensemble.py` | CP library, per-draw forecasts, oracle moments, evaluation draws with deployable features |
| `oracle.py` | oracle state quantities, w*, curvature, characteristic and realized horizons |
| `allocation.py` | rules A0–A5, A4o, A*, seed proxies, regime trees |

### The data and settings of a run

| Module | Contents |
|---|---|
| `config.py` | `StudyConfig`, presets `full`, `pilot`, `smoke` |
| `seeds.py` | seed registry, guard of the confirmatory seed |
| `data.py` | trajectories, normalization, whitening, library/construction/calibration/test splits |
| `provenance.py` | what a result came from: commit, platform, seed, versions |
| `records.py` | record types that the stages pass to one another |

### The run

These modules put the steps in order and count each special case.

| Module | Contents |
|---|---|
| `__main__.py` | the command `python -m lpcstudy` |
| `experiments.py` | stage orchestration, convergence check V4, robustness |
| `pipeline.py` | `Study`: caches and forecast cells |
| `rules.py` | fitting of the allocation rules |
| `scoring.py` | rule weights, errors and horizons |
| `handling.py` | counts of clipped, replaced and failed values |

### The hypotheses and their statistics

| Module | Contents |
|---|---|
| `identifiers.py` | names, roles and pass rules of the hypotheses |
| `criteria.py` | levels and result helpers shared by the hypothesis modules |
| `h1.py`, `h2.py`, `h3.py` | statistics of the hypotheses H1a–H1d, H2a–H2e and H3a–H3c |
| `qn.py` | secondary question Q-N |
| `gain_bound.py` | reported gain bound |
| `ablation.py` | ablation estimates of the follow-on study (no verdicts) |
| `clip_sensitivity.py` | sensitivity of the verdicts to the error clip |
| `statistics.py` | Kaplan–Meier, log-rank, Holm, block bootstrap, partial correlation |

### The checks and the report

| Module | Contents |
|---|---|
| `validation.py` | validation checks V1–V3, V5 and V6, the gate over V1, V2 and V4–V7 (V3 is reported only) |
| `v7.py` | estimator check V7 |
| `summaries.py` | reported summaries of the rule scores |
| `budget.py` | fixed report texts: interval labels, captions, uncertainty budget |
| `report.py` | verdicts, `RESULTS.md`, figures |
| `dump.py` | optional archive of per-state arrays (`--states-dump`) |

### Later studies

These modules build on the modules above. The first four are for phase J and later screens, and `rq5/` is a folder.

| Module | Contents |
|---|---|
| `contribution.py` | phase J experiments A, B and D |
| `joint_decisions.py` | phase J experiment C: one profile, two decisions |
| `mechanisms.py` | phase J experiment E: mechanisms |
| `screening.py` | fast exploratory screens (alignment, gain at the horizon), arithmetic modes, used by `tools/screen.py` |
| `error_budget.py` | split of the PLP error between the start state and the equations (exploratory) |
| `error_law.py` | test of the error law of the draft methods version 4: predicts the error of both forecasts from the conditions (no fitted coefficient), used by `tools/error_law.py` |
| `rq5/` | the RQ5 "Central Fair" experiments (development seeds only), report in `docs/agent/notes/rq5/report.md` |

### The long-window method

This is a separate method, in development. See [Two ways to find the present state](method.md#two-ways-to-find-the-present-state).

| Module | Contents |
|---|---|
| `window_fit.py` | fit of the state to every sample of a long window, the misfit test of the equations |
| `correction.py` | correction of the parameters of the equations from the stored record, the diagnosis "adequate", "corrected" or "cannot tell" |
| `trust.py` | the trust horizon: how far ahead the corrected equations hold, and what ends the forecast |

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
- `--skip-robustness` skips the robustness stage (stage (v) in `lpcstudy/experiments.py`).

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
- Errors are measured against the noise-free truth. Realized horizons use the noisy observation at the time of the check.
- All computations use 64-bit floating-point numbers.
- All random numbers come from `lpcstudy.data.make_rng`.

## Glossary of terms

| Term | Definition | First use |
|---|---|---|
| AMI | Average mutual information, a method to select the delay of the delay vector. | [The method](#the-method) |
| CP | Context parroting, the forecast that copies the past. | [Conventions](#conventions) |
| CPU | Central processing unit, the main processor of a computer. | [Run the study](#run-the-study) |
| Lyapunov exponent | The average growth rate of a small error. The code calculates the largest one, λ_max, with the method of Benettin. | [The method](#the-method) |
| MLP | Multilayer perceptron, a feed-forward neural network. | [The method](#the-method) |
| oracle | Values that use the true state. They are not available in practice. | [The method](#the-method) |
| PLP | Latent-state propagation, the forecast that solves the equations. | [Conventions](#conventions) |
| preset | A named set of sample sizes for a run. | [Run the study](#run-the-study) |
| profile | The four conditions of one moment together. | [Conventions](#conventions) |
| RK4 | The classical fourth-order Runge–Kutta integrator. | [The method](#the-method) |

## Glossary of symbols

| Symbol | Meaning | Units | First use |
|---|---|---|---|
| g_H | Amplifier: the factor by which the system multiplies a starting error after H steps | 1 | [The method](#the-method) |
| w | Weight on CP in the mix of the two forecasts | 1 | [Conventions](#conventions) |
| w\* | Best weight on CP: it gives the least mean squared error over the draws of the noise | 1 | [The method](#the-method) |
| λ_max | Largest Lyapunov exponent of a system | 1/(time unit of the equations) | [The method](#the-method) |
| ν | Observability factor of a state, ν² = tr[(JᵀJ)⁻¹], with J the derivatives of the delay vector with respect to the state | 1 | [The method](#the-method) |
| σ_x | Standard deviation of the measured variable | units of the measured variable | [Conventions](#conventions) |
| ψ | The estimator of the hidden state from the delay vector | whitened units | [The method](#the-method) |
