# lpcstudy: when should a forecaster trust the past, and when the physics?

<!-- techlint: ste flavored -->

`lpcstudy` holds the research code, records and results of a science-fair mathematics study. The study compares two forecasters of chaotic systems:

- *CP*: the analog forecaster (context parroting). It copies the future of the nearest past delay vector. A *delay vector* is the vector of the most recent observations of the measured variable, at a fixed delay between them.
- *PLP*: the physics-based forecaster (latent-state propagation). It estimates the hidden state, then integrates the known equations.

The study tests whether four *local predictability conditions* (LPC) decide how to blend the two forecasts. The four conditions are recurrence, observability, instability and noise sensitivity. The study uses three chaotic systems: Lorenz-63, Rössler and Chua's circuit.

**Start here:** [`docs/results_guide.md`](docs/results_guide.md) explains both confirmatory results below, what each verdict word allows you to say, and the common misreadings. The [Glossary of terms](#glossary-of-terms) at the end of this file defines the terms of this README.

The study has two confirmatory results. A *confirmatory result* comes from a design that was written down and frozen before the run, on a *sealed seed*: a random-number seed that the owner drew after the freeze and recorded only as a hash. The two results answer different questions on different sealed seeds. They are never combined or compared number for number.

## Result 1: the v3 hypotheses (CONF-1, promoted 2026-10-23)

The design was written down and frozen before the confirmatory run (git tag `freeze-1`, `docs/study/proposal_and_methods_v3.md`). This design is called v3. The run used one sealed seed, CONF-1. The result was *promoted*: the owner recorded it in the ledger as an official result of the study. The three primary hypotheses read:

| Hypothesis | Overall word | Lorenz-63 | Rössler | Chua |
|---|---|---|---|---|
| H2a | **not supported** | fail | fail | fail |
| H2b | **supported** | pass | pass | pass |
| H3c | **inconclusive** | inconclusive | pass | inconclusive |

In plain words, the three hypotheses predicted this (v3 section 2):

- H2a, separation: when the starting errors of the two forecasters are fixed, the best blend weight does not depend on the forecast horizon or on instability.
- H2b: the best weight on CP increases with the noise level, and with library size below saturation.
- H3c: a few regimes defined by the conditions cost almost nothing against the closed-form rule.

"Not supported" is not "disproved", and "inconclusive" does not mean "no effect". "Supported" means that, on these three systems, with an exact physics model and one measured variable, the pre-registered prediction held in this run. It does not show the same for other models, real data, higher-dimensional systems or other seeds.

**Read the promoted report:** [`promoted/CONF-1/report.md`](promoted/CONF-1/report.md), with its figures in `promoted/CONF-1/report.figures/`, and the report that the code itself wrote, [`promoted/CONF-1/RESULTS.md`](promoted/CONF-1/RESULTS.md). All numbers are in [`promoted/CONF-1/results.json`](promoted/CONF-1/results.json).

### Limitations, as ruled

- Three low-dimensional systems, one measured variable, one sealed seed (one realization for each system).
- The second part of H2a has low power: it can be refuted, but it essentially cannot pass.
- The same person regenerated the run on the same computer. This shows determinism (bitwise equal results), not an independent reproduction. The results depend on the thread count and on the linear-algebra library of the computer.
- The owner's code review was waived. The owner spot-checked the results, and independent AI-agent reviews covered the code.
- The secondary and reported rows carry no estimate of numerical error for each quantity, and no verification status.
- The four built-in report figures name no experiment or hypothesis, and they show no interval.
- A later pre-registered study will need different intervals and sample sizes.

## Result 2: which conditions carry information (phase J, CONF-5 to CONF-9, promoted 2026-10-28)

A follow-on study, phase J, asked which of the four conditions carry information for the blend and for the forecast horizon. The four conditions have these letters:

- recurrence R
- observability O, labeled "separation" in the phase J claims
- instability I
- noise sensitivity N.

The *blend* is the weighted combination of the two forecasts. The *horizon* is the number of steps until the error of a forecast first exceeds the tolerance. Time is in steps, and 30 steps = 1 Lyapunov time (LT). The *profile* is the four conditions together. The *oracle* profile uses the true state, and the *deployable* profile uses only the observations.

Twelve claims, found on development seeds, were pre-registered in `docs/study/preregistration_phase_j.md`, with the code frozen at git tag `freeze-j`. A *development seed* (DEV-n) is a registered random seed for exploration, never for a hypothesis test. The claims were tested one time on five new sealed seeds. A claim is confirmed on a system if at least 4 of the 5 seeds support every one of its rows and no two seeds contradict each other. A *row* is one case of a claim, such as one system and one profile.

| Claim | Statement | Verdict |
|---|---|---|
| J-H1 | Dropping instability (I) raises the horizon loss by more than 5% | **confirmed** on each system |
| J-H2 | Dropping separation (O) raises the horizon loss | **confirmed** on each system |
| J-H3 | Dropping noise (N) changes the horizon loss by at most 5% | **confirmed** on each system |
| J-H4 | O and I interact in the horizon | **confirmed** on each system |
| J-H5 | The four-condition profile predicts the horizon better than the Lyapunov rank by more than 5% | **confirmed** on each system |
| J-H6 | Adding the raw delay vector to the profile lowers the horizon loss | **confirmed** on each system |
| J-A1 | Rössler, oracle, 1 LT: dropping R raises the allocation MSE by more than 5% | **confirmed** |
| J-A2 | Rössler, deployable, 1 LT: the profile improves the allocation MSE over a fitted constant by at most 5% | **confirmed** |
| J-A3 | 4 LT: a fitted constant weight has a lower MSE than the separation formula | **confirmed** on each system |
| J-A4 | Lorenz-63, deployable, 1 LT: the raw delay vector alone has a lower allocation MSE than the profile | **not confirmed** |
| J-I1 | Instability adds information about the logit weight given R, O and N (deployable profile) | **confirmed** on Lorenz-63 and Chua |
| J-C2 | Rössler: the full deployable system's realized false-trust rate is above the 10% target | **confirmed** |

The terms in the table are defined in [Part 3 of the results guide](docs/results_guide.md#part-3-phase-j-which-conditions-carry-information): the horizon loss (pinball loss), the Lyapunov rank, the allocation MSE, the separation formula and the false-trust rate.

"Not confirmed" does not mean "no effect". The claims are about prediction, not cause. Phase J does not test, confirm or revise any v3 hypothesis or the CONF-1 result.

**Read the promoted report:** [`promoted/phase-J/report.md`](promoted/phase-J/report.md), the readings of each seed in [`promoted/phase-J/confirm/confirm.md`](promoted/phase-J/confirm/confirm.md), and the figures in [`docs/archive/notes/2026-10-28-phase-j-figures/`](docs/archive/notes/2026-10-28-phase-j-figures/).

**Limitations** (section 6 of the phase J report):

- The claims were chosen after the development seeds were seen.
- Five seeds, each one realization for each system, never pooled.
- The blend below 2 Lyapunov times on Lorenz-63 and Chua is mostly unreadable.
- Three systems only.
- The regeneration repeated each run on the same machine. GPU runs are not bitwise reproducible, and no reading changed.
- Agents built and tested the phase J code, and the owner did not review it.

## How the results were checked

- The *ledger* is a hash-chained, append-only record of every decision: `docs/agent/governance/ledger.jsonl`. To check the chain, run `python3 tools/ledger.py verify`.
- The official CPU run and a regeneration at the same commit gave bitwise-equal results (20766 of 20766 leaves equal). A *leaf* is one stored value in `results.json`. A GPU cross-check agreed statistically. The records are in `docs/agent/records/results-manifest.md`.
- Every number in the findings document is traced to a leaf of `results.json`. The findings document is `docs/archive/notes/2026-10-20-prelim-findings-conf1.md`, with its `.trace.csv` and `.sources.json`. The file keeps its name from before the promotion, and `promoted/CONF-1/report.md` is the promoted copy. To check the trace, run `python3 tools/findings_build.py check docs/archive/notes --stem 2026-10-20-prelim-findings-conf1 --td "$PWD/docs/archive/notes/2026-10-20-prelim-findings-conf1.compare.txt"`. The check works only in the folder where the document was built, because the document records absolute paths.
- Two audits: `docs/archive/notes/2026-10-21-audit-pre-promotion-conf1.md` and `docs/archive/notes/2026-10-22-audit-promotion-conf1.md`.
- Phase J:
  - The validation gate passed for all three systems on all five official runs, so no row is missing.
  - Each seed was run a second time from the same frozen code. The regeneration gave the same reading on every seed of all 48 claim rows (section 3 of `promoted/phase-J/report.md`).
  - One audit found zero blockers: `docs/archive/records/audits/2026-10-28-phase-j-confirmatory.md`.
  - The figures and the results guide check every plotted or quoted reading again against `promoted/phase-J/confirm/confirm.json` (`python tools/phasej_figures.py promoted/phase-J --out <dir>`).

## Development context (not part of the results)

After the pre-registered run, the team ran six more chaotic systems and a development ensemble on other seeds, as an exploration. These runs are on **development seeds only, exploratory, never confirmatory**. They have readings for each system only and no overall verdict. Five of the six extension systems failed a validity check and are marked PROVISIONAL. The notes `docs/archive/notes/2026-10-23-appendix-a-standalone.md` and `docs/archive/notes/2026-10-23-extension-ensemble-summary.md` describe them. They never appear beside the result above.

The phase J claims were found on development seeds: DEV-1, DEV-3 and DEV-4, then DEV-5 to DEV-9 as a held-out set. The development report is `docs/archive/notes/2026-10-26-phase-j-report.md`. Those numbers are for development only, and they never appear beside the phase J result.

A later development campaign, RQ5 (the Central Fair campaign), is also development work only, on development seeds, with provisional thresholds and no verdict. Its report is `docs/agent/notes/rq5/report.md`, and its release is `docs/release/rq5-central-fair/`. It is kept apart from the sealed results.

The extension code is in `lpcstudy/systems.py` and `lpcstudy/report.py`, as entries that add to the code and change nothing in it. The three studied systems are unchanged from the frozen pipeline.

## Reproduce

```bash
uv pip install -r requirements.txt      # or pip install, without uv
python -m lpcstudy --preset smoke --out results        # plumbing check (about 1 min)
```

The official full-size run took about 4.3 hours on a CPU. The sealed seed itself is not in this repository. Only its hash commitment is in the ledger.

## Where things are

| Path | Contents |
|---|---|
| `lpcstudy/` | The study code |
| `docs/study/` | The frozen design (v3), methods, pilot results |
| `docs/results_guide.md` | How to read both results |
| `promoted/CONF-1/` | The promoted v3 result |
| `promoted/phase-J/` | The promoted phase J result |
| `runs/confirmatory/` | The official run, the GPU cross-check and the regeneration (outputs added to git on purpose) |
| `docs/agent/` | Governance, decisions, defects, and notes of current work |
| [`docs/archive/`](docs/archive/README.md) | Closed notes, work records and old procedures, with plain-language guides |
| `tools/` | Ledger, findings builder, run wrappers |
| `tests/` | Unit, integration, slow and GPU tests |

## Install and run

```bash
uv venv --python 3.13                             # one time; creates .venv
uv pip install -r requirements.txt                # pinned (LPC.PC.17)
tools/run_tests.sh unit tests/unit/test_oracle.py # tests of one module
python -m lpcstudy --preset smoke --out results   # end-to-end plumbing check (about 1 min)
python -m lpcstudy --preset pilot --out results   # pilot sample sizes (about 70 min, 2 CPU cores)
python -m lpcstudy --preset full  --out results   # study sample sizes (hours on CPU; use a GPU)
python -m lpcstudy --preset pilot --out results --report-only   # rebuild report from results.json
```

`tools/run_tests.sh` sets the device and runs a tier in parallel processes. `python3 tools/test_impact.py --run` runs only the tests that a change can affect, and `tools/run_tests.sh gate` runs all unit and integration tests. See `DEVELOPMENT_WORKFLOW.md`.

Useful options of `python -m lpcstudy`:

- `--systems lorenz63 rossler` limits the run to the named core systems.
- `--skip-robustness` skips the robustness stage (stage (v) in `lpcstudy/experiments.py`).

Without `uv`, use `python3.13 -m venv .venv` and `pip install`. On a CUDA machine, also run `uv pip install "jax[cuda12]==0.11.2"`; the code runs unchanged. All computations use float64.

## Layout

The modules of the v3 study:

| Module | Contents |
|---|---|
| `config.py` | `StudyConfig`; presets `full`, `pilot`, `smoke` |
| `seeds.py` | seed registry; guard of the confirmatory seed |
| `provenance.py` | what a result came from: commit, platform, seed, versions |
| `identifiers.py` | names, roles and pass rules of the hypotheses |
| `systems.py` | Lorenz-63, Rössler, Chua; RK4 flow maps; Benettin λ_max |
| `embedding.py` | delay vectors; AMI delay selection; autocorrelation time |
| `data.py` | trajectories, normalization, whitening, library/construction/calibration/test splits |
| `networks.py` | MLP training (learned initial guess of ψ; error-predictor allocator) |
| `estimation.py` | ψ = learned initial guess + Levenberg–Marquardt refinement with the model |
| `dynamics.py` | batched forecasts; amplifier g_H; growth exponents; observability ν (forward formula) |
| `ensemble.py` | CP library; per-draw forecasts; oracle moments; evaluation draws with deployable features |
| `oracle.py` | oracle state quantities; w*, curvature; characteristic and realized horizons |
| `allocation.py` | rules A0–A5, A4o, A*; seed proxies; regime trees |
| `records.py` | record types that the stages pass to one another |
| `pipeline.py` | `Study`: caches and forecast cells |
| `rules.py` | fitting of the allocation rules |
| `scoring.py` | rule weights, errors and horizons |
| `handling.py` | counts of clipped, replaced and failed values |
| `criteria.py` | levels and result helpers shared by the hypothesis modules |
| `h1.py`, `h2.py`, `h3.py` | statistics of the hypotheses H1a–H1d, H2a–H2e and H3a–H3c |
| `qn.py` | secondary question Q-N |
| `gain_bound.py` | reported gain bound |
| `v7.py` | estimator check V7 |
| `summaries.py` | reported summaries of the rule scores |
| `ablation.py` | ablation estimates of the follow-on study (no verdicts) |
| `clip_sensitivity.py` | sensitivity of the verdicts to the error clip |
| `experiments.py` | stage orchestration; convergence check V4; robustness |
| `validation.py` | validation checks V1–V3, V5 and V6; the gate over V1, V2 and V4–V7 (V3 is reported only) |
| `statistics.py` | Kaplan–Meier, log-rank, Holm, block bootstrap, partial correlation |
| `budget.py` | fixed report texts: interval labels, captions, uncertainty budget |
| `report.py` | verdicts, `RESULTS.md`, figures |
| `dump.py` | optional archive of per-state arrays (`--states-dump`) |

The modules of the later studies, which build on the v3 modules:

| Module | Contents |
|---|---|
| `contribution.py` | phase J experiments A, B and D |
| `joint_decisions.py` | phase J experiment C: one profile, two decisions |
| `mechanisms.py` | phase J experiment E: mechanisms |
| `screening.py` | fast exploratory screens (alignment, gain at the horizon); arithmetic modes; used by `tools/screen.py` |
| `rq5/` | the RQ5 "Central Fair" experiments (development seeds only); report in `docs/agent/notes/rq5/report.md` |

## Outputs

`results/<preset>/` contains:

- `results.json`: all numbers.
- `RESULTS.md`: hypothesis table, rule scores, validation and robustness tables.
- `figures/*.png`
- `run.log`

## Conventions

- Time is in observation steps. 1 Lyapunov time = 30 steps for every system.
- Observations are in units of σ_x, the standard deviation of the measured variable. Latent quantities are in whitened coordinates. Thus the error seeds, ν, g_H and the profile are dimensionless.
- The weight w is always the weight on CP.
- Errors are measured against the noise-free truth. Realized horizons use the noisy verifying observation.

## Glossary of terms

| Term | Definition | First use |
|---|---|---|
| AMI | Average mutual information, a method to select the delay of the delay vector. | [Layout](#layout) |
| blend | The weighted combination of the CP and PLP forecasts, with weight w on CP. | [Result 2](#result-2-which-conditions-carry-information-phase-j-conf-5-to-conf-9-promoted-2026-10-28) |
| confirmatory result | A result from a design that was written down and frozen before the run, on a sealed seed. | [Introduction](#lpcstudy-when-should-a-forecaster-trust-the-past-and-when-the-physics) |
| CONF-1, CONF-5 to CONF-9 | The sealed seeds of the CONF-1 run and of the phase J round. | [Result 1](#result-1-the-v3-hypotheses-conf-1-promoted-2026-10-23) |
| CP | The analog forecaster (context parroting). It copies the future of the nearest past delay vector. | [Introduction](#lpcstudy-when-should-a-forecaster-trust-the-past-and-when-the-physics) |
| delay vector | The vector of the most recent observations of the measured variable, at a fixed delay between them. | [Introduction](#lpcstudy-when-should-a-forecaster-trust-the-past-and-when-the-physics) |
| deployable | Values that use only the observations. | [Result 2](#result-2-which-conditions-carry-information-phase-j-conf-5-to-conf-9-promoted-2026-10-28) |
| development seed | A registered random seed (DEV-n) for exploration, never for a hypothesis test. | [Result 2](#result-2-which-conditions-carry-information-phase-j-conf-5-to-conf-9-promoted-2026-10-28) |
| error seed | The starting error of a forecaster, before the dynamics amplify it (v3 section 3). | [Conventions](#conventions) |
| horizon | The number of steps until the error of a forecast first exceeds the tolerance. Time is in steps, and 30 steps = 1 Lyapunov time. | [Result 2](#result-2-which-conditions-carry-information-phase-j-conf-5-to-conf-9-promoted-2026-10-28) |
| leaf | One stored value in `results.json`. | [How the results were checked](#how-the-results-were-checked) |
| ledger | The hash-chained, append-only record of every decision, `docs/agent/governance/ledger.jsonl`. | [How the results were checked](#how-the-results-were-checked) |
| LPC | Local predictability conditions: recurrence, observability, instability and noise sensitivity. | [Introduction](#lpcstudy-when-should-a-forecaster-trust-the-past-and-when-the-physics) |
| LT | Lyapunov time: the mean time in which small errors grow by a factor of e. 1 LT = 30 steps. | [Result 2](#result-2-which-conditions-carry-information-phase-j-conf-5-to-conf-9-promoted-2026-10-28) |
| MLP | Multilayer perceptron, a feed-forward neural network. | [Layout](#layout) |
| oracle | Values that use the true state. They are not available in practice. | [Result 2](#result-2-which-conditions-carry-information-phase-j-conf-5-to-conf-9-promoted-2026-10-28) |
| PLP | The physics-based forecaster (latent-state propagation). It estimates the hidden state, then integrates the known equations. | [Introduction](#lpcstudy-when-should-a-forecaster-trust-the-past-and-when-the-physics) |
| profile | The four conditions together, (R, O, I, N). | [Result 2](#result-2-which-conditions-carry-information-phase-j-conf-5-to-conf-9-promoted-2026-10-28) |
| promoted | Recorded by the owner in the ledger as an official result of the study. | [Result 1](#result-1-the-v3-hypotheses-conf-1-promoted-2026-10-23) |
| RK4 | The classical fourth-order Runge–Kutta integrator. | [Layout](#layout) |
| row | One case of a phase J claim, such as one system and one profile. | [Result 2](#result-2-which-conditions-carry-information-phase-j-conf-5-to-conf-9-promoted-2026-10-28) |
| sealed seed | A random-number seed that the owner drew after the freeze and recorded only as a hash. | [Introduction](#lpcstudy-when-should-a-forecaster-trust-the-past-and-when-the-physics) |
| v3 | The frozen study design, `docs/study/proposal_and_methods_v3.md`. | [Result 1](#result-1-the-v3-hypotheses-conf-1-promoted-2026-10-23) |

## Glossary of symbols

| Symbol | Meaning | Units | First use |
|---|---|---|---|
| g_H | Amplifier: the factor by which the dynamics multiply a starting error after H steps | 1 | [Layout](#layout) |
| w | Weight on CP in the blended forecast | 1 | [Conventions](#conventions) |
| w\* | Best weight on CP: it minimizes the mean squared error of the blended forecast over the noise draws (Theorem P1) | 1 | [Layout](#layout) |
| λ_max | Largest Lyapunov exponent of a system | 1/(time unit of the equations) | [Layout](#layout) |
| ν | Observability of a state, ν² = tr[(JᵀJ)⁻¹] with the Jacobian J of v3 section 5, calculated by a forward formula | 1 | [Layout](#layout) |
| σ_x | Standard deviation of the measured variable | units of the measured variable | [Conventions](#conventions) |
| ψ | Estimate of the hidden state | whitened units | [Layout](#layout) |
