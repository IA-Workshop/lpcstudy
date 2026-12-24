# History of the study

<!-- techlint: ste flavored -->
<!-- techlint: glossary glossary.md -->
<!-- techlint: allow ROADMAP -->

This guide tells what the team did, from the first commit in October 2026 to the change of procedure in December 2026. It is a summary of the old roadmap ([ROADMAP-2026-12-22.md](workflow/ROADMAP-2026-12-22.md)) and of the notes behind it. Terms are defined at first use and in the [Glossary of terms](glossary.md#glossary-of-terms) and the [Glossary of symbols](glossary.md#glossary-of-symbols).

## The question

A *chaotic system* follows exact rules, but two almost equal starts soon lead to very different futures. The study forecasts such systems from one noisy measured variable. It uses two forecasters that work in different ways:

- *Context parroting (CP)* searches a library of past data for the moment most like the present, and copies what happened next.
- *Physics-based latent-state propagation (PLP)* estimates the hidden state of the system, then integrates the known equations.

The study blends the two forecasts. It asks if four *local predictability conditions* can set the blend for each state, and can predict how long the forecast stays good. The conditions are recurrence (R), observability (O), instability (I) and noise sensitivity (N). The [results guide](../results_guide.md) explains each one.

## Two kinds of evidence

The history makes sense only with this distinction:

- **Exploration.** The team can look at the result, change the design, and look again. Exploration uses *development seeds* (`DEV-n`), which are registered random seeds.
- **Confirmation.** The team first writes down the claims, the rules and the code, and freezes them. Then the owner runs the frozen code one time on a new random seed. A *sealed seed* (`CONF-n`) is such a seed: nobody used it before the freeze.

A hypothesis that was found in some data always looks good in the same data. Only fresh data can test it. This is why development numbers and sealed results are never shown side by side.

## The phases

| Phase | Purpose | How it ended |
|---|---|---|
| A. Foundations | Version control, a fixed software environment, test levels, a reference run | Done |
| B. Code changes | Make the code follow version 3 of the design | Done |
| C. Numerical checks | Test each numerical part against an independent reference | Done |
| D. Rehearsal | Practice the full run on development seeds | Done |
| E. Freeze | Fix the code, the design and the settings | Done: git tag `freeze-1` |
| F. Sealed run | Run the frozen code on `CONF-1`, then repeat the run | Done |
| G. Report | Write, audit and promote the result | Promoted on 2026-10-23 (ledger entry 40, the CONF-1 promotion) |
| H. More systems | Explore six more chaotic systems | Done, exploratory only |
| I. Follow-on study | Plan a second sealed study on more systems | Paused |
| J. Contribution of each condition | Ask which conditions carry information | Promoted on 2026-10-28 (ledger entry 69, the phase J promotion) |
| RQ5. Comparison campaign | Compare the hybrid with other methods | Development only, merged after the owner's approval of 2026-12-01 |

The *ledger* is the append-only list of the owner's approvals and rulings, in `docs/agent/governance/ledger.jsonl`. A result is *promoted* when the owner records it there as an official result.

### Phase A: foundations

The team put the code under version control and marked the first version with the tag `v1-baseline`. It sorted the tests by cost, and built a tool that finds the tests a change can affect. It also audited the 14 original tests. One of them compared the code with its own output, so it could not detect an error. The team replaced it.

### Phase B: code changes

The code got a list of allowed random seeds and refused any other seed. Each output file got a *provenance* block: the seed, the code version, the environment and the device that made it. The team removed experiments that the design had dropped, and corrected the statistics and the verdict rules. It also made the code count each replaced or clipped value, so that no correction was silent.

One finding changed every number. The start of each trajectory did not depend on the random seed, so all runs used the same orbit with different noise. From then on, the seed also set the start state.

### Phase C: numerical checks

Each numerical part was compared with something that does not use the same code: an exact solution, a simple brute-force search, or a published value. Simulations measured how often the confidence intervals contain a known true value. The [technical lessons](technical-lessons.md) give the findings.

### Phase D: rehearsal

The team ran the whole study on development seeds, on a central processing unit (CPU) and on a graphics processing unit (GPU). The rehearsal showed which hypotheses could reach a clear answer at the planned size. It also showed how much a result changes between devices. From this evidence, the owner kept the planned sample size and set the rules for comparing two runs.

### Phases E to G: the CONF-1 result

The freeze recorded the code version, the design document and the settings. The owner then drew the seed `CONF-1` and first published only its digest, so that nobody could change the seed later without detection. The official run used the CPU. A GPU run of the same seed was a cross-check, and it could not change a verdict. A repeat of the CPU run gave exactly the same numbers.

The repeat ran on the same computer and was started by the same person. Thus it shows that the program is deterministic, but it is not an independent reproduction.

### Phase H: more systems

Six more systems, S1 to S6, were added to see if the picture changes:

| Name | System | Why it was chosen |
|---|---|---|
| S1 | Hyperchaotic Rössler | Four dimensions and two growing directions |
| S2 | Lorenz-63 at a larger driving parameter (166.1) | Long quiet periods interrupted by bursts |
| S3 | Rössler, observed through its z variable | The same system, but a much worse view of it |
| S4 | Hindmarsh–Rose neuron model | Very different local growth rates |
| S5 | Hyper-Jha system | Two growing directions of similar size |
| S6 | Lorenz-96 with four variables | A small model of waves in the atmosphere |

On the development seed DEV-3, only S1 passed the *validation gate*, the set of checks that each run must pass. The others failed check V7 (efficiency of the state estimator), so their results are labeled provisional. The [technical lessons](technical-lessons.md#the-state-estimator-can-settle-on-a-wrong-answer) explain why. The team also compared its systems with *Dysts*, a published collection of chaotic systems.

### Phase I: a paused plan

Phase I planned a second sealed study with S1 to S6. A draft pre-registration exists ([2026-10-25-phase-i-preregistration-draft.md](notes/2026-10-25-phase-i-preregistration-draft.md)). Phase J went first. The owner has not decided whether to resume or retire the remaining stages.

### Phase J: which conditions carry information

Phase J removed one condition at a time and measured how much worse the predictions became. It had three steps:

1. Explore on the seeds DEV-1, DEV-3 and DEV-4.
2. Freeze the analysis, and repeat it on the held-out seeds DEV-5 to DEV-9.
3. Write 12 claims, freeze them (git tag `freeze-j`), and test them on five new sealed seeds, CONF-5 to CONF-9.

A claim had to hold on at least four of the five seeds, with no contradiction. The [results guide](../results_guide.md) gives the outcome of each claim.

### RQ5: the comparison campaign

RQ5 compared the hybrid with *next-generation reservoir computing (NGRC)*, a forecaster that fits a polynomial to recent observations and uses no physical equations. It is development work on DEV-10 to DEV-14, with provisional thresholds:

- The hybrid was less accurate than NGRC at 1 Lyapunov time and 1% noise in all three core systems.
- The conditions helped only a little to diagnose why a forecast fails.
- The explanations of the blend matched its behavior, but they changed from seed to seed.
- The clearest signal was about data. When the library grows, the conditions predict the direction in which the best blend moves.

The full report stays at [docs/agent/notes/rq5/report.md](../agent/notes/rq5/report.md).

## What was still open in December 2026

| Item | State on 2026-12-22 |
|---|---|
| Phase I, stages P3 to P6 | Paused. The owner can resume or retire them |
| WU-0019 (close-out: retention and final review of the rules) | Held by the owner |
| DEF-0031 (check V1 fails on some Chua seeds) and DEF-0032 (the Chua exponent varies on the GPU) | No final ruling in the register. See the [defect register](decisions-and-defects.md#register-of-defects) |

The current [ROADMAP.md](../../ROADMAP.md) replaces this table.
