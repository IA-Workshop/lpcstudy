# Results guide: what the LPC study found, and how to read it

<!-- techlint: ste flavored -->

This guide explains the two confirmatory results of the local predictability conditions (LPC) study. A *confirmatory result* is a result from a design that was written down and frozen before the run, on random seeds that nobody had used before. The two results are:

- **CONF-1**, the test of the hypotheses of the study design v3. The owner promoted it on 2026-10-23 (ledger entry 40, the CONF-1 promotion).
- **Phase J**, the follow-on study of which conditions carry information. It ran on the sealed seeds CONF-5 to CONF-9, and the owner promoted it on 2026-10-28 (ledger entry 69, the phase J promotion).

Each result is named after its sealed seeds. A *sealed seed* is a random-number seed that the owner drew after the freeze and recorded only as a hash in the ledger. The *ledger* is the hash-chained, append-only record of every decision of the study, in `docs/agent/governance/ledger.jsonl`. A result is *promoted* when the owner records it in the ledger as an official result of the study.

The guide tells you what each result says, what it allows you to say, and where it is easy to read too much into it. It is a reading aid, written after both results were frozen and promoted. It computes no statistic and changes no verdict. The verdict words are copied exactly as stored. The student's own interpretation is in the student's sections of the reports and in the research statement. Terms are defined at first use, and the [Glossary of terms](#glossary-of-terms) and the [Glossary of symbols](#glossary-of-symbols) at the end collect them.

## How to read this guide

Read the parts in this order:

1. [Part 1](#part-1-the-study-in-one-page) gives the question, the two forecasters, the four conditions and how the results were made.
2. [Part 2](#part-2-conf-1-the-test-of-the-v3-hypotheses) gives the CONF-1 result.
3. [Part 3](#part-3-phase-j-which-conditions-carry-information) gives the phase J result.
4. [Part 4](#part-4-reading-the-two-results-together) shows which questions the two results share, and the common misreadings.
5. [Part 5](#part-5-where-everything-is) tells you where each file is.

The sources of this guide are these files:

- CONF-1: `promoted/CONF-1/report.md` (section 4 verdicts, section 5 estimates, section 10 limitations).
- Phase J: `promoted/phase-J/report.md` and `promoted/phase-J/confirm/confirm.md`, with the records of each seed.
- Figures: `promoted/CONF-1/report.figures/` and `docs/archive/notes/2026-10-28-phase-j-figures/`.

The two parts use numbers in different ways:

- Part 2 (CONF-1) gives words only. Its estimates and intervals are in section 5 of the CONF-1 report.
- Part 3 (phase J) quotes the stored values of each seed. The script `docs/archive/notes/2026-10-29-phase-j-interpretation-guide.values.py` printed them from the promoted records.
- "Between a and b on every seed" means the lowest and the highest of the five stored values. Nothing is averaged across seeds.

The two results answer different questions on different seeds. Their numbers are never set side by side or compared (section 9 of the phase J pre-registration), and phase J changes nothing in CONF-1. No number from a development seed appears in this guide. A *development seed* (DEV-n) is a registered random seed for exploration and tuning. A result on a development seed is never a hypothesis test.

## Part 1. The study in one page

### The question

Two forecasters predict a chaotic system from one noisy measured variable:

- *CP*: the analog forecaster (context parroting). It copies the future of the nearest past delay vector. A *delay vector* is the vector of the most recent observations of the measured variable, at a fixed delay between them. CP searches a library of past data for the most similar delay vector, and copies what happened next.
- *PLP*: the physics-based forecaster (latent-state propagation). It estimates the hidden state, then integrates the known equations.

The study blends the two forecasts with a weight w on CP: the blended forecast is w times the CP forecast plus (1 − w) times the PLP forecast. The study asks two things:

- Can four measurable *local predictability conditions* decide, state by state, how much to trust each forecaster? This is the *blend*.
- Can they predict for how long the forecast stays good? This is the *horizon*.

A *state* is a start point of a forecast on the trajectory. The *horizon* is the number of steps until the error of a forecast first exceeds the tolerance. Time is in steps, and 30 steps = 1 Lyapunov time. The *Lyapunov time* (LT) is the mean time in which small errors grow by a factor of e on the system.

### The systems

The study uses Lorenz-63, Rössler and Chua's circuit. These are three standard three-dimensional chaotic systems with exact equations.

### Two meanings of "seed"

The study uses the word "seed" in two senses. Read each sentence with the correct sense:

- A *random seed* starts the random-number generator of a run. CONF-1, CONF-5 to CONF-9 and DEV-n are random seeds.
- An *error seed* is the starting error of a forecaster, before the chaotic dynamics amplify it (v3 section 3). The CP error seed is the mismatch of the chosen analog, with r.m.s. size ε. The PLP error seed is the state-estimation error, with r.m.s. size δ. The v3 hypotheses use "seeds" in this sense.

### How the results were made

1. The design and the code were written down and frozen first. For CONF-1, the freeze is git tag `freeze-1`. For phase J, it is git tag `freeze-j` and the phase J pre-registration. A *pre-registration* is a document that fixes the claims, the rules and the analysis before the data exist.
2. The owner then drew the sealed seeds and ran the frozen code one time on them.
3. The pre-registered rules turned the outputs into verdict words.
4. Each result was run a second time (regenerated), audited, and promoted by the owner.

### The four conditions and the other terms

| Term | Meaning |
|---|---|
| R, recurrence | How close the nearest past match is: the log of the CP starting error in noise units, ln ε/ρ |
| O, observability | The log of the PLP starting error in noise units, ln δ/ρ. v3 calls it **observability**. The phase J claims label the same coordinate **separation**. It is one quantity with two names |
| I, instability | The local growth rate of errors, Λ̃ |
| N, noise sensitivity | How much the analog retrieval moves when the noise changes |
| Profile | The four conditions together, (R, O, I, N) |
| Oracle profile | The conditions calculated exactly from the true state. They are not available in practice. They show what the conditions could do if they were known |
| Deployable profile | The conditions estimated from the noisy observations only. A real forecaster could use this profile |
| w\* | The best weight on CP, clip(u, 0, 1). It minimizes the mean squared error of the blended forecast over the noise draws (Theorem P1). 0 means trust PLP fully, 1 means trust CP fully |
| Separation | The v3 idea behind H2a: when both error seeds are known, the growth rate cancels from w\*. This idea gives the *separation formula*, a weight from R and O with no fitted parameters |
| Horizon | The number of steps until the error of a forecast first exceeds the tolerance. 1 Lyapunov time (LT) = 30 steps |
| Interval | A bootstrap confidence interval at a stated level. The verdicts depend on where the interval is, not on the point estimate |

In the table, ρ is the noise level as a fraction of σ_x, and σ_x is the standard deviation of the measured variable on the attractor. The value u is the unclipped minimizer of the error quadratic of Theorem P1.

The *LPC profile* is the deployable profile of the four local predictability conditions: recurrence, observability, instability and noise sensitivity. The *oracle* values use the true state. *Deployable* values use only the observations.

A *bootstrap confidence interval* is an interval from many resamples of the test states. The study uses a *moving-block bootstrap*: a bootstrap that resamples blocks of consecutive states with replacement, so their serial dependence stays.

## Part 2. CONF-1: the test of the v3 hypotheses

### What was tested

The study design v3 (`docs/study/proposal_and_methods_v3.md`, section 2) pre-registered:

- three primary hypotheses
- nine secondary hypotheses
- one estimate, Q-N (how much noise sensitivity N adds to the other three conditions).

They ran on one sealed seed, CONF-1, as the official CPU run.

### How the verdict words work

A *verdict* is "pass", "fail" or "inconclusive", from an interval and a target band. The rules are in v3 section 7:

- **Pass, fail and inconclusive.** Each part of a hypothesis gets **pass** if its interval is fully inside the pass band. It gets **fail** if its interval is fully outside the band, and **inconclusive** in all other cases. A hypothesis passes on a system only if every part passes.
- **Overall words.**
  - **supported** means pass on all three systems.
  - **not supported** means fail on at least one system.
  - **inconclusive** is every other case.
- **Levels.** The parts of the primary hypotheses use 98.33% intervals. All other parts use 95% intervals.
- **Meaning.**
  - "Not supported" is not "disproved".
  - "Inconclusive" means that the data could not decide at this precision. It does not mean that the effect is absent.
  - "Supported" means that the prediction held on these three systems in this run.

### The primary hypotheses

| Hypothesis | What it predicted | Lorenz-63 | Rössler | Chua | Overall |
|---|---|---|---|---|---|
| H2a | Separation: when the error seeds are fixed, w\* does not depend on the horizon or on instability | fail | fail | fail | **not supported** |
| H2b | w\* increases with the noise level, and with library size below saturation | pass | pass | pass | **supported** |
| H3c | A few regimes defined by the conditions cost almost nothing against the closed-form rule | inconclusive | pass | inconclusive | **inconclusive** |

**H2a, not supported.**

- **What failed:** w\* still depends on instability or on the horizon when the error seeds are fixed, on all three systems. These parts failed:
  - Lorenz-63: the interior part
  - Rössler: part (i)
  - Chua: part (i) and the interior part.
- **The pre-registered reading of a failure (v3 section 7):** instability enters the weight through uneven error seeds, and the size of the departure measures how far real attractors are from the separation assumption. This reading was stated in advance, and the study does not test it.
- **Power:** the second part of H2a has low power. It can be refuted but essentially cannot pass. The owner accepted this as a known limitation. See DEF-0022 (low power of the second part of H2a) in `docs/agent/records/defects.md`.

**H2b, supported.** The two interventions moved the weight in the predicted direction on every system:

- more noise moves trust toward CP
- a larger library moves trust toward CP.

**H3c, inconclusive.**

- Rössler passed.
- On Lorenz-63 and Chua, the interval was too wide to decide.
- No system failed.

### The secondary hypotheses (95% level, no adjustment for multiple tests)

| ID | What it predicted | Lorenz-63 | Rössler | Chua | Overall |
|---|---|---|---|---|---|
| H1a | The CP error seed decreases with library size as nearest-neighbor theory predicts | pass | pass | inconclusive | inconclusive |
| H1b | PLP error = error seed × amplifier | inconclusive | fail | pass | not supported |
| H1c | The horizon increases with log tolerance at rate 1/Λ | fail | pass | inconclusive | not supported |
| H1d | Deployable estimates of R, O and I track their exact values | pass | pass | inconclusive | inconclusive |
| H2c | The closed-form allocator beats a global weight and the better single forecaster | inconclusive | inconclusive | pass | inconclusive |
| H2d | The closed form is within 10% of a learned allocator | inconclusive | pass | pass | inconclusive |
| H2e | CP and PLP errors become correlated as the library grows | pass | pass | pass | supported |
| H3a | Regimes separate forecast horizons | inconclusive | inconclusive | inconclusive | inconclusive |
| H3b | Instability sets the horizon, not the weight | fail | pass | inconclusive | not supported |

The *amplifier* is the factor by which the dynamics multiply a starting error at a horizon. The same amplifier acts on both error seeds (v3 section 3).

**Q-N** (how much N adds to the other three conditions) is an estimate with readings, not a pass or fail. A *reading* is the fixed words for an interval. It is not a pass or fail verdict.

- On every system, the stored reading is "logit: reduces; indicator: substantial".
- The stored overall word keeps only the logit part.

**The gain bound** compares the horizon gain of the blended forecaster with the bound of Theorem P1. The study reports it with no pass or fail.

### CONF-1 figures

| Figure | Shows |
|---|---|
| `promoted/CONF-1/report.figures/F1_primary.png` | Each primary part: estimate, interval and pass band, with the stored verdict as the marker shape |
| `promoted/CONF-1/report.figures/F2_secondary.png` | The same for the secondary rows and Q-N |
| `promoted/CONF-1/report.figures/F3_crosscheck.png` | The GPU cross-check of the same seed. For information only |
| `promoted/CONF-1/figures/*.png` | The four built-in plots of the run. They show point values only and no intervals. Section 10 of the CONF-1 report maps them to their experiments: w\* against horizon (H2a); Kaplan–Meier survival by rule; regret against the number of regimes (H3c); w\* against library size (H2b). The dotted 5% line on the regret plot is a reference line, not a pre-registered criterion |

### CONF-1 limitations, as ruled (section 10 of the CONF-1 report)

- One sealed seed: one realization for each system, so the variation from seed to seed is not estimated.
- Three low-dimensional systems, one measured variable and an exact physics model.
- The block-bootstrap intervals slightly undercover: they contain the true value a little less often than their level states. See DEF-0020 (bootstrap intervals undercover at pilot sample sizes) in `docs/agent/records/defects.md`.
- The same person regenerated the run on the same computer. This shows determinism, not independent reproduction.
- The owner's code review was waived. Independent agent reviews covered the code.
- The secondary rows carry no estimate of numerical error.

## Part 3. Phase J: which conditions carry information

### What was tested

CONF-1 tested the predictions of the theory. The follow-on phase J asked a different, more direct question: which of R, O, I and N carry information for the blend and for the horizon?

1. **Development.** Phase J was developed on development seeds. The readings that replicated there were written down as 12 claims, with 48 rows in total (`docs/study/preregistration_phase_j/claims.json`). A *row* is one case of a claim: one system and one profile, and for some claims one horizon.
2. **The test.** The claims were tested one time, on five new sealed seeds (CONF-5 to CONF-9), with the code frozen at `freeze-j`.
3. **The rule.**
   - A row is **confirmed** if the readings of at least 4 of the 5 seeds imply the claim, and no two seeds contradict each other.
   - A claim is confirmed on a system if all its rows on that system are confirmed.
   - The other verdicts are **not confirmed**, **contradicted** and **not confirmable**. No claim was contradicted or not confirmable.

Phase J does not test, confirm or revise any v3 hypothesis or the CONF-1 result. The pre-registration says so (sections 1 and 9).

### Reading words

Most phase J claims use a ratio: the loss of a model without one input, divided by its loss with all inputs. The interval of each seed for the ratio gets one reading word:

| Word | Interval |
|---|---|
| **substantial** | lower bound above 1.05 |
| **needed, size not determined** | lower bound above 1, upper bound above 1.05 |
| **small** | lower bound above 1, upper bound at most 1.05 |
| **negligible** | lower bound at or below 1, upper bound between 1 and 1.05 |
| **lowers** | upper bound below 1 |
| **undetermined** | none of the above, or fewer than 50 effective states |

The *pinball loss* scores how well a model predicts the (median, log) horizon of each state. A lower loss is better. The *allocation MSE* is the mean squared error of the blended forecast when a model sets the weight. For the blend claims, the number of *effective states* is the Kish effective size of the test states, with each state weighted by its curvature κ = E[(e_C − e_P)²]. Here e_C and e_P are the CP and PLP forecast errors against the noise-free truth. When a few states carry most of the weight, the effective size is small.

### Verdicts

The claims are in three tiers of the pre-registration. Tier 1 is the six horizon claims (J-H1 to J-H6). Tier 2 is the four blend claims (J-A1 to J-A4). Tier 3 is the two claims that the student asked for (J-I1 and J-C2).

| Claim | Statement (as stored) | Systems | Verdict |
|---|---|---|---|
| J-H1 | Dropping instability (I) raises the horizon loss by more than 5% | all three | **confirmed** on each |
| J-H2 | Dropping separation (O) raises the horizon loss | all three | **confirmed** on each |
| J-H3 | Dropping noise (N) changes the horizon loss by at most 5% | all three | **confirmed** on each |
| J-H4 | O and I interact in the horizon | all three | **confirmed** on each |
| J-H5 | The four-condition profile predicts the horizon better than the Lyapunov rank by more than 5% | all three | **confirmed** on each |
| J-H6 | Adding the raw delay vector to the profile lowers the horizon loss | all three | **confirmed** on each |
| J-A1 | Rossler, oracle, 1 LT: dropping R raises the allocation MSE by more than 5% | Rössler | **confirmed** |
| J-A2 | Rossler, deployable, 1 LT: the profile improves the allocation MSE over a fitted constant by at most 5% | Rössler | **confirmed** |
| J-A3 | 4 LT: a fitted constant weight has a lower MSE than the separation formula | all three | **confirmed** on each |
| J-A4 | Lorenz-63, deployable, 1 LT: the raw delay vector alone has a lower allocation MSE than the profile | Lorenz-63 | **not confirmed** |
| J-I1 | Instability adds information about the logit weight given R, O and N (deployable profile) | Lorenz-63, Chua | **confirmed** on each |
| J-C2 | Rossler: the full deployable system's realized false-trust rate is above the 10% target | Rössler | **confirmed** |

### The horizon: how long a forecast can be trusted

**J-H1, instability.**

- **Stored values:** when the model lost I, the horizon loss increased by 21 to 29% (ratios 1.209 to 1.287) on every seed, system and profile.
- **Readings:** every lower bound is at least 1.172, so every seed reads substantial.

**J-H2, O.**

- **Stored values:** when the model lost O, the loss increased by 5 to 13% (ratios 1.050 to 1.130).
- **Readings:** on Chua with the oracle profile, four seeds read "needed, size not determined". The claim needs only a ratio above 1, so these seeds count.
- **I against O:** on every seed, the drop-I ratio is larger than the drop-O ratio. The lowest drop-I value, 1.209, is above the highest drop-O value, 1.130.

**J-H3, noise.**

- **Stored values:** when the model lost N, the loss changed by between −0.8% and +1.4% (ratios 0.992 to 1.014). Every upper bound is at most 1.024.
- **What it means:** when R, O and I are known, N adds almost nothing to the prediction of the horizon. This is a statement about prediction. It does not claim that noise is unimportant for the forecast.

**J-H4, O and I interact.**

- **What Δ measures:** Δ is the loss of a model that must treat O and I separately, minus the loss of a model that can combine them. A Δ above zero means that the effect of O on the horizon depends on the level of I.
- **Stored values:** the Holm-adjusted test found the gain on every seed, system and profile, with Δ between 0.0052 and 0.0185. The *Holm adjustment* is a correction of the p-values for the number of tests in a family.
- **Size:** Δ is in units of the loss, not a percentage. Read its sign, not its size.

**J-H5, the profile against the Lyapunov rank.**

- **What it compares:** the *Lyapunov rank* is the classical estimate of the horizon: the Lyapunov time from the local growth rate, scaled by constants fitted on training data. The claim compares it with the four-condition model. The ratio is the loss of the classical estimate divided by the loss of the profile model.
- **Stored values:**
  - Lorenz-63: 1.86 to 2.06
  - Rössler: 1.36 to 1.47
  - Chua: 1.56 to 1.65.
- **What it means:** the conditions predict the horizon much better than the growth rate alone.

**J-H6, the raw state adds more.**

- **Stored values:** when the raw delay vector was added to the four conditions, the loss decreased by 9 to 25% (ratios 0.754 to 0.910). Every seed reads lowers.
- **What it means:** the four conditions do not hold all the horizon information in the state. Say this together with J-H1 to J-H5.

**Oracle and deployable.** For J-H1 to J-H6, the deployable rows got the same verdict as the oracle rows on every system. For the horizon, the estimation of the conditions from noisy data did not change a verdict.

### The blend: how much to trust each forecaster

**J-A1, recurrence on Rössler (oracle, 1 LT).**

- **Stored values:** when the model lost R, the allocation MSE increased by 9 to 13% (ratios 1.086 to 1.126). Every lower bound is above 1.05.
- **What it means:** with exact conditions, R sets the blend on Rössler.

**J-A2, the estimated profile on Rössler (deployable, 1 LT).**

- **Stored values:** the MSE of the constant weight divided by the MSE of the profile model was between 0.992 and 1.014, all negligible. The estimated profile did not set the weight better than one constant weight, within 5%.
- **With J-A1:** the exact conditions help the blend on Rössler, and the estimated conditions do not beat a constant. This agrees with a limit in the estimates rather than in the conditions, but the round did not test that explanation directly.

**J-A3, a constant beats the separation formula at 4 LT.**

- **Stored values:** the MSE of the constant weight divided by the MSE of the formula was 0.923 to 0.987. Thus the error of the constant was about 1 to 8% lower.
- **Readings:** two rows read negligible on one seed each, and every row had at least 4 of 5 seeds that read lowers.
- **Scope:** this holds at 4 LT. The claim says nothing about shorter horizons.

**J-A4, not confirmed.** The claim was that on Lorenz-63 at 1 LT, a weight set from the raw delay vector alone beats a weight set from the estimated profile.

| Seed | Ratio (raw / profile) | Interval (level 0.99615) | Reading |
|---|---|---|---|
| CONF-5 | 0.894 | 0.699 to 1.106 | undetermined (effective size under 50) |
| CONF-6 | 0.886 | 0.780 to 0.983 | lowers |
| CONF-7 | 0.742 | 0.570 to 0.909 | undetermined (effective size under 50) |
| CONF-8 | 0.778 | 0.642 to 0.905 | lowers |
| CONF-9 | 0.836 | 0.724 to 0.975 | lowers |

- **Why it failed:** three seeds read lowers, and the rule needs four.
- **CONF-7:** its interval is fully below 1. A guard that was fixed in advance still makes it "undetermined": a few states carry most of the error, so the effective sample is under 50.
- **What you cannot say:** "not confirmed" does not mean that the raw state fails to beat the profile.

**J-I1, instability and the weight (deployable).**

- **What it measures:** ΔR² is the gain in explained variance of the logit of w\* when I is added to R, O and N.
- **Stored values:**
  - Lorenz-63: 0.009 to 0.051
  - Chua: 0.046 to 0.076.
- **Readings:** on Lorenz-63, one seed reads "reduces", with an interval that includes zero. This word agrees with the claim but does not imply it, so the row is confirmed on 4 of 5 seeds.
- **Size:** I explains a few hundredths of the variance of the weight. The effect is real on these two systems, but small.
- **Rössler:** the round made no claim for Rössler.

**J-C2, over-trust on Rössler.**

- **What it measures:** the full deployable system sets the weight. For each state, it also predicts a horizon that the forecast should survive 90% of the time. The *false-trust rate* is the fraction of states whose forecast failed before that horizon. A calibrated system gives 10%.
- **Stored values:** 13.4% to 14.3% on Rössler, and the lower bound of every seed is at least 12.7%.
- **What it means:** on Rössler, the system trusts its forecasts for too long. The round does not say why.

### How much to trust the phase J verdicts

- **The rule is strict.**
  - A confirmed row needs 4 of 5 seeds, each with an interval at its pre-registered level. For Tiers 1 and 2, that level is corrected for the number of rows.
  - The pre-registration (section 4) puts the chance that a false Tier 1 or Tier 2 row reads confirmed at about 1.5 in 1000 for each row.
  - The two Tier 3 claims, J-I1 and J-C2, have no measured rate.
- **No contradictions.** No row had two seeds that pulled in opposite directions.
- **Repeated runs agree.** Each seed was run two times. The second runs gave the same reading on every seed of every row. The GPU produced numerical differences on four seeds, and none changed a reading. See DEF-0033 (state-estimator values differ between GPU runs) and DEF-0035 (estimator network weights differ between GPU runs) in `docs/agent/records/defects.md`.
- **Rows close to their line:**
  - J-H2 on Chua (oracle)
  - two J-A3 oracle rows
  - J-I1 on Lorenz-63
  - J-A4.

  Most other rows are far from their line.

### The v3 words in the phase J report

The sealed phase J runs also produced the v3 verdict words as a side output (section 5 of the phase J report). They are a **secondary description, not a test**: the settings are not the v3 settings (a larger test split, the GPU, no robustness sweep). They do not confirm, revise or replace CONF-1.

### Phase J figures (`docs/archive/notes/2026-10-28-phase-j-figures/`)

| Figure | Shows |
|---|---|
| `F1_horizon_ablation.png` | J-H1 to J-H3: the effect on the horizon loss when each condition is removed, by system and profile |
| `F2_allocation_ablation.png` | J-A1, with the other allocation rows faded as context |
| `F3_horizon_claims.png` | J-H4 to J-H6 |
| `F4_allocation_claims.png` | J-A2, J-A3, J-A4, J-I1, J-C2 |
| `F5_reading_grid.png` | The reading of every row on every seed, and its verdict |

Each seed is a separate colored point with its own interval. A filled point means that the reading of that seed implies the claim. A hollow point means that it does not.

### Phase J limitations (section 6 of the phase J report)

- The claims were chosen after the development seeds were seen. For this reason, they were tested on new sealed seeds. They were expected to confirm, so the confirmation checks stability. It is not a discovery.
- Five seeds, each one realization for each system. Nothing is pooled.
- Below 2 LT, the blend on Lorenz-63 and Chua is mostly unreadable, because of the effective-size guard. No claim was made there, and J-A4 met the same guard.
- Three systems only.
- The second runs repeated the first runs on the same machine. This is a repetition, not an independent reproduction.
- Agents built and tested the phase J code, and the owner did not review it.

## Part 4. Reading the two results together

The two results ask related questions with different instruments. The table maps the questions only. It does not set their results side by side, and neither result changes the other.

| Question | CONF-1 (v3) | Phase J |
|---|---|---|
| Does instability cancel from the weight when the starting errors are known? | H2a, H3b (weight-tree part) | J-I1 (a different instrument: the gain in explained variance of logit w\*) |
| Does the separation formula set a good weight? | H2c (closed form against a global weight) | J-A3 (at 4 LT only) |
| Does instability set the horizon? | H3b (horizon-tree part), H1c | J-H1, J-H5 |
| Does noise sensitivity add to the other three conditions? | Q-N (for the weight) | J-H3 (for the horizon) |
| Can the conditions be estimated well enough to use? | H1d | Oracle rows against deployable rows; J-A2 |

**Common misreadings:**

| Tempting sentence | Why not | Instead |
|---|---|---|
| "Phase J confirms (or overturns) H2a." | Phase J tests no v3 hypothesis and changes nothing in CONF-1 | "Phase J asked a related question (J-I1) with a different instrument." |
| "47 of 48 rows were confirmed, so the theory is right." | No overall verdict or count of claims can be presented as a finding (phase J pre-registration, section 9), and the phase J claims are not the v3 hypotheses | Give the verdict of each claim on each system |
| "Instability causes forecasts to fail sooner." | Both studies test prediction, not cause | "Removing instability from the model made its horizon predictions worse on every seed." |
| "Across the seeds, the drop-I ratio was 1.25." | That pools seeds | "Between 1.21 and 1.29 on every seed, system and profile." |
| "H3c is false" or "J-A4 shows no effect." | Inconclusive and not confirmed are not "no effect" | "The data could not decide it at this precision." |
| "The conditions explain the horizon completely." | J-H6: the raw state still lowers the loss by 9 to 25% | "The conditions carry much of the horizon information, but not all of it." |
| "The conditions decide the blend." | Among the phase J claims, the estimated conditions show a gain for the blend only in J-I1, and it is small. On Rössler, the estimated profile does no better than a constant (J-A2) | Give each blend claim with its system and profile |
| "This holds for chaotic systems in general." | Three low-dimensional systems with exact models | Name the three systems |

## Part 5. Where everything is

| Path | Contents |
|---|---|
| `promoted/CONF-1/` | The promoted CONF-1 result: report, `RESULTS.md`, `results.json`, figures (hashes in `promoted/CONF-1.sha256`) |
| `promoted/phase-J/` | The promoted phase J result: report, verdicts, the records of each seed (hashes in `promoted/phase-J.sha256`) |
| `docs/study/proposal_and_methods_v3.md` | The v3 design that CONF-1 tested |
| `docs/study/preregistration_phase_j.md`, `docs/study/preregistration_phase_j/claims.json` | The phase J pre-registration and its claims |
| `docs/archive/notes/2026-10-28-phase-j-figures/` | The phase J presentation figures, made after the freeze from the promoted records |
| `docs/archive/notes/2026-10-29-phase-j-interpretation-guide.md` | The longer phase J reading guide, with its values script and output |
| `docs/agent/governance/ledger.jsonl` | The hash-chained record of every decision (`python3 tools/ledger.py verify`) |

## Development work that is not part of the results

After the pre-registered run, the team ran six more chaotic systems and a development ensemble on other seeds, as an exploration. These runs are on **development seeds only, exploratory, never confirmatory**. They have readings for each system only and no overall verdict. Five of the six extension systems failed a validity check, so their results have the label PROVISIONAL. The notes `docs/archive/notes/2026-10-23-appendix-a-standalone.md` and `docs/archive/notes/2026-10-23-extension-ensemble-summary.md` describe them. They never appear beside the result above.

The phase J claims were found on development seeds: DEV-1, DEV-3 and DEV-4, then DEV-5 to DEV-9 as a held-out set. The development report is `docs/archive/notes/2026-10-26-phase-j-report.md`. Those numbers are for development only, and they never appear beside the phase J result.

A later development campaign, RQ5 (the Central Fair campaign), is also development work only, on development seeds, with provisional thresholds and no verdict. Its report is `docs/agent/notes/rq5/report.md`, and its release is `docs/release/rq5-central-fair/`. It is kept apart from the sealed results.

The extension code is in `lpcstudy/systems.py` and `lpcstudy/report.py`, as entries that add to the code and change nothing in it. The three studied systems are unchanged from the frozen pipeline.

## Glossary of terms

| Term | Definition | First use |
|---|---|---|
| allocation MSE | The mean squared error of the blended forecast when a model sets the weight. | [Reading words](#reading-words) |
| amplifier | The factor by which the dynamics multiply a starting error at a horizon. The same amplifier acts on both error seeds. | [The secondary hypotheses](#the-secondary-hypotheses-95-level-no-adjustment-for-multiple-tests) |
| blend | The weighted combination of the CP and PLP forecasts, with weight w on CP. | [The question](#the-question) |
| bootstrap confidence interval | An interval from many resamples of the test states, at a stated level. Also called interval. | [The four conditions](#the-four-conditions-and-the-other-terms) |
| CONF-1 | The sealed random seed of the first confirmatory run, and the name of the result on it. | [Introduction](#results-guide-what-the-lpc-study-found-and-how-to-read-it) |
| CONF-5 to CONF-9 | The five sealed random seeds of the phase J confirmatory round. | [Introduction](#results-guide-what-the-lpc-study-found-and-how-to-read-it) |
| confirmatory result | A result from a design that was written down and frozen before the run, on random seeds that nobody had used before. | [Introduction](#results-guide-what-the-lpc-study-found-and-how-to-read-it) |
| confirmed, not confirmed, contradicted, not confirmable | The phase J verdicts for a row or a claim on a system. Confirmed needs at least 4 of 5 seeds whose readings imply the claim and no two seeds that contradict each other. | [What was tested](#what-was-tested-1) |
| CP | The analog forecaster (context parroting). It copies the future of the nearest past delay vector. | [The question](#the-question) |
| delay vector | The vector of the most recent observations of the measured variable, at a fixed delay between them. | [The question](#the-question) |
| deployable | Values that use only the observations. The deployable profile is what a real forecaster could use. | [The four conditions](#the-four-conditions-and-the-other-terms) |
| development seed | A registered random seed (DEV-n) for exploration and tuning. A result on it is never a hypothesis test. | [How to read this guide](#how-to-read-this-guide) |
| effective states | The Kish effective size of the test states, with each state weighted by its curvature κ. Fewer than 50 gives "undetermined". | [Reading words](#reading-words) |
| error seed | The starting error of a forecaster, before the dynamics amplify it. The v3 hypotheses use "seed" in this sense. | [Two meanings of "seed"](#two-meanings-of-seed) |
| false-trust rate | The fraction of states whose forecast failed before the horizon that the system predicted it would survive 90% of the time. | [The blend](#the-blend-how-much-to-trust-each-forecaster) |
| freeze | The point at which the design and the code were fixed, marked by a git tag (`freeze-1`, `freeze-j`). | [How the results were made](#how-the-results-were-made) |
| Holm adjustment | A correction of the p-values for the number of tests in a family. | [The horizon](#the-horizon-how-long-a-forecast-can-be-trusted) |
| horizon | The number of steps until the error of a forecast first exceeds the tolerance. Time is in steps, and 30 steps = 1 Lyapunov time. | [The question](#the-question) |
| I, instability | The local growth rate of errors, Λ̃. | [The four conditions](#the-four-conditions-and-the-other-terms) |
| inconclusive | A v3 verdict: the interval is neither fully inside nor fully outside the pass band. Overall, it is every case that is neither supported nor not supported. | [How the verdict words work](#how-the-verdict-words-work) |
| LPC | Local predictability conditions: recurrence, observability, instability and noise sensitivity. | [Introduction](#results-guide-what-the-lpc-study-found-and-how-to-read-it) |
| LPC profile | The deployable profile of the four local predictability conditions: recurrence, observability, instability and noise sensitivity. Also called profile. | [The four conditions](#the-four-conditions-and-the-other-terms) |
| ledger | The hash-chained, append-only record of every decision of the study, `docs/agent/governance/ledger.jsonl`. | [Introduction](#results-guide-what-the-lpc-study-found-and-how-to-read-it) |
| LT | Lyapunov time: the mean time in which small errors grow by a factor of e. 1 LT = 30 steps. | [The question](#the-question) |
| Lyapunov rank | The classical estimate of the horizon: the Lyapunov time from the local growth rate, scaled by constants fitted on training data. | [The horizon](#the-horizon-how-long-a-forecast-can-be-trusted) |
| moving-block bootstrap | A bootstrap that resamples blocks of consecutive states with replacement, so their serial dependence stays. | [The four conditions](#the-four-conditions-and-the-other-terms) |
| N, noise sensitivity | How much the analog retrieval moves when the noise changes. | [The four conditions](#the-four-conditions-and-the-other-terms) |
| O, observability | The log of the PLP starting error in noise units. The phase J claims call it separation. | [The four conditions](#the-four-conditions-and-the-other-terms) |
| oracle | Values that use the true state. They are not available in practice. | [The four conditions](#the-four-conditions-and-the-other-terms) |
| pass, fail | v3 verdicts for one part: the interval is fully inside (pass) or fully outside (fail) the pass band. | [How the verdict words work](#how-the-verdict-words-work) |
| pinball loss | The score of how well a model predicts the (median, log) horizon of each state. Lower is better. | [Reading words](#reading-words) |
| PLP | The physics-based forecaster (latent-state propagation). It estimates the hidden state, then integrates the known equations. | [The question](#the-question) |
| pre-registration | A document that fixes the claims, the rules and the analysis before the data exist. | [How the results were made](#how-the-results-were-made) |
| promoted | Recorded by the owner in the ledger as an official result of the study. | [Introduction](#results-guide-what-the-lpc-study-found-and-how-to-read-it) |
| Q-N | The v3 estimate of how much noise sensitivity N adds to the other three conditions. It has readings, not a verdict. | [What was tested](#what-was-tested) |
| R, recurrence | How close the nearest past match is: the log of the CP starting error in noise units. | [The four conditions](#the-four-conditions-and-the-other-terms) |
| random seed | A number that starts the random-number generator of a run. | [Two meanings of "seed"](#two-meanings-of-seed) |
| reading | The fixed words for an interval. It is not a pass or fail verdict. | [The secondary hypotheses](#the-secondary-hypotheses-95-level-no-adjustment-for-multiple-tests) |
| row | One case of a phase J claim: one system and one profile, and for some claims one horizon. | [What was tested](#what-was-tested-1) |
| sealed seed | A random seed that the owner drew after the freeze and recorded only as a hash in the ledger. | [Introduction](#results-guide-what-the-lpc-study-found-and-how-to-read-it) |
| separation | The v3 idea that the growth rate cancels from w\* when both error seeds are known. In the phase J claims, also the name of O. | [The four conditions](#the-four-conditions-and-the-other-terms) |
| separation formula | The weight from R and O that separation gives, with no fitted parameters. | [The four conditions](#the-four-conditions-and-the-other-terms) |
| state | A start point of a forecast on the trajectory. | [The question](#the-question) |
| supported, not supported | Overall v3 words: pass on all three systems (supported), or fail on at least one system (not supported). | [How the verdict words work](#how-the-verdict-words-work) |
| Tier 1, 2, 3 | The priority groups of the phase J claims: the horizon claims, the blend claims, and the two claims that the student asked for. | [Verdicts](#verdicts) |
| v3 | The study design, `docs/study/proposal_and_methods_v3.md`. | [Introduction](#results-guide-what-the-lpc-study-found-and-how-to-read-it) |
| verdict | "pass", "fail" or "inconclusive", from an interval and a target band. Phase J uses its own verdict words. | [How the verdict words work](#how-the-verdict-words-work) |

## Glossary of symbols

| Symbol | Meaning | Units | First use |
|---|---|---|---|
| e_C, e_P | CP and PLP forecast errors against the noise-free truth | units of σ_x | [Reading words](#reading-words) |
| R² | Fraction of the variance of a target that a model explains | 1 | [The blend](#the-blend-how-much-to-trust-each-forecaster) |
| u | Unclipped minimizer of the error quadratic | 1 | [The four conditions](#the-four-conditions-and-the-other-terms) |
| w | Weight on CP in the blended forecast | 1 | [The question](#the-question) |
| w\* | Best weight on CP, clip(u, 0, 1) (Theorem P1) | 1 | [The four conditions](#the-four-conditions-and-the-other-terms) |
| δ | r.m.s. size of the PLP error seed (state-estimation error) | units of σ_x | [Two meanings of "seed"](#two-meanings-of-seed) |
| Δ | Interaction gain of J-H4: loss of the model that treats O and I separately minus loss of the model that combines them | units of the pinball loss | [The horizon](#the-horizon-how-long-a-forecast-can-be-trusted) |
| ΔR² | Gain in R² of logit w\* when I is added to R, O and N | 1 | [The blend](#the-blend-how-much-to-trust-each-forecaster) |
| ε | r.m.s. size of the CP error seed (analog mismatch) | units of σ_x | [Two meanings of "seed"](#two-meanings-of-seed) |
| κ | Curvature of the error quadratic, E[(e_C − e_P)²], the mean over the noise draws of a state | squared units of σ_x | [Reading words](#reading-words) |
| Λ | Growth rate of errors in H1c (Λ̄ in v3 section 5) | 1/step | [The secondary hypotheses](#the-secondary-hypotheses-95-level-no-adjustment-for-multiple-tests) |
| Λ̃ | Local growth exponent of errors, the instability I | 1/LT | [The four conditions](#the-four-conditions-and-the-other-terms) |
| ρ | Noise level, as a fraction of σ_x | 1 | [The four conditions](#the-four-conditions-and-the-other-terms) |
| σ_x | Standard deviation of the measured variable on the attractor | units of the measured variable | [The four conditions](#the-four-conditions-and-the-other-terms) |
