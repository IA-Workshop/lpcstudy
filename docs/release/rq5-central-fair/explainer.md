---
title: Can local predictability conditions guide a chaotic forecast? The RQ5 development results explained
audience: undergraduate-intro
prerequisites:
  - "single-variable calculus: derivatives, the exponential function"
  - "introductory statistics: mean, standard deviation, percentile, confidence interval"
  - "basic programming: arrays, a loop, a function"
assumed-terms: [derivative, differential equation, exponential growth, mean, standard deviation, percentile, confidence interval, regression, classifier]
objectives:
  - Explain why a forecast of a chaotic system loses accuracy after a fixed time, and how that time is measured.
  - Describe the two forecasting methods that the study blends, and the method it compares them against.
  - Compute an error ratio and decide, from its upper bound and a fixed margin, whether two forecasters count as close.
  - Read each of the six test results (T5a to T5f) and say what it does and does not show.
  - Explain why the results are labelled "development" and cannot be read as a confirmed finding.
---

# Can local predictability conditions guide a chaotic forecast?

This page explains a set of computer experiments from a high-school science-fair study in mathematics, and what they found. It assumes first-year calculus and an introductory statistics course. Every other idea is explained where it first appears. A table of terms is at the end.

A shorter summary for readers who already work with forecasting methods is in [README.md](README.md).

## Before you start

You need three things:

1. **Derivatives and differential equations.** A *differential equation* gives the rate of change of a quantity in terms of the quantity itself. Quick check: if dx/dt = 0.5 x and x(0) = 2, what is x(2)? (Answer: the solution is x(t) = 2 e^(0.5t), so x(2) = 2 e¹ ≈ 5.44.)
2. **Mean, standard deviation and percentiles.** Quick check: in a list of 100 sorted numbers, which entry is near the 95th percentile? (Answer: the 95th.)
3. **Confidence intervals, as an idea.** A confidence interval is a range computed from data that would contain the true value in a stated share of repeated experiments, for example 95 %.

Any first-year calculus or statistics text reviews these.

## 1. The problem: forecasting a chaotic system

### Chaotic systems

Some systems follow exact equations and still cannot be predicted far ahead. The standard example is the Lorenz-63 system, three coupled differential equations first written as a simple model of air convection. We show them only to make "exact equations" concrete; nothing below depends on their form:

dx/dt = 10 (y − x),  dy/dt = x (28 − z) − y,  dz/dt = x y − (8/3) z.

The *state* of the system at one time is the list of numbers that fixes its future, here the three numbers (x, y, z). Start two copies of the system at states that differ by one part in a million. Their difference then grows roughly like e^(λt), where λ is a positive constant of the system, until the two copies are completely different. A system that behaves like this is called *chaotic*, and λ, the average exponential growth rate of small differences, is its *largest Lyapunov exponent*.

The study uses three chaotic systems with exact, known equations: **Lorenz-63**, **Rössler** and **Chua's circuit** (an electronic circuit). Their details do not matter here; treat the names as labels for three different test problems. Some tests also use a fourth, *hyperchaotic Rössler*, which has two independent directions in which small differences grow instead of one, and so is harder.

### Measuring time in Lyapunov times

Because small errors grow like e^(λt), a natural clock is the time 1/λ, over which an error grows by a factor e ≈ 2.72. This time is one *Lyapunov time* (LT). A computer solves the equations in small, equal time increments called *steps*. The study chose the step length separately for each system so that **1 LT = 30 steps** in every system, which makes horizons comparable across systems. A forecast is usually useful for a few Lyapunov times at most.

### What the forecaster can see

In the experiments the forecaster does not see the full state. It sees only one variable (for Lorenz-63, x), and that measurement carries random *noise*. The sequence of true values of the measured variable is the *signal*. The noise level is stated as a fraction of the signal's standard deviation: "1 % noise" means random errors with a standard deviation equal to 1 % of the signal's standard deviation. Forecast errors are always measured against the clean, noise-free value. The *horizon* of a forecast is how far ahead it predicts, in steps or Lyapunov times.

## 2. The forecasters

### Two ways to forecast

The study blends two forecasters that work in opposite ways.

- *CP* (context parroting) is an *analog* forecaster. Its *library* is a long record of past measurements; "library 10,000" means 10,000 past moments. To forecast, CP takes the last few measurements, finds the past moment whose preceding measurements are closest to them (smallest distance), and copies what happened after that moment. It needs no equations, only data.
- *PLP* (physics-based latent propagation) uses the known equations. Only one variable is measured, so the others (for Lorenz-63, y and z) are *hidden*. PLP estimates the hidden variables from the recent measurements, then solves the differential equations forward from that estimated state.

Each one fails in a different way. CP fails when no close match is in the library. PLP fails when the estimate of the hidden state is poor, because chaos then makes the error grow quickly.

### The blend and its weight

A *blend* combines the two forecasts as

forecast = w × (CP forecast) + (1 − w) × (PLP forecast),

where the *weight* w is a number between 0 and 1. w = 1 trusts CP fully and w = 0 trusts PLP fully. The best possible weight for one state, w\*, is the weight that gives the smallest forecast error at that state. It can be computed only in the simulation, where the true future is known, so it serves as a reference, not as a usable forecaster.

### Local predictability conditions

The study's main idea is that four numbers, computed from the measurements at each state, can tell how much to trust each forecaster. These are the *local predictability conditions* (LPCs). Each is a single number per state:

| Condition | Plain meaning |
|---|---|
| R, recurrence | How close the nearest past match in CP's library is |
| O, observability | How well PLP can estimate the hidden state |
| I, instability | How fast small errors grow near the current state |
| N, noise sensitivity | How far CP's chosen past match moves when the measurements are redrawn with fresh noise |

The *A5 hybrid* (A5 is its name in the study's plan) is the study's practical forecaster. It computes the four LPCs at each state and sets the blend weight w from them, using a rule fitted beforehand on separate simulated data, the *training data*.

### The comparison method: NGRC

To judge whether the hybrid is any good, the study compares it with a standard data-driven method. *NGRC* (next-generation reservoir computing) takes the recent measurements, forms products of them (for example x(t)·x(t−5)), and fits a linear *regression* from these features to the next value. It uses no equations. It is a strong, widely used benchmark for chaotic forecasting.

## 3. How the experiments were run

### Seeds and the freeze

Every simulation uses random numbers, for example to draw the noise and the test states. A *seed* is the starting value of the random-number generator, so a seed fixes one complete, repeatable set of random draws. This study labels its seeds DEV-1, DEV-2, and so on.

The work followed a strict order, so that no result could influence the rules used to judge it:

1. **Design.** All methods were built and tuned using seeds DEV-1 to DEV-4 only.
2. **Freeze.** The code, the tests, and every *threshold* (a fixed number that a result must pass, such as the margin in Section 4) were fixed and recorded on 2026-11-15 and 2026-11-17, before any test result existed. A *freeze* means the code cannot change afterwards without a recorded exception; the project's software checks this automatically.
3. **Held-out run.** The frozen code then ran once on five fresh seeds, DEV-10 to DEV-14, that had never been used. These are the *held-out seeds*. Each analysis ran once.

### Why "development" and not "confirmed"

A *hypothesis test* is a decision rule, written down before the data exist, that turns a result into "holds" or "does not hold". The study's formal, *confirmatory* tests run once on secret seeds drawn by the study's owner; none was used here. Everything on this page comes from development seeds, and the thresholds are provisional. So every number carries the label **DEVELOPMENT (DEV-10 to DEV-14): exploratory, not a hypothesis test; provisional thresholds**. The results are a careful rehearsal: they say what the confirmatory test would probably find, not what it did find.

## 4. Reading an error ratio: worked example

The first test compares the hybrid's error with NGRC's error. Before reading that result, we need the error measure and the rule.

### The error measure

The *NMSE* (normalized mean squared error) at a forecast horizon is the mean of the squared forecast errors, divided by the *variance* of the signal (the square of its standard deviation). NMSE = 0 is a perfect forecast. A forecast that always guesses the signal's mean has mean squared error equal to the variance, by the definition of variance, so it scores NMSE = 1.

The *error ratio* is

Q = NMSE(A5 hybrid) / NMSE(NGRC),

measured at 1 LT, 1 % noise and a library of 10,000. Each NMSE is averaged over all test cases of the five held-out seeds together (4,000 test states per seed, each with 4 noise draws), so Q is one number per system. Q below 1 means the hybrid has the smaller error; Q above 1 means NGRC has. The *stored* values quoted on this page are the numbers that the frozen code wrote to its output files; the summary files are in [data/](data/).

### The rule

The study fixed a *margin* of 1.20 before any data: the hybrid counts as competitive with NGRC on a system only if we can be 95 % sure that Q is below 1.20, that is, at most 20 % worse.

"95 % sure" is made precise with a bootstrap bound. A *bootstrap* imitates repeating the experiment. It draws a new set of test cases from the actual ones, at random with replacement, and recomputes Q; it does this 10,000 times. Neighbouring test cases are similar, so they are drawn in blocks of 5, and each seed's cases are drawn only from that seed. The recomputed values show how much Q could vary from one experiment to another. The *upper 95 % bound*, U95, is their 95th percentile: only 5 % of the recomputed values lie above it. The rule is: competitive if U95 < 1.20.

### Example 1: Chua's circuit

**Problem.** On Chua's circuit the stored values are Q = 1.126 and U95 = 2.101. The hybrid's error is only 12.6 % above NGRC's. Is the hybrid competitive by the rule?

**Plan.** Compare U95, not Q, with the margin.

**Solution.**

**Subgoal 1: interpret the point estimate.**

1. Q = 1.126 lies below the margin 1.20, so the best single guess says "less than 20 % worse".

**Subgoal 2: apply the rule.**

2. The rule uses the upper bound: U95 = 2.101.
3. 2.101 is not below 1.20, so the rule is not met. The stored reading is "U95 not below 1.20 (provisional margin)".

**Check.** Look at the five seeds separately. The stored per-seed values of Q for Chua are 1.639, 1.897, 2.254, 1.353 and 0.455. Four of the five are above 1.20 and one is far below 1. Q is clearly sensitive to which test cases it is computed from, and the bootstrap measures exactly that sensitivity. Its upper bound, 2.101, lies within the range of the per-seed values, so a bound this wide is consistent with what the seeds show.

**Self-explanation prompt.** Why does the rule use the upper bound instead of the point estimate? **Answer.** A point estimate below the margin could be luck. Requiring the upper bound below the margin asks for evidence that the hybrid is close, not just a lucky draw.

**Takeaway.** A point estimate inside a margin is not enough; the whole plausible range has to be inside it.

### Example 2: a system with a narrow bound

**Problem.** On Rössler, Q = 1.974 and U95 = 2.061. What is the reading?

**Solution.**

1. Q itself is above 1.20, so even the best guess says the hybrid is about twice as bad as NGRC.
2. U95 = 2.061 is not below 1.20, so the reading is again "U95 not below 1.20".

**Check.** All five per-seed values for Rössler lie between 1.746 and 2.167, so the bootstrap range is narrow and the answer does not depend on one seed.

**Takeaway.** Chua and Rössler get the same reading for different reasons: Rössler because the hybrid is clearly worse, Chua because the data cannot rule out that it is much worse.

## 5. The six tests and what they found

The study's protocol defines six tests, T5a to T5f, and two formal hypotheses tested together: H5a (the hybrid is competitive with NGRC on all three systems, the rule of Section 4) and H5b (the LPCs improve failure diagnosis by a practically useful amount, Section T5b below). Each test allows a small chance of a *false alarm*, a reading of "holds" when the effect is absent. Testing two hypotheses doubles that chance unless the rules are tightened. The *Holm method* does this: it judges the hypothesis with the stronger evidence at a stricter level (97.5 % instead of 95 %) and the other at the usual level.

The table gives each test in one line, in the order of the technical report. The sections after it explain each one.

| Test | Question | Main stored result |
|---|---|---|
| T5a | Is the A5 hybrid within 20 % of NGRC's error? | No, on all three systems (U95 2.06 to 3.65) |
| T5b | Do the LPCs diagnose why a forecast fails better than raw data? | Slightly better (0.0134), below the 0.05 needed |
| T5d | Do explanations of the hybrid's weight agree with the measured effects? | They agree on every system, but change from seed to seed |
| T5e | Does choosing fixes using LPCs reduce error more than choosing with raw data? | No: raw data did better on average |
| T5c | Can LPCs predict how the best weight shifts when conditions change? | Yes for a larger library, on every seed; not for more noise |
| T5f | Do the readings above survive changes to the setup? | T5a readings mostly persist; T5b and T5c mostly undetermined |

After the Holm adjustment, neither formal hypothesis holds: the stored results for H5a and H5b are both "does not hold".

### T5a: is the hybrid competitive with NGRC?

Section 4 showed the rule. The stored values:

| System | Q | U95 | Reading |
|---|---|---|---|
| Lorenz-63 | 2.516 | 3.648 | U95 not below 1.20 |
| Rössler | 1.974 | 2.061 | U95 not below 1.20 |
| Chua | 1.126 | 2.101 | U95 not below 1.20 |

![Error ratio Q against forecast horizon for the three systems](figures/F2_q_horizon.png)

**Figure 1.** Error ratio Q against horizon, with the 1.20 margin (dashed), Q = 1 (dotted) and 1 LT (grey vertical line). Logarithmic vertical axes. Bands: 95 % interval at each horizon separately.

The figure shows the ratio at every horizon, not only at 1 LT. In Lorenz-63 the hybrid is far worse at very short horizons (Q about 26 at the first step) and still above the margin at 4 LT. In Rössler and Chua, Q falls below 1 later in the forecast: from about 3.2 LT in Rössler and, by the stored values, from step 67 (about 2.2 LT) in Chua. The hybrid therefore does better than NGRC at long horizons in those two systems, but the test was fixed in advance at 1 LT.

A further point matters for fairness. The hybrid uses the true equations of each system and NGRC does not. T5a compares two complete systems; it does not measure the value of the LPCs alone.

### T5b: diagnosing why a forecast fails

**The setup.** A forecast *fails* at a test state if its error grows past a tolerance fixed in advance (0.2 on the study's normalized error scale) within 1 LT. For each failed state the study tried two fixes: give CP a library ten times larger, and redo PLP's estimate of the hidden variables starting from 8 candidate states taken from CP's closest library matches. A fix *helps* if it lowers the error by at least 5 %. Each failed state then gets a *response category*:

| Category | Meaning |
|---|---|
| A | Only the CP fix helps |
| B | Only the PLP fix helps |
| C | Both help |
| D | Neither helps |

A *classifier* then predicts the category of each failed state. Two classifiers are compared: one that sees the four LPCs, and an *empirical* one that sees the raw recent measurements.

**The score.** For one category, let P be the share of states predicted to be in it that really are (precision), and R the share of states really in it that are predicted to be (recall). The *F1 score* is 2PR/(P + R); it runs from 0 to 1. The *macro-F1* is the mean of the F1 scores over the categories. The improvement is dF1 = macro-F1(LPC) − macro-F1(empirical). The study fixed a practical criterion in advance: the average dF1 must be at least 0.05.

**Example 3: the average improvement.**

**Problem.** The stored dF1 values are 0.0190 for Lorenz-63 and 0.0078 for Chua. Rössler is *not estimable*: too few failed states fell into any category to train a classifier (the minimum is 50 distinct states per category). Does the average meet the criterion?

**Solution.**

1. Average over the estimable systems: (0.0190 + 0.0078) / 2 = 0.0268 / 2 = 0.0134.
2. Compare with the criterion: 0.0134 < 0.05.
3. The stored reading is "does not meet".

**Check.** The lower 95 % bound of the average is 0.0027, above zero. So the LPC classifier is probably better than the empirical one, but by about a quarter of the amount the study decided would matter in practice.

**Takeaway.** "Better than zero" and "better by a useful amount" are different questions; the criterion asks the second.

One more limitation. Before the held-out run, each fix had to pass a check that it really works: at least 10 % of failed states improved by at least 5 %. No version of the PLP fix passed. Categories B and C need the PLP fix to help, so they are rare: only Lorenz-63 has enough states in all four categories, and Chua keeps only A and D.

### T5d: do explanations match the measured effects?

A *Shapley value* splits a model's output among its inputs by averaging each input's effect over all orders in which the inputs could be added. Here it says how much each of the four LPCs contributed to the hybrid's chosen weight at each state. A *rank correlation* compares two orderings of the same items: 1 means the same order, 0 no relation, −1 the reverse order. Two properties were tested:

- **Faithful:** the sizes of the Shapley values should rank the LPCs in the same order as their measured effects, and replacing the top-ranked LPC (by the value at a similar state) should change the response more than replacing the lowest-ranked one. This held on all three systems (fidelity, a rank correlation, 0.885, 0.642 and 0.863; at least 0.5 was required).
- **Stable:** the ranking of the four LPCs should be similar from seed to seed (every pair of seeds at least 0.8 rank correlation). This failed on all three systems; the lowest pairs were 0.738, 0.632 and −0.258. The negative value for Chua means two seeds ranked the LPCs in roughly opposite orders.

So the explanations describe the hybrid well on each seed, but which condition matters most changes from seed to seed.

### T5e: choosing which forecasts to fix

Suppose you can afford to apply a fix to only 25 % of the states. A *policy* chooses which states and which fix. The study compared a policy that chooses using the LPCs with one that chooses using raw data, and with an ideal *oracle* policy that knows the answers.

| System | Error reduction, LPC policy | Error reduction, empirical policy | Stored reading |
|---|---|---|---|
| Lorenz-63 | 0.243 | 0.340 | empirical better |
| Rössler | 0.009 | 0.006 | LPC policy better |
| Chua | 0.083 | 0.101 | not resolved |
| Average | 0.111 | 0.149 | empirical better |

The reduction is the mean share of the error removed. The reading compares the two policies with a 95 % bound on the difference: "LPC policy better" if the difference is surely positive, "empirical better" if surely negative, "not resolved" otherwise. Both policies beat random choice: the average gain over random is 0.066 to 0.117 for the LPC policy and 0.100 to 0.155 for the empirical policy (95 % intervals). The LPC policy wins only on Rössler, where both reductions are below 1 %.

![Mean error reduction against the share of states fixed](figures/F8_reduction_budget.png)

**Figure 2.** Mean error reduction against the share of test cases fixed ("origins" on the axis: a test state with one noise draw), for the LPC, empirical, oracle and random policies.

### T5c: predicting how the best weight shifts

When conditions change, the best weight w\* shifts. A larger library makes CP better, so w\* should usually rise; more noise affects both forecasters. T5c asks whether a model using the LPCs can predict the *direction* of the shift (up or down) at each state, compared with an empirical model, a *constant* model that always guesses the most common direction, and an oracle model that sets the best reachable accuracy. Only states where w\* moves by at least 0.10 count. The reading "LPC higher" means that, on that seed, the 95 % interval for (LPC accuracy − empirical accuracy) lies above zero.

- **Library grows from 10,000 to 100,000:** the LPC model predicts the direction correctly 68.5 % to 72.5 % of the time (system means), against 54.1 % to 56.7 % for the empirical model. The stored reading is "LPC higher" on all five seeds in all three systems.
- **Noise doubles from 1 % to 2 %:** the LPC model is at 61.6 % to 64.8 %, and the stored readings are mostly "no difference shown".

This is the clearest result in favour of the LPCs: they carry real information about how the best blend changes when the library changes.

![Direction accuracy per model for the library and noise changes](figures/F9_substitute_direction_accuracy.png)

**Figure 3.** Direction accuracy at 1 LT per model (LPC, empirical, constant, oracle), for the library and noise changes; one point per seed.

### T5f: do the readings survive changes?

T5f reran the analyses of T5a, T5b, T5c and T5e under 10 to 15 variations each: other noise levels, library sizes and horizons, less training data, a new condition (2 % noise, with 200 new states allowed for refitting), training on two systems and testing on the third, and the hyperchaotic system. A *guard* is an automatic quality check that marks a result as unreliable instead of reading it, for example when too few states are available or when the labels are too noisy to trust. For each variation and seed it compares the result with the same seed's base result and gives one of seven labels.

The label depends on whether each result is *clear*, meaning its 95 % interval excludes "no effect":

| Base result | Variation result | Label |
|---|---|---|
| clear | clear, same sign | persists |
| clear | clear, opposite sign | reversed |
| clear | not clear, same sign | attenuated |
| clear | not clear, opposite sign | attenuated (sign change) |
| not clear | clear | appears |
| not clear | not clear | none in either |
| a quality guard fired on either | any | undetermined |

**Example 4: labelling one entry.** (The intervals here are made up for illustration.)

**Problem.** On one seed the base effect is 0.30 with interval [0.10, 0.50]. Under a variation it is 0.12 with interval [−0.05, 0.29]. No guard fired. Which label applies?

**Solution.**

1. The base interval [0.10, 0.50] excludes 0, so the base is clear and positive.
2. The variation interval [−0.05, 0.29] contains 0, so the variation is not clear. Its estimate, 0.12, is positive: the same sign.
3. Clear base, unclear variation with the same sign: **attenuated**.

**Check.** If the variation interval had been [0.02, 0.22], both would be clear with the same sign and the label would be "persists".

**The stored counts**, summed over variations, seeds and *system pairs* (the system a model was trained on and the system it was tested on; usually the same):

| Test | Entries | Most common labels |
|---|---|---|
| T5a | 165 | persists 81, appears 27, reversed 19 |
| T5b | 280 | undetermined 125, none in either 111, appears 42 |
| T5c | 405 | undetermined 143, none in either 112, appears 97 |
| T5e | 220 | none in either 94, persists 48, attenuated 27 |

The T5a comparison with NGRC mostly holds up under the changes. The T5b and T5c results are mostly undetermined (a guard fired, usually label noise or too few states) or not clear in either condition, so T5f gives no support for reading them as robust.

## 6. What went wrong, and how it was handled

A careful study records its problems. The full list has 18 numbered *deviations* (departures from the written plan) in the [technical report](../../agent/notes/rq5/report.md). Three are worth knowing:

- **The T5f run crashed once.** One case (Rössler at 0.5 % noise) had no failed states at all, and the code tried to take the maximum of an empty list. The fix returns zero counts for an empty input and changes nothing else. The owner approved it, it was recorded, and T5f was restarted once. Before and after the restart, a fingerprint of every one of the 1,066 earlier output files was taken. The fingerprint (a SHA-256 hash) is a 64-character code computed from a file's bytes; changing any byte changes it. All fingerprints were identical, so no earlier output file changed.
- **The PLP fix was never validated.** No version of it improved enough failed states. This weakens T5b, T5d and T5e on the PLP side.
- **Rössler could not be scored in T5b.** It had too few failed states per category, so the T5b average covers two systems.

No threshold, margin or rule was changed after any held-out result was seen.

## 7. What the results mean

In plain terms, on these development seeds:

1. At the pre-set horizon of 1 LT, the A5 hybrid has the larger error in every system, and in no system do the data show it within 20 % of NGRC.
2. The LPCs help diagnose failures a little, but not by the amount fixed in advance as useful.
3. Explanations of the hybrid are faithful but change from seed to seed.
4. Using LPCs to choose fixes does not beat using raw data.
5. The LPCs do predict how the best blend shifts when the library grows, consistently.
6. Under changed setups, the comparison with NGRC mostly holds; the diagnosis and shift readings mostly cannot be decided.

**Misconception: "The hypotheses read false, so the LPC idea is disproved."** This is wrong for two reasons. First, these are development results with provisional thresholds, not a formal test. Second, a reading of false means the evidence did not meet a pre-set bar; it is not evidence that the effect is zero. T5b, for example, found a small positive effect whose lower bound is above zero.

**Misconception: "The hybrid lost to NGRC, so the LPCs are useless."** T5a compares complete forecasters, not the LPCs alone. T5c, which isolates what the LPCs know, gives the most favourable result.

## 8. Check your understanding

1. A system has Q = 0.95 and U95 = 1.31. What is the T5a reading, and why?
2. Why are the held-out seeds run only once?
3. True or false: a T5f label of "none in either" means the variation destroyed the base effect. Give the reason.
4. In T5b, the lower 95 % bound of dF1 is above zero, yet the reading is "does not meet". Explain.

## Solutions

1. "U95 not below 1.20". The point estimate says the hybrid is slightly better than NGRC, but the upper bound 1.31 is above the margin, so the data cannot rule out that it is more than 20 % worse.
2. Running them again and choosing the run you like would let the result influence the analysis. One run, with the code frozen in advance, prevents that.
3. False. "None in either" means the base result was already not clear, so there was no clear effect to destroy.
4. The bound above zero says the improvement is probably real. The criterion asks for an average of at least 0.05, and the observed average is 0.0134.

## Reproducing and checking the numbers

- The summary files behind every number on this page are in [data/](data/), with their SHA-256 fingerprints in `data/SHA256SUMS`. For example, Example 1's values are in `data/t5a_analysis.json` under `chua.q`, and the T5f counts are in `data/persistence_analysis.json` under `counts`.
- The full outputs (about 1,000 files) stay on the study workstation under `runs/dev/rq5/`; the freeze record `docs/agent/notes/rq5/rq5-frozen-2.json` lists their fingerprints.
- The code is frozen at git tags `rq5-freeze` (all stages) and `rq5-freeze-2` (the T5f restart). The single entry point is `tools/rq5_heldout.py`.
- The held-out seeds DEV-10 to DEV-14 are now marked used and are not run again.

## Glossary of terms

| Term | Definition | First use |
|---|---|---|
| A5 hybrid | The study's forecaster: blends CP and PLP with a weight set from the four LPCs | [Local predictability conditions](#local-predictability-conditions) |
| blend, weight w | forecast = w × CP + (1 − w) × PLP; w\* is the best weight for one state | [The blend and its weight](#the-blend-and-its-weight) |
| bootstrap, U95 | Resampling the test cases to measure uncertainty; U95 is the 95th percentile of the resampled values | [The rule](#the-rule) |
| chaotic | A system in which small differences grow roughly exponentially | [Chaotic systems](#chaotic-systems) |
| classifier | A model that assigns each case to one of several categories | [T5b](#t5b-diagnosing-why-a-forecast-fails) |
| clear | A result whose 95 % interval excludes "no effect" | [T5f](#t5f-do-the-readings-survive-changes) |
| confirmatory test | A formal test run once on secret seeds; none is reported here | [Why "development"](#why-development-and-not-confirmed) |
| constant model | A model that always predicts the most common answer | [T5c](#t5c-predicting-how-the-best-weight-shifts) |
| CP | Context parroting: forecasts by copying what followed the closest past match | [Two ways to forecast](#two-ways-to-forecast) |
| deviation | A recorded departure from the written plan | [Section 6](#6-what-went-wrong-and-how-it-was-handled) |
| dF1, macro-F1, F1 | Classification scores; dF1 is the LPC classifier's macro-F1 minus the empirical one's | [T5b](#t5b-diagnosing-why-a-forecast-fails) |
| empirical model | A comparison model that uses the raw recent measurements instead of the LPCs | [T5b](#t5b-diagnosing-why-a-forecast-fails) |
| failed state | A test state where the forecast's error leaves the tolerance within 1 LT | [T5b](#t5b-diagnosing-why-a-forecast-fails) |
| freeze | Fixing code, tests and thresholds before results exist, checked by software | [Seeds and the freeze](#seeds-and-the-freeze) |
| guard | An automatic quality check that marks a result unreliable instead of reading it | [T5f](#t5f-do-the-readings-survive-changes) |
| held-out seeds | DEV-10 to DEV-14, used once after the freeze | [Seeds and the freeze](#seeds-and-the-freeze) |
| Holm method | An adjustment for testing two hypotheses together | [Section 5](#5-the-six-tests-and-what-they-found) |
| horizon | How far ahead a forecast predicts | [What the forecaster can see](#what-the-forecaster-can-see) |
| hypothesis test | A decision rule, fixed before the data, that turns a result into "holds" or "does not hold" | [Why "development"](#why-development-and-not-confirmed) |
| library | CP's store of past measurements | [Two ways to forecast](#two-ways-to-forecast) |
| LPC | Local predictability condition: R, O, I or N | [Local predictability conditions](#local-predictability-conditions) |
| Lyapunov exponent, Lyapunov time (LT) | λ, the growth rate of small errors; 1 LT = 1/λ = 30 steps here | [Chaotic systems](#chaotic-systems) |
| margin | The fixed value 1.20 that U95 must be below in T5a | [The rule](#the-rule) |
| NGRC | Next-generation reservoir computing: regression on products of recent measurements | [The comparison method](#the-comparison-method-ngrc) |
| NMSE | Mean squared error divided by the variance of the clean signal | [The error measure](#the-error-measure) |
| noise | Random measurement error, stated as a share of the signal's standard deviation | [What the forecaster can see](#what-the-forecaster-can-see) |
| not estimable | A system or reading without enough data for a fixed minimum (for example 50 distinct states per category); shown, not dropped | [T5b](#t5b-diagnosing-why-a-forecast-fails) |
| oracle | An ideal reference that uses information unavailable in practice | [T5e](#t5e-choosing-which-forecasts-to-fix) |
| PLP | Physics-based latent propagation: estimates the hidden state and solves the equations | [Two ways to forecast](#two-ways-to-forecast) |
| policy | A rule that chooses which states to fix and with which fix | [T5e](#t5e-choosing-which-forecasts-to-fix) |
| Q | NMSE(A5) / NMSE(NGRC) at 1 LT | [The error measure](#the-error-measure) |
| rank correlation | Agreement of two orderings: 1 same order, −1 reverse | [T5d](#t5d-do-explanations-match-the-measured-effects) |
| response category | A, B, C or D: which fix helps a failed state | [T5b](#t5b-diagnosing-why-a-forecast-fails) |
| seed | The starting value of the random-number generator | [Seeds and the freeze](#seeds-and-the-freeze) |
| Shapley value | A fair split of a model's output among its inputs | [T5d](#t5d-do-explanations-match-the-measured-effects) |
| signal | The true, noise-free values of the measured variable | [What the forecaster can see](#what-the-forecaster-can-see) |
| state | The numbers that fix a system's future, here (x, y, z) | [Chaotic systems](#chaotic-systems) |
| step | One small, equal time increment of the computer solution | [Measuring time](#measuring-time-in-lyapunov-times) |
| stored value | A number written by the frozen code to its output files | [The error measure](#the-error-measure) |
| system pair | The system a model was trained on and the system it was tested on | [T5f](#t5f-do-the-readings-survive-changes) |
| threshold | A fixed number a result must pass | [Seeds and the freeze](#seeds-and-the-freeze) |
| training data | Separate simulated data used to fit a rule or model before testing | [Local predictability conditions](#local-predictability-conditions) |
| variance | The square of the standard deviation | [The error measure](#the-error-measure) |
