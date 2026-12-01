# Can local predictability conditions guide a chaotic forecast?

This page explains the RQ5 experiments of the LPC study, a science-fair project in mathematics, and what they found. The study asks whether four simple measurements, taken at each moment, can tell a forecaster how much to trust each of two very different prediction methods when the system being predicted is chaotic. The short version: on these development runs, the combined forecaster did not beat a standard data-driven method, the measurements helped only a little with most tasks, and the clearest benefit appeared when predicting how the best mix of the two methods shifts as more past data becomes available.

## Forecasting a chaotic system

Some systems follow exact equations and still cannot be predicted far ahead. The best-known example is the Lorenz-63 system, three coupled differential equations first written as a simple model of air convection:

dx/dt = 10 (y − x),  dy/dt = x (28 − z) − y,  dz/dt = x y − (8/3) z.

The three numbers (x, y, z) at one moment make up the state of the system, and the state fixes everything that follows. Start two copies at states that differ by one part in a million and their difference grows roughly like e^(λt), where λ is a positive constant of the system, until the two copies have nothing in common. Systems that behave this way are called chaotic, and λ is the largest Lyapunov exponent. The study uses three such systems with known equations, Lorenz-63, Rössler and Chua's circuit (an electronic circuit), and in some tests a harder fourth one, hyperchaotic Rössler, in which small differences grow in two independent directions instead of one.

Because errors grow like e^(λt), the natural clock for a forecast is 1/λ, the time over which an error grows by a factor e ≈ 2.72. This is one Lyapunov time (LT). The equations are solved in small equal time increments, and the study chose the increment for each system so that 1 LT is always 30 steps. A forecast of a chaotic system is useful for a few Lyapunov times at most.

The forecaster never sees the full state. It sees one variable (for Lorenz-63, x), and that measurement is noisy. Noise is stated as a fraction of the standard deviation of the true signal, so "1 % noise" means random errors whose standard deviation is 1 % of the signal's. Forecast errors are always measured against the true, noise-free values. The horizon of a forecast is how far ahead it predicts.

## The forecasters

The study blends two forecasters that work in opposite ways.

Context parroting (CP) is an analog method. It keeps a library of past measurements; "library 10,000" means 10,000 past moments. To forecast, it takes the last few measurements, finds the past moment whose preceding measurements are closest to them, and copies what happened next. It needs no equations. It fails when nothing in the library is a close match.

Physics-based latent propagation (PLP) uses the known equations. Only one variable is measured, so PLP first estimates the hidden ones (for Lorenz-63, y and z) from the recent measurements, then solves the equations forward. It fails when that estimate is poor, because chaos then amplifies the error quickly.

A blend combines the two as w × (CP forecast) + (1 − w) × (PLP forecast), with a weight w between 0 and 1. The best weight at a given state, written w\*, is the one that gives the smallest error there. It can only be computed in a simulation, where the true future is known, so it serves as a reference rather than a usable forecaster.

The study's idea is that four numbers, computed from the measurements at each state, can indicate how much to trust each method. These are the local predictability conditions (LPCs): recurrence R, how close the nearest past match in CP's library is; observability O, how well PLP can estimate the hidden state; instability I, how fast small errors grow near the current state; and noise sensitivity N, how far CP's chosen match moves when the measurements are redrawn with fresh noise. The study's practical forecaster, called A5, computes the four LPCs at each state and sets w from them, using a rule fitted beforehand on separate training data.

To judge A5, the study compares it with next-generation reservoir computing (NGRC), a standard data-driven method. NGRC takes the recent measurements, forms products of them such as x(t)·x(t−5), and fits a linear regression from those features to the next value. It uses no equations and is a strong benchmark for chaotic forecasting.

## How the experiments were run

Every simulation draws random numbers, for the noise and for the choice of test states. A seed is the starting value of the random-number generator, so one seed fixes one complete, repeatable set of draws. The study names its seeds DEV-1, DEV-2, and so on.

The work followed a strict order so that no result could shape the rules used to judge it. All methods were built and tuned on seeds DEV-1 to DEV-4. The code, the tests and every threshold were then fixed on 2026-11-15 and 2026-11-17, before any test result existed; after this freeze the project's software refuses to run analysis code that differs from the recorded version. Finally the frozen code ran once on five fresh seeds, DEV-10 to DEV-14, which had never been used.

These are development seeds. The study's formal confirmatory tests run once on secret seeds drawn by its owner, and none of those was used here. The thresholds are also provisional. Every number below therefore carries the label "DEVELOPMENT (DEV-10 to DEV-14): exploratory, not a hypothesis test; provisional thresholds". The results are a careful rehearsal of what a confirmatory test would probably find, not a confirmed finding.

## Comparing A5 with NGRC

The error measure is the normalized mean squared error (NMSE): the mean of the squared forecast errors divided by the variance of the signal. A perfect forecast scores 0. A forecast that always guesses the signal's mean scores 1, because its mean squared error is the variance by definition.

The comparison uses the ratio Q = NMSE(A5) / NMSE(NGRC) at 1 LT, 1 % noise and a library of 10,000, with each NMSE averaged over all test cases of the five seeds (4,000 test states per seed, each with 4 noise draws). Q below 1 means A5 has the smaller error.

Before any data existed, the study set a margin of 1.20: A5 counts as competitive on a system only if the data show, with 95 % confidence, that Q is below 1.20, meaning A5 is at most 20 % worse than NGRC. The confidence comes from a bootstrap, which imitates repeating the experiment. It redraws the test cases at random with replacement, recomputes Q, and repeats this 10,000 times. Neighboring test cases are similar, so they are redrawn in blocks of 5, and each seed's cases are redrawn only from that seed. The 95th percentile of the recomputed values, U95, is the upper bound. The rule is that A5 is competitive if U95 is below 1.20.

Chua's circuit shows why the rule uses the bound and not Q itself. There Q = 1.126, so A5's error is only 12.6 % above NGRC's and the point estimate sits inside the margin. But U95 = 2.101, well above 1.20, so the rule is not met. The five seeds explain the gap: their separate values of Q are 1.639, 1.897, 2.254, 1.353 and 0.455. One seed pulls the pooled value down, and the other four sit above the margin. A point estimate inside the margin can be luck; the rule asks for the whole plausible range to be inside it.

Rössler fails the same rule for a different reason. Its Q is 1.974 with U95 = 2.061, and all five seeds lie between 1.746 and 2.167. A5 is about twice as bad as NGRC there, and the narrow bound leaves no doubt. Lorenz-63 is worse still: Q = 2.516 and U95 = 3.648.

![Error ratio Q against forecast horizon for the three systems](figures/F2_q_horizon.png)

**Figure 1.** Error ratio Q against horizon, with the 1.20 margin (dashed), Q = 1 (dotted) and 1 LT (gray vertical line). Logarithmic vertical axes; bands are 95 % intervals at each horizon.

The figure shows Q at every horizon, not only at 1 LT. In Lorenz-63, A5 is far worse at very short horizons (Q is about 26 at the first step) and still above the margin at 4 LT. In Rössler and Chua, Q drops below 1 later in the forecast, from about 3.2 LT in Rössler and from step 67 (about 2.2 LT) in Chua, so A5 does better than NGRC at long horizons in those two systems. The test was fixed in advance at 1 LT, however. Note also that A5 uses the true equations and NGRC does not, so this comparison is between two complete forecasters. It does not measure what the LPCs contribute on their own.

## The six tests

The campaign's protocol defines six tests, T5a to T5f. Two of them carry formal hypotheses: H5a, that A5 is competitive with NGRC on all three systems (the rule above, test T5a), and H5b, that the LPCs improve the diagnosis of forecast failures by a practically useful amount (test T5b). Testing two hypotheses doubles the chance of a false alarm unless the rules are tightened, so the two were judged together with the Holm method, which applies a stricter level (97.5 % instead of 95 %) to the hypothesis with the stronger evidence. Neither hypothesis holds.

### T5b: diagnosing why a forecast fails

A forecast fails at a test state if its error grows past a fixed tolerance (0.2 on the study's normalized scale) within 1 LT. For each failed state the study tried two fixes: giving CP a library ten times larger, and redoing PLP's estimate of the hidden variables from 8 starting points taken from CP's closest library matches. A fix helps if it lowers the error by at least 5 %. Each failed state then falls into one of four categories: A if only the CP fix helps, B if only the PLP fix helps, C if both help and D if neither does.

Two classifiers then predict the category of each failed state, one from the four LPCs and one from the raw recent measurements (the empirical classifier). Each is scored by macro-F1, the mean over categories of the F1 score. For one category, if P is the share of states predicted to be in it that really are, and R the share of states really in it that are predicted to be, then F1 = 2PR/(P + R). The improvement dF1 is the LPC classifier's macro-F1 minus the empirical one's, and the study required an average dF1 of at least 0.05.

The stored values are dF1 = 0.0190 for Lorenz-63 and 0.0078 for Chua. Rössler could not be scored: too few of its failed states fell into any category to train a classifier (the minimum is 50 distinct states per category). The average over the two scored systems is (0.0190 + 0.0078) / 2 = 0.0134, below 0.05, so the reading is "does not meet". The lower 95 % bound of the average is 0.0027, above zero, so the LPC classifier is probably better, but by about a quarter of the amount the study had decided would matter in practice.

The PLP fix weakens this test. Before the held-out run, each fix had to show that it really works, with at least 10 % of failed states improved by at least 5 %, and no version of the PLP fix did. Categories B and C require the PLP fix to help, so they are rare: only Lorenz-63 has enough states in all four, and Chua keeps only A and D.

### T5d: do explanations match the measured effects?

A Shapley value divides a model's output among its inputs by averaging each input's effect over every order in which the inputs could be added. Here it says how much each LPC contributed to A5's chosen weight at each state. The test asked two things. First, are the explanations faithful: do the Shapley values rank the LPCs in the same order as their measured effects? Measured by a rank correlation (1 for the same order, −1 for the reverse), they are, on all three systems: 0.885, 0.642 and 0.863, against a required 0.5. Second, are they stable: do different seeds rank the LPCs alike, with every pair of seeds at a rank correlation of at least 0.8? They are not. The lowest pairs were 0.738 for Lorenz-63, 0.632 for Rössler and −0.258 for Chua, where two seeds ranked the conditions in roughly opposite orders. The explanations describe A5 well on each seed, but which condition matters most changes from seed to seed.

### T5e: choosing which forecasts to fix

Suppose a fix can be applied to only 25 % of the states. A policy chooses which states and which fix. The study compared a policy that chooses from the LPCs with one that chooses from the raw data, measuring the mean share of the error removed:

| System | LPC policy | Empirical policy | Stored reading |
|---|---|---|---|
| Lorenz-63 | 0.243 | 0.340 | empirical better |
| Rössler | 0.009 | 0.006 | LPC policy better |
| Chua | 0.083 | 0.101 | not resolved |
| Average | 0.111 | 0.149 | empirical better |

A reading names a winner only when the 95 % bound on the difference excludes zero; otherwise it is "not resolved". Both policies beat random choice, by 0.066 to 0.117 for the LPC policy and 0.100 to 0.155 for the empirical one (95 % intervals of the average gain). The LPC policy wins only on Rössler, where both reductions are below 1 %.

![Mean error reduction against the share of states fixed](figures/F8_reduction_budget.png)

**Figure 2.** Mean error reduction against the share of test cases fixed ("origins": a test state with one noise draw), for the LPC, empirical, ideal and random policies.

### T5c: predicting how the best weight shifts

When conditions change, the best weight w\* shifts. A larger library makes CP better, so w\* usually rises; more noise affects both methods. T5c asked whether a model given the LPCs can predict the direction of the shift (up or down) at states where w\* moves by at least 0.10. It was compared with an empirical model, a constant model that always guesses the more common direction, and an ideal model that marks the best reachable accuracy. A seed reads "LPC higher" when the 95 % interval for the LPC model's accuracy minus the empirical model's lies above zero.

When the library grows from 10,000 to 100,000, the LPC model gets the direction right 68.5 % to 72.5 % of the time (means per system), against 54.1 % to 56.7 % for the empirical model, and the reading is "LPC higher" on all five seeds in all three systems. When the noise doubles from 1 % to 2 %, the LPC model reaches 61.6 % to 64.8 % and the readings are mostly "no difference shown". This is the strongest result in favor of the LPCs: they carry real information about how the best blend changes with the size of the library.

![Direction accuracy per model for the library and noise changes](figures/F9_substitute_direction_accuracy.png)

**Figure 3.** Direction accuracy at 1 LT per model (LPC, empirical, constant, ideal), for the library and noise changes; one point per seed.

### T5f: do the readings survive changes?

T5f reran the analyses of T5a, T5b, T5c and T5e under 10 to 15 variations each: other noise levels, library sizes and horizons, less training data, a new condition (2 % noise, with 200 new states allowed for refitting), training on two systems and testing on the third, and the hyperchaotic system. For each variation and seed it compared the result with the same seed's base result. A result is clear when its 95 % interval excludes "no effect", and the comparison gets a label from that. A clear base effect that stays clear with the same sign "persists"; one that stays clear with the opposite sign is "reversed"; one that becomes unclear is "attenuated" (or "attenuated (sign change)" if the estimate also flips). An unclear base that becomes clear "appears", and two unclear results give "none in either". When an automatic quality check fires on either result, for example because too few states were available or the labels were too noisy, the label is "undetermined".

For instance, a base effect of 0.30 with interval [0.10, 0.50] is clear. If a variation gives 0.12 with interval [−0.05, 0.29], the variation is not clear but keeps the sign, so the label is "attenuated". (These intervals are made up for illustration.)

Summed over variations, seeds and system pairs, T5a has 81 of 165 entries that persist. T5b has 236 of 280 entries undetermined or none in either, T5c has 255 of 405, and T5e has 48 of 220 that persist and 94 with none in either. The comparison with NGRC mostly holds up under the changes. The T5b and T5c results mostly cannot be decided, so T5f gives no support for treating them as robust.

## What went wrong and how it was handled

The technical report lists 18 deviations from the written plan. Three matter most here.

The T5f run crashed once. One case, Rössler at 0.5 % noise, had no failed states at all, and the code tried to take the maximum of an empty list. The fix returns zero counts for an empty input and changes nothing else. The owner approved it, it was recorded, and T5f was restarted once. Before and after the restart, a SHA-256 fingerprint was taken of each of the 1,066 earlier output files; changing any byte of a file changes its fingerprint. All 1,066 were identical, so no earlier result changed.

The PLP fix was never validated, which weakens the PLP side of T5b, T5d and T5e. And Rössler could not be scored in T5b, so the T5b average covers only two systems.

No threshold, margin or rule was changed after any held-out result was seen.

## What the results mean

On these development seeds, A5 has a larger error than NGRC at the pre-set horizon of 1 LT in every system, and in no system do the data show it within 20 %. The LPCs improve failure diagnosis a little, but not by the amount fixed in advance as useful. Explanations of A5 are faithful but change from seed to seed. Choosing fixes from the LPCs does not beat choosing from raw data. The LPCs do predict, consistently, how the best blend shifts when the library grows. Under changed setups the comparison with NGRC mostly holds, while the diagnosis and shift readings mostly cannot be decided.

Two readings of this would go too far. That neither hypothesis holds does not disprove the LPC idea: these are development results with provisional thresholds, and "does not hold" means the evidence did not reach a bar set in advance, not that the effect is zero. T5b in fact found a small positive effect whose lower bound is above zero. Nor does A5's loss to NGRC show that the LPCs are useless, because T5a compares complete forecasters. T5c, which isolates what the LPCs know, gives the most favorable result.

## Checking the numbers

The summary files behind every number on this page are in [data/](data/), with their SHA-256 fingerprints in `data/SHA256SUMS`. The Chua values above, for example, are in `data/t5a_analysis.json` under `chua.q`, and the T5f counts are in `data/persistence_analysis.json` under `counts`. The full outputs, about 1,000 files, stay on the study workstation under `runs/dev/rq5/`, and the freeze record `docs/agent/notes/rq5/rq5-frozen-2.json` lists their fingerprints. The code is frozen at git tags `rq5-freeze` (all stages) and `rq5-freeze-2` (the T5f restart), with the single entry point `tools/rq5_heldout.py`. The held-out seeds are now marked used and will not be run again. All tables, sources and deviations are in the [technical report](../../agent/notes/rq5/report.md).

## Glossary

### Terms

| Term | Meaning |
|---|---|
| A5 | The study's forecaster: blends CP and PLP with a weight set from the four LPCs |
| blend | w × (CP forecast) + (1 − w) × (PLP forecast) |
| bootstrap | Redrawing the test cases at random with replacement to measure how much a result could vary |
| chaotic | Describes a system in which small differences grow roughly exponentially |
| clear | A result whose 95 % interval excludes "no effect" |
| confirmatory test | A formal test run once on secret seeds; none is reported here |
| CP | Context parroting: forecasts by copying what followed the closest past match in the library |
| deviation | A recorded departure from the written plan |
| empirical classifier, model or policy | A comparison method that uses the raw recent measurements instead of the LPCs |
| failed state | A test state where the forecast error passes the tolerance within 1 LT |
| freeze | Fixing code, tests and thresholds before any result exists, enforced by software |
| held-out seeds | DEV-10 to DEV-14, each run once after the freeze |
| Holm method | A rule for judging two hypotheses together without doubling the false-alarm chance |
| horizon | How far ahead a forecast predicts |
| library | CP's record of past measurements |
| LPC | Local predictability condition: R, O, I or N |
| macro-F1 | The mean of the F1 scores over the categories |
| margin | The value 1.20 that U95 must be below in T5a |
| NGRC | Next-generation reservoir computing: regression on products of recent measurements |
| NMSE | Mean squared forecast error divided by the variance of the signal |
| noise | Random measurement error, stated as a share of the signal's standard deviation |
| not estimable | Without enough data for a fixed minimum (for example 50 distinct states per category); shown, not dropped |
| origin | A test state with one noise draw |
| PLP | Physics-based latent propagation: estimates the hidden variables and solves the equations forward |
| policy | A rule that chooses which states to fix and with which fix |
| response category | A (only the CP fix helps), B (only the PLP fix), C (both) or D (neither) |
| seed | The starting value of the random-number generator |
| Shapley value | An input's share of a model's output, averaged over every order of adding the inputs |
| signal | The true, noise-free values of the measured variable |
| state | The numbers that fix a system's future, for Lorenz-63 (x, y, z) |
| step | One equal time increment of the computer solution; 30 steps = 1 LT |
| system pair | The system a model was trained on and the system it was tested on |

### Symbols

| Symbol | Meaning |
|---|---|
| λ | Largest Lyapunov exponent: the average exponential growth rate of small differences |
| LT | Lyapunov time, 1/λ; 30 steps in every system here |
| w, w\* | Blend weight on CP; the best weight at one state |
| R, O, I, N | The four LPCs: recurrence, observability, instability, noise sensitivity |
| Q | NMSE(A5) / NMSE(NGRC) at 1 LT, 1 % noise, library 10,000 |
| U95 | Upper 95 % bootstrap bound of Q |
| P, R (in F1) | Precision and recall of one category |
| F1 | 2PR/(P + R) |
| dF1 | Macro-F1 of the LPC classifier minus macro-F1 of the empirical classifier |
| H5a, H5b | The two formal hypotheses: A5 competitive with NGRC; LPCs improve failure diagnosis by at least 0.05 |
| DEV-n | Development seed number n |
