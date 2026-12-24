# Technical lessons from the development work

<!-- techlint: ste flavored -->
<!-- techlint: glossary glossary.md -->

This guide collects what the team learned about the systems, the mathematics, the numerical methods and the statistics. Each section names the original notes. All numbers here come from theory, from published sources, from synthetic data or from *development seeds* (`DEV-n`), which are random seeds used for exploration. None of them is a test of a hypothesis, and none may be set beside a sealed result. Terms are defined at first use and in the [Glossary of terms](glossary.md#glossary-of-terms) and the [Glossary of symbols](glossary.md#glossary-of-symbols).

## The mathematics behind the blend

The study blends two forecasts. *Context parroting (CP)* copies what followed the most similar moment in the past. *Physics-based latent-state propagation (PLP)* estimates the hidden state and integrates the equations. The blend is

forecast = w × (CP forecast) + (1 − w) × (PLP forecast),

where w is the *weight on CP*, a number from 0 to 1.

Three theorems support the design. In October 2026, an independent check derived each algebraic step again, with symbolic algebra and with exact fractions. It found no wrong theorem. It found places where the text needed one more condition:

| Theorem | What it says | Condition that the text did not state |
|---|---|---|
| P1 (optimal weight) | The mean squared error of the blend is a parabola in w, so one formula gives the best weight | A stated lower limit on the curvature holds only if the average includes the noise of the library |
| P1 (limit on the gain) | If the two errors do not cancel, a blend can extend the forecast only by a limited time | The errors must not cancel at any horizon, and the weight must not depend on the noise draw |
| P2 (stability of the analog search) | Small noise does not change which past moment is nearest, if the second nearest is far enough away | None. But the limit is loose: 3 to 5 times larger than the measured effect |
| P3 (cost of groups) | One weight for each group of states costs a calculable extra error | None that affects the study |

Two consequences are useful for a new application of the method:

- **Blending helps most when the two errors have opposite signs.** If both forecasters err in the same direction, the best weight is often 0 or 1.
- **The simple formula for the weight is an approximation.** It uses only the two starting errors. It leaves out the noise that CP copies from its library, and it assumes that both errors grow in the same way.

Sources: [other attractors and soundness of the theorems](notes/2026-10-19-math-other-attractors.md), [check of the proofs](notes/2026-10-21-math-theory-verification.md), [checks on stored data](notes/2026-10-21-theory-dump-checks.md), [detailed proofs](notes/theorem_checks/theorem_proofs_detailed.md).

### Which coefficients of the closed formula matter

Rule A4 estimates the two starting errors with four fitted coefficients: a and b for CP, and a′ and b′ for PLP. The team set one coefficient at a time to zero, on development data:

- Without a, the error became about 3 to 10 times larger in five of six cases. The sixth case was not clear.
- Without a′, the error grew by 5% to 9% in three of six cases, with no clear change in the others.
- Without b or b′, almost nothing changed. The fit had already set b almost to zero, so this does not test the idea behind b.

Source: [ablation of the A4 coefficients](notes/2026-10-25-a4-coefficient-ablation-stage1.md).

## Measuring chaos

The *Lyapunov exponent* (λ) is the mean rate at which two almost equal states separate. Its inverse is the *Lyapunov time (LT)*, the natural clock of a chaotic system. The study divides 1 LT into 30 steps, so an error in λ changes the time unit of every result.

The team compared its exponents with published values:

| System | Exponent of the study (per unit time) | Published value | Difference |
|---|---|---|---|
| Lorenz-63 | 0.9055 | 0.9056 | Less than 0.1% |
| Rössler | 0.0719 | 0.0714 and 0.0706 | 0.8% and 1.9% |
| Chua | 0.4311 | None found for these parameters | Not checked against a source |

For Chua, the team wrote a second program that shares no code with the first, and it gave the same value within its error. The program also gave 0.33 for a classical set of parameters, which agrees with a paper and a 1984 memorandum.

The *Dysts* collection lists 1.23 for the largest exponent of Chua, about three times the value of the study. The team excluded different equations, parameters, time units, attractors and settings as causes. The collection's own full list of exponents gives 0.46 for the same system, which is near the value of the study. The cause of the entry 1.23 is not known.

Three practical lessons follow:

- **A diverging orbit can give a normal-looking exponent.** Some Chua starts escape to infinity, and the calculation still returned a positive number. Always check that the orbit stays bounded.
- **The exponent converges slowly.** The extension systems needed 10 to 40 times more steps than the default.
- **A published number needs its context.** Check the parameters, the unit of time and the method before you compare.

Sources: [published exponents](notes/2026-10-10-research-lyapunov.md), [the Chua difference](notes/2026-10-23-math-chua-attribution.md), [the Dysts script](notes/2026-10-23-researcher-dysts-lyapunov-script.md).

## Integrating the equations

The study uses the fourth-order Runge–Kutta method (RK4). If you halve the step, its error falls by a factor of about 16, but only for smooth equations.

- **Corners reduce the accuracy.** The Chua circuit has a component whose slope changes suddenly at two points. RK4 loses its fourth order where the orbit crosses such a point.
- **Rare states control a check that takes a maximum.** Check V6 halves the step and takes the largest change over 20 states. A few states are much worse than the rest. Thus V6 fails on about 4.4% of random seeds for Chua, although the program is correct.
- **One good result says little about a random check.** An early plan said that a V6 failure had almost no chance, from the margin of one run. The margin itself changes from seed to seed.
- **Stability limits the step.** In the hyperchaotic Rössler system, rare excursions made one direction decay so fast that RK4 became unstable. The numbers went to infinity. This was a fault of the step, and not a property of the system. Half the step solved it.

Check V1 has a related problem. It compares the exact derivative with a *finite difference*, the change of a function over a small step. If the step crosses a corner, the finite difference mixes two slopes. This occurs on about 5% of the Chua seeds. The exact derivative is correct.

Sources: [mathematics of V6](notes/2026-10-13-v6-margin-mathematics.md), [V6 and V4 on development seeds](notes/2026-10-17-v6-v4-offline-check.md), [diagnosis of V1](notes/2026-10-27-chua-v1-diagnosis.md), [second specification note, section 11](notes/2026-10-20-math-extension-specs-2.md).

## The state estimator can settle on a wrong answer

PLP needs the hidden state. A neural network proposes a start, and then the *Levenberg–Marquardt (LM)* method improves it. LM is a step-by-step search for the state that fits the observations best, in the least-squares sense. The search walks downhill, so it can stop in a *local minimum*: a valley that is not the deepest.

| System | What happened on the development seed DEV-3 | Can it be fixed? |
|---|---|---|
| Lorenz-63 | 0.1% to 0.5% of the estimates were far from the truth | No fix was necessary |
| S2 (Lorenz-63 at 166.1) | 24% to 30% were far, in wrong valleys | Yes, with a second start |
| S4 (Hindmarsh–Rose) | 42% to 49% were far, in very narrow valleys | Yes, with a second start |
| S5 (Hyper-Jha) and S6 (Lorenz-96) | 16% to 21% were far | Yes, with a second start |
| S3 (Rössler observed through z) | The search was correct, but the noise was too large for the linear theory | Not without a new design |

The proposed fix starts LM from two points, the network and the nearest pair in the library, and keeps the better fit. More iterations do not help when the valley is wrong. System S3 fails for another reason. From 1% noise on, the errors of about half of its states are too large for a linear prediction, and a better search cannot change that.

The number of iterations also matters. The study uses 15. With 30 and 60 iterations, the remaining error was shown to be negligible for only 5 of 18 quantities on DEV-0. The study kept 15 as its definition of PLP and reports this limit.

Sources: [diagnosis of V7](notes/2026-10-25-v7-diagnosis.md), [plan of the iteration study](records/work/WU-0005.6-lm-doubling.md), [how its rule is read](notes/2026-10-14-math-wu0005-6-rule-r-reading.md).

## Statistics of a chaotic series

Neighboring states on an orbit resemble each other, so they are not independent samples. The study uses the *moving-block bootstrap*. It draws blocks of consecutive states with replacement, calculates the statistic for each new sample, and uses the spread as the interval.

- **Is a block of five states enough?** Yes, on the evidence of two development runs. Neighboring states depend on each other over a few states, and a block of five covers most of this. Blocks of 10 or 20 states changed the variance by only a few percent, within the noise. No full-size verdict changed.
- **The intervals are slightly too narrow.** In simulations, nominal 95% intervals contained the true value in 93.8% to 94.7% of cases with independent states. With moderate dependence, the share was 92.3% to 93.1%. The cause is the method, and not an error in the code.
- **Check that a test can pass.** Part of hypothesis H2a needs an interval inside the band from −0.1 to 0.1. The interval itself is about 0.2 wide, so it almost never fits. This was found by simulation, not by reading the formula.
- **Adding a useless variable can make a fitted model worse.** A criterion expected a gain of exactly zero. The fitted models showed a small loss, because each added variable adds noise to the fit.
- **Small groups give extreme p-values.** In the *log-rank test*, which compares how long two groups survive, one event in a tiny group can look overwhelming.
- **Equal values need a rule.** Sorting methods can put equal values in a different order on different processors. Use a stable sort. A rounded copy of the data can also create ties that the original data did not have.

Sources: [block length](notes/2026-10-17-math-block-length.md), [coverage simulations](notes/2026-10-11-math-wu0006.md), [power of H2a(ii)](notes/2026-10-21-def0022-proposal.md), [ties in a rank correlation](notes/2026-10-17-h1d-spearman-mismatch.md), [idea for a Bayesian analysis](notes/2026-10-19-future-bayesian-analysis.md).

## Making a result repeatable

A computer rounds each number to about 16 digits. The order of the operations changes the rounding. Thus the number of threads, the processor and the device can change the last digit. Chaos then amplifies it. A difference of 1 part in 10¹⁶ grows to 1 part in 10⁶ in about 23 LT, because the growth factor is e²³ ≈ 10¹⁰. After about 37 LT, the two orbits have nothing in common.

So two correct runs on two devices can never agree point by point over a long orbit. Compare statistics there, and demand exact agreement only on one device with fixed settings. The team found these causes of differences:

| Cause | Effect | What to do |
|---|---|---|
| Number of CPU threads | Last digit of the network results | Fix the number, and record it |
| Processor type | The linear-algebra library uses different code | Record the processor and the library |
| Last digit of λ on the GPU | A different step, thus a different orbit | Calculate λ one time, store it, and use the stored value |
| Network training on the GPU | Different weights in 1 of 5 repeat runs of phase J | Compare the conclusions, not the digits |
| Large random seeds | A library accepts seeds only below 2³² | Derive a smaller seed with a fixed rule |

The [lessons for the RQ5 code](../agent/notes/rq5/kb-lessons.md) give 12 more points, such as empty lists, overflow warnings and the order of sums.

Sources: [tiers for the comparison of runs](notes/2026-10-14-math-wu0003.md), [the platform effect](records/work/WU-0002.12-pilot-regression.md), [limiting the threads](notes/2026-10-11-research-xla-threads.md), [report on phase J, section 3](notes/2026-10-28-phase-j-confirmatory-report.md).

## Choosing the settings of the method

- **Delay between observations.** The delay comes from the first minimum of the *average mutual information (AMI)*, a measure of how much one value tells about a later one. For Lorenz-63 the code finds 5 steps, which agrees with a paper (4.9 steps). That minimum is shallow, and the same paper prefers a delay about three times longer.
- **Dimension of the attractor.** The study uses the Levina–Bickel estimate, which counts how fast the number of neighbors grows with distance. The paper averages over the points, and the code takes the median. This is a known difference.
- **Which systems to add.** Useful tests are systems that break one assumption: more dimensions, uneven growth, or a poor view of the state.

Sources: [delay](notes/2026-10-11-research-ami-delay.md), [dimension](notes/2026-10-10-research-levina-bickel.md), [candidate systems](notes/2026-10-19-math-other-attractors.md), [check of their parameters](notes/2026-10-25-extension-parameter-check.md).

For S4 and S5, the team could not get the original papers. The parameters agree with the Dysts collection, not with a first source.

## If you apply the method to a new problem

These points come from the lessons above:

1. Check that the orbit stays bounded. Then calculate λ one time and store it.
2. Check the state estimator on data with a known state. Count the estimates that are far away.
3. Give the estimator more than one start.
4. Halve the integration step on many states, and look at the worst state.
5. Compare each rule with one constant weight for all states. It is a strong and simple competitor.
6. Simulate each statistical test at your sample size, and check that it can pass.
7. Count each clipped, replaced or skipped value.
8. Record the seed, the code version, the device and the number of threads.
