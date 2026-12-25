# Phase J: what does each condition add?

<!-- techlint: ste flavored -->
<!-- techlint: allow A0 A1 A2 A3 A4 A5 H2a H2e H3c Q-N M-1 M-2 M-3 M-4 M-5 M-7 M-8 R1 R2 R3 S2 C1 C2 C3 P1 P3 -->

This page explains the design behind the code in `lpcstudy/phase_j/`. Read the [method page](method.md) first: it explains the two forecasts and the four conditions. The [Glossary of terms](#glossary-of-terms) and the [Glossary of symbols](#glossary-of-symbols) are at the end.

The method has four local predictability conditions. Phase J asks how much each one helps with two decisions: how to mix the forecasts, and how far ahead to trust the mix. It has five experiments:

| Experiment | Question | Code |
|---|---|---|
| A | What do we lose if we drop one condition? How do the four share the credit? | `allocation_tables.py`, `horizon_tables.py` |
| B | Does a pair of conditions add more than its two members alone? | `pair_tables.py` |
| C | Can one description of the moment serve both decisions? | `joint/` |
| D | Is the profile better than simpler or richer predictors? | `allocation_tables.py`, `horizon_tables.py` |
| E | Why do some results differ between systems? | `mechanisms/` |

`analysis.analyze_system` runs A, B and D on one system, and `joint/analysis.analyze_joint` runs C. The code reads a state dump (`lpcstudy.dump`, schema /3) and never runs a forecast.

Every number of this code is a *development estimate*. It comes from a development seed, and it is for exploration only. No number passes or fails. Each result gets a *reading*: a fixed phrase for its interval. The authors chose the phrases before they saw the results of the experiment. No reading claims a cause, and no result goes beside a sealed result.

The original documents are in the archive. They are the [phase J plan](archive/notes/2026-10-26-phase-j-lpc-contribution-plan.md) and the [phase J mathematics specification](archive/notes/2026-10-26-phase-j-math-spec.md), called "the math spec" here and in the code. The math spec governs where the two differ. The governing design of the study is [proposal and methods, version 3](study/proposal_and_methods_v3.md). The sealed results are in Part 3 of the [results guide](results_guide.md).

## What the code knows about a moment

A *state* is the start point of a forecast. For each state, the study repeats the forecast with many random draws of the measurement noise. The forecast by analog, context parroting (CP), has the error $e_C$. The forecast by the equations, latent-state propagation (PLP), has the error $e_P$. Both are errors against the noise-free truth, in units of $\sigma_x$, the standard deviation of the signal. Three averages over the draws describe the state at each horizon:

$$E_C = \langle e_C^2 \rangle, \qquad E_P = \langle e_P^2 \rangle, \qquad C = \langle e_C e_P \rangle,$$

where $\langle\cdot\rangle$ is the mean over the noise draws. These *moments* have squared error units.

The *profile* of a state holds its four conditions: recurrence $R$, observability $O$, instability $I$ and noise sensitivity $N$. It has two versions:

- The *oracle* profile uses the true state. There is one row for each state.
- The *deployable* profile uses only the observations. There is one row for each of the $E$ evaluation draws of a state.

The training states are the construction split, then the calibration split. The secondary question Q-N uses the same order. (Q-N asks if the noise sensitivity adds information to the other three conditions.) The plan says "trained on construction" for experiment C. The code reads that as the same training states.

## The first decision: how to mix

The *allocation* sets the weight $w$ on CP at each evaluation horizon, with one fit for each horizon (math spec, section M-1). Two quantities of the state decide the best weight:

$$\kappa = E_C + E_P - 2C, \qquad u = \frac{E_P - C}{\kappa},$$

where:

- $\kappa$ is the *curvature* (squared error units). It is also the mean of $(e_C - e_P)^2$.
- $u$ is the weight with the smallest expected error, before a clip (dimensionless).

The expected squared error of a weight is the parabola $V(w) = \kappa (w - u)^2 + V(u)$. A weight must be from 0 to 1, so the best one is $w^* = \mathrm{clip}(u, 0, 1)$. The cost of another weight is its *excess* (Theorem P1, version 3):

$$V(w) - V(w^*) = \kappa\left[(w - u)^2 - (w^* - u)^2\right].$$

The mean excess over the states is the decision loss $L_A$. A learned rule fits $u$ with the sample weight $\kappa$ divided by its training mean (section M-2). The code clips each prediction to the range from 0 to 1 and counts the clips. A second loss, $L_w$, is the same with $\kappa = 1$ and a fit with unit weights. It counts each state once, and it is reported beside $L_A$.

There are two ways to score a rule:

- The *moment form* uses the moments of the state. It scores the oracle profile.
- The *realized score* uses the errors of each draw. It is $S_i = \langle (g_{ij} e_C + (1 - g_{ij}) e_P)^2 \rangle$, the mean over the draws $j$. Here $g_{ij}$ is the weight of the rule for draw $j$ of state $i$. It scores the deployable profile (section M-8).

**Dependence bias.** A deployable weight depends on the noise of its draw. Thus $V$ in place of $S$ gives a slightly wrong score. The *dependence bias* is the part of the difference that comes from this dependence (`dependence.py`, addendum R3). The code reports it with an interval, and it does not gate a result.

The $z$ value of an earlier check is a secondary column. If $|z| > 4$ and the interval of the bias contains 0, the reading is "realized-noise outlier, no detectable dependence bias".

## The second decision: how far to trust

The *horizon* is the *crossing time* $T_c$ of the oracle hybrid, the mix with the weight $w^*$ at each horizon. It is the time at which the root-mean-square (RMS) error first exceeds the tolerance $\theta$. The code finds it between two steps by an interpolation that is linear in the log of the error (section M-4). $T$ is the first whole step above the tolerance, so $T_c$ rounded up is $T$. A state that is still accurate at the last step $H_{\max}$ is *censored*: we know only that its horizon is longer.

Three models predict the quantiles 0.1, 0.5 and 0.9 of $Y = \ln \min(T_c, H_{\max})$. They have three scores:

- the *pinball loss*, the loss that a quantile minimizes
- *Harrell's C*, the share of pairs of states that the model puts in the correct order, with the tie rules of section M-4
- the *coverage*, the share of states below the predicted quantile. It is exact for predictions below the cap. At the cap, a censored state is unknown. Thus the code also gives a bracket over all states, with the unknown states set to 0 and to 1

The *Lyapunov form* is a rival with no fitted function of the profile (section M-5, `horizon_scores.lyapunov_horizon`). It is not defined for each state, and the code counts the states where it is not.

## The learner

The models are gradient-boosted trees (`HistGradientBoosting` of scikit-learn).

- **Settings.** The hyperparameters are one setting of a small grid that was fixed in advance (`learner.GRID`). One of them is the setting of Q-N.
- **Choice of the setting.** Cross-validation on the training states chooses it for each model. It uses five blocks that are contiguous in time, and the decision loss of the model. A tie goes to the more regularized setting.
- **Rows.** The smallest leaf size counts states, not rows. A deployable model has $E$ rows for each state, and each row has $1/E$ of the weight of the state.
- **No conditions.** The empty set of conditions is a constant in closed form: rule A2 (one global weight per horizon), refitted on the training rows.

## Intervals and readings

The states follow one another in time, so they are not independent. The *moving-block bootstrap* draws blocks of 5 consecutive test states with replacement, which keeps their serial dependence. Each system has one set of resamples. All rows, decisions, profiles and horizons share it, and the models stay fixed. A resample *fails* if its value is not finite. Each failure is counted and goes to the unfavorable tail (section M-7).

- **Ratios.** The allocation rows use the mean squared error (MSE). They read the ratio of the simpler model to the richer model, with the margin 1.05 (`readings.ratio_reading`). The ratio of the excess losses and the share of the gain, $G$, are estimates without a reading.
- **Effective size.** A few states can dominate a mean. The *Kish effective size* of the values $x$ is $(\sum x)^2 / \sum x^2$. Two effective sizes matter: that of $\kappa$, and that of the excess of the reference rule. If one is below 50, the ratio reads "undetermined (n_eff < 50)". Deployable rows use the excess with $V$ substituted (addendum R2).
- **Many tests.** Holm's step-down method adjusts the p-values in each family. The families are the four drop-one rows of A, the six pairs of B, and the rungs of D against the full profile. The intervals of a family of $m$ rows have the level $1 - 0.05/m$.
- **Pairs.** The upper bound of the gain of a pair can be below 0. The reading is then `no interaction gain; the pair model fits worse` (addendum R1). The pair model then fits noise. This is not a negative interaction.
- **Estimates.** The Shapley shares and the reference columns are estimates with 95% intervals. A *Shapley share* is the mean drop of the loss when a condition joins the others, over all orders.
- **Theory gap.** The loss that remains with the exact profile is an upper bound of what the four conditions cannot explain (section M-2, rule 3). It is the floor of Theorem P3 plus the error of the learner.

## Experiment C: one profile, two decisions

The mathematics specification replaces the C2 design of the plan.

### C1: separate performance

`joint/rankings.c1_rows` puts the results of A and D for both decisions in one table, with no new fit. `shapley_rank_rows` gives the rank correlation of the Shapley shares of the two decisions on the oracle profile. It has only four items, so it is descriptive.

### C2: shared information

C2 asks if the output of one decision is enough to make the other. It runs on both profiles.

- *Forward bottleneck*: the horizon models see only the five allocation outputs $g$ (the clipped weights at the five evaluation horizons), not the profile. One more median model sees the output of a single horizon.
- *Reverse bottleneck*: the allocation models see only the three horizon quantiles $h$, not the profile.

A model can look too good if its inputs already saw the target. Thus the inputs of the training states are *cross-fitted*: a model that did not see a block of states predicts that block. There are five blocks in time order, and each of the five models has its own cross-validation. The test inputs come from the models that saw all training states.

The *retained skill* is

$$\frac{L(\text{constant}) - L(\text{bottleneck})}{L(\text{constant}) - L(F)},$$

where $L$ is the loss, and $F$ is the model with the full profile. The loss is the pinball loss at 0.5 for the horizon, the MSE for the $L_A$ rows, and $L_w$ for their companions. The companions are the reverse rows with unit weights, and the forward rows with the outputs $g_w$ of the $L_w$ fits. The readings are:

| Reading | Condition |
|---|---|
| "keeps most" | The 95% interval is above 0.5 |
| "loses most" | The 95% interval is below 0.5 |
| "not determined" | The interval contains 0.5, or the skill of $F$ is not established (its lower bound is not above 0), or a bound is infinite. For the $L_A$ rows, also if an effective size is below 50 |

The 1.05 margin also reads the MSE ratio of the bottleneck to $F$. `retention_comparison` gives the retained skill of the deployable profile minus that of the oracle profile. The reading is "not determined" if one of the two profiles is not determined for its full-profile skill or its effective size. In all other cases, it is "deployable retains less", "deployable retains more" or "no difference detected".

### C3: the full chain

C3 compares four policies that a user could run. One of them uses the Kaplan-Meier (KM) method, a standard estimate for censored data. Each policy gives a weight for steps 1 to $H_{\max}$ and a *trusted horizon* $q_{0.1}$, the predicted 10% quantile of the horizon.

| Policy | Weight | Trusted horizon |
|---|---|---|
| A2 + constant | Rule A2, one weight per horizon | The 10% quantile of its crossing time in training |
| A2 + h(F-hat) | The same | Quantile models on the deployable profile |
| A4 + KM leaf | Rule A4, the closed form | One quantile for each group (leaf) of rule A5, by the KM method |
| g(F-hat) + h(F-hat) | The learned allocation on the deployable profile | Quantile models on the deployable profile |

- **A2 on the full grid.** The code rebuilds the weight for each step and checks it bit for bit against the dumped weight at the five evaluation horizons.
- **A4 + KM leaf.** The *Kaplan-Meier curve* $S(H)$ is the estimated share of forecasts still accurate at step $H$, with censored forecasts included. The quantile is the smallest $H$ with $S(H) \le 0.9$. It uses the calibration pairs (state, draw) of the leaf. The dump has no errors of each draw for these pairs on the full grid, so the characteristic horizon replaces the realized one. Each table says so. A test leaf with no calibration pair takes the pooled quantile, and the code counts it.
- **g(F-hat) + h(F-hat).** The weights at the five horizons are extended to each step. They are linear in $\ln H$, and constant before the first horizon (8 steps) and after the last (120 steps). The horizon models train on the crossing time of this mix, with cross-fitted weights.

The joint metrics on the test states have 95% intervals:

- the realized MSE at each evaluation horizon, and its ratio to A2
- the *false-trust rate*, the share of draws with $T \le q_{0.1}$. The target is 10%. $T$ is the first passage of the draw, as in the main run
- the mean trusted horizon in Lyapunov times

The trusted horizon is at most $H_{\max}$. Thus a censored forecast is never a false trust, and the rate is exact.

## Experiment E: mechanisms

Experiment E describes three results of the study. The reference horizon $H_0$ is 1 Lyapunov time (30 steps). A *tercile* is one of three groups with equal counts, from low to high.

### Hypothesis H2a (separation)

H2a fixes the starting errors. It then says that the best weight does not depend on the horizon or on the instability. The two forecasts would then grow their errors at the same rate. The *mismatch* measures the difference:

$$m(H) = \ln\frac{E_C(H)}{E_C(H_0)} - \ln\frac{E_P(H)}{E_P(H_0)}.$$

An entry is kept only if both RMS errors are at most 0.5 $\sigma_x$, at $H$ and at $H_0$. The other entries are counted. The *drift* is $w^*(H) - w^*(H_0)$. For each tercile of $I$, the block gives three medians: the mismatch, the drift, and the uncentered error correlation $C / \sqrt{E_C E_P}$. The correlation uses every state. *Spearman's rho*, the correlation of the ranks, measures the association of $m$ with $I$.

A horizon is *usable* if it is after $H_0$ and has at least 50 kept states. The readings are:

- "consistent" if two statements are true at one usable horizon. First, the interval of rho is above 0.1 or below −0.1. Second, the median size of the drift is larger in the high tercile of $I$ than in the low one. Instability then enters the weight through uneven growth.
- "not consistent" if the interval of rho is between −0.1 and 0.1 at each usable horizon.
- "not determined" in all other cases, with the reason if no horizon is usable.

The margin is the same on both sides, so the two determined readings contradict each other (addendum S2).

### Hypothesis H2e (noise matching)

H2e says that the errors of the two forecasts become correlated as the library grows. The block uses the first test states, those of the library sweep. At each noise level, it compares the smallest and the largest library. In the full preset, they have 1,000 and 100,000 vectors. Two changes matter:

- the change of the error correlation. This correlation is centered over the oracle draws. It is 0 by convention where an error is constant over the draws, and these states are counted.
- the change of $R$, which is half of the change of the log of the squared starting error of CP. A starting error that is not finite or not positive is excluded and counted.

The block gives both changes for each tercile of the four conditions, and for each tercile of the change of $R$.

The plan stated a candidate mechanism before the data were seen: the correlation increases most where $R$ decreases most. The readings are:

- "consistent" if the interval of the median change of the correlation is above 0, and the interval of rho between the two changes is below 0.
- "not consistent" if the interval of rho is above 0, or the interval of the median is below 0.
- "not determined" in all other cases.

The code reads this two times: with all valid states, and with the states whose correlation is not 0 at both sizes. If the two readings differ, the result is "not determined (depends on the zero-variance convention)".

### Hypothesis H3c (a few regimes)

H3c says that a few groups of states (rule A5) do almost as well as the closed form (rule A4). The block repeats the ratio and interval of the main run, with no verdict. Then it describes each system:

- the share of the loss in the top 1% of the states
- the autocorrelation of the difference between the two rules, and of its block means
- the number of groups and their sizes
- the variance of the best weight in the groups and between them
- the shape of each condition: quantiles, skewness, excess kurtosis and the *Sarle bimodality coefficient*. A coefficient above 5/9 suggests more than one mode
- Spearman's rho of each pair of conditions
- the position of the top 1% of the states in the profile
- two signs of a switch between the two lobes of Lorenz-63. One is the percentile of the size of $x$. The other is a change of the sign of $x$ in the delay window

The plan stated the candidate explanation before the data were seen. The wide interval of Lorenz-63 comes from a heavy-tailed loss in the states with a high $I$. The narrow interval of Rössler comes from a profile with almost one mode. The readings of each seed are:

| Part | "consistent" | "not consistent" |
|---|---|---|
| Lorenz-63 | The top 1% of the states have at least 10% of the summed difference, and their median percentile of $I$ is at least 2/3 | The share is below 5%, or the percentile is below 1/2 |
| Rössler | Each condition of the deployable profile has a coefficient below 5/9 | Two or more conditions have a coefficient above 5/9 |
| Overall | Both parts are consistent | One part is not consistent |

All other cases are "not determined". So is the overall reading if an interval is missing, or if Lorenz-63 does not have the widest interval and Rössler the narrowest.

## Random numbers

- The bootstrap of A to D and of H2a uses `make_rng(seed, system, "bootstrap", "phase-J-contrib")`.
- The bootstrap of H2e uses `make_rng(seed, system, "bootstrap", "phase-J-H2e")`.
- `system_data.qn_cross_check` repeats the stream of Q-N on purpose, to reproduce its rows.
- The seed of scikit-learn is `sklearn_seed(seed, "phase-j-learner")`.

Nothing else is random. The folds and the sample for the interaction strength (Friedman's $H^2$) are fixed.

## Handled cases

The code counts each case that it handles, and never hides one:

- a curvature below $10^{-300}$
- a weight clipped to the range from 0 to 1
- quantile predictions that cross or that exceed the cap
- a horizon of one step, and an error that equals the tolerance exactly
- a training set with a single class, and a failed cross-validation fold
- an undefined Lyapunov form
- a test group with no calibration pair
- a failed resample

## Glossary of terms

| Term | Definition | First use |
|---|---|---|
| allocation | The decision on the weight of each forecast at each horizon | [The first decision](#the-first-decision-how-to-mix) |
| censored | Still accurate at the last step, so that only a lower limit of the horizon is known | [The second decision](#the-second-decision-how-far-to-trust) |
| coverage | The share of states below a predicted quantile | [The second decision](#the-second-decision-how-far-to-trust) |
| CP | Context parroting: the forecast that copies the future of the most similar past moment | [What the code knows](#what-the-code-knows-about-a-moment) |
| cross-fitted | Predicted by a model that did not see the state | [C2](#c2-shared-information) |
| crossing time | The time at which the RMS error first exceeds the tolerance | [The second decision](#the-second-decision-how-far-to-trust) |
| curvature | The mean squared difference of the two errors. It sets the cost of a wrong weight | [The first decision](#the-first-decision-how-to-mix) |
| dependence bias | The part of a score difference that comes from a weight that depends on the noise | [The first decision](#the-first-decision-how-to-mix) |
| deployable | Computed from the observations alone | [What the code knows](#what-the-code-knows-about-a-moment) |
| development estimate | A number on a development seed, for exploration | [Phase J](#phase-j-what-does-each-condition-add) |
| drift | The change of the best weight from the reference horizon | [H2a](#hypothesis-h2a-separation) |
| excess | The expected squared error of a weight minus that of the best weight | [The first decision](#the-first-decision-how-to-mix) |
| false-trust rate | The share of draws that fail at or before the trusted horizon | [C3](#c3-the-full-chain) |
| forward bottleneck | A horizon model that sees only the allocation outputs | [C2](#c2-shared-information) |
| Harrell's C | The share of comparable pairs that a model puts in the correct order | [The second decision](#the-second-decision-how-far-to-trust) |
| horizon | How far ahead a forecast stays within the tolerance | [The second decision](#the-second-decision-how-far-to-trust) |
| Kaplan-Meier (KM) curve | The estimated share of forecasts still accurate at each step, with censored forecasts included | [C3](#c3-the-full-chain) |
| Kish effective size | The number of equal values that would give the same concentration of a sum | [Intervals](#intervals-and-readings) |
| Lyapunov form | The rival rule that computes a horizon from the growth rate of small errors | [The second decision](#the-second-decision-how-far-to-trust) |
| mismatch | The difference of the log growth of the two errors | [H2a](#hypothesis-h2a-separation) |
| moment form | A score from the moments of a state | [The first decision](#the-first-decision-how-to-mix) |
| moments | The means of the squared errors and of their product over the noise draws | [What the code knows](#what-the-code-knows-about-a-moment) |
| moving-block bootstrap | A resampling method that draws blocks of consecutive states | [Intervals](#intervals-and-readings) |
| MSE | Mean squared error | [Intervals](#intervals-and-readings) |
| oracle | Computed from the true state | [What the code knows](#what-the-code-knows-about-a-moment) |
| pinball loss | The loss that a quantile minimizes | [The second decision](#the-second-decision-how-far-to-trust) |
| PLP | Latent-state propagation: the forecast that solves the equations from the estimated state | [What the code knows](#what-the-code-knows-about-a-moment) |
| profile | The four conditions of a state | [What the code knows](#what-the-code-knows-about-a-moment) |
| reading | One of a few fixed phrases for an interval | [Phase J](#phase-j-what-does-each-condition-add) |
| realized score | A score from the errors of each draw | [The first decision](#the-first-decision-how-to-mix) |
| retained skill | The share of the skill of the full model that a bottleneck keeps | [C2](#c2-shared-information) |
| reverse bottleneck | An allocation model that sees only the horizon outputs | [C2](#c2-shared-information) |
| RMS | Root mean square | [The second decision](#the-second-decision-how-far-to-trust) |
| Sarle bimodality coefficient | A number from the skewness and kurtosis that suggests more than one mode above 5/9 | [H3c](#hypothesis-h3c-a-few-regimes) |
| Shapley share | The mean drop of the loss when a condition joins the others, over all orders | [Intervals](#intervals-and-readings) |
| Spearman's rho | The correlation of the ranks of two variables | [H2a](#hypothesis-h2a-separation) |
| state | The start point of a forecast | [What the code knows](#what-the-code-knows-about-a-moment) |
| tercile | One of three groups with equal counts | [Experiment E](#experiment-e-mechanisms) |
| trusted horizon | The predicted 10% quantile of the horizon | [C3](#c3-the-full-chain) |
| usable | After the reference horizon, with at least 50 kept states | [H2a](#hypothesis-h2a-separation) |

## Glossary of symbols

| Symbol | Meaning | Units | First use |
|---|---|---|---|
| $C$ | Mean of the product of the two errors | squared error | [What the code knows](#what-the-code-knows-about-a-moment) |
| $E$ | Number of evaluation draws of each state | 1 | [What the code knows](#what-the-code-knows-about-a-moment) |
| $E_C$, $E_P$ | Mean squared error of CP and of PLP | squared error | [What the code knows](#what-the-code-knows-about-a-moment) |
| $e_C$, $e_P$ | Error of CP and of PLP | $\sigma_x$ | [What the code knows](#what-the-code-knows-about-a-moment) |
| $F$ | The model with the full profile | n/a | [C2](#c2-shared-information) |
| $G$ | Share of the possible gain that a rule reaches | 1 | [Intervals](#intervals-and-readings) |
| $g$, $g_w$ | Clipped weights of the learned allocation, fitted with $L_A$ and with $L_w$ | 1 | [C2](#c2-shared-information) |
| $g_{ij}$ | Weight of a rule for draw $j$ of state $i$ | 1 | [The first decision](#the-first-decision-how-to-mix) |
| $H$ | Horizon | steps | [C3](#c3-the-full-chain) |
| $H_0$ | Reference horizon, 1 Lyapunov time | steps | [Experiment E](#experiment-e-mechanisms) |
| $H_{\max}$ | Last step of a forecast | steps | [The second decision](#the-second-decision-how-far-to-trust) |
| $H^2$ | Friedman's interaction strength | 1 | [Random numbers](#random-numbers) |
| $h$ | The three predicted quantiles of the horizon | log steps | [C2](#c2-shared-information) |
| $I$ | Instability | 1 per Lyapunov time | [What the code knows](#what-the-code-knows-about-a-moment) |
| $i$, $j$ | Index of a state, index of a draw | n/a | [The first decision](#the-first-decision-how-to-mix) |
| $L$ | A loss | depends on the row | [C2](#c2-shared-information) |
| $L_A$ | Mean excess | squared error | [The first decision](#the-first-decision-how-to-mix) |
| $L_w$ | Mean excess with $\kappa = 1$ | 1 | [The first decision](#the-first-decision-how-to-mix) |
| $m$ | Number of rows of a family | 1 | [Intervals](#intervals-and-readings) |
| $m(H)$ | Mismatch at the horizon $H$ | 1 | [H2a](#hypothesis-h2a-separation) |
| $N$ | Noise sensitivity | 1 | [What the code knows](#what-the-code-knows-about-a-moment) |
| $O$ | Observability, the log of the starting error of PLP in noise units | 1 | [What the code knows](#what-the-code-knows-about-a-moment) |
| $q_{0.1}$ | Trusted horizon | steps | [C3](#c3-the-full-chain) |
| $R$ | Recurrence, the log of the starting error of CP in noise units | 1 | [What the code knows](#what-the-code-knows-about-a-moment) |
| $S(H)$ | Share of forecasts still accurate at step $H$ | 1 | [C3](#c3-the-full-chain) |
| $S_i$ | Realized score of state $i$ | squared error | [The first decision](#the-first-decision-how-to-mix) |
| $T$ | First step with an error above the tolerance | steps | [The second decision](#the-second-decision-how-far-to-trust) |
| $T_c$ | Crossing time | steps | [The second decision](#the-second-decision-how-far-to-trust) |
| $u$ | Best weight before the clip | 1 | [The first decision](#the-first-decision-how-to-mix) |
| $V(w)$ | Expected squared error of the weight $w$ | squared error | [The first decision](#the-first-decision-how-to-mix) |
| $w$, $w^*$ | Weight on CP, and its best value | 1 | [The first decision](#the-first-decision-how-to-mix) |
| $x$ | The signal. In the Kish effective size, any list of values | $\sigma_x$ | [Intervals](#intervals-and-readings) |
| $Y$ | Log of the horizon, with the cap $H_{\max}$ | log steps | [The second decision](#the-second-decision-how-far-to-trust) |
| $z$ | Difference divided by its standard error | 1 | [The first decision](#the-first-decision-how-to-mix) |
| $\theta$ | Error tolerance | $\sigma_x$ | [The second decision](#the-second-decision-how-far-to-trust) |
| $\kappa$ | Curvature | squared error | [The first decision](#the-first-decision-how-to-mix) |
| $\sigma_x$ | Standard deviation of the signal | units of the signal | [What the code knows](#what-the-code-knows-about-a-moment) |
| $\langle\cdot\rangle$ | Mean over the noise draws | n/a | [What the code knows](#what-the-code-knows-about-a-moment) |
