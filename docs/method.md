# The method: when to trust the past, and when the physics

<!-- techlint: ste flavored -->

Some moments in chaos are easier to forecast than others. This page explains how the study measures that, and what it does with the answer. It follows the order of the project website: one signal, four conditions, groups of moments, and the mix of two forecasts. The [Glossary of terms](#glossary-of-terms) and the [Glossary of symbols](#glossary-of-symbols) are at the end.

You need calculus and some linear algebra. You do not need to know chaos theory. To see the method run, start the [first example](../examples/README.md), which takes less than a minute.

## The problem

*Chaos* is motion that follows fixed rules but is hard to forecast, because small errors grow quickly. The *state* of a system is the list of all values that describe it at one moment. Each system of the study has a state of three values. We measure only one of them over time, with some noise. That measured quantity is the *signal*, $x$.

There are two natural ways to forecast the signal:

- **Copy the past.** Find the past moment that looks most like the present one, and copy what happened after it. This past moment is the *match*, also called an analog. In the code and the study documents, this forecast has the name *context parroting* (CP).
- **Solve the equations.** Estimate the full state from the recent signal. Then solve the equations of the system forward from that state. In the code, this forecast has the name *latent-state propagation* (PLP).

The first way needs a long record and no equations. The second way needs equations and a good estimate of the state. Which one is better can change from moment to moment. The method asks which properties of the present moment tell us how long each forecast lasts, and how to mix the two.

## Conventions

- The signal is divided by its standard deviation $\sigma_x$, so $x$ has no units. The noise level $\rho$ is a fraction of $\sigma_x$. The main setting of the study is $\rho$ = 0.01.
- Time is in steps. A *Lyapunov time* (LT) is the time in which a small error grows by a factor of e (about 2.7), on average. For each system, 1 LT is 30 steps.
- States are *whitened*: they are shifted, scaled and rotated so that each component has variance 1 and the components have no correlation. Thus distances between states have no units.

## Step 1: describe the present by its recent past

One value of the signal does not show the full state. The recent past fills the gap. Put the present value and six earlier values in a list:

$$\mathbf{X}_t = (x_t,\; x_{t-\tau},\; x_{t-2\tau},\; \ldots,\; x_{t-6\tau}),$$

where:

- $\mathbf{X}_t$ is the *delay vector* of the moment $t$ (dimensionless).
- $\tau$ is the delay between neighboring values (3 to 5 steps, set for each system).

Takens' theorem says why this can work. If the list has more than twice as many values as the state, then for typical systems and signals, different states give different lists. The state has three values, so the list has 2 × 3 + 1 = 7.

## Step 2: measure the four conditions

A *local predictability condition* (LPC) is a property of one moment that affects how well we can forecast from it. There are four. For each one, a low value is good for the forecast.

| Condition | The question | What is measured |
|---|---|---|
| Recurrence | Have we been here before? | $R$, the distance to the best match |
| Observability | Do we know exactly where we are? | $\nu$, the error of the state for each unit of noise |
| Instability | How fast do small errors grow? | $\bar\Lambda$, the growth rate of a small error |
| Noise sensitivity | Can a little noise fool us? | $N$, how much noise moves the match |

### Recurrence: have we been here before?

$$R = \min_j \lVert \mathbf{X} - \mathbf{X}_j \rVert,$$

where $\mathbf{X}$ is the delay vector of the present, and $\mathbf{X}_j$ is the delay vector of the past moment $j$ in the record. The value $R$ is dimensionless.

If $R$ is small, the system was in nearly the same state before. The match then starts close to the truth. A longer record makes $R$ smaller.

### Observability: do we know exactly where we are?

$$\nu^2 = \mathrm{tr}\big[(\mathbf{J}^{\mathsf T}\mathbf{J})^{-1}\big],$$

where:

- $\mathbf{J}$ is the matrix of derivatives of the seven values in $\mathbf{X}$ with respect to the three components of the state (dimensionless).
- $\mathrm{tr}$ is the trace, the sum of the diagonal of a matrix.
- $\mathsf T$ marks the transpose of a matrix.

If the state changes a little and the seven values change a lot, the signal shows the state well. Then $\mathbf{J}$ is large and $\nu$ is small. Noise of size $\rho$ in the signal becomes an error of about $\rho\nu$ in the estimated state. Thus a large $\nu$ is bad, although the name is "observability".

### Instability: how fast do small errors grow?

$$\bar\Lambda = \text{slope of } \ln g_H \text{ against } H,$$

where:

- $H$ is the *horizon*, the number of steps ahead.
- $g_H$ is the *amplifier*: how much larger a small error of the state is in the signal after $H$ steps (dimensionless).
- $\bar\Lambda$ is the slope of a line fitted over 30 steps (1/step).

The average growth rate is the same for the whole system, but $\bar\Lambda$ is different for each moment. This is the reason why some moments are easier than others.

### Noise sensitivity: can a little noise fool us?

$$N^2 = \frac{1}{7\rho^2}\,\Big\langle \lVert \mathbf{X}_B - \langle\mathbf{X}_B\rangle \rVert^2 \Big\rangle,$$

where:

- $\mathbf{X}_B$ is the delay vector of the match $B$, found again for each new draw of the noise.
- $\langle\cdot\rangle$ is the mean over the draws.
- $N$ is dimensionless.

If $N$ = 0, noise never changes the match. If $N$ = 1, the match moves by about as much as the noise.

## Why these four

Each forecast starts with an error, and then the system makes that error grow. For small errors, this is a product:

$$\text{error after } H \text{ steps} \;\approx\; \text{starting error} \times g_H.$$

The conditions describe the two factors:

- **Recurrence** sets the starting error of the copied past, because the match is not exactly the present state.
- **Observability** sets the starting error of the equations, because the estimated state has an error of about $\rho\nu$.
- **Instability** sets the growth, which is the same for both forecasts.
- **Noise sensitivity** asks if noise makes us select a different match.

This picture also gives the time until a forecast fails. An error that starts at $e_0$ and grows at the rate $\bar\Lambda$ reaches the tolerance $\theta$ after about $\ln(\theta/e_0)/\bar\Lambda$ steps. Here $e_0$ and $\theta$ are errors of the signal, in units of $\sigma_x$. Thus a ten times better start adds a fixed number of steps, not ten times as many.

## Step 3: sort the moments into groups

Four numbers for each moment are hard to picture. A *regime* is a group of moments with similar conditions. Two splits give four groups that are easy to name:

| Group | Error growth | Second split |
|---|---|---|
| Calm and familiar | slow | the match is close |
| Calm but unfamiliar | slow | the match is distant |
| Sensitive but clear | fast | the signal shows the state |
| Sensitive and unclear | fast | the signal does not show the state well |

The website and the first example split at the middle value. The study fits a decision tree instead, so its groups follow the data.

## Step 4: mix the two forecasts

The *hybrid* forecast is a weighted mean:

$$\hat{x} = w\,\hat{x}_{\mathrm{C}} + (1 - w)\,\hat{x}_{\mathrm{P}},$$

where:

- $\hat{x}$ is the mixed forecast. A hat marks a forecast.
- $\hat{x}_{\mathrm{C}}$ is the forecast that copies the past, and $\hat{x}_{\mathrm{P}}$ is the forecast from the equations.
- $w$ is the weight on the past, from 0 to 1.

The mean squared error of the mix is a parabola in $w$, so the best weight has a formula (Theorem P1):

$$w^* = \mathrm{clip}\left(\frac{E_{\mathrm{P}} - C}{E_{\mathrm{C}} + E_{\mathrm{P}} - 2C},\; 0,\; 1\right),$$

where:

- $E_{\mathrm{C}}$ and $E_{\mathrm{P}}$ are the mean squared errors of the two forecasts, over draws of the noise.
- $C$ is the mean product of the two errors.
- $\mathrm{clip}$ limits the value to the range from 0 to 1.

The formula shows two things. First, the forecast with the smaller error gets more weight. Second, a mix helps most if the two errors have opposite signs, because they then cancel.

Nobody knows the true errors at the time of the forecast. Thus the study needs a weight that uses only the conditions. If the two starting errors are independent and have the same shape, the growth cancels:

$$w^* \approx \frac{\delta^2}{\varepsilon^2 + \delta^2},$$

where $\varepsilon$ is the starting error of the copied past, and $\delta$ is the starting error of the equations. This is the *separation formula*. Recurrence and observability estimate $\varepsilon$ and $\delta$, with four constants that are fitted on separate moments. The study tests if real systems obey this formula. It also compares it with other rules, such as one weight for all moments and a small neural network.

## What the study found

- The equations are usually the better forecast when they are exact.
- The conditions say more about how long a forecast lasts than about the best mix.
- Instability is the best clue to how long a forecast lasts, and observability is second. Noise sensitivity adds almost nothing.
- The copied past earns more weight when the signal is noisier or the record is longer.
- Growth does not cancel fully from the best weight, so the separation formula is only an approximation.

These sentences are a summary. The [results guide](results_guide.md) gives each tested claim, its verdict, and its limits. All results come from simulations of three systems with exact equations.

## Two ways to find the present state

The repository has two methods to estimate the state for the equations. They answer different questions, so their names stay separate:

- **The study method** fits the state to the 7 values of the delay vector, then mixes the two forecasts. It asks how much each forecast should count. All results above use it.
- **The long-window method** fits the state to every sample of several Lyapunov times. It also asks if the equations explain those samples, corrects their parameters if they do not, and says how far ahead they hold. It is development work, not a confirmed result. See the [note on the long-window method](agent/notes/2026-12-24-long-window-method.md) and the [note on the trust horizon](agent/notes/2026-12-24-trust-horizon.md).

A new version of the study method is a draft. This page describes version 3, which gave the results. The [roadmap](../ROADMAP.md) has the status.

## Use the method on another problem

The method needs four things:

1. a signal at equal time steps
2. a record of its past that returns near most states
3. equations of the system, for all conditions except recurrence and noise sensitivity
4. the noise level of the signal.

The code can measure the four conditions of a signal from a system outside the study. This was checked for one simulated system with exact equations. The fit of the mix needs moments with known true errors, so on a new problem it must come from a simulation. That step is not tested yet.

## From the idea to the code

| Idea | Where in the code |
|---|---|
| Delay vector | `delay_vectors` in `lpc/signal/delay_vectors.py` |
| Match and recurrence $R$ | `AnalogLibrary.query` in `lpc/forecast/analog.py` |
| Observability $\nu$ | `make_observability` in `lpc/conditions/observability.py` |
| Amplifier $g_H$ and instability $\bar\Lambda$ | `make_amplification` and `growth_exponent` in `lpc/conditions/instability.py` |
| Noise sensitivity $N$ | `retrieval_spread` in `lpc/forecast/analog.py` |
| Estimate of the state | `StateEstimator` in `lpc/state/estimator.py` |
| Both forecasts | `forecast_draws` in `lpcstudy/evaluation/draws.py` |
| Best weight $w^*$ | `oracle_weight` in `lpc/blend/weight.py` |
| Separation formula and the other rules | `lpc/blend/` |
| Time until a forecast fails | `realized_horizon` in `lpc/horizon/crossing.py` |

The [code map](code_map.md) shows where each part of the code is. The theorems, their proofs and the exact design are in the [study design, version 3](study/proposal_and_methods_v3.md).

## Glossary of terms

| Term | Definition | First use |
|---|---|---|
| amplifier | The factor by which the system multiplies a small error of the state, as seen in the signal some steps later. | [Instability](#instability-how-fast-do-small-errors-grow) |
| chaos | Motion that follows fixed rules but is hard to forecast, because small errors grow quickly. | [The problem](#the-problem) |
| CP | Context parroting, the forecast that copies what followed the best match. | [The problem](#the-problem) |
| delay vector | The list of the present value of the signal and six earlier values, at a fixed delay. | [Step 1](#step-1-describe-the-present-by-its-recent-past) |
| horizon | The number of steps ahead. The horizon of a forecast is the number of steps until its error passes the tolerance. | [Instability](#instability-how-fast-do-small-errors-grow) |
| hybrid | The weighted mean of the two forecasts. Also called blend or mix. | [Step 4](#step-4-mix-the-two-forecasts) |
| LPC | Local predictability condition: a property of one moment that affects how well we can forecast from it. | [Step 2](#step-2-measure-the-four-conditions) |
| LT | Lyapunov time: the time in which a small error grows by a factor of e, on average. 1 LT = 30 steps. | [Conventions](#conventions) |
| match | The past moment whose delay vector is closest to the present one. Also called analog. | [The problem](#the-problem) |
| PLP | Latent-state propagation, the forecast that estimates the state and solves the equations. | [The problem](#the-problem) |
| regime | A group of moments with similar conditions. | [Step 3](#step-3-sort-the-moments-into-groups) |
| separation formula | The weight that follows if error growth cancels: it uses only the two starting errors. | [Step 4](#step-4-mix-the-two-forecasts) |
| signal | The one quantity that we measure over time. | [The problem](#the-problem) |
| state | All values that describe the system at one moment. | [The problem](#the-problem) |
| whitened | Shifted, scaled and rotated so that each component has variance 1 and no correlation with the others. | [Conventions](#conventions) |

## Glossary of symbols

| Symbol | Meaning | Units | First use |
|---|---|---|---|
| $B$ | The match | n/a | [Noise sensitivity](#noise-sensitivity-can-a-little-noise-fool-us) |
| $C$ | Mean product of the two forecast errors | 1 | [Step 4](#step-4-mix-the-two-forecasts) |
| $e_0$ | Starting error, as seen in the signal | 1 | [Why these four](#why-these-four) |
| $E_{\mathrm{C}}$ | Mean squared error of the copied past | 1 | [Step 4](#step-4-mix-the-two-forecasts) |
| $E_{\mathrm{P}}$ | Mean squared error of the equations | 1 | [Step 4](#step-4-mix-the-two-forecasts) |
| $g_H$ | Amplifier after $H$ steps | 1 | [Instability](#instability-how-fast-do-small-errors-grow) |
| $H$ | Horizon | steps | [Instability](#instability-how-fast-do-small-errors-grow) |
| $j$ | Index of a past moment in the record | n/a | [Recurrence](#recurrence-have-we-been-here-before) |
| $\mathbf{J}$ | Derivatives of the delay vector with respect to the state | 1 | [Observability](#observability-do-we-know-exactly-where-we-are) |
| $N$ | Noise sensitivity | 1 | [Step 2](#step-2-measure-the-four-conditions) |
| $R$ | Recurrence distance | 1 | [Step 2](#step-2-measure-the-four-conditions) |
| $t$ | Time | steps | [Step 1](#step-1-describe-the-present-by-its-recent-past) |
| $w$ | Weight on the copied past | 1 | [Step 4](#step-4-mix-the-two-forecasts) |
| $w^*$ | Best weight on the copied past | 1 | [Step 4](#step-4-mix-the-two-forecasts) |
| $x$ | Signal, divided by $\sigma_x$ | 1 | [The problem](#the-problem) |
| $\hat{x}$ | Mixed forecast of the signal | 1 | [Step 4](#step-4-mix-the-two-forecasts) |
| $\hat{x}_{\mathrm{C}}$ | Forecast that copies the past | 1 | [Step 4](#step-4-mix-the-two-forecasts) |
| $\hat{x}_{\mathrm{P}}$ | Forecast from the equations | 1 | [Step 4](#step-4-mix-the-two-forecasts) |
| $\mathbf{X}, \mathbf{X}_t, \mathbf{X}_j, \mathbf{X}_B$ | Delay vector of the present, of moment $t$, of past moment $j$, and of the match | 1 | [Step 1](#step-1-describe-the-present-by-its-recent-past) |
| $\delta$ | Starting error of the equations | 1 | [Step 4](#step-4-mix-the-two-forecasts) |
| $\varepsilon$ | Starting error of the copied past | 1 | [Step 4](#step-4-mix-the-two-forecasts) |
| $\theta$ | Largest error that we accept, the tolerance | 1 | [Why these four](#why-these-four) |
| $\bar\Lambda$ | Instability: growth rate of a small error over the next 30 steps | 1/step | [Step 2](#step-2-measure-the-four-conditions) |
| $\nu$ | Observability factor | 1 | [Step 2](#step-2-measure-the-four-conditions) |
| $\rho$ | Noise level, as a fraction of $\sigma_x$ | 1 | [Conventions](#conventions) |
| $\sigma_x$ | Standard deviation of the measured variable | units of the variable | [Conventions](#conventions) |
| $\tau$ | Delay between neighboring values of the delay vector | steps | [Step 1](#step-1-describe-the-present-by-its-recent-past) |
| $\mathrm{clip}$ | Limits a value to a range | n/a | [Step 4](#step-4-mix-the-two-forecasts) |
| $\mathrm{tr}$, $\mathsf T$ | Trace and transpose of a matrix | n/a | [Observability](#observability-do-we-know-exactly-where-we-are) |
| $\langle\cdot\rangle$ | Mean over the draws of the noise | n/a | [Noise sensitivity](#noise-sensitivity-can-a-little-noise-fool-us) |
