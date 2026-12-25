# Screens: try an idea quickly

<!-- techlint: ste flavored -->

A *screen* is a small exploratory run that tests an idea before it earns a study run. It uses development seeds only, and it takes minutes. Its numbers are never study results. A useful idea is run again in double precision.

This page explains the two screens in `lpcstudy/screens/`. Read the [method page](method.md) first: it explains the two forecasts and the four conditions. The [Glossary of terms](#glossary-of-terms) and the [Glossary of symbols](#glossary-of-symbols) are at the end.

| Screen | Question | Command |
|---|---|---|
| Conditions | How much of the forecast error do the conditions explain? | `python3 tools/screen.py --out runs/dev/screen` |
| Error budget | Does an error come from the start state or from wrong equations? | `python3 tools/screen.py --study budget --out runs/dev/budget` |

Time is in steps, and 30 steps are one Lyapunov time. Errors are measured against the noise-free truth, in units of $\sigma_x$, the standard deviation of the signal. The signal $x$ is the observed variable. A *state* is the start point of a forecast. For each state, a screen repeats the forecast with several random draws of the noise. A *measured error* is the root mean square over these draws.

Some systems must stay unseen until the sealed run of version 4. The tool refuses them.

## Screen 1: the conditions

The forecast by the equations is latent-state propagation (PLP). The forecast by analog is context parroting (CP). To first order, the error of each one after $H$ steps is a product:

$$e(H) = \varepsilon \, g_H \, a_H,$$

where:

- $\varepsilon$ is the *starting error*, the size of the error of the start state (whitened units, in which the attractor has unit covariance).
- $g_H$ is the *gain*, the largest factor by which a small starting error grows in the observation after $H$ steps.
- $a_H$ is the *alignment*, from 0 to 1. It is the part of the gain that occurs, because the error does not lie along the most sensitive direction.

For PLP, the starting error is $\varepsilon = \rho \nu$. Here $\rho$ is the noise level (a fraction of $\sigma_x$), and $\nu$ is the *observability factor*, the state error for unit noise in the readings. For CP, the starting error is the *mismatch*: the distance from the state to its analog. CP also copies the noise of the analog reading, and this noise adds in squares.

The screen measures how much of the variation of the log error, from state to state, each product explains. The score is $R^2$, the explained share of the variance. No coefficient is fitted, except one constant offset. The *Shapley share* divides the explained variance among the factors in a fair way: it averages over all orders in which the factors can enter.

The screen compares each product with an alternative:

| Prediction | What it changes |
|---|---|
| `without` | Starting error and gain, without alignment. The other predictions are compared with it |
| `with_alignment` | Adds the alignment |
| `with_alignment_at_estimate` | The same, but computed at the estimated state, so it uses no truth |
| `with_rate` | Replaces the gain by $\exp(L H)$, where $L$ is the mean growth rate of the state (per step) |
| `with_curvature` | Adds the factor $\sqrt{1 + c^2}$. The *curvature* $c$ is the second-order part of the PLP error over the first-order part |

Three fixed rules in `rules.py` say if alignment, gain and curvature are useful. Each rule needs a higher $R^2$ and a Shapley share of at least 0.05.

## Precision modes

The study computes in float64. A consumer graphics processor (GPU) does float64 arithmetic at 1/64 of its float32 rate, so screen 1 can choose its arithmetic:

- `double`: float64 throughout.
- `single`: float32 throughout.
- `paired`: each state is the sum of two float32 numbers that are not added. The second number keeps what each addition of the Runge-Kutta increment rounds off (error-free `two_sum`). The vector field stays in float32, and there is no float64 arithmetic on the device. This is the two-float state of Barad (2026), arXiv:2611.05365.

The pair removes the part of the rounding error that accumulates, because each Runge-Kutta step adds an increment to the state.

In all three modes the reference orbit is float64 on the CPU. Thus the modes use the same states and the same noise, and their results can be compared state by state.

The least-squares fits factor the matrix $A$, the sensitivity of the readings to the start state. They do not factor the product of the transpose of $A$ and $A$. That product squares the condition number, which measures how much a problem amplifies rounding errors. In float32, that decides if $\nu$ is usable at the worst-observed states.

## Screen 2: the error budget

PLP fits a start state to the noisy readings, then integrates its equations. Its error has two causes: the noise of the readings (*start error*) and wrong equations (*model error*). This screen predicts both from the local geometry, and measures both in a controlled test. It needs double precision, because the model error without noise can be close to the rounding error of float32.

### The prediction

Take one orbit of the *believed equations*, those that the forecaster uses, and one orbit of the true equations, from the same start state. Their first-order difference follows

$$m_{k+1} = J_k m_k + d_k,$$

where:

- $m_k$ is the difference of the two orbits after $k$ steps. It is zero at $k = 0$.
- $J_k$ is the Jacobian of one true step.
- $d_k$ is the difference of one believed step and one true step.

The fit sees this difference in the readings, and it moves the start state to hide it. The two parts of the error $H$ steps after the window are

$$S_H = \rho \, \lVert G_H A^+ \rVert, \qquad B_H = m_H - G_H A^+ m_{\mathrm{w}}, \qquad E_H = \sqrt{S_H^2 + B_H^2},$$

where:

- $S_H$ is the *start size*. It is the starting error of screen 1 with its gain and alignment.
- $B_H$ is the *model part*. It has a sign, and it has no noise in it.
- $E_H$ is the predicted error. The noise has mean zero, so the two parts add in squares.
- $A$ is the sensitivity of the readings to the start state, and $A^+$ is its pseudoinverse.
- $G_H$ is the sensitivity of the observation $H$ steps after the window.
- $m_{\mathrm{w}}$ is the difference at the reading times. In these formulas, $m_H$ and $m_{\mathrm{w}}$ are the observed component, in units of $\sigma_x$.

$B_H$ needs the true equations. Thus the budget explains errors in a controlled test. It does not detect a fault in practice.

Two more quantities show what the readings can tell:

- The *visible part* is the root mean square of $m_{\mathrm{w}}$ that is left after the fit, over the root mean square that noise leaves. Much below 1, the window cannot show that the equations are wrong.
- The *mimic share* belongs to a false term. Take its $B_H^2$ over all states, in units of $S_H^2$. The mimic share is the part of it that some change of the named parameters reproduces. Near 1, forecast errors cannot tell the false term from wrong parameters.

### The test

| Case | Believed equations |
|---|---|
| `exact` | The true equations |
| `parameters` | Each parameter is wrong by 5 %, with the signs of `Study.setup` |
| `term` | The first equation has a false term $q \sin(3u)$ |

Here $u$ is the normalized observation. The amplitude $q$ gives the term a root mean square of about 5 % of that equation. To first order, a missing term is the same case with the opposite sign. The long-window method uses the same cases.

The measured start error is that of the exact equations with noise. The measured model error is that of the wrong equations without noise.

### The rules

The rules were fixed before the first run. They are for one Lyapunov time (30 steps) and for errors of 5 %:

- `size_rule`: $E_H$ explains at least half of the variation of the log error from state to state, with no fitted coefficient. It also explains more than $S_H$ alone and more than $|B_H|$ alone.
- `blame_rule`: a state is *clear* if one measured part is at least twice the other. The geometry blames the larger predicted part. For each cause with at least 10 clear states, at least 80 % must be blamed correctly.

The visible part and the mimic share are reported, with no rule.

## The code

| Module | Job |
|---|---|
| `conditions.py` | Run screen 1 |
| `condition_scores.py` | Score the predictions of screen 1 |
| `error_budget.py` | Run screen 2 |
| `wrong_equations.py` | Make the wrong equations of the test |
| `budget_geometry.py` | Predict the start size, the model part and the visible part |
| `budget_scores.py` | Score the budget, the blame and the mimic share |
| `trial.py` | Give both screens the same states, readings and fits |
| `tables.py` | Select horizons and usable states. A state with a value that is not finite or not positive is dropped and counted |
| `rules.py` | The fixed rules of both screens |
| `fission_loop.py` | An exploratory system, [a coolant loop that fission heats](fission_loop.md). No screen uses it yet |

The gain, the alignment, the fits and the precision modes are in `lpc/alignment/`.

## Glossary of terms

| Term | Definition | First use |
|---|---|---|
| alignment | The part of the gain that occurs, from 0 to 1 | [Screen 1](#screen-1-the-conditions) |
| believed equations | The equations that the physics forecaster uses. They can be wrong | [The prediction](#the-prediction) |
| clear state | A state for which one measured part of the error is at least twice the other | [The rules](#the-rules) |
| CP | Context parroting, the forecast by analog | [Screen 1](#screen-1-the-conditions) |
| CPU | Central processing unit, the main processor of a computer | [Precision modes](#precision-modes) |
| curvature | The second-order part of the PLP error over the first-order part | [Screen 1](#screen-1-the-conditions) |
| gain | The largest factor by which a small starting error grows in the observation | [Screen 1](#screen-1-the-conditions) |
| GPU | Graphics processing unit, a processor that does many calculations at once | [Precision modes](#precision-modes) |
| measured error | The root mean square of the error over the noise draws of one state | [Introduction](#screens-try-an-idea-quickly) |
| mimic share | The part of the model part of a false term that wrong parameters can reproduce | [The prediction](#the-prediction) |
| mismatch | The distance from the state to its analog | [Screen 1](#screen-1-the-conditions) |
| model error | The part of the error that wrong equations cause | [Screen 2](#screen-2-the-error-budget) |
| model part | The predicted model error, with its sign | [The prediction](#the-prediction) |
| observability factor | The state error for unit noise in the readings | [Screen 1](#screen-1-the-conditions) |
| PLP | Latent-state propagation, the forecast by the equations | [Screen 1](#screen-1-the-conditions) |
| screen | A small exploratory run with development seeds | [Introduction](#screens-try-an-idea-quickly) |
| Shapley share | A fair division of the explained variance among the factors | [Screen 1](#screen-1-the-conditions) |
| start error | The part of the error that the noise of the readings causes | [Screen 2](#screen-2-the-error-budget) |
| start size | The predicted start error | [The prediction](#the-prediction) |
| starting error | The size of the error of the start state, before it grows | [Screen 1](#screen-1-the-conditions) |
| state | The start point of a forecast | [Introduction](#screens-try-an-idea-quickly) |
| visible part | What the fit leaves of the model difference in the readings, over what noise leaves | [The prediction](#the-prediction) |

## Glossary of symbols

| Symbol | Meaning | Units | First use |
|---|---|---|---|
| $A$, $A^+$ | Sensitivity of the readings to the start state, and its pseudoinverse | $\sigma_x$ per whitened unit, and the inverse | [Precision modes](#precision-modes) |
| $a_H$ | Alignment after $H$ steps | 1 | [Screen 1](#screen-1-the-conditions) |
| $B_H$ | Model part of the predicted error | $\sigma_x$ | [The prediction](#the-prediction) |
| $c$ | Curvature | 1 | [Screen 1](#screen-1-the-conditions) |
| $d_k$ | Difference of one believed step and one true step | state units | [The prediction](#the-prediction) |
| $E_H$ | Predicted error | $\sigma_x$ | [The prediction](#the-prediction) |
| $e(H)$ | Forecast error after $H$ steps | $\sigma_x$ | [Screen 1](#screen-1-the-conditions) |
| $G_H$ | Sensitivity of the observation $H$ steps after the window to the start state | $\sigma_x$ per whitened unit | [The prediction](#the-prediction) |
| $g_H$ | Gain after $H$ steps | $\sigma_x$ per whitened unit | [Screen 1](#screen-1-the-conditions) |
| $H$ | Forecast horizon | steps | [Screen 1](#screen-1-the-conditions) |
| $J_k$ | Jacobian of one true step | 1 | [The prediction](#the-prediction) |
| $k$ | Index of the step, from 0 | n/a | [The prediction](#the-prediction) |
| $L$ | Mean growth rate of the state over one Lyapunov time | per step | [Screen 1](#screen-1-the-conditions) |
| $m_k$, $m_H$, $m_{\mathrm{w}}$ | Difference of the believed and the true orbit after $k$ steps, at the horizon, and at the reading times | state units, then $\sigma_x$ | [The prediction](#the-prediction) |
| $q$ | Amplitude of the false term | units of the first equation | [The test](#the-test) |
| $R^2$ | Explained share of the variance of the log error | 1 | [Screen 1](#screen-1-the-conditions) |
| $S_H$ | Start size | $\sigma_x$ | [The prediction](#the-prediction) |
| $u$ | Normalized observation | 1 | [The test](#the-test) |
| $x$ | Observed variable, the signal | signal units | [Introduction](#screens-try-an-idea-quickly) |
| $\varepsilon$ | Starting error | whitened units | [Screen 1](#screen-1-the-conditions) |
| $\nu$ | Observability factor | whitened units per $\sigma_x$ | [Screen 1](#screen-1-the-conditions) |
| $\rho$ | Noise level | fraction of $\sigma_x$ | [Screen 1](#screen-1-the-conditions) |
| $\sigma_x$ | Standard deviation of the signal | signal units | [Introduction](#screens-try-an-idea-quickly) |
