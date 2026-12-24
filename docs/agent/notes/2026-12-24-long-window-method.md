# Long-window method: definition and pass criteria

Development work, approved by the owner on 2026-12-24. This page was committed before the first run on a development seed. The results are at the end, and the criteria do not change after the runs.

Terms: 1 Lyapunov time (LT) is 30 steps, the time in which a small error grows by a factor of e. ρ is the noise level, as a fraction of σ_x, the standard deviation of the observed signal. The *analog forecaster* (CP) copies what followed the most similar past pattern. The *physics forecaster* (PLP) estimates the hidden state and integrates the equations.

## Two methods, kept apart

| | Study method | Long-window method |
|---|---|---|
| Question | How much should each forecast count? | Are the equations adequate, and if not, what is wrong? |
| Start state | Fit to 7 delay samples | Fit to every sample of the last 4 LT (121 samples) |
| Use of the library | Copied, as the analog forecast | Fitted, to correct the named parameters of the equations |
| Data and physics meet | After the forecast, in the blend weight | Before the forecast, in the equations |
| Wrong equations | The weight moves toward the analog | The parameters are corrected, or the answer is "cannot tell" |
| Code | `estimation.py`, `allocation.py`, `pipeline.py` (unchanged) | `window_fit.py`, `correction.py`, `tools/long_window.py` |
| Output | `results.json` | `long_window.json` |
| Status | Holds the sealed results | Exploratory. Its numbers never stand beside a sealed result |

No module of the study method imports the long-window method.

## Procedure of the long-window method

1. **Long fit.** Fit the state at the start of the window to all 121 samples by least squares. The window grows from 1 LT in steps of 0.5 LT, so that each fit starts the next. The fit runs from 10 candidate states and keeps the lowest cost. The candidates come from an orbit of the believed equations, never from the true states.
2. **Misfit test.** The misfit of one window is its cost divided by ρ² and by the 118 degrees of freedom. The *misfit ratio* is the median misfit of the 400 calibration windows, divided by the median that noise alone gives. The equations are *adequate* if the ratio is at most 1.05: errors of the equations add no more than about 5% to the noise variance. With noise alone, the standard error of the ratio is 1.25 · sqrt(2/118) / sqrt(400) = 0.008, so the limit is 6 standard errors above 1.
3. **Parameter correction.** If the equations are not adequate, fit one relative change of each named parameter to the 10 000 library samples, together with the start state of each library segment. Then repeat the misfit test on the calibration windows. The verdict is "parameters corrected" if the ratio is now at most 1.05, and "cannot tell" if it is not.

The method knows ρ, as the study's rules do.

## Comparison

Systems: Lorenz-63, Rössler, Chua. Seeds: DEV-0, DEV-1, DEV-2. ρ = 1%, library 10 000, 400 calibration states and 400 test states, one noise draw for each state. The study arms use the estimator settings of the `full` preset.

Three cases of the believed equations: *exact*; *parameters* (each parameter 5% wrong, with the random signs of `Study.setup`); *extra term* (a false `sin(3u)` in the first equation, `u` the standardized x, with a root-mean-square size of 5% of that equation's).

The arms change one thing at a time:

| Arm | Start state | Equations | Analog |
|---|---|---|---|
| Study physics | 7 samples | as believed | no |
| Study constant blend | 7 samples | as believed | one weight per horizon |
| Long fit | 121 samples | as believed | no |
| Long fit, corrected | 121 samples | parameters corrected | no |

"Study physics" to "long fit" shows the effect of the window alone. "Long fit" to "long fit, corrected" shows the effect of the correction alone.

The score is the valid time: the first horizon at which the error against the noisy signal exceeds 0.2 σ_x. The table gives the Kaplan-Meier median over the 400 test states. The mean squared error at 1 LT is reported, with no criterion, because a few large misses decide it.

## Pass criteria

- **C1, long fit.** With exact equations, the median valid time of the long fit is at least 0.5 LT above that of the study physics, in all 9 cells (3 systems, 3 seeds).
- **C2, misfit test.** The verdict is right in all 27 cells: "adequate" for exact equations, "parameters corrected" for wrong parameters, "cannot tell" for the extra term.
- **C3, correction.** With 5% wrong parameters, in all 9 cells: each corrected parameter is within 0.5% of its true value, and the median valid time of the corrected long fit is at least 0.5 LT above the study's constant blend and at most 0.5 LT below the long fit with exact equations.

A cell that fails is reported as a failure. A change of the method after a failure is a new version, with its own criteria and new development seeds.

These limits were chosen after exploratory runs on other data (2026-12-24, separate code and seeds), which gave a gain of about 1.2 to 1.6 LT for the long fit and parameter errors of about 0.1%. So the criteria test whether those findings hold in the study code. They are not a blind prediction.

## Results, 2026-12-24

All 27 cells ran once, in a cloud container on the CPU, with the code of commit 1222463. A run with 40 states on Lorenz-63, DEV-0, checked the program before that. No criterion or limit changed after it.

| Criterion | Result |
|---|---|
| C1, long fit | Pass, 9 of 9 cells |
| C2, misfit test | Pass, 27 of 27 cells |
| C3, correction | **Fail**, 8 of 9 cells. Chua, DEV-1 lost 0.93 LT against exact equations; the limit is 0.5 LT |

Median valid time in LT, as the range over the three seeds:

| System | Believed equations | Study physics | Study constant blend | Long fit | Long fit, corrected | Verdict |
|---|---|---|---|---|---|---|
| Lorenz-63 | exact | 2.73 | 2.27 to 2.47 | 4.13 to 4.33 | | adequate |
| | parameters | 0.73 to 0.77 | 1.10 to 1.20 | 0.03 to 0.13 | 4.10 to 4.23 | parameters corrected |
| | extra term | 0.90 to 1.00 | 1.30 to 1.43 | 0.03 | 0.03 | cannot tell |
| Rössler | exact | 3.63 to 3.83 | 3.20 to 3.27 | 4.63 to 4.83 | | adequate |
| | parameters | 0.63 to 1.07 | 1.97 to 2.20 | 0.13 | 4.57 to 4.70 | parameters corrected |
| | extra term | 0.30 to 0.33 | 2.10 to 2.43 | 0.03 | 0.03 to 0.07 | cannot tell |
| Chua | exact | 3.10 to 3.33 | 2.60 to 2.83 | 4.50 to 4.77 | | adequate |
| | parameters | 0.07 to 0.23 | 1.33 to 1.77 | 0.03 | 3.57 to 4.47 | parameters corrected |
| | extra term | 1.43 to 1.57 | 1.83 to 1.87 | 0.73 to 0.90 | 2.53 to 2.80 | cannot tell |

### What this says about why forecasts diverge

1. **With exact equations, only the start error is left, and it sets the divergence time.** The long fit changes nothing except the start state, and it moves the divergence 0.8 to 1.6 LT later.
2. **With wrong equations, a better fit to the past does not help.** The long fit then diverges sooner than the 7-sample fit in all 18 cells. No start state makes wrong equations follow a long signal, so the best compromise is far from the true state. A short window hides the fault, because the start state absorbs it.
3. **That conflict is the evidence for the cause.** The misfit ratio is 0.99 to 1.02 with exact equations and 10 or more with wrong ones. After the correction it is 0.99 to 1.03 if parameters were the only fault, and at least 1.3 if a term was false.
4. **The correction names the fault.** Each 5% error was found to within 0.14%. With a false term, the fitted parameters move to wrong values (up to 69% on Rössler), and the misfit test refuses that explanation.

### Why Chua, DEV-1 failed

A separate check, made after the result, ran the corrected equations from the *true* start states. Then only the leftover equation error can cause divergence. The table compares it with the long fit under exact equations, where only the start error can.

| Cell | Equation error alone | Start error alone | Both |
|---|---|---|---|
| Chua, DEV-1 | 4.12 | 4.50 | 3.57 |
| The other 8 cells | 5.27 to 7.83 | 4.13 to 4.83 | 4.10 to 4.70 |

In 8 cells the start error is the first limit. In Chua, DEV-1 the leftover parameter error is. It is 0.10% to 0.14% in three parameters, 2 to 3 of its standard errors, against 0.03% or less in Chua, DEV-0. The believed equations of that cell have an orbit on one side of the attractor only, so they gave poor starts and 82 of 217 library segments were left out. That is not the cause: a second correction from the corrected equations used all 217 and gave the same parameters.

The misfit test passed this cell with 1.026. So the test does not see an equation error that matters only after its window of 4 LT. "Adequate" means adequate over the window, not at each horizon.

### Limits

- On Lorenz-63 with a false term, the parameter search did not converge in 1 of 3 seeds, and it did not move the parameters there. "Cannot tell" was the right answer, but in that cell it rests on a failed search. The verdict does not yet separate the two reasons. Rössler, DEV-0 with a false term also stopped at the iteration limit.
- The mean squared error at 1 LT with exact equations fell in 7 of 9 cells and rose in 2 (Lorenz-63, DEV-2: 0.038 to 0.046; Chua, DEV-0: 0.013 to 0.017). A few large misses decide it: some windows still fit a wrong state.
- No forecast error was clipped, and no fit failed.
- The size of the misfit ratio does not measure the size of the equation error, because error growth over the window multiplies it.
- One noise level, one library size, one false term, and simulated Gaussian noise of known size.
- After "cannot tell", the method gives no forecast of its own. The study blend was better there on Lorenz-63 and Rössler.
