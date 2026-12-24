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
