# Long-window method, version 2: the trust horizon

Development work, approved by the owner on 2026-12-24. This page was committed before the first run of version 2. The results are at the end, and the criteria do not change after the runs.

Version 1 is defined in [the note on the long-window method](2026-12-24-long-window-method.md). It is not the study method, and that stays so for version 2. Terms: 1 Lyapunov time (LT) is 30 steps; ρ is the noise level as a fraction of σ_x; the *valid time* of a forecast is the first horizon at which its error exceeds 0.2 σ_x.

## Why a second version

Version 1 calls equations "adequate" if they explain the last 4 LT of the signal. On Chua, DEV-1 they did, but a leftover parameter error of 0.14% limited the forecast before the start error did. So "adequate" needs a range: *adequate up to which horizon*, and *what ends the forecast there*.

## What is new

1. **Parameter uncertainty.** The library fit gives the covariance matrix of the relative parameter changes, not only the best values. It says which equation errors the library cannot exclude.
2. **Divergence from the equations alone.** Draw 100 parameter sets from that covariance. For each, run the corrected and the drawn equations from the same 100 fitted states and record when they differ by more than 0.2 σ_x. The median over the states is the *equation horizon* of the draw.
3. **Divergence from the start alone.** Draw one start error for each window from the covariance of the window fit. Run the corrected equations from both states. The median is the *start horizon*.
4. **Statement.** The *trust horizon* is the 5% quantile of the equation horizon over the draws: up to there, the leftover equation error alone does not end the forecast, with 95% confidence. The *share* is the fraction of the draws in which the equation horizon is shorter than the start horizon. A share near 1 means that the equations end the forecast, and near 0 that the start does.
5. **Misfit limit.** A small library leaves larger parameter errors, and these raise the misfit even if the form of the equations is right. After a correction, the limit is 1.05 plus the 95% quantile of the misfit that the parameter covariance predicts for the windows. Before a correction the limit stays 1.05.
6. **Failed search.** "Cannot tell" now says whether the parameter search converged. If it did not, the answer rests on a failed search.

None of these steps uses the true states or the true equations. If the verdict is "cannot tell", there is no trust horizon, because the covariance describes only errors of the named parameters.

A check on the version 1 data (DEV-0 to DEV-2, each library cut into thirds, 27 fits) showed that the parameter errors are about as large as their standard errors, so the covariance is usable. On Chua, DEV-1 a third of the segments was left out, and there the errors all had the same sign. That is a warning, not a calibration.

## Test

Seeds: DEV-3, DEV-4, DEV-5. They are new to this method. Every registered development seed has been used for something else before. ρ = 1%, 400 calibration and 400 test states, horizons up to 12 LT. Library sizes 10 000 and 1000. The smaller one has about 3 times the parameter error, which should shorten the equation horizon by about ln(sqrt(10)) = 1.15 LT.

Cells: *parameters* (each 5% wrong) on 3 systems, 3 seeds and 2 libraries, so 18 cells. *Extra term* on Chua only, where it is hardest to refuse, 3 seeds and 2 libraries, so 6 cells.

The measured quantities use the truth, which the method never sees. All use the noise-free signal and are medians over the 400 test states:

- *measured equation horizon*: the corrected equations from the true states;
- *measured start horizon*: the exact equations from the long fit;
- *measured valid time*: the corrected equations from the long fit.

## Pass criteria

- **E1, the bound holds.** The measured equation horizon is at least the trust horizon in at least 15 of the 18 parameter cells. If the bound is right, each cell misses with a probability of 5%, and 4 or more misses have a probability of 1%.
- **E2, no systematic error.** The mean over the 18 cells of the measured equation horizon minus the median predicted one is within ±0.8 LT. The size of one random parameter error changes the horizon by about 1.1 LT (one standard deviation of the log of a normal variable), so ±0.8 is 3 standard errors.
- **E3, the start horizon.** The predicted start horizon is within 0.5 LT of the measured one in all 9 cells with the 10 000 library.
- **E4, both together.** The measured valid time lies between the 1% and 99% quantiles of the predicted valid time with both errors drawn, widened by 0.3 LT for the sampling error of a median, in at least 16 of the 18 cells.
- **E5, the verdicts.** "Parameters corrected" in all 18 parameter cells, and "cannot tell" in all 6 cells with the extra term.

A parameter cell with a wrong verdict has no statement, so it counts as a miss in E1 and E4 and is left out of E2.

The share has no criterion, because these cells may not include one that the equations clearly end. It is reported.
