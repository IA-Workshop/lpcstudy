# Rules of the pendulum test

Approved by the owner on 2026-12-24 (local time), before any forecast on a real recording. The text for readers is the project document [Pendulum test: draft rules](https://claude.ai/artifact/X2sQUmd9Yso5xjKF8Ti6Fd). This page holds the same rules for the program. The recordings, the reserved launches and the suitability check are in [the preparation note](2026-12-25-dysts-preparation.md), Part 5.

**Claim.** The error law of [methods version 4](../../study/methods_v4.md) for the physics forecast holds on a real double pendulum. One Lyapunov time (LT) is 195 frames here.

## Procedure

1. *Fit.* Fit six constants (mass distribution, gravity, friction) to the 14 open launches.
2. *Practice.* Run the whole test on the open launches, each forecast from constants fitted to the others. This may correct the program or add a friction term. It may not change a limit below.
3. *Freeze.* Commit the program and the constants. The owner is asked again.
4. *Test.* Open the seven reserved launches one time, run the frozen program, report every number.

## Forecasts

- Readings: both arm angles, 7 times over the last 1 LT, with added Gaussian noise of 0.01 rad and 40 draws.
- Target: the angle of the lower arm, 1 LT ahead, against the film.
- States: 40 for each launch, evenly spaced, at least 1 LT apart, with at least 15% of the energy of both arms upright.
- Error E: root-mean-square over draws 2 to 40. Draw 1 gives the fitted state at which the law makes its prediction.

## Rules

| Rule | Passes if |
|---|---|
| P1 Warning | Misfit at most 1.10 and median E / prediction in 0.8 to 1.25, or misfit above 1.10 and median E / prediction above 1.25 |
| P2 Law | Explained share S above 0.5 |
| P3 Proportion | Slope of log E on log prediction in 0.8 to 1.2 |
| P4 Gain | S(gain at the horizon) − S(growth rate) above 0 |

- P1 uses medians over all test states. P2 to P4 use a 95% percentile interval of a bootstrap with blocks of 5 neighboring states within each launch, 2,000 resamples. Pass: entirely inside. Fail: entirely outside. Otherwise inconclusive.
- The law holds on the pendulum if P1, P2 and P3 pass with a misfit of at most 1.10. P4 is read by itself.
- With a misfit above 1.10 the answer is "cannot tell" for P2 to P4. Their numbers are still reported.
- Reported without a verdict: alignment, the forecast that copies the most similar stored motion, estimated against filmed speeds, states left out, fits that did not converge.

The limits of P1 were set after 12 simulated runs. Those runs are in the project files, folder `dysts-real-data-plan/pendulum/rehearsal`.

## Practice on the open launches (2026-12-25)

Everything in this section used only the 14 open launches. No reserved launch was opened, and no limit changed. The numbers are practice results, not evidence for the claim.

**Corrections to the program.**

- *Markers.* The markers do not sit exactly on the joints, and their picture positions carry constant offsets of 1 to 2 px. `calibrate_markers` finds the offsets from the condition that the arms are rigid. The scatter of the arm lengths falls from about 1.4 px to about 0.6 to 0.75 px. The estimated camera noise is now about 0.0010 rad (upper arm) and 0.0017 rad (lower arm).
- *Rest angles.* Two constants give the angle of each arm at rest, 0.008 and 0.013 rad. The picture axis is not exactly vertical.
- *Dry friction.* Two constants give a friction that does not depend on the speed. The fit now has ten constants, not six.

**Results.** Each launch was forecast from constants fitted to the other 13. 560 states.

| | First run | Corrected program | Corrected, noise 0.02 rad | Corrected, noise 0.03 rad |
|---|---|---|---|---|
| Added noise (rad) | 0.01 | 0.01 (approved) | 0.02 | 0.03 |
| Misfit | 1.557 | 1.304 | 1.101 | 1.057 |
| Median E / prediction | 2.28 | 1.96 | 1.36 | 1.23 |
| Explained share S | 0.49 [0.46, 0.60] | 0.57 [0.54, 0.67] | 0.69 [0.67, 0.78] | 0.71 [0.67, 0.79] |
| Slope | 0.80 [0.76, 0.87] | 0.85 [0.81, 0.93] | 0.85 [0.82, 0.92] | 0.82 [0.78, 0.89] |
| S(gain) − S(growth) | 0.25 [0.18, 0.30] | 0.24 [0.18, 0.28] | 0.27 [0.20, 0.31] | 0.27 [0.20, 0.32] |
| P1 | pass (warning) | pass (warning) | pass (warning) | pass (no warning) |
| P2, P3, P4 | cannot tell | cannot tell | cannot tell | pass, inconclusive, pass |

The two runs with more noise are exploratory. They were made after the results at 0.01 rad were known.

**Reading.** At 0.01 rad the equations, not the readings, limit the forecast: the errors are twice the prediction, and the misfit says so. With readings three times as noisy, the reading error dominates and the misfit allows a verdict.

**What the equations still miss.** Over a window of 1 LT the median reduced chi-square against the camera noise is 7.7, not 1. These additions were tried and did not remove it: quadratic friction, an angle offset between the arms, harmonic errors of the angles, a time shift, and a support that yields to the force of the pendulum. The cause is open.

**Fits that did not finish.** At 0.01 rad, 541 of 22,400 fits still lowered their cost by more than 1e-6 in the last step. They stay in the results.

**Frozen constants,** fitted to all 14 open launches with seed 20261225. The tool computes them again and prints them:

```
9.673452272686191, 0.7393870709028965, 671.6169169074881, 68.93060413086384,
0.16299320691188784, 0.06646265597403819, 0.9336759205259786,
0.5351170250521209, 0.007826489359341165, 0.01309149227832528
```

## Approval of the test (2026-12-25)

The owner approved opening the seven reserved launches one time, at both noise levels: 0.01 rad (the approved rules) and 0.03 rad (added after practice). Both runs use the frozen program of commit 3503c27 and the same limits. Both are reported, whatever they give. The verdict of the approved rules is the one at 0.01 rad. The verdict at 0.03 rad is a second result, and its noise level was chosen with knowledge of the practice results.

## Result on the reserved launches (2026-12-25)

The seven reserved launches (0, 5, 8, 11, 13, 16, 19) were opened one time, after the approval above was committed. The program had not changed since commit 3503c27, and the fitted constants equal the frozen ones exactly. 280 states, 11,200 fits per noise level. Brackets give 95% intervals.

| | 0.01 rad (approved rules) | 0.03 rad (added after practice) |
|---|---|---|
| Misfit | 1.328 | 1.052 |
| Median E / prediction | 2.15 | 1.234 |
| P1 Warning | pass (warning) | pass (no warning) |
| P2 Law: S | 0.55 [0.47, 0.65], cannot tell | 0.75 [0.69, 0.84], pass |
| P3 Proportion: slope | 0.84 [0.77, 0.93], cannot tell | 0.86 [0.804, 0.92], pass |
| P4 Gain: S(gain) − S(growth) | 0.20 [0.13, 0.26], cannot tell | 0.25 [0.17, 0.32], pass |
| The law holds | not decided | yes |
| Alignment (no verdict) | −0.09 [−0.13, −0.03] | 0.03 [−0.02, 0.09] |
| Physics error, median (rad) | 0.087 | 0.143 |
| Error of the copied motion, median (rad) | 0.84 | 0.87 |
| Physics better than copied motion | 92% of states | 90% of states |
| Speed error, upper and lower arm, median (rad/s) | 0.050, 0.117 | 0.086, 0.204 |
| Fits that did not finish | 145 | 112 |

A separate script recomputed the medians, the explained shares and the slopes from the stored states, with its own bootstrap. All agree, and the intervals differ by at most 0.02 from the program's.

**Reading.**

- At the approved noise, the warning works on a real system: the misfit is above 1.10, and the errors are twice the prediction. The law gets no verdict there.
- At 0.03 rad the law holds by the approved limits, narrowly on two of them. The lower end of the slope interval is 0.804 against a limit of 0.80. The median ratio is 1.234 against 1.25. The errors are still 23% larger than the prediction, and the misfit does not warn of that.
- The result at 0.03 rad is weaker evidence than one at the approved noise, because that noise level was chosen after the practice results. The launches themselves were unseen.
- It is one pendulum. The test says nothing about blending.

For the visual explainer, the frozen program ran again on the reserved launches to export the fitted start states. The errors and predictions of all 560 cases equal the stored ones bit for bit. Nothing was changed or chosen from that run except three example moments for display.
