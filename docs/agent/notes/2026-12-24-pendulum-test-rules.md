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
