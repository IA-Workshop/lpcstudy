# Rules of the swinging-stick test

Approved by the owner on 2026-12-25, before any practice run. The text for readers is the project document [Swinging-stick test](https://claude.ai/artifact/KUjFkptnjbz9gZa6wuHq26). The recordings, the reserved clips and the suitability check are in [the preparation note](2026-12-25-dysts-preparation.md), Part 7. The rules follow [the pendulum test](2026-12-24-pendulum-test-rules.md), and the cause rules follow [the cause analysis](2026-12-25-pendulum-causes.md).

**Known before these rules.** On the open clips 1, 5, 15 and 84, forecasts from readings without added noise had a median error of 7.8 and 8.1 degrees after 1 LT. No error law and no cause has been computed on any clip.

**Claims.** (1) The error law of methods version 4 for the physics forecast holds on a second real system. (2) The program can name why a forecast fails.

## Procedure

1. *Practice* on the 57 open clips. This may correct the reading of the angles (the camera moves in some clips) and the program. It may not change a limit below.
2. *Freeze.* Commit the program and the constants, fitted to open clips only. The owner is asked again.
3. *Test.* Open the 28 reserved clips (41 to 68) one time, run the frozen program, report every number.

## Forecasts

- One Lyapunov time (LT) is 156 images (2.6 s).
- Readings: both angles, 7 times over the last 1 LT, with added Gaussian noise and 40 draws. Noise: 0.03 rad for the main verdict, and 0.01 rad as a second run. Both are fixed now.
- Target: the angle of the second stick, 1 LT ahead, against the film.
- States: 6 for each clip, 1 LT apart, so 168 in all.
- Error E: root-mean-square over draws 2 to 40. Draw 1 gives the state at which the law makes its prediction.
- A clip with more than 1% misread images is left out and counted.

## Rules

| Rule | Passes if |
|---|---|
| P1 Warning | Misfit at most 1.10 and median E / prediction in 0.8 to 1.25, or misfit above 1.10 and median E / prediction above 1.25 |
| P2 Law | Explained share S above 0.5 |
| P3 Proportion | Slope of log E on log prediction in 0.8 to 1.2 |
| P4 Gain | S(gain at the horizon) - S(growth rate) above 0 |
| C1 Source | The named source, readings or equations, is confirmed by its repair in at least 75% of the named moments, and more often than the commonest name would be |
| C2 Amplifier | The same for gain, alignment and size of the start error |

- P1 uses medians over all states. P2 to P4 use a 95% bootstrap interval, 2,000 resamples of whole clips. Pass: entirely inside. Fail: entirely outside. Otherwise inconclusive. With a misfit above 1.10 they get "cannot tell".
- C1 names a source only if its probability is at least 75%. This is the stricter rule made after the pendulum results, so this is its first test on new data. Both noise levels count together. C2 uses 0.03 rad.
- C1 and C2 also report how often the program says "cannot tell". Fewer than 40 named moments give no verdict.
- The law holds on this system if P1, P2 and P3 pass at 0.03 rad with a misfit of at most 1.10.

## Limits of the test

- One device. Some reserved clips can come from the same video as open clips, because the source cut long videos.
- The pull between the sticks was found in open clips and is fitted, not derived.
