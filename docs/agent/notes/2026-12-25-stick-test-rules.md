# Rules of the swinging-stick test

Approved by the owner on 2026-12-25, before any practice run. The text for readers is the project document [Swinging-stick test](https://claude.ai/artifact/KUjFkptnjbz9gZa6wuHq26). The recordings, the reserved clips and the suitability check are in [the preparation note](2026-12-25-dysts-preparation.md), Part 7. The rules follow [the pendulum test](2026-12-24-pendulum-test-rules.md), and the cause rules follow [the cause analysis](2026-12-25-pendulum-causes.md).

**Known before these rules.** On the open clips 1, 5, 15 and 84, forecasts from readings without added noise had a median error of 7.8 and 8.1 degrees after 1 LT. No error law and no cause has been computed on any clip.

**Claims.** (1) The error law of methods version 4 for the physics forecast holds on a second real system. (2) The program can name why a forecast fails.

## Procedure

1. *Practice* on the 57 open clips. This may correct the reading of the angles (the camera height differs between videos) and the program. It may not change a limit below.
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

## First practice on the open clips (2026-12-25, commit a8a4d16)

The program forecast each clip from constants that were fitted to the other three quarters of the 57 open clips: 342 states at each noise level, 40 draws. No image was misread and no fit was unfinished. These numbers are practice, not a test result.

**Changes made during practice.** None changes a limit.

- The equations got a steady torque on each stick. It cut the median error after 1 LT, from readings at every image and without added noise, from 0.18 to 0.04 rad for stick 1 and from 0.15 to 0.11 rad for stick 2, on clips not used for the fit. The cause is unknown. A drive in the base is possible.
- A correction of the reading angles (up to 8 harmonics for each stick) improved the error of stick 2 by about 10% and changed that of stick 1 by even less, so it was left out.
- The state fit now adds the readings in stages, tries each guess in two ways, and continues a fit that is not finished. Before, some fast motions stopped at a wrong minimum in every draw. On 4 clips with 288 fits, 5 fits still miss the lowest known cost.

| Rule | 0.03 rad (main) | 0.01 rad |
|---|---|---|
| Misfit | 1.098 | 1.66 |
| Median E / prediction | 1.68 | 3.40 |
| P1 Warning | fail | pass |
| P2 Law, S (95%) | pass, 0.65 (0.56 to 0.72) | cannot tell |
| P3 Slope (95%) | inconclusive, 0.87 (0.798 to 0.928) | cannot tell |
| P4 Gain - growth (95%) | pass, 0.17 (0.08 to 0.28) | cannot tell |

| Rule | Named | Cannot tell | Confirmed (95%) | Commonest name | Practice verdict |
|---|---|---|---|---|---|
| C1 Source, both levels | 366 | 318 | 85.5% (81 to 89) | 74.3% | pass |
| C1 at 0.03 rad only | 97 | 245 | 82.5% | 56.7% | not a rule |
| C1 at 0.01 rad only | 269 | 73 | 86.6% | 85.5% | not a rule |
| C2 Amplifier, 0.03 rad | 141 | 39 | 84.4% (78 to 90) | 67.4% | pass |

**Reading.** Even at 0.03 rad the equations cause much of the error. The misfit does not show this: it is 1.098 against the limit of 1.10. Its bootstrap interval is 1.08 to 1.11, so on the reserved clips P1 can pass or fail by chance, and the law as a whole will probably not hold.

With the computed motion as the truth, E / prediction is 0.99, S is 0.88 and the slope is 1.00 at 0.03 rad. So the law describes what noisy readings do, and the excess error comes from the equations.

**Exploratory, no verdict.** Add the error of unknown pushes to the prediction: sqrt(law^2 + (strength x push)^2). The strength is estimated from other clips. It is 0.028 to 0.030 at both noise levels, although each level estimated it alone. The slope becomes 0.99 (0.91 to 1.07) at 0.03 rad and 0.93 (0.79 to 1.07) at 0.01 rad. The medians E / prediction are 0.81 and 0.71. A value near 0.67 to 1 is expected, because the equation error is one draw for each state and not a root mean square. The same numbers will be reported for the reserved clips, without a verdict.

## Second practice with better equations (2026-12-25)

The owner chose "Improve the equations first" on the decision card. The reserved clips stayed closed. Only open clips were used, and no limit changed.

**Search.** The leftover change of speed over 1 s was repeatable: pairs of close states from different clips had correlations of 0.60 (stick 1) and 0.52 (stick 2). About 25 candidate terms were scored on clips that were not used for the fit.

**Kept.** 40 sizes of reading errors and 2 constants of drag:

- The drag of the air on stick 2, which counts the motion of its hinge.
- A reading error that depends on the angle of the stick (about 5 mrad for stick 1).
- A reading error of the form of a tilted camera.
- A reading error in proportion to the speed, as from a camera that records the rows of an image one after the other (about 1 ms).

**Dropped.** A magnet in the base looked likely at first, but forecasts were as good without it. Friction that grows with the load, other friction laws, a rocking stand, a finer pull between the sticks and a pull that depends on direction did not help either, or not beyond the kept terms. The steady torque on stick 2 was removed, because the mean pull can replace it.

**Effect.** From readings at every image, without added noise, the median error after 1 LT on clips not used for the fit fell from 0.057 to 0.049 rad (stick 1) and from 0.080 to 0.067 rad (stick 2), as the mean of two halves. The correlations of close pairs fell to 0.12 and 0.27 (pairs within 0.3 instead of 0.25, so the comparison is approximate). What is left is mostly not a function of the state, so a better equation of the state can gain little more.

The constants now come from changes of speed over 24 and 60 images, without the slower fit of windows. One RK4 step for each image replaces three. This changes an angle by 4e-6 rad (median) after 1 LT.

| Rule | 0.03 rad (main) | 0.01 rad |
|---|---|---|
| Misfit | 1.071 | 1.49 |
| Median E / prediction | 1.52 | 3.05 |
| P1 Warning | fail | pass |
| P2 Law, S (95%) | pass, 0.67 (0.59 to 0.73) | cannot tell |
| P3 Slope (95%) | inconclusive, 0.84 (0.77 to 0.90) | cannot tell |
| P4 Gain - growth (95%) | pass, 0.17 (0.09 to 0.27) | cannot tell |

| Rule | Named | Cannot tell | Confirmed (95%) | Commonest name | Practice verdict |
|---|---|---|---|---|---|
| C1 Source, both levels | 355 | 329 | 81.7% (78 to 86) | 68.5% | pass |
| C1 at 0.03 rad only | 103 | 239 | 75.7% | 67.0% | not a rule |
| C1 at 0.01 rad only | 252 | 90 | 84.1% | 82.9% | not a rule |
| C2 Amplifier, 0.03 rad | 129 | 36 | 88.4% (83 to 93) | 63.6% | pass |

With the computed motion as the truth, E / prediction is 1.01 at 0.03 rad.

**Exploratory, no verdict.** With the error of unknown pushes added to the prediction, at 0.03 rad: E / prediction 0.85, slope 0.91 (0.81 to 1.01), S 0.66 (0.57 to 0.74). At 0.01 rad: 0.72, 0.85 (0.71 to 0.98), 0.48 (0.34 to 0.59).

## Freeze

The constants are in `lpcstudy/survey/stick_frozen.json`, fitted to all 57 open clips. The commit that adds this section is the freeze and replaces the one of the first practice. After approval, read clips 41 to 68 with `tools/stick_test.py read --reserved`, then run `tools/stick_test.py test` one time.
